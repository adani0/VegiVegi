"""Score direct spike models against stored prices on the same 2026 dates."""
import argparse
import json
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from paired_spike_metrics_intervals import BLOCK_LENGTHS, DRAWS, block_weights, weighted_metrics


ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "model_results/four_crop_exact7_frozen_paper_v01"
OUT = ROOT / "model_results/four_crop_exact7_direct_spike_2026_v01"
PRICE = ROOT / "model_results/four_crop_exact7_diffs_2026_v01/spike20_paired_v02/matched_prices.csv"
DATE = "경매일자"
KEYS = ["item", DATE, "resolved_at"]
GROUPS = {"tabular_fno": ("logistic", "xgboost", "fno"),
          "arima_sarima": ("arima", "sarima"),
          "neuralprophet": ("neuralprophet",),
          "qwen": ("qwen",)}
PRICE_MODELS = ("arima", "sarima", "neuralprophet", "xgboost", "qwen", "fno")
LABELS = {"arima": "ARIMA", "sarima": "SARIMA", "neuralprophet": "NeuralProphet",
          "xgboost": "XGBoost", "qwen": "Qwen", "fno": "FNO", "logistic": "로지스틱 회귀"}
FPR_BUDGET = .10
PRICE_VALIDATION_MODELS = ("xgboost", "fno")


def read_scores(path):
    data = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
    assert data[KEYS].notna().all().all() and not data.duplicated(KEYS[:2]).any(), path
    assert (data.resolved_at - data[DATE]).eq(pd.Timedelta(days=7)).all(), path
    return data


def align(spine, scorer):
    assert len(spine) == len(scorer)
    result = spine[KEYS].merge(scorer, on=KEYS, how="left", indicator=True, validate="one_to_one")
    assert result.pop("_merge").eq("both").all()
    return result


def audit_optional_targets(reference, scorer):
    if "spike_label" in scorer:
        np.testing.assert_array_equal(reference.spike_label.to_numpy(), scorer.spike_label.to_numpy())
    for name in ("origin_price", "actual_price"):
        if name in scorer:
            np.testing.assert_allclose(reference[name], scorer[name], rtol=0, atol=1e-9)


def validation_cut(negative_scores):
    assert len(negative_scores) and np.isfinite(negative_scores).all()
    budget = floor(FPR_BUDGET * len(negative_scores))
    boundary = np.sort(negative_scores)[::-1][budget]
    return np.nextafter(float(boundary), np.inf)


def select_alerts(validation, test, model, method, score_column, output_column):
    by_crop, audit = {}, []
    for crop, subset in validation.groupby("item", sort=True):
        negative = subset.loc[subset.spike_label.eq(0), score_column].to_numpy()
        threshold = validation_cut(negative)
        by_crop[crop] = threshold
        fp = int((negative >= threshold).sum())
        assert fp <= floor(FPR_BUDGET * len(negative))
        audit.append({"model": model, "item": crop, "method": method, "threshold": threshold,
                      "validation_n": len(subset), "validation_negative": len(negative),
                      "validation_false_alarms": fp, "validation_false_positive_rate": fp / len(negative),
                      "last_validation_label": subset.resolved_at.max()})
    test[output_column] = test[score_column] >= test.item.map(by_crop)
    return audit


def metrics(rows, score, alerts):
    y = rows.spike_label.astype(bool).to_numpy()
    assert 0 < y.sum() < len(y)
    tp, fp = int((y & alerts).sum()), int((~y & alerts).sum())
    fn, tn = int(y.sum() - tp), int((~y).sum() - fp)
    episodes = rows.loc[y, ["item", "run_id"]].drop_duplicates().shape[0]
    detected = rows.loc[y & alerts, ["item", "run_id"]].drop_duplicates().shape[0]
    return {"n": len(rows), "actual_spikes": int(y.sum()), "episodes": episodes,
            "ap": average_precision_score(y, score), "roc_auc": roc_auc_score(y, score),
            "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.,
            "f1": 2 * tp / (2 * tp + fp + fn), "accuracy": (tp + tn) / len(rows),
            "false_positive_rate": fp / (fp + tn), "detected_episodes": detected}


def evaluate(data, available, variant):
    rows = []
    for model in available:
        for crop, subset in [("전체", data), *data.groupby("item", sort=True)]:
            measured = metrics(subset, subset[f"{variant}_{model}"].to_numpy(),
                               subset[f"alert_{variant}_{model}"].to_numpy(dtype=bool))
            rows.append({"item": crop, "model": model, "method": variant, **measured})
    return rows


def uncertainty(test, paired):
    y = test.spike_label.to_numpy(dtype=bool)
    output = []
    for length in BLOCK_LENGTHS:
        weights = block_weights(test[DATE], length)
        for model in paired:
            results = {}
            for method in ("direct", "price"):
                score = test[f"{method}_{model}"].to_numpy()
                alert = test[f"alert_{method}_{model}"].to_numpy(dtype=bool)
                results[method] = weighted_metrics(weights, y, alert, score)
            delta = results["direct"] - results["price"]
            for index, metric in [(0, "roc_auc"), (4, "ap")]:
                draws = delta[np.isfinite(delta[:, index]), index]
                lower, upper = np.quantile(draws, [.025, .975])
                output.append({"model": model, "metric": metric, "block_days": length,
                               "draws": DRAWS, "valid_draws": len(draws),
                               "lower_95": lower, "upper_95": upper})
    return pd.DataFrame(output)


def markdown(table, conf, validation, test, paired, shared_policy):
    overall = table.loc[table.item.eq("전체")].set_index(["model", "method"])
    direct = overall.xs("direct", level="method")
    title = "# 7달력일 뒤 도매가격의 20% 급등을 직접 예측한 실험"
    lines = [title, "",
             "출발일 가격을 P(t)라 할 때 정확히 7달력일 뒤 실제 가격이 1.20 × P(t) 이상이면 급등으로 표시했다.",
             "평가일과 급등의 정의는 가격을 먼저 예측한 실험과 같다. 7일 뒤 실거래 가격이 있는 날만 포함했다.",
             "",
             f"2025년 검증은 {len(validation):,}건이며, 2026년 시험은 {len(test):,}건이다. "
             f"시험은 {test[DATE].min():%Y-%m-%d}부터 {test[DATE].max():%Y-%m-%d}까지로 "
             "급등일 126건이 54구간에 걸쳐 발생했다.",
             "직접 예측의 검증 점수는 2025년 전에 정답이 확정된 자료로 학습해 만들었다. "
             "시험용 모델은 2026년 전에 정답이 확정된 자료로 다시 학습했다.",
             "", "## 같은 날짜의 급등 순위 비교", "",
             "AP와 ROC-AUC는 값이 높을수록 좋다. 전체 1,099건을 합산했다. "
             f"모든 날에 같은 점수를 줄 때 AP는 급등일 비율인 {test.spike_label.mean():.4f}다. "
             "14일과 28일 날짜 블록별로 두 방식의 예측을 함께 재표집한 탐색적 95% 구간은 CSV에 있다.",
             "", "| 모델 | 가격 경유 AP | 직접 AP | AP 차이 | 가격 경유 ROC-AUC | 직접 ROC-AUC |",
             "|---|---:|---:|---:|---:|---:|"]
    for model in paired:
        p, d = overall.loc[(model, "price")], direct.loc[model]
        lines.append(f"| {LABELS[model]} | {p.ap:.4f} | {d.ap:.4f} | "
                     f"{d.ap - p.ap:+.4f} | {p.roc_auc:.4f} | {d.roc_auc:.4f} |")
    if "logistic" in direct.index:
        d = direct.loc["logistic"]
        lines.append(f"| 로지스틱 회귀 | — | {d.ap:.4f} | — | — | {d.roc_auc:.4f} |")
    lines += ["", "가격 경유 점수는 예상 가격의 당일 대비 상승률이다. 직접 예측 점수는 0과 1로 "
              "표시한 실제 급등 여부를 학습해 얻었다. ARIMA와 SARIMA는 Gaussian 모형으로 "
              "이진값을 학습한 순위 점수다.",
              "", "## 직접 예측의 2026년 경보 성능", "",
              "모델마다 품목별 2025년 급등이 없던 날에서 오경보율이 최대 10%가 되도록 기준을 "
              "정하고 2026년에 그대로 적용했다. 각 구간에서 하루라도 적중하면 탐지한 구간으로 센다. "
              "2026년의 오경보율은 자료 변화에 따라 10%를 넘을 수 있다.",
              "", "| 모델 | 탐지 구간 / 54 | 전체 경보 | 적중 | 오경보 | 재현율 | 정밀도 | F1 | 정확도 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, d in direct.sort_values("ap", ascending=False).iterrows():
        lines.append(f"| {LABELS[model]} | {int(d.detected_episodes)} | {int(d.alerts)} | "
                     f"{int(d.tp)} | {int(d.fp)} | {d.recall:.3f} | {d.precision:.3f} | "
                     f"{d.f1:.3f} | {d.accuracy:.3f} |")
    if not shared_policy.empty:
        lines += ["", "## XGBoost와 FNO의 경보 기준을 통일한 비교", "",
                  "가격 경유 방식도 2025년 자료에서 오경보율 상한 10%로 별도의 기준을 정했다. "
                  "두 방식은 같은 오경보율 상한에서 출발하지만 2026년 실제 오경보 건수는 달라질 수 있다.",
                  "", "| 모델 | 방식 | 탐지 구간 / 54 | 전체 경보 | 적중 | 오경보 | 재현율 | 정밀도 | F1 | 정확도 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for d in shared_policy.loc[shared_policy.item.eq("전체")].itertuples():
            label = "급등 직접" if d.method == "direct" else "가격 경유"
            lines.append(f"| {LABELS[d.model]} | {label} | {d.detected_episodes} | {d.alerts} | "
                         f"{d.tp} | {d.fp} | {d.recall:.3f} | {d.precision:.3f} | "
                         f"{d.f1:.3f} | {d.accuracy:.3f} |")
    if len(conf):
        lines += ["", "## 해석", ""]
        best = direct.ap.idxmax()
        lines.append(f"직접 예측의 AP는 {LABELS[best]}가 가장 높았다({direct.loc[best, 'ap']:.4f}). "
                     "AP는 높은 점수를 받은 날에 실제 급등이 얼마나 모여 있는지를 보여 준다. "
                     "ROC-AUC와 실제 경보 건수는 각각 전체 순위와 정해진 기준에서의 운영 결과를 보여 준다.")
        ap_intervals = conf.loc[conf.metric.eq("ap")]
        if (ap_intervals.lower_95.le(0) & ap_intervals.upper_95.ge(0)).all():
            lines.append("같은 모형에서 직접 방식과 가격 경유 방식의 AP 차이는 "
                         "모든 14일·28일 재표집 구간에 0이 포함됐다.")
        if not shared_policy.empty:
            common = shared_policy.loc[shared_policy.item.eq("전체")].set_index(["model", "method"])
            for model in PRICE_VALIDATION_MODELS:
                if (model, "direct") not in common.index:
                    continue
                a, b = common.loc[(model, "price_calibrated")], common.loc[(model, "direct")]
                lines.append(f"{LABELS[model]}의 직접 예측은 가격 경유 예측과 비교해 "
                             f"탐지 구간 {b.detected_episodes - a.detected_episodes:+d}개, "
                             f"오경보 {b.fp - a.fp:+d}건이었다.")
        if "qwen" in direct.index:
            lines.append(f"Qwen 직접 예측은 총 {int(direct.loc['qwen', 'alerts'])}건에 경보를 내면서 "
                         f"{int(direct.loc['qwen', 'detected_episodes'])}구간을 찾았다. "
                         "검증에서 정한 기준을 재학습한 시험 모형에 적용했을 때 거짓 경보가 크게 늘었다.")
        lines += ["", "이 시험 기간은 가격 예측 연구에서 이미 평가한 기간이다. "
                  "새 기간의 경보 성능을 확인하려면 이번 기준을 고정한 후 추가 자료로 평가해야 한다."]
    return "\n".join(lines) + "\n"


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    validation = read_scores(LOCK / "rolling_predictions.csv")
    validation = validation.loc[validation[DATE].dt.year.eq(2025)
                                & validation.resolved_at.lt(pd.Timestamp("2026-01-01"))].copy()
    test = read_scores(LOCK / "fixed_2026_predictions.csv")
    assert len(validation) == 1191 and len(test) == 1099
    for part in (validation, test):
        assert part.spike_label.eq(part.actual_price.ge(1.20 * part.origin_price)).all()
        assert part.run_id.ge(0).eq(part.spike_label).all()
    assert test.spike_label.sum() == 126
    assert test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
    listed = [model for group in args.groups for model in GROUPS[group]]
    paired = [model for model in PRICE_MODELS if model in listed]
    price = align(test, read_scores(PRICE))
    assert price.actual_spike_20.eq(test.spike_label).all()
    np.testing.assert_allclose(price[["origin_price", "actual_price"]], test[["origin_price", "actual_price"]],
                               rtol=0, atol=1e-9)
    for model in paired:
        prediction = price[model]
        assert np.isfinite(prediction).all() and prediction.gt(0).all()
        test[f"price_{model}"] = prediction / test.origin_price - 1.
        test[f"alert_price_{model}"] = prediction.ge(1.20 * test.origin_price)

    cuts = []
    for group in args.groups:
        val_scores = align(validation, read_scores(OUT / group / "validation_scores.csv"))
        test_scores = align(test, read_scores(OUT / group / "test_scores.csv"))
        audit_optional_targets(validation, val_scores)
        audit_optional_targets(test, test_scores)
        for model in GROUPS[group]:
            which = f"score_{model}"
            assert np.isfinite(val_scores[which]).all() and np.isfinite(test_scores[which]).all()
            validation[f"direct_{model}"] = val_scores[which].to_numpy()
            test[f"direct_{model}"] = test_scores[which].to_numpy()
            cuts.extend(select_alerts(validation, test, model, "direct", f"direct_{model}",
                                      f"alert_direct_{model}"))
    table = pd.DataFrame(evaluate(test, listed, "direct") + evaluate(test, paired, "price"))
    print(table.loc[table.item.eq("전체")].round(4).to_string(index=False), flush=True)
    if args.preview:
        return
    shared_policy = pd.DataFrame()
    calibration = OUT / "price_validation_scores.csv"
    if calibration.exists():
        val_price = align(validation, read_scores(calibration))
        audit_optional_targets(validation, val_price)
        records = []
        for model in PRICE_VALIDATION_MODELS:
            if model not in paired:
                continue
            col = f"price_{model}"
            alert_col = f"alert_price_calibrated_{model}"
            validation[col] = val_price[col].to_numpy()
            cuts.extend(select_alerts(validation, test, model, "price_calibrated", col, alert_col))
            for crop, subset in [("전체", test), *test.groupby("item", sort=True)]:
                for method, score_col, alerts in (("price_calibrated", col, alert_col),
                                                  ("direct", f"direct_{model}", f"alert_direct_{model}")):
                    record = metrics(subset, subset[score_col].to_numpy(), subset[alerts].to_numpy(dtype=bool))
                    records.append({"item": crop, "model": model, "method": method, **record})
        shared_policy = pd.DataFrame(records)
        if len(shared_policy):
            shared_policy.to_csv(OUT / "same_alert_policy_metrics.csv", index=False, encoding="utf-8-sig")
    conf = uncertainty(test, paired)
    report = markdown(table, conf, validation, test, paired, shared_policy)
    for name, data in (("test_metrics", table), ("paired_rank_intervals", conf),
                       ("alert_thresholds", pd.DataFrame(cuts)), ("test_predictions", test),
                       ("validation_predictions", validation)):
        data.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    (OUT / "실험결과.md").write_text(report, encoding="utf-8")
    info = {"validation_rows": len(validation), "test_rows": len(test),
            "test_spike_rows": int(test.spike_label.sum()), "test_episodes": 54,
            "test_cutoff": "2026-01-01", "target": "observed 20% increase exactly 7 calendar days later",
            "direct_policy": "per model and item, maximum 10% false positive rate among 2025 non-events",
            "price_policy": "predicted price at least 1.20 times issue price, ranking uses the predicted return",
            "direct_model_protocols": [f"{group}/protocol.json" for group in args.groups],
            "price_scores": str(PRICE.relative_to(ROOT)),
            "matched_alert_policy_price_models": list(PRICE_VALIDATION_MODELS) if not shared_policy.empty else []}
    (OUT / "protocol.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

