"""Step 06: package verified evidence and a 10-minute M2 outline.

This prepares presentation inputs. It neither edits the open M1 deck nor trains
models, recomputes embeddings, or replaces missing results with claimed values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from workflow_common import ROOT, OUT, stage_dir, write_csv, write_json, write_text, copy_artifact, cached_audit_status

LATEST = ROOT / "model_results/audit_fixed_data_oof"
STEPS = ["01_data_check", "02_eda", "03_preprocessing", "04_modeling_plan", "05_feedback"]


def relative(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    output = stage_dir("06_m2_presentation")
    cache_status = cached_audit_status()
    cached_verified = cache_status.get("verified") is True
    write_json(output / "cached_audit_status.json", cache_status)
    tables, figures = output / "assets/tables", output / "assets/figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    inventory = []

    def add(source: Path, requirement: str, role: str, destination: Path | None = None,
            note: str = "") -> None:
        source = Path(source)
        exists = source.is_file()
        if exists and destination is not None:
            copy_artifact(source, destination)
        inventory.append({
            "requirement": requirement, "role": role, "source": relative(source),
            "status": "available" if exists else "missing",
            "bytes": source.stat().st_size if exists else None,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest() if exists else None,
            "packet_copy": relative(destination) if exists and destination is not None else "",
            "note": note,
        })

    # New step outputs are the main navigation path. Do not assume the names of
    # every table that sibling stages choose to produce.
    for step in STEPS:
        folder = OUT / step
        files = sorted(p for p in folder.rglob("*") if p.is_file()) if folder.exists() else []
        if not files:
            inventory.append(dict(requirement=step, role="ordered_workflow", source=relative(folder),
                status="missing", bytes=None, sha256=None, packet_copy="", note="선행 단계 산출물이 없음"))
        for p in files:
            if p.suffix.lower() not in {".csv", ".json", ".md", ".txt", ".png"}:
                continue
            # Stage directories remain the canonical source. Copy small tables
            # and figures only, not large market panels or inference traces.
            dest = None
            if p.suffix.lower() == ".png":
                dest = figures / f"{step}__{p.name}"
            elif p.suffix.lower() == ".csv" and p.stat().st_size <= 1_000_000:
                dest = tables / f"{step}__{p.name}"
            legacy = "auxiliary_legacy_eda" in p.parts
            add(p, step, "historical_descriptive_only" if legacy else "ordered_workflow", dest,
                "과거 전 기간 프로필·희소 행 시차·기상 표준화를 포함한 보조 EDA. 예측 입력 또는 성능 근거로 사용하지 않음" if legacy else "")

    add(ROOT / "slides/M1_agri_price_spike_PCS_basic.pdf", "문제 정의·진행 상황", "M1_reference",
        note="M1 기준 문서 위치만 기록. 원본 슬라이드는 편집하지 않음")
    add(ROOT / "docs/M1_EXECUTION_ORDER.md", "문제 정의·진행 상황", "M1_plan")
    for filename in ["01_cleaning_counts.csv", "02_horizon_calendar_span.csv",
                     "02_quarter_event_rates.csv", "02_aggregation_gap.csv"]:
        add(ROOT / "model_results/m1_ordered" / filename, "정제·탐색", "M1_descriptive_evidence",
            tables / f"m1__{filename}", "기존 M1 계획에 따른 기술적 요약; 예측 성능표와 구분")
    for filename in ["02_quarter_event_rates.png", "02_aggregation_prices.png"]:
        add(ROOT / "model_results/m1_ordered" / filename, "탐색 결과", "M1_descriptive_figure",
            figures / filename, "발표 시 전달할 결론에 맞춰 선택; 원본 탐색 그림의 무조건 사용은 아님")

    dimension = ROOT / "model_results/m2_dimension_reduction"
    dimension_note = ("과거 시장×품목 프로필에 대한 보조 EDA. 전 기간 요약·급등비율 및 시장별 행 시차가 "
                      "포함되므로 예측 피처·시간 순서 검증·자연 군집의 증거로 사용하지 않음")
    for filename in ["pca_variance.csv", "pca_loadings.csv", "cluster_selection.csv", "cluster_profiles.csv"]:
        add(dimension / filename, "차원 축소·군집화", "historical_descriptive_only",
            tables / filename, dimension_note)
    for filename in ["pca_market_item.png", "tsne_market_item.png", "umap_market_item.png"]:
        add(dimension / filename, "차원 축소·군집화", "historical_descriptive_only",
            figures / filename, dimension_note)
    for filename in ["alternative_cluster_scores.csv", "alternative_clustering_report.md"]:
        add(dimension / "alternatives" / filename, "차원 축소·군집화", "historical_descriptive_only",
            tables / filename if filename.endswith(".csv") else None,
            "거래량 규모·변환·군집 방법에 대한 민감도. 예측력 비교 아님")

    verification = load_json(LATEST / "audit_verification.json")
    semantic = load_json(LATEST / "llm_semantic_verification.json")
    manifest = load_json(LATEST / "llm_run_manifest.json")
    national_verified = cached_verified and bool(verification) and all(v is True for v in verification.values())
    llm_verified = (national_verified and semantic.get("all_strict_json_and_prompts_verified") is True
                    and semantic.get("all_numeric_test_and_OOF_comparators_verified") is True
                    and manifest.get("batch_size") == 1)
    for filename in ["new_sources_metrics.csv", "before_after_comparison.csv", "retrieval_before_after.csv",
                     "llm_metrics.csv", "llm_evidence_available_metrics.csv", "llm_missing_evidence.csv"]:
        artifact_verified = llm_verified if filename.startswith("llm_") else national_verified
        add(LATEST / filename, "모델링 계획·피드백 반영", "latest_audit_evidence" if artifact_verified else "cached_unverified_archived",
            tables / filename, "최신 검증 파일과 함께 읽고, 동일 표본·임계값 효과를 구분" if artifact_verified else "현재 입력·코드 또는 검증 이력이 일치하지 않는 보관 결과. 현재 성능으로 제시하지 않음")
    add(LATEST / "audit_before_after.png", "진행 상황·피드백 반영", "latest_audit_figure" if cached_verified else "cached_unverified_archived",
        figures / "audit_before_after.png", "현재 성능 그림으로 사용할 수 없음" if not cached_verified else "")
    for filename in ["AUDIT_RERUN_COMPARISON.md", "audit_verification.json", "llm_semantic_verification.json",
                     "frozen_protocol.json", "llm_run_manifest.json"]:
        add(LATEST / filename, "재실행 근거", "latest_audit_provenance")
    add(ROOT / "model_results/m1_ordered/06_market_external/metrics.csv", "M1 피드백 반영",
        "legacy_market_import_exploration", note="시장별 날씨·수입 결과는 단일 2025Q4 임계값 경로. 최신 전국 OOF 검증 완료로 표시하지 않음")

    ml_summary = pd.DataFrame(columns=["feature_set", "model", "average_precision", "precision", "recall", "f1", "accuracy", "aggregation"])
    llm_summary = pd.DataFrame(columns=["method", "calibration", "item", "threshold", "n", "positives", "average_precision", "precision", "recall", "f1", "accuracy", "brier", "log_loss", "alerts", "scope"])
    if national_verified and (LATEST / "new_sources_metrics.csv").exists():
        m = pd.read_csv(LATEST / "new_sources_metrics.csv")
        if not m.threshold_method.eq("pooled_oof").all() or not m.threshold_identifiable.all():
            raise ValueError("Latest national metrics do not have identifiable pooled-OOF thresholds")
        metrics = ["average_precision", "precision", "recall", "f1", "accuracy"]
        ml_summary = m.groupby(["feature_set", "model"], as_index=False)[metrics].mean()
        ml_summary["aggregation"] = "macro_mean_across_four_commodities"
        write_csv(output / "approved_model_summary.csv", ml_summary)
    if llm_verified and (LATEST / "llm_metrics.csv").exists():
        m = pd.read_csv(LATEST / "llm_metrics.csv")
        llm_summary = m[(m.item == "ALL") & (m.calibration == "raw")].copy()
        llm_summary["scope"] = "same_88_test_tasks_with_explicit_missing_evidence_fallback"
        write_csv(output / "llm_summary.csv", llm_summary)
    # A prior successful packet may already exist. Always overwrite approval
    # views, including empty schemas, so stale values cannot remain current.
    write_csv(output / "approved_model_summary.csv", ml_summary)
    write_csv(output / "llm_summary.csv", llm_summary)

    inv = pd.DataFrame(inventory)
    write_csv(output / "evidence_inventory.csv", inv)
    requirements = [
        ("문제 정의와 진행 상황", "01_data_check;05_feedback", "M1의 대상·타깃·범위와 변경 이유, 피드백 대응표"),
        ("데이터 정제", "03_preprocessing", "점검 문제, 처리 근거와 대안, 정제 전후 관측 수"),
        ("탐색 결과", "02_eda", "질문-그림-요약값-결론을 한 묶음으로 제시"),
        ("차원 축소와 군집화", "02_eda;model_results/m2_dimension_reduction", "PCA·군집 민감도 중심, t-SNE·UMAP은 보조 EDA"),
        ("모델링 계획", "04_modeling_plan", "입력·타깃·기준선·시간분할·OOF·평가 지표"),
    ]
    requirement_rows = []
    required_files = {
        "문제 정의와 진행 상황": [OUT / "01_data_check/data_check.json", OUT / "05_feedback/feedback_matrix.csv"],
        "데이터 정제": [OUT / "03_preprocessing/01_cleaning_counts.csv", OUT / "03_preprocessing/preprocessing_protocol.json", OUT / "03_preprocessing/split_counts.csv"],
        "탐색 결과": [OUT / "02_eda/price_volume_summary.csv", OUT / "02_eda/event_rates_m1_grid.csv", OUT / "02_eda/quarter_event_availability.csv"],
        "차원 축소와 군집화": [dimension / "pca_variance.csv", dimension / "cluster_selection.csv", dimension / "alternatives/alternative_cluster_scores.csv"],
        "모델링 계획": [OUT / "04_modeling_plan/modeling_plan.json", OUT / "04_modeling_plan/input_feature_dictionary.csv", OUT / "04_modeling_plan/oof_fold_counts.csv"],
    }
    for name, stages, needed in requirements:
        missing = [p for p in required_files[name] if not p.is_file()]
        available = not missing
        requirement_rows.append(dict(requirement=name, evidence_stage=stages,
            status="available" if available else "missing", preparation=needed,
            expected_files="; ".join(relative(p) for p in required_files[name]),
            missing_files="; ".join(relative(p) for p in missing)))
    write_csv(output / "requirement_evidence.csv", pd.DataFrame(requirement_rows))

    pages = [
        (1, "문제 정의와 M1 이후 진행", 30, "전국 도매시장 네 품목의 미래 가격 급등을 예측한다.",
         "M1의 다음 7번째 관측일 +20% 사건을 유지한다. 7달력일 또는 7일 안 최고가격 사건과 구분한다.", "01_data_check; M1 PDF"),
        (2, "M1 피드백과 반영 범위", 45, "예측기간·수입·품목별·시장별·event forecasting 질문을 실험에 연결했다.",
         "실제 수행과 미확인 부분을 나눈다. 품목별 모델은 수행했고 통합모델 우열을 확인했다고 말하지 않는다.", "05_feedback"),
        (3, "데이터 표본과 분석 단위", 40, "한 행의 의미와 전국가격 계산이 연구 타깃을 결정한다.",
         "시장×품목×날짜 집계 행, 총금액/총물량 가격과 시장 거래량 가중 전국가격을 설명한다.", "01_data_check 표본·스키마"),
        (4, "정제 전후와 처리 대안", 55, "가격 계산 불가 행과 저거래일을 같은 방식으로 삭제하지 않는다.",
         "정제 전후 행 수·제외 행·중복·결측을 제시한다. 저거래일은 표시/민감도로 분리하고 타깃 날짜를 재계산하지 않는다.", "03_preprocessing; m1__01_cleaning_counts.csv"),
        (5, "EDA: 관측 간격과 사건 확보", 55, "7관측의 실제 달력 간격과 분기별 양성 수가 검증 설계에 영향을 준다.",
         "분기 말까지 정답이 확정되는 표본을 구분한다. 양파의 단일 검증 구간 양성 부족을 OOF로 연결한다.", "02_eda__quarter_completed_event_counts.png; quarter_event_availability.csv"),
        (6, "EDA: 시장 규모와 전국가격", 50, "단순 시장 평균과 물량가중 전국가격은 서로 다른 통계량이다.",
         "한 그림에서 두 가격의 차이를 보인다. 시장별 가중 학습과 전국가격 가중 집계를 구분한다.", "02_eda__national_aggregation_comparison.png; market_volume_influence.csv"),
        (7, "PCA와 군집화: 보조 EDA", 70, "시장×품목 프로필의 차이는 거래량 표현에 민감하다.",
         "PCA 설명분산·적재량과 군집 대안 비교를 중심으로 제시한다. t-SNE·UMAP은 부록 또는 작은 보조 그림으로 사용한다. 전체 기간의 프로필을 예측 입력으로 사용하지 않는다.", "pca_variance.csv; pca_loadings.csv; alternative_cluster_scores.csv"),
        (8, "모델링 계획", 65, "입력·타깃·기준선·분할·평가를 먼저 고정한다.",
         "가격만→거래량→계절/시장→외생정보 비교, 품목별 모델, 시간순 분할과 라벨 종료일 purge, OOF 임계값, AP·Recall·F1·Accuracy·오경보를 설명한다.", "04_modeling_plan"),
        (9, "외생자료와 문헌 피드백", 45, "자료 가용 시점을 검증해야 외생정보 비교가 성립한다.",
         "산지 기상과 과거 예보, 월보 OCR·품목 분류를 설명한다. 과거 시장/수입 단일분기 결과와 최신 전국 OOF 결과를 구분한다. arXiv는 공개 수식·구조의 독립 구현이다.", "05_feedback; retrieval_before_after.csv"),
        (10, "재검증 결과", 65, "OOF는 과잉 경보를 줄였지만 자료 결합의 개선은 확인되지 않았다.",
         "같은 품목·모델의 전후 표를 사용한다. Recall 감소도 함께 말한다. LLM은 212 검증/88 시험, 배치1 결과를 쓰고 근거 미확보 2건과 공통 86건을 구분한다.", "audit_before_after.png; approved_model_summary.csv; llm_summary.csv"),
        (11, "남은 불확실성과 다음 분석", 50, "새 기간에서 검증할 수 있는 설계가 필요하다.",
         "이미 반복 확인한 시험기간, OCR 수치·공개일 근사, 대표 산지 가중치, 작은 LLM 사건 수, 백본/정보량 차이를 적는다. 미확보 자료나 통합모델을 완료로 쓰지 않는다.", "05_feedback; AUDIT_RERUN_COMPARISON.md"),
        (12, "결론과 질의응답", 30, "데이터와 질문은 연결되지만 복잡한 보강의 우월성은 입증되지 않았다.",
         "M2의 중심은 정제·EDA·차원 축소·군집화의 실제 근거다. 모델 결과는 설계 판단을 보조하는 수준으로 정리한다.", "requirement_evidence.csv"),
    ]
    if not national_verified:
        pages[9] = (10, "재검증 상태와 필요한 실행", 65,
            "현재 입력·코드와 일치하는 승인된 결과가 없어 새 재검증이 필요하다.",
            "기존 성능표·그림은 보관 자료로만 구분한다. approved_model_summary.csv와 llm_summary.csv의 현재 승인 표는 비워 두며, 05단계 재검증 후 다시 패키지를 만든다.", "cached_audit_status.json")
        pages[11] = (12, "결론과 질의응답", 30,
            "현재 정제·EDA 근거와 아직 승인되지 않은 모델 결과를 구분한다.",
            "M2의 중심은 정제·EDA·차원 축소·군집화의 실제 근거다. 입력·코드 해시가 일치하지 않는 보관 결과를 현재 성능으로 결론 내리지 않는다.", "requirement_evidence.csv")
    elif not llm_verified:
        p = pages[9]
        pages[9] = (*p[:4], "국가 단위 수치모델의 승인 결과만 제시한다. LLM은 별도 검증이 누락되어 승인 표를 비웠으므로 현재 성능으로 제시하지 않는다.", p[5])
    assert sum(p[2] for p in pages) == 600
    page_sources = {
        1: [ROOT / "slides/M1_agri_price_spike_PCS_basic.pdf", OUT / "01_data_check/data_check.json"],
        2: [OUT / "05_feedback/feedback_matrix.csv"],
        3: [OUT / "01_data_check/panel_head.csv", OUT / "01_data_check/panel_schema.csv"],
        4: [OUT / "03_preprocessing/01_cleaning_counts.csv", OUT / "03_preprocessing/preprocessing_protocol.json"],
        5: [OUT / "02_eda/quarter_completed_event_counts.png", OUT / "02_eda/quarter_event_availability.csv"],
        6: [OUT / "02_eda/national_aggregation_comparison.png", OUT / "02_eda/market_volume_influence.csv"],
        7: [dimension / "pca_variance.csv", dimension / "pca_loadings.csv", dimension / "alternatives/alternative_cluster_scores.csv"],
        8: [OUT / "04_modeling_plan/modeling_plan.json", OUT / "04_modeling_plan/input_feature_dictionary.csv", OUT / "04_modeling_plan/oof_fold_counts.csv"],
        9: [OUT / "05_feedback/feedback_matrix.csv", LATEST / "retrieval_before_after.csv"],
        10: ([LATEST / "audit_before_after.png", output / "approved_model_summary.csv", output / "llm_summary.csv"] if national_verified else [output / "cached_audit_status.json"]),
        11: [OUT / "05_feedback/external_source_inventory.json", LATEST / "AUDIT_RERUN_COMPARISON.md"],
        12: [output / "requirement_evidence.csv"],
    }
    pages = [(*p[:5], "; ".join(relative(s) for s in page_sources[p[0]])) for p in pages]
    write_csv(output / "presentation_source_status.csv", pd.DataFrame([
        dict(page=page, source=relative(source), status="available" if source.is_file() else "missing")
        for page, sources in page_sources.items() for source in sources]))
    write_csv(output / "page_plan.csv", pd.DataFrame(pages, columns=["page", "title", "seconds", "message", "speaker_notes", "evidence"]))
    lines = ["# M2 발표 준비: 10분 구성", "", "이 파일은 슬라이드 작성용 구성안과 근거 목록이다. 기존 M1/M2 TeX·PDF를 수정하지 않는다.", "",
             "## 필수 내용과 근거", "", "| 필수 항목 | 단계 | 상태 | 준비할 내용 |", "|---|---|---|---|"]
    for r in requirement_rows:
        lines.append(f"| {r['requirement']} | {r['evidence_stage']} | {r['status']} | {r['preparation']} |")
    lines += ["", "## 페이지별 구성", "", "총 발화 시간은 600초이며 이동 시간을 포함한 연습에서 조정한다.", ""]
    for number, title, seconds, message, notes, evidence in pages:
        lines += [f"### {number}. {title} ({seconds}초)", "", message, "", notes, "", f"근거: {evidence}", ""]
    lines += ["## 결과를 옮길 때 확인할 점", "",
              f"- 보관 결과와 현재 입력·코드의 해시 일치 검증: {'통과' if cached_verified else '미확인 또는 불일치; 성능 결과는 보관 자료로만 사용'}. 상세: cached_audit_status.json.",
              f"- 최신 전국 OOF 검증 상태: {'통과' if national_verified else '미확인 또는 누락: 성능표를 확정하지 말 것'}.",
              f"- 최신 LLM 검증 상태: {'배치1·JSON·수치모델 연결 확인' if llm_verified else '미확인 또는 누락: 성능표를 확정하지 말 것'}.",
              "- approved_model_summary.csv는 품목별 결과를 모델별로 평균낸 표이며, LLM의 pooled 88개 표본 성능과 직접 같은 평균으로 취급하지 않는다.",
              "- 전체 기간 EDA와 군집 프로필은 예측 검증에 쓰는 학습자료가 아니다. 과거 임베딩의 거래일/급등 요약 제한을 함께 제시한다.",
              "- 결과가 없는 항목은 evidence_inventory.csv에 missing으로 남긴다. 그림을 복사한 사실만으로 설명용 그림의 검토가 완료됐다고 표시하지 않는다.",
              "- 기존 current_session의 수정 전 수치나 단일분기 시장별 경보 성능을 최신 OOF 결과로 대체 표기하지 않는다.", ""]
    if not llm_summary.empty:
        lines += ["## 최신 LLM 참고표: raw, 같은 시험 88건", "", "| 방법 | n | AP | Recall | F1 | Accuracy |", "|---|---:|---:|---:|---:|---:|"]
        for r in llm_summary.itertuples():
            lines.append(f"| {r.method} | {r.n} | {r.average_precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.accuracy:.4f} |")
        lines.append("")
    write_text(output / "presentation_outline.md", "\n".join(lines))
    write_json(output / "packet_manifest.json", {
        "stage": "06_m2_presentation", "presentation_seconds": 600, "pages": len(pages),
        "national_metrics_verified": national_verified, "llm_metrics_verified": llm_verified,
        "cached_audit_status": cache_status,
        "evidence_available": int(inv.status.eq("available").sum()),
        "evidence_missing": int(inv.status.eq("missing").sum()),
        "latest_result_root": relative(LATEST), "slides_modified": False,
        "model_training_run": False, "historical_embeddings_predictive_inputs": False,
    })
    print(f"Step 06 presentation packet: {output}")


if __name__ == "__main__":
    main()
