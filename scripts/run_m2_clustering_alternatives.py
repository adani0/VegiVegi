"""Check whether the M2 clusters depend on market scale or clustering method."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "model_results/m2_dimension_reduction/market_item_embeddings.csv"
OUTPUT = ROOT / "model_results/m2_dimension_reduction/alternatives"
SEED = 20261030
META = {"품목명", "item_en", "도매시장코드", "도매시장명", "관측일수",
        "PCA1", "PCA2", "TSNE1", "TSNE2", "UMAP1", "UMAP2",
        "cluster", "hierarchical_cluster"}


def representations(frame: pd.DataFrame, features: list[str]) -> dict[str, pd.DataFrame]:
    original = frame[features].copy()
    log_volume = original.copy()
    log_volume["거래량중앙값"] = np.log1p(log_volume["거래량중앙값"].clip(lower=0))
    no_volume_scale = original.drop(columns=["거래량중앙값"])
    return {
        "original": original,
        "log_volume": log_volume,
        "without_volume_level": no_volume_scale,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(INPUT, encoding="utf-8-sig")
    features = [c for c in frame.columns if c not in META]
    rows: list[dict] = []
    assignments = frame[["품목명", "도매시장코드", "도매시장명"]].copy()

    for representation, values in representations(frame, features).items():
        x = RobustScaler().fit_transform(values)
        labels_by_method: dict[tuple[str, int], np.ndarray] = {}
        for k in range(2, 7):
            candidates = {
                "kmeans": KMeans(n_clusters=k, n_init=50, random_state=SEED).fit_predict(x),
                "ward": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x),
                "gmm": GaussianMixture(n_components=k, covariance_type="full",
                                       n_init=20, random_state=SEED).fit_predict(x),
            }
            for method, labels in candidates.items():
                labels_by_method[(method, k)] = labels
                rows.append({
                    "representation": representation,
                    "method": method,
                    "k": k,
                    "silhouette": silhouette_score(x, labels),
                })

        rep_rows = pd.DataFrame([r for r in rows if r["representation"] == representation])
        best = rep_rows.loc[rep_rows.groupby("method")["silhouette"].idxmax()]
        for _, row in best.iterrows():
            method, k = row["method"], int(row["k"])
            assignments[f"{representation}_{method}_k{k}"] = labels_by_method[(method, k)]

        best_k = int(best.loc[best["method"] == "kmeans", "k"].iloc[0])
        base = labels_by_method[("kmeans", best_k)]
        for method in ["ward", "gmm"]:
            alternative = labels_by_method[(method, best_k)]
            rows.append({
                "representation": representation,
                "method": f"agreement_kmeans_{method}",
                "k": best_k,
                "silhouette": np.nan,
                "ari_with_kmeans": adjusted_rand_score(base, alternative),
            })

    scores = pd.DataFrame(rows)
    scores.to_csv(OUTPUT / "alternative_cluster_scores.csv", index=False, encoding="utf-8-sig")
    assignments.to_csv(OUTPUT / "alternative_cluster_assignments.csv", index=False,
                       encoding="utf-8-sig")

    regular = scores[scores["method"].isin(["kmeans", "ward", "gmm"])].copy()
    best = regular.loc[regular.groupby(["representation", "method"])["silhouette"].idxmax()]
    agreement = scores[scores["method"].str.startswith("agreement")]
    lines = [
        "# M2 군집화 대체 방법 비교", "",
        "시장 규모가 군집을 지배하는지 확인하기 위해 원본, 거래량 로그변환, "
        "거래량 수준 제외 표현을 비교했다.", "", "## 방법별 최적 결과", "",
        "| 피처 표현 | 방법 | 최적 K | Silhouette |",
        "|---|---|---:|---:|",
    ]
    for _, r in best.sort_values(["representation", "method"]).iterrows():
        lines.append(f"| {r.representation} | {r.method} | {int(r.k)} | {r.silhouette:.3f} |")
    lines += ["", "## 같은 K에서 K-means와의 일치도", "",
              "| 피처 표현 | 비교 | K | ARI |", "|---|---|---:|---:|"]
    for _, r in agreement.iterrows():
        lines.append(f"| {r.representation} | {r.method} | {int(r.k)} | {r.ari_with_kmeans:.3f} |")
    lines += ["", "## 해석", "",
              "원본 K-means는 서울가락도매의 네 품목만 별도 군집으로 분리했다. "
              "그러나 거래량 로그변환 또는 거래량 수준 제외 후 K-means 군집은 "
              "강릉·청주·충주·구미도매시장의 무와 창원팔용도매시장의 배추 5개 조합으로 바뀌었다.", "",
              "따라서 원래의 서울가락 군집은 품목 구조보다 거래량 규모에 민감한 결과다. "
              "Silhouette만으로 실질적인 시장 유형이 발견됐다고 결론내리지 않고, "
              "원본과 대체 표현을 함께 제시한다."]
    (OUTPUT / "alternative_clustering_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
