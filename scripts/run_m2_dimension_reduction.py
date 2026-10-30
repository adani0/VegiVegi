"""Create market-item features and run PCA, clustering, t-SNE and UMAP for M2."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".deps"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import RobustScaler


INPUT = ROOT / "data/processed/target_items_daily_market_weather_imports.csv"
OUTPUT = ROOT / "model_results/m2_dimension_reduction"
ITEM_EN = {"배추": "Cabbage", "무": "Radish", "양파": "Onion", "대파": "Green onion"}
SEED = 20261030


def build_summary(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    groups = []
    for (item, code, name), market in data.groupby(["품목명", "도매시장코드", "도매시장명"]):
        market = market.sort_values("경매일자").copy()
        price = market["가격_원kg"].astype(float)
        volume = market["거래물량_kg"].astype(float)
        ret1 = price.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        ret7 = price.pct_change(7, fill_method=None).replace([np.inf, -np.inf], np.nan)
        future = price.shift(-7)
        spike = (future / price - 1 >= 0.20)[future.notna()]
        row = {
            "품목명": item, "item_en": ITEM_EN[item], "도매시장코드": code, "도매시장명": name,
            "관측일수": len(market), "가격중앙값": price.median(), "가격IQR": price.quantile(.75)-price.quantile(.25),
            "일변화율표준편차": ret1.std(), "7일변화율표준편차": ret7.std(),
            "거래량중앙값": volume.median(), "거래량변동계수": volume.std()/max(volume.mean(), 1e-9),
            "급등비율": spike.mean(),
            "가격거래량상관": price.corr(volume),
            "강수가격변화상관": ret1.corr(market["강수량_직전3일합_mm"]),
            "가뭄가격변화상관": ret1.corr(market["가뭄지표_직전3일_z"]),
        }
        for quarter in range(1, 5):
            q_price = price[market["경매일자"].dt.quarter == quarter].median()
            row[f"Q{quarter}가격비"] = q_price / max(price.median(), 1e-9)
        groups.append(row)
    summary = pd.DataFrame(groups)
    summary = summary[summary["관측일수"] >= 365].reset_index(drop=True)
    feature_columns = [c for c in summary.columns if c not in {"품목명", "item_en", "도매시장코드", "도매시장명", "관측일수"}]
    summary[feature_columns] = summary[feature_columns].replace([np.inf, -np.inf], np.nan)
    summary[feature_columns] = summary.groupby("품목명")[feature_columns].transform(lambda x: x.fillna(x.median()))
    summary[feature_columns] = summary[feature_columns].fillna(summary[feature_columns].median())
    return summary, feature_columns


def plot_embedding(frame: pd.DataFrame, x: str, y: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for item, part in frame.groupby("item_en"):
        ax.scatter(part[x], part[y], s=34, alpha=.78, label=item)
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT, encoding="utf-8-sig", parse_dates=["경매일자"])
    data = data[(data["가격_원kg"] > 0) & (data["거래물량_kg"] > 0)].copy()
    summary, features = build_summary(data)
    x = RobustScaler().fit_transform(summary[features])

    pca = PCA(random_state=SEED).fit(x)
    pca2 = pca.transform(x)[:, :2]
    summary[["PCA1", "PCA2"]] = pca2
    loadings = pd.DataFrame(pca.components_[:2].T, index=features, columns=["PC1", "PC2"])
    loadings["PC1_abs"] = loadings["PC1"].abs()
    loadings["PC2_abs"] = loadings["PC2"].abs()
    loadings.to_csv(OUTPUT / "pca_loadings.csv", encoding="utf-8-sig")
    pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_)+1),
                  "explained_ratio": pca.explained_variance_ratio_,
                  "cumulative_ratio": np.cumsum(pca.explained_variance_ratio_)}).to_csv(
                      OUTPUT / "pca_variance.csv", index=False, encoding="utf-8-sig")

    scores = []
    fitted = {}
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit_predict(x)
        scores.append({"method": "kmeans", "k": k, "silhouette": silhouette_score(x, labels)})
        fitted[k] = labels
    score_table = pd.DataFrame(scores)
    best_k = int(score_table.loc[score_table["silhouette"].idxmax(), "k"])
    summary["cluster"] = fitted[best_k]
    summary["hierarchical_cluster"] = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(x)
    ari = adjusted_rand_score(summary["cluster"], summary["hierarchical_cluster"])

    summary[["TSNE1", "TSNE2"]] = TSNE(n_components=2, perplexity=20, init="pca", learning_rate="auto",
                                           random_state=SEED).fit_transform(x)
    summary[["UMAP1", "UMAP2"]] = umap.UMAP(n_neighbors=15, min_dist=.15, n_components=2,
                                                 metric="euclidean", random_state=SEED).fit_transform(x)
    summary.to_csv(OUTPUT / "market_item_embeddings.csv", index=False, encoding="utf-8-sig")
    score_table.to_csv(OUTPUT / "cluster_selection.csv", index=False, encoding="utf-8-sig")

    cluster_summary = summary.groupby("cluster").agg(
        조합수=("cluster", "size"), 가격중앙값=("가격중앙값", "median"), 가격IQR=("가격IQR", "median"),
        급등비율=("급등비율", "median"), 거래량중앙값=("거래량중앙값", "median"),
        일변화율표준편차=("일변화율표준편차", "median"))
    cluster_items = pd.crosstab(summary["cluster"], summary["품목명"])
    cluster_summary.join(cluster_items).to_csv(OUTPUT / "cluster_profiles.csv", encoding="utf-8-sig")

    plot_embedding(summary, "PCA1", "PCA2", "PCA of market-item profiles", OUTPUT / "pca_market_item.png")
    plot_embedding(summary, "TSNE1", "TSNE2", "t-SNE of market-item profiles", OUTPUT / "tsne_market_item.png")
    plot_embedding(summary, "UMAP1", "UMAP2", "UMAP of market-item profiles", OUTPUT / "umap_market_item.png")

    report = [
        "# M2 차원 축소·군집화 결과", "",
        f"- 분석 단위: 시장×품목 {len(summary)}개 조합", f"- 요약 피처: {len(features)}개",
        f"- PCA 2개 축 설명분산: {pca.explained_variance_ratio_[:2].sum():.3f}",
        f"- silhouette 기준 최적 K-means 군집 수: {best_k} (score={score_table.loc[score_table['k']==best_k,'silhouette'].iloc[0]:.3f})",
        f"- K-means와 계층 군집의 ARI: {ari:.3f}", "",
        "## PCA 주요 변수", "",
        "### PC1", "",
    ]
    report += [f"- {idx}: {row.PC1:.3f}" for idx, row in loadings.sort_values("PC1_abs", ascending=False).head(5).iterrows()]
    report += ["", "### PC2", ""]
    report += [f"- {idx}: {row.PC2:.3f}" for idx, row in loadings.sort_values("PC2_abs", ascending=False).head(5).iterrows()]
    report += ["", "## 해석 원칙", "",
               "PCA는 어떤 변수가 시장-품목 차이를 만드는지 설명하고, t-SNE와 UMAP은 국소적으로 비슷한 조합을 시각화한다. 축 사이 거리와 군집 모양을 가격예측 성능으로 직접 해석하지 않는다."]
    (OUTPUT / "dimension_reduction_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(cluster_summary.join(cluster_items).round(3).to_string())
    print(f"Complete: {OUTPUT}")


if __name__ == "__main__":
    main()
