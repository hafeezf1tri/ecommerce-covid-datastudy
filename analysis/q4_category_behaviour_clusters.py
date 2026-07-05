import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib.pyplot as plt
import pandas as pd
from pandas.plotting import parallel_coordinates
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from _common import TARGET, figure_path, load_data, percent_change, print_header, write_csv


def label_cluster(row: pd.Series) -> str:
    if row["avg_apr20_change_pct"] <= -60 or row["avg_jun21_change_pct"] <= -40:
        return "High restriction sensitivity"
    if row["avg_apr20_change_pct"] >= -15:
        return "Resilient essentials"
    return "Moderate discretionary/wholesale"


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()

    category_month = df.pivot_table(index="group_desc", columns="month", values=TARGET)
    standardized = category_month.sub(category_month.mean(axis=1), axis=0).div(
        category_month.std(axis=1), axis=0
    )
    standardized = standardized.fillna(0)

    max_k = min(7, len(standardized) - 1)
    scores = []
    for k in range(2, max_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=50).fit_predict(standardized)
        scores.append({"k": k, "silhouette_score": silhouette_score(standardized, labels)})
    score_table = pd.DataFrame(scores).sort_values("silhouette_score", ascending=False)
    best_k = int(score_table.iloc[0]["k"])
    write_csv(score_table.sort_values("k"), "q4_cluster_silhouette_scores.csv")

    model = KMeans(n_clusters=best_k, random_state=42, n_init=50)
    clusters = model.fit_predict(standardized)

    assignments = pd.DataFrame({"group_desc": standardized.index, "cluster": clusters})
    category_stats = (
        df.groupby("group_desc", as_index=False)
        .agg(
            avg_sales_rm_million=(TARGET, "mean"),
            total_sales_rm_million=(TARGET, "sum"),
            sd_sales_rm_million=(TARGET, "std"),
        )
        .assign(cv_sales=lambda x: x["sd_sales_rm_million"] / x["avg_sales_rm_million"])
    )

    wide = category_month.copy()
    category_stats["apr20_vs_mar20_pct"] = [
        percent_change(wide.loc[cat, pd.Timestamp("2020-04-01")], wide.loc[cat, pd.Timestamp("2020-03-01")])
        for cat in category_stats["group_desc"]
    ]
    category_stats["jun21_vs_may21_pct"] = [
        percent_change(wide.loc[cat, pd.Timestamp("2021-06-01")], wide.loc[cat, pd.Timestamp("2021-05-01")])
        for cat in category_stats["group_desc"]
    ]
    category_stats["dec22_vs_apr20_pct"] = [
        percent_change(wide.loc[cat, pd.Timestamp("2022-12-01")], wide.loc[cat, pd.Timestamp("2020-04-01")])
        for cat in category_stats["group_desc"]
    ]

    assignments = assignments.merge(category_stats, on="group_desc", how="left")
    summary = (
        assignments.groupby("cluster", as_index=False)
        .agg(
            categories=("group_desc", "count"),
            avg_sales_rm_million=("avg_sales_rm_million", "mean"),
            avg_cv_sales=("cv_sales", "mean"),
            avg_apr20_change_pct=("apr20_vs_mar20_pct", "mean"),
            avg_jun21_change_pct=("jun21_vs_may21_pct", "mean"),
            avg_dec22_recovery_pct=("dec22_vs_apr20_pct", "mean"),
        )
        .assign(cluster_label=lambda x: x.apply(label_cluster, axis=1))
    )
    assignments = assignments.merge(summary[["cluster", "cluster_label"]], on="cluster", how="left")
    assignments = assignments.sort_values(["cluster_label", "avg_sales_rm_million"], ascending=[True, False])
    write_csv(assignments, "q4_category_cluster_assignments.csv")
    write_csv(summary, "q4_category_cluster_summary.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=score_table.sort_values("k"), x="k", y="silhouette_score", marker="o", ax=ax)
    ax.set_title("Cluster Count Check Using Silhouette Score")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Silhouette score")
    fig.tight_layout()
    fig.savefig(figure_path("q4_silhouette_scores.png"), dpi=180)
    plt.close(fig)

    ordered_index = assignments["group_desc"].tolist()
    heat = standardized.loc[ordered_index]
    fig, ax = plt.subplots(figsize=(13, 8))
    sns.heatmap(
        heat,
        cmap="vlag",
        center=0,
        xticklabels=[col.strftime("%Y-%m") for col in heat.columns],
        yticklabels=True,
        ax=ax,
    )
    ax.set_title("Product Category Sales Trajectories, Standardized Within Category")
    ax.set_xlabel("Month")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figure_path("q4_category_trajectory_heatmap.png"), dpi=180)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(standardized)
    pca_frame = pd.DataFrame(
        {
            "group_desc": standardized.index,
            "pc1": coords[:, 0],
            "pc2": coords[:, 1],
        }
    ).merge(assignments[["group_desc", "cluster_label"]], on="group_desc")
    write_csv(pca_frame, "q4_category_cluster_pca_coordinates.csv")

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(data=pca_frame, x="pc1", y="pc2", hue="cluster_label", s=90, ax=ax)
    for _, row in pca_frame.iterrows():
        ax.text(row["pc1"], row["pc2"], row["group_desc"][:18], fontsize=7)
    ax.set_title("Category Behaviour Clusters in PCA Space")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.legend(title="Cluster label", loc="best")
    fig.tight_layout()
    fig.savefig(figure_path("q4_category_cluster_pca.png"), dpi=180)
    plt.close(fig)

    profile_cols = [
        "avg_sales_rm_million",
        "avg_cv_sales",
        "avg_apr20_change_pct",
        "avg_jun21_change_pct",
        "avg_dec22_recovery_pct",
    ]
    profile = summary[["cluster_label"] + profile_cols].copy()
    for col in profile_cols:
        spread = profile[col].max() - profile[col].min()
        profile[col] = 0 if spread == 0 else (profile[col] - profile[col].min()) / spread

    fig, ax = plt.subplots(figsize=(10, 5))
    parallel_coordinates(profile, class_column="cluster_label", ax=ax, linewidth=2)
    ax.set_title("Parallel Coordinates Profile of Category Clusters")
    ax.set_ylabel("Scaled cluster metric")
    ax.legend(title="Cluster label", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figure_path("q4_cluster_parallel_coordinates.png"), dpi=180)
    plt.close(fig)

    print_header("Q4: Are there hidden clusters of customer behaviour?")
    print(
        "This dataset has product categories, not customers. The honest version is "
        "hidden clusters of product-category behaviour."
    )
    print(summary.to_string(index=False))
    print("\nCategory assignments:")
    print(assignments[["group_desc", "cluster_label", "avg_sales_rm_million", "cv_sales"]].to_string(index=False))

    print_header("Recommended Visualization")
    print(
        "Use a standardized trajectory heat map plus PCA scatter and parallel "
        "coordinates. The heat map preserves the time pattern, PCA shows separation, "
        "and parallel coordinates compare cluster profiles across multiple metrics."
    )
    print(
        "A Grand Tour is appropriate only as an optional interactive extension for "
        "exploring the full 34-month trajectory space. For this report, PCA and heat "
        "maps are more reproducible and easier to justify with only 20 categories."
    )
    print(
        "Decision-maker insight: motor-related categories are highly restriction "
        "sensitive, while food/agriculture and some store formats are more resilient."
    )


if __name__ == "__main__":
    main()
