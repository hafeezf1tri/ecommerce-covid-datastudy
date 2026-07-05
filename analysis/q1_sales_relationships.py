import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from _common import (
    TARGET,
    build_monthly_frame,
    figure_path,
    load_data,
    numeric_feature_columns,
    print_header,
    write_csv,
)


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()
    monthly = build_monthly_frame(df)
    features = numeric_feature_columns(monthly)

    pearson = monthly[[TARGET] + features].corr(method="pearson")[TARGET].drop(TARGET)
    spearman = monthly[[TARGET] + features].corr(method="spearman")[TARGET].drop(TARGET)
    ranked = (
        pd.DataFrame(
            {
                "variable": pearson.index,
                "pearson_corr": pearson.values,
                "spearman_corr": spearman.reindex(pearson.index).values,
            }
        )
        .assign(
            abs_pearson=lambda x: x["pearson_corr"].abs(),
            abs_spearman=lambda x: x["spearman_corr"].abs(),
            avg_abs_corr=lambda x: (x["abs_pearson"] + x["abs_spearman"]) / 2,
        )
        .sort_values("avg_abs_corr", ascending=False)
    )
    write_csv(ranked, "q1_sales_relationship_rankings.csv")

    top = ranked.head(15).sort_values("pearson_corr")
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#bf4f51" if value < 0 else "#2f7f73" for value in top["pearson_corr"]]
    ax.barh(top["variable"], top["pearson_corr"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Strongest Monthly Relationships with Total Retail Sales")
    ax.set_xlabel("Pearson correlation with monthly sales")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figure_path("q1_ranked_sales_correlations.png"), dpi=180)
    plt.close(fig)

    heatmap_vars = [TARGET] + ranked.head(10)["variable"].tolist()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        monthly[heatmap_vars].corr(),
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heat Map: Sales and Top Related Variables")
    fig.tight_layout()
    fig.savefig(figure_path("q1_top_relationship_heatmap.png"), dpi=180)
    plt.close(fig)

    print_header("Q1: Which variables have the strongest relationships with sales revenue?")
    print(ranked.head(12).to_string(index=False))

    print_header("Recommended Visualization")
    print(
        "Use a ranked correlation bar chart plus a focused heat map. The bar chart "
        "answers strongest-to-weakest directly, while the heat map shows whether the "
        "top variables also overlap with each other."
    )
    print(
        "A full scatter plot matrix is less suitable here because there are many "
        "numeric variables but only 34 monthly observations; it becomes cluttered "
        "before it becomes informative."
    )
    print(
        "Decision-maker insight: sales revenue moves most closely with retail volume "
        "and payment activity measures, especially face-to-face credit/payment volume "
        "and e-money volume. Treat this as association, not proof of causality."
    )


if __name__ == "__main__":
    main()
