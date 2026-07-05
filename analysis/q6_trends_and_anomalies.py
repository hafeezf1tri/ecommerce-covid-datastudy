import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from _common import TARGET, build_monthly_frame, figure_path, load_data, print_header, write_csv


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()
    monthly = build_monthly_frame(df)

    monthly["sales_z_score"] = (
        monthly[TARGET] - monthly[TARGET].mean()
    ) / monthly[TARGET].std(ddof=0)
    monthly_anomalies = monthly.reindex(
        monthly["sales_z_score"].abs().sort_values(ascending=False).index
    )[["month", "covid_phase", TARGET, "sales_z_score"]]
    monthly_out = monthly_anomalies.copy()
    monthly_out["month"] = monthly_out["month"].dt.strftime("%Y-%m")
    write_csv(monthly_out, "q6_monthly_sales_anomalies.csv")

    category = df.copy()
    category["category_mean"] = category.groupby("group_desc")[TARGET].transform("mean")
    category["category_std"] = category.groupby("group_desc")[TARGET].transform("std")
    category["category_sales_z_score"] = (
        category[TARGET] - category["category_mean"]
    ) / category["category_std"]
    category_anomalies = category.reindex(
        category["category_sales_z_score"].abs().sort_values(ascending=False).index
    )[
        ["month", "group_desc", "covid_phase", TARGET, "category_sales_z_score"]
    ].head(30)
    category_out = category_anomalies.copy()
    category_out["month"] = category_out["month"].dt.strftime("%Y-%m")
    write_csv(category_out, "q6_category_sales_anomalies.csv")

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=monthly, x="month", y=TARGET, marker="o", ax=ax)
    highlight = monthly.loc[monthly["sales_z_score"].abs() >= 1.5]
    ax.scatter(highlight["month"], highlight[TARGET], color="#bf4f51", s=70, zorder=3)
    for _, row in highlight.iterrows():
        ax.annotate(
            row["month"].strftime("%Y-%m"),
            (row["month"], row[TARGET]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Monthly Total Sales with Statistical Anomaly Highlights")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales, RM million")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_path("q6_monthly_sales_anomaly_line.png"), dpi=180)
    plt.close(fig)

    z_heat = category.pivot_table(
        index="group_desc",
        columns="month",
        values="category_sales_z_score",
        observed=True,
    )
    fig, ax = plt.subplots(figsize=(13, 8))
    sns.heatmap(
        z_heat,
        cmap="vlag",
        center=0,
        xticklabels=[col.strftime("%Y-%m") for col in z_heat.columns],
        yticklabels=True,
        cbar_kws={"label": "Within-category sales z-score"},
        ax=ax,
    )
    ax.set_title("Category-Month Sales Anomaly Heat Map")
    ax.set_xlabel("Month")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figure_path("q6_category_month_anomaly_heatmap.png"), dpi=180)
    plt.close(fig)

    print_header("Q6: Are there unexpected trends or anomalies?")
    print("Largest monthly anomalies:")
    print(monthly_anomalies.head(8).to_string(index=False))
    print("\nLargest category-month anomalies:")
    print(category_anomalies.head(15).to_string(index=False))

    print_header("Recommended Visualization")
    print(
        "Use an annotated time-series line chart for total-sales anomalies and a "
        "category-month z-score heat map for localized category shocks. These show "
        "when the anomaly happened and which categories were affected."
    )
    print(
        "A scatter plot matrix is less suitable for anomaly detection here because "
        "the anomalies are time-ordered shocks, not just unusual bivariate points."
    )
    print(
        "Decision-maker insight: April 2020 and the June/July 2021 restriction period "
        "stand out as sharp category-level shocks, especially for motor-related and "
        "discretionary categories."
    )


if __name__ == "__main__":
    main()
