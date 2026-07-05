import matplotlib.pyplot as plt
import pandas as pd
from pandas.plotting import scatter_matrix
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

    corr = monthly[features].corr()
    pairs = []
    for i, left in enumerate(features):
        for right in features[i + 1 :]:
            value = corr.loc[left, right]
            pairs.append(
                {
                    "variable_1": left,
                    "variable_2": right,
                    "pearson_corr": value,
                    "abs_pearson_corr": abs(value),
                }
            )
    pair_table = pd.DataFrame(pairs).sort_values("abs_pearson_corr", ascending=False)
    write_csv(pair_table, "q3_predictor_correlation_pairs.csv")

    selected = [
        "retail_volume_index",
        "total_online_payment_value",
        "total_offline_payment_value",
        "total_online_payment_volume",
        "total_offline_payment_volume",
        "online_value_share_pct",
        "online_volume_share_pct",
        "total_covid_cases_age_known",
        "cases_child",
        "cases_adult",
        "cases_elderly",
        "payment_cheque_value",
        "payment_cheque_volume",
        "payment_credit_f2f_value",
        "payment_emoney_value",
    ]
    selected = [col for col in selected if col in monthly.columns]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        monthly[selected].corr(),
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Correlation Heat Map of Main Predictor Groups")
    fig.tight_layout()
    fig.savefig(figure_path("q3_predictor_correlation_heatmap.png"), dpi=180)
    plt.close(fig)

    strongest_to_sales = (
        monthly[[TARGET] + features]
        .corr()[TARGET]
        .drop(TARGET)
        .abs()
        .sort_values(ascending=False)
        .head(5)
        .index.tolist()
    )
    matrix_vars = [TARGET] + strongest_to_sales
    axes = scatter_matrix(
        monthly[matrix_vars],
        figsize=(12, 12),
        diagonal="kde",
        alpha=0.8,
        color="#2f7f73",
    )
    for ax_row in axes:
        for ax in ax_row:
            ax.tick_params(axis="x", labelrotation=45)
            ax.tick_params(axis="y", labelrotation=0)
    plt.suptitle("Scatter Plot Matrix: Sales and Top Five Related Variables", y=0.995)
    plt.tight_layout()
    plt.savefig(figure_path("q3_scatter_plot_matrix_top_variables.png"), dpi=180)
    plt.close()

    print_header("Q3: Which variables are correlated?")
    print(pair_table.head(20).to_string(index=False))

    print_header("Recommended Visualization")
    print(
        "Use a heat map for the full correlation structure and a scatter plot matrix "
        "only for a small top-variable subset. The heat map reveals multicollinearity "
        "quickly; the scatter matrix validates shape and outlier patterns without "
        "drawing every possible scatter plot."
    )
    print(
        "Decision-maker insight: many COVID age variables move almost together, and "
        "several payment totals/ratios duplicate the same information. Models and "
        "reports should avoid counting those redundant variables as separate evidence."
    )


if __name__ == "__main__":
    main()
