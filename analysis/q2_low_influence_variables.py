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


def feature_family(variable: str) -> str:
    if variable.startswith("cases_") or variable == "total_covid_cases_age_known":
        return "COVID cases"
    if "payment" in variable or variable.startswith("online_") or variable.startswith("offline_"):
        return "Payment"
    if "retail" in variable:
        return "Retail index"
    return "Other"


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()
    monthly = build_monthly_frame(df)
    features = numeric_feature_columns(monthly)

    corr = monthly[[TARGET] + features].corr(method="pearson")[TARGET].drop(TARGET)
    low = (
        pd.DataFrame({"variable": corr.index, "pearson_corr": corr.values})
        .assign(
            abs_pearson=lambda x: x["pearson_corr"].abs(),
            simple_r_squared=lambda x: x["pearson_corr"] ** 2,
            family=lambda x: x["variable"].map(feature_family),
        )
        .sort_values("abs_pearson")
    )
    write_csv(low, "q2_low_influence_rankings.csv")

    plot_data = low.head(15).sort_values("abs_pearson", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=plot_data, x="abs_pearson", y="variable", hue="family", dodge=False, ax=ax)
    ax.set_title("Variables with Weakest Simple Monthly Association with Sales")
    ax.set_xlabel("Absolute Pearson correlation")
    ax.set_ylabel("")
    ax.legend(title="Variable family", loc="lower right")
    fig.tight_layout()
    fig.savefig(figure_path("q2_weakest_correlations.png"), dpi=180)
    plt.close(fig)

    family_summary = (
        low.groupby("family", as_index=False)
        .agg(
            variables=("variable", "count"),
            median_abs_corr=("abs_pearson", "median"),
            min_abs_corr=("abs_pearson", "min"),
            max_abs_corr=("abs_pearson", "max"),
        )
        .sort_values("median_abs_corr")
    )
    write_csv(family_summary, "q2_low_influence_family_summary.csv")

    print_header("Q2: Which variables appear to have little influence?")
    print(low.head(15).to_string(index=False))

    print_header("Recommended Visualization")
    print(
        "Use a ranked absolute-correlation bar chart. It is more suitable than a "
        "heat map for this question because the task is to identify near-zero "
        "relationships, not inspect every pairwise relationship."
    )
    print(
        "Decision-maker insight: raw COVID case counts and several age-bucket case "
        "variables have weak direct monthly association with sales in this dataset. "
        "That does not mean COVID was unimportant; restriction phase captures policy "
        "effects better than raw case totals."
    )


if __name__ == "__main__":
    main()
