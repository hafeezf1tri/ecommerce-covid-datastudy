import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from _common import (
    RESTRICTION_HEAVY_PHASES,
    TARGET,
    build_monthly_frame,
    figure_path,
    load_data,
    print_header,
    write_csv,
)


FEATURES = [
    "retail_volume_index",
    "total_online_payment_value",
    "total_offline_payment_value",
    "total_online_payment_volume",
    "total_offline_payment_volume",
    "online_value_share_pct",
    "online_volume_share_pct",
    "total_covid_cases_age_known",
    "payment_cheque_value",
    "payment_cheque_volume",
    "payment_credit_f2f_value",
    "payment_debit_f2f_value",
    "payment_emoney_value",
]


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()
    monthly = build_monthly_frame(df)
    available_features = [col for col in FEATURES if col in monthly.columns]

    monthly["era"] = monthly["covid_phase"].astype(str).apply(
        lambda phase: "restriction_heavy" if phase in RESTRICTION_HEAVY_PHASES else "reopening_endemic"
    )

    phase_sizes = (
        monthly.groupby("covid_phase", observed=True)
        .size()
        .reset_index(name="months")
        .sort_values("covid_phase")
    )
    write_csv(phase_sizes, "q7_phase_month_counts.csv")

    rows = []
    for era, group in monthly.groupby("era"):
        for feature in available_features:
            rows.append(
                {
                    "era": era,
                    "variable": feature,
                    "pearson_corr_with_sales": group[[TARGET, feature]].corr().iloc[0, 1],
                    "months": len(group),
                }
            )
    importance = pd.DataFrame(rows)
    wide = importance.pivot(index="variable", columns="era", values="pearson_corr_with_sales").reset_index()
    if {"restriction_heavy", "reopening_endemic"}.issubset(wide.columns):
        wide["corr_change_reopening_minus_restriction"] = (
            wide["reopening_endemic"] - wide["restriction_heavy"]
        )
        wide["abs_change"] = wide["corr_change_reopening_minus_restriction"].abs()
    wide = wide.sort_values("abs_change" if "abs_change" in wide.columns else "variable", ascending=False)
    write_csv(importance, "q7_variable_importance_by_era_long.csv")
    write_csv(wide, "q7_variable_importance_by_era_wide.csv")

    heat = importance.pivot(index="variable", columns="era", values="pearson_corr_with_sales")
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(
        heat,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Sales Relationship Strength by COVID Restriction Era")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figure_path("q7_era_correlation_heatmap.png"), dpi=180)
    plt.close(fig)

    rolling_features = [
        "total_online_payment_value",
        "total_offline_payment_value",
        "total_covid_cases_age_known",
        "online_value_share_pct",
        "payment_emoney_value",
        "payment_credit_f2f_value",
    ]
    rolling_features = [col for col in rolling_features if col in monthly.columns]
    rolling_rows = []
    for feature in rolling_features:
        rolling_corr = monthly[TARGET].rolling(6).corr(monthly[feature])
        for month, value in zip(monthly["month"], rolling_corr):
            rolling_rows.append(
                {
                    "month": month,
                    "variable": feature,
                    "six_month_rolling_corr": value,
                }
            )
    rolling = pd.DataFrame(rolling_rows).dropna()
    rolling_out = rolling.copy()
    rolling_out["month"] = rolling_out["month"].dt.strftime("%Y-%m")
    write_csv(rolling_out, "q7_six_month_rolling_correlations.csv")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=rolling, x="month", y="six_month_rolling_corr", hue="variable", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Six-Month Rolling Correlations with Monthly Sales")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rolling correlation")
    ax.legend(title="Variable", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_path("q7_rolling_correlations.png"), dpi=180)
    plt.close(fig)

    print_header("Q7: How did variable importance change during COVID restriction phases?")
    print("Phase month counts:")
    print(phase_sizes.to_string(index=False))
    print("\nEra-level correlation shifts:")
    print(wide.to_string(index=False))

    print_header("Recommended Visualization")
    print(
        "Use a heat map of correlations by broad COVID era plus rolling-correlation "
        "lines. This is more suitable than per-phase models because several phases "
        "have only one or two months, which would make phase-specific importance "
        "unstable."
    )
    print(
        "Grand Tours are not recommended for this specific question because the "
        "sample size is small and the question is temporal. Rolling trellis/line "
        "views communicate changing importance more clearly."
    )
    print(
        "Decision-maker insight: during restriction-heavy months, offline and "
        "face-to-face payment variables have stronger sales association; during "
        "reopening/endemic months, online/e-money and payment volume measures become "
        "more prominent."
    )


if __name__ == "__main__":
    main()
