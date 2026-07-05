import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from _common import (
    TARGET,
    build_monthly_frame,
    figure_path,
    load_data,
    print_header,
    write_csv,
)


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()
    monthly = build_monthly_frame(df)

    print_header("Dataset Audit")
    print(f"Rows x columns: {df.shape[0]} x {df.shape[1]}")
    print(f"Month range: {df['month'].min().date()} to {df['month'].max().date()}")
    print(f"Unique months: {df['month'].nunique()}")
    print(f"Product categories: {df['group'].nunique()}")
    print(f"Missing values in full dataset: {int(df.isna().sum().sum())}")
    print("State column present:", "state" in df.columns)
    print(
        "Important caution: payment and COVID fields are monthly national values "
        "repeated across product-category rows."
    )

    profile = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[col].dtype) for col in df.columns],
            "non_null": [int(df[col].notna().sum()) for col in df.columns],
            "missing": [int(df[col].isna().sum()) for col in df.columns],
            "missing_pct": [df[col].isna().mean() * 100 for col in df.columns],
            "unique_values": [int(df[col].nunique(dropna=True)) for col in df.columns],
        }
    )
    write_csv(profile, "00_column_profile.csv")

    numeric_summary = df.select_dtypes(include="number").describe(
        percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]
    ).T
    numeric_summary = numeric_summary.reset_index().rename(columns={"index": "column"})
    write_csv(numeric_summary, "00_numeric_summary.csv")

    category_table = (
        df.groupby(["group", "group_desc"], as_index=False)
        .agg(
            total_sales_rm_million=(TARGET, "sum"),
            avg_monthly_sales_rm_million=(TARGET, "mean"),
            min_monthly_sales_rm_million=(TARGET, "min"),
            max_monthly_sales_rm_million=(TARGET, "max"),
        )
        .sort_values("total_sales_rm_million", ascending=False)
    )
    write_csv(category_table, "00_category_sales_profile.csv")

    phase_counts = (
        df.groupby("covid_phase", observed=True)
        .size()
        .reset_index(name="rows")
        .assign(months=lambda x: x["rows"] / df["group"].nunique())
    )
    write_csv(phase_counts, "00_phase_counts.csv")

    monthly_out = monthly.copy()
    monthly_out["month"] = monthly_out["month"].dt.strftime("%Y-%m")
    write_csv(monthly_out, "00_monthly_aggregated_frame.csv")

    fig, ax = plt.subplots(figsize=(11, 6))
    top = category_table.head(12).sort_values("total_sales_rm_million")
    ax.barh(top["group_desc"], top["total_sales_rm_million"])
    ax.set_title("Top Product Categories by Total Sales")
    ax.set_xlabel("Total sales, RM million")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figure_path("00_top_categories_by_sales.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(data=monthly, x="month", y=TARGET, marker="o", ax=ax)
    ax.set_title("Total Monthly Retail Sales")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales, RM million")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_path("00_monthly_total_sales.png"), dpi=180)
    plt.close(fig)

    print_header("Audit Outputs")
    print("Tables saved under analysis/outputs/tables")
    print("Figures saved under analysis/outputs/figures")
    print("Use this audit before interpreting any per-question script.")


if __name__ == "__main__":
    main()
