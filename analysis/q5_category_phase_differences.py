import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal
import statsmodels.api as sm
import statsmodels.formula.api as smf

from _common import PHASE_ORDER, TARGET, figure_path, load_data, print_header, write_csv


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()

    print_header("State Availability Check")
    print(
        "No state column is present in this final CSV, so state-level differences "
        "cannot be analyzed without rebuilding or replacing the dataset."
    )

    model = smf.ols(f"{TARGET} ~ C(group_desc) + C(covid_phase) + C(group_desc):C(covid_phase)", data=df).fit()
    anova = sm.stats.anova_lm(model, typ=2).reset_index().rename(columns={"index": "effect"})
    write_csv(anova, "q5_two_way_anova_category_phase.csv")

    kruskal_rows = []
    for category, group in df.groupby("group_desc"):
        phase_values = [
            phase_group[TARGET].to_numpy()
            for _, phase_group in group.groupby("covid_phase", observed=True)
            if len(phase_group) >= 2
        ]
        if len(phase_values) >= 2:
            stat, p_value = kruskal(*phase_values)
            kruskal_rows.append(
                {
                    "group_desc": category,
                    "kruskal_h": stat,
                    "p_value": p_value,
                    "avg_sales_rm_million": group[TARGET].mean(),
                    "cv_sales": group[TARGET].std() / group[TARGET].mean(),
                }
            )
    kruskal_table = pd.DataFrame(kruskal_rows).sort_values("p_value")
    write_csv(kruskal_table, "q5_phase_sensitivity_by_category.csv")

    phase_category = df.pivot_table(
        index="group_desc",
        columns="covid_phase",
        values=TARGET,
        aggfunc="mean",
        observed=True,
    )
    phase_category = phase_category[[phase for phase in PHASE_ORDER if phase in phase_category.columns]]
    normalized = phase_category.div(phase_category.mean(axis=1), axis=0) * 100
    normalized_out = normalized.reset_index()
    write_csv(normalized_out, "q5_category_phase_sales_index.csv")

    fig, ax = plt.subplots(figsize=(14, 9))
    sns.heatmap(
        normalized,
        cmap="vlag",
        center=100,
        annot=False,
        linewidths=0.3,
        cbar_kws={"label": "Sales index, category average = 100"},
        ax=ax,
    )
    ax.set_title("Category Sales Change Across COVID Phases")
    ax.set_xlabel("COVID phase")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figure_path("q5_category_phase_heatmap.png"), dpi=180)
    plt.close(fig)

    top_categories = (
        df.groupby("group_desc")[TARGET]
        .sum()
        .sort_values(ascending=False)
        .head(12)
        .index.tolist()
    )
    trellis = df[df["group_desc"].isin(top_categories)].copy()
    grid = sns.FacetGrid(
        trellis,
        col="group_desc",
        col_wrap=3,
        height=2.4,
        sharey=False,
        despine=True,
    )
    grid.map_dataframe(sns.lineplot, x="month", y=TARGET, marker="o", linewidth=1.4)
    grid.set_titles("{col_name}", size=8)
    grid.set_axis_labels("", "Sales, RM million")
    for ax in grid.axes.flatten():
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    grid.fig.suptitle("Trellis Plot: Monthly Sales for Top Categories", y=1.02)
    grid.fig.tight_layout()
    grid.fig.savefig(figure_path("q5_trellis_top_category_sales.png"), dpi=180)
    plt.close(grid.fig)

    print_header("Q5: Which variables change significantly across states or product categories?")
    print("State-level answer: not available in this dataset.")
    print("\nTwo-way ANOVA:")
    print(anova.to_string(index=False))
    print("\nMost phase-sensitive product categories:")
    print(kruskal_table.head(12).to_string(index=False))

    print_header("Recommended Visualization")
    print(
        "Use a category-by-phase heat map and trellis plots. The heat map compares "
        "all categories across COVID phases after normalizing each category to its "
        "own average; trellis plots preserve each category's monthly trajectory."
    )
    print(
        "Mosaic plots are less suitable for this question because sales revenue is "
        "continuous. A mosaic plot would require arbitrary binning and would hide "
        "the magnitude of sales changes."
    )
    print(
        "Decision-maker insight: category, phase, and category-by-phase interaction "
        "all matter. Restrictions did not affect all product categories equally."
    )


if __name__ == "__main__":
    main()
