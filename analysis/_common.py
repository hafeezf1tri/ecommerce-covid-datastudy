from pathlib import Path
import re

import matplotlib
import pandas as pd


matplotlib.use("Agg")

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT_DIR / "final_payment_covid_retail_malaysia.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

TARGET = "retail_sales_rm_million"

PHASE_ORDER = [
    "Pre-MCO / MCO Start",
    "MCO 1.0 / CMCO",
    "RMCO",
    "Targeted CMCO",
    "MCO 2.0",
    "Mixed Restrictions / MCO 3.0",
    "Full Lockdown / FMCO",
    "National Recovery Plan",
    "Reopening / NRP Phase 4",
    "Endemic Transition",
]

RESTRICTION_HEAVY_PHASES = {
    "Pre-MCO / MCO Start",
    "MCO 1.0 / CMCO",
    "Targeted CMCO",
    "MCO 2.0",
    "Mixed Restrictions / MCO 3.0",
    "Full Lockdown / FMCO",
    "National Recovery Plan",
}

ROW_LEVEL_COLUMNS = {
    "series",
    "date",
    "group",
    "group_desc",
    "month",
    TARGET,
    "retail_sales_billion_rm",
}

DUPLICATE_SCALE_COLUMNS = {
    "online_payment_value_billion_rm",
    "offline_payment_value_billion_rm",
}


def ensure_output_dirs() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)
    for col in ("date", "month"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if "covid_phase" in df.columns:
        df["covid_phase"] = pd.Categorical(
            df["covid_phase"],
            categories=[p for p in PHASE_ORDER if p in set(df["covid_phase"])],
            ordered=True,
        )
    return df


def build_monthly_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate category rows before relating monthly payment/COVID variables to sales."""
    monthly = df.groupby("month", as_index=False).agg(
        retail_sales_rm_million=(TARGET, "sum"),
        retail_volume_index=("retail_volume_index", "mean"),
        group_count=("group", "nunique"),
        covid_phase=("covid_phase", "first"),
    )

    grouped = df.groupby("month")
    skip = ROW_LEVEL_COLUMNS | DUPLICATE_SCALE_COLUMNS | {"retail_volume_index", "covid_phase"}
    for col in df.columns:
        if col in skip or col in monthly.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            monthly[col] = grouped[col].first().to_numpy()

    return monthly.sort_values("month").reset_index(drop=True)


def numeric_feature_columns(frame: pd.DataFrame, target: str = TARGET) -> list[str]:
    excluded = {target, "group_count"} | DUPLICATE_SCALE_COLUMNS | {"retail_sales_billion_rm"}
    return [
        col
        for col in frame.select_dtypes(include="number").columns
        if col not in excluded and frame[col].nunique(dropna=True) > 1
    ]


def write_csv(df: pd.DataFrame, filename: str) -> Path:
    ensure_output_dirs()
    path = TABLE_DIR / filename
    df.to_csv(path, index=False)
    return path


def figure_path(filename: str) -> Path:
    ensure_output_dirs()
    return FIGURE_DIR / filename


def slugify(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "value"


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def phase_sorted_frame(df: pd.DataFrame, phase_col: str = "covid_phase") -> pd.DataFrame:
    frame = df.copy()
    if phase_col in frame.columns:
        frame[phase_col] = pd.Categorical(
            frame[phase_col],
            categories=[p for p in PHASE_ORDER if p in set(frame[phase_col].astype(str))],
            ordered=True,
        )
        frame = frame.sort_values(phase_col)
    return frame


def percent_change(new_value, old_value):
    if pd.isna(old_value) or old_value == 0:
        return pd.NA
    return (new_value - old_value) / old_value * 100
