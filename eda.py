import pandas as pd

# =========================
# 1. Dataset URLs
# =========================

# Daily FPX Transactions
fpx_url = "https://storage.data.gov.my/finsector/payments/trnsc_daily_fpx.csv"

# Daily COVID-19 Cases by Age Group & State
covid_age_url = "https://storage.data.gov.my/healthcare/covid_cases_age.csv"


# =========================
# 2. Load datasets
# =========================

print("Loading datasets...")

fpx = pd.read_csv(fpx_url)
covid_age = pd.read_csv(covid_age_url)

print("FPX dataset shape:", fpx.shape)
print("COVID age dataset shape:", covid_age.shape)


# =========================
# 3. Convert date columns
# =========================

fpx["date"] = pd.to_datetime(fpx["date"])
covid_age["date"] = pd.to_datetime(covid_age["date"])


# =========================
# 4. Keep Malaysia-level COVID data only
# =========================

covid_my = covid_age[covid_age["state"] == "Malaysia"].copy()

print("Malaysia COVID dataset shape:", covid_my.shape)


# =========================
# 5. Pivot FPX data
# =========================
# Original FPX data has rows like:
# date | model | volume | value
#
# We convert it into:
# date | fpx_b2c_volume | fpx_b2c_value | fpx_b2b_volume | fpx_b2b_value | ...

fpx_pivot = fpx.pivot_table(
    index="date",
    columns="model",
    values=["volume", "value"],
    aggfunc="sum"
)

# Flatten multi-level column names
fpx_pivot.columns = [
    f"fpx_{model.lower()}_{metric}"
    for metric, model in fpx_pivot.columns
]

fpx_pivot = fpx_pivot.reset_index()

print("Pivoted FPX dataset shape:", fpx_pivot.shape)


# =========================
# 6. Merge datasets by date
# =========================

merged_df = pd.merge(
    fpx_pivot,
    covid_my,
    on="date",
    how="inner"
)


# =========================
# 7. Filter COVID/MCO period
# =========================
# You can adjust the end date if needed.

merged_df = merged_df[
    (merged_df["date"] >= "2020-03-18") &
    (merged_df["date"] <= "2022-12-31")
].copy()


# =========================
# 8. Add MCO phase column
# =========================

def assign_mco_phase(date):
    if pd.Timestamp("2020-03-18") <= date <= pd.Timestamp("2020-05-03"):
        return "MCO"
    elif pd.Timestamp("2020-05-04") <= date <= pd.Timestamp("2020-06-09"):
        return "CMCO"
    elif pd.Timestamp("2020-06-10") <= date <= pd.Timestamp("2020-12-31"):
        return "RMCO"
    elif pd.Timestamp("2021-01-01") <= date <= pd.Timestamp("2021-12-31"):
        return "2021 COVID Phase"
    elif pd.Timestamp("2022-01-01") <= date <= pd.Timestamp("2022-12-31"):
        return "2022 Recovery Phase"
    else:
        return "Other"

merged_df["mco_phase"] = merged_df["date"].apply(assign_mco_phase)


# =========================
# 9. Basic checking
# =========================

print("\nMerged dataset shape:", merged_df.shape)
print("Number of variables:", merged_df.shape[1])

print("\nColumn names:")
print(merged_df.columns.tolist())

print("\nFirst 5 rows:")
print(merged_df.head())

print("\nMissing values:")
print(merged_df.isnull().sum())

print("\nSummary statistics:")
print(merged_df.describe())


# =========================
# 10. Save merged dataset
# =========================

output_file = "merged_fpx_covid_malaysia.csv"
merged_df.to_csv(output_file, index=False)

print(f"\nMerged dataset saved as: {output_file}")