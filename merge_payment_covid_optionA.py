import pandas as pd

# ============================================================
# OPTION A:
# Monthly Payment Instruments + MOH COVID-19 Age Cases
# Malaysia, COVID period
# ============================================================

# -------------------------
# 1. Dataset URLs
# -------------------------

payment_url = "https://storage.data.gov.my/finsector/payments/instruments.csv"
covid_age_url = "https://storage.data.gov.my/healthcare/covid_cases_age.csv"


# -------------------------
# 2. Load datasets
# -------------------------

print("Loading datasets...")

payment = pd.read_csv(payment_url)
covid_age = pd.read_csv(covid_age_url)

print("Payment instruments shape:", payment.shape)
print("COVID age dataset shape:", covid_age.shape)

print("\nPayment columns:")
print(payment.columns.tolist())

print("\nCOVID columns:")
print(covid_age.columns.tolist())


# -------------------------
# 3. Convert date columns
# -------------------------

payment["date"] = pd.to_datetime(payment["date"])
covid_age["date"] = pd.to_datetime(covid_age["date"])


# -------------------------
# 4. Create month column
# -------------------------
# Payment data is already monthly, but COVID data is daily.
# We convert both into month-level format so they can be merged.

payment["month"] = payment["date"].dt.to_period("M").dt.to_timestamp()
covid_age["month"] = covid_age["date"].dt.to_period("M").dt.to_timestamp()


# -------------------------
# 5. Filter COVID data to national Malaysia level
# -------------------------

covid_my = covid_age[covid_age["state"] == "Malaysia"].copy()

print("\nMalaysia-only COVID data shape:", covid_my.shape)


# -------------------------
# 6. Aggregate COVID daily data into monthly totals
# -------------------------

covid_monthly = covid_my.groupby("month", as_index=False).agg({
    "cases_child": "sum",
    "cases_adolescent": "sum",
    "cases_adult": "sum",
    "cases_elderly": "sum",
    "cases_0_4": "sum",
    "cases_5_11": "sum",
    "cases_12_17": "sum",
    "cases_18_29": "sum",
    "cases_30_39": "sum",
    "cases_40_49": "sum",
    "cases_50_59": "sum",
    "cases_60_69": "sum",
    "cases_70_79": "sum",
    "cases_80": "sum"
})

print("Monthly COVID data shape:", covid_monthly.shape)


# -------------------------
# 7. Pivot payment instruments
# -------------------------
# Original format:
# month | instrument | volume | value
#
# New format:
# month | payment_credit_online_volume | payment_credit_online_value | etc.

payment_pivot = payment.pivot_table(
    index="month",
    columns="instrument",
    values=["volume", "value"],
    aggfunc="sum"
)

# Flatten multi-level columns
payment_pivot.columns = [
    f"payment_{instrument}_{metric}"
    for metric, instrument in payment_pivot.columns
]

payment_pivot = payment_pivot.reset_index()

print("Pivoted payment data shape:", payment_pivot.shape)


# -------------------------
# 8. Merge payment + COVID data
# -------------------------

merged_df = pd.merge(
    payment_pivot,
    covid_monthly,
    on="month",
    how="inner"
)


# -------------------------
# 9. Filter COVID analysis period
# -------------------------
# Malaysia's first MCO started on 18 March 2020.
# Since this dataset is monthly, March 2020 is included.

merged_df = merged_df[
    (merged_df["month"] >= "2020-03-01") &
    (merged_df["month"] <= "2022-12-01")
].copy()


# -------------------------
# 10. Add MCO / COVID phase column
# -------------------------

def assign_covid_phase(month):
    if pd.Timestamp("2020-03-01") <= month <= pd.Timestamp("2020-05-01"):
        return "MCO"
    elif pd.Timestamp("2020-06-01") <= month <= pd.Timestamp("2020-12-01"):
        return "RMCO / Later 2020"
    elif pd.Timestamp("2021-01-01") <= month <= pd.Timestamp("2021-12-01"):
        return "2021 COVID Phase"
    elif pd.Timestamp("2022-01-01") <= month <= pd.Timestamp("2022-12-01"):
        return "2022 Recovery Phase"
    else:
        return "Other"

merged_df["covid_phase"] = merged_df["month"].apply(assign_covid_phase)


# -------------------------
# 11. Add useful derived variables
# -------------------------
# These help with visualization and analysis.

online_volume_cols = [
    col for col in merged_df.columns
    if "online_volume" in col or "emoney_volume" in col
]

online_value_cols = [
    col for col in merged_df.columns
    if "online_value" in col or "emoney_value" in col
]

offline_volume_cols = [
    col for col in merged_df.columns
    if "f2f_volume" in col or "cheque_volume" in col
]

offline_value_cols = [
    col for col in merged_df.columns
    if "f2f_value" in col or "cheque_value" in col
]

merged_df["total_online_payment_volume"] = merged_df[online_volume_cols].sum(axis=1)
merged_df["total_online_payment_value"] = merged_df[online_value_cols].sum(axis=1)
merged_df["total_offline_payment_volume"] = merged_df[offline_volume_cols].sum(axis=1)
merged_df["total_offline_payment_value"] = merged_df[offline_value_cols].sum(axis=1)

merged_df["total_covid_cases_age_known"] = (
    merged_df["cases_child"] +
    merged_df["cases_adolescent"] +
    merged_df["cases_adult"] +
    merged_df["cases_elderly"]
)

merged_df["online_to_offline_volume_ratio"] = (
    merged_df["total_online_payment_volume"] /
    merged_df["total_offline_payment_volume"].replace(0, pd.NA)
)

merged_df["online_to_offline_value_ratio"] = (
    merged_df["total_online_payment_value"] /
    merged_df["total_offline_payment_value"].replace(0, pd.NA)
)


# -------------------------
# 12. Basic checking
# -------------------------

print("\nFinal merged dataset shape:", merged_df.shape)
print("Number of variables:", merged_df.shape[1])

print("\nColumn names:")
for col in merged_df.columns:
    print("-", col)

print("\nFirst 5 rows:")
print(merged_df.head())

print("\nMissing values:")
print(merged_df.isnull().sum())

print("\nSummary statistics:")
print(merged_df.describe())


# -------------------------
# 13. Save output
# -------------------------

output_file = "merged_payment_covid_optionA_malaysia.csv"
merged_df.to_csv(output_file, index=False)

print(f"\nMerged dataset saved as: {output_file}")