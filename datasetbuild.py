import pandas as pd
import re

# ============================================================
# FINAL FROM-SCRATCH DATASET BUILDER
# Payment Instruments + COVID Age Cases + Retail Sales Category
# ============================================================

payment_url = "https://storage.data.gov.my/finsector/payments/instruments.csv"
covid_age_url = "https://storage.data.gov.my/healthcare/covid_cases_age.csv"

retail_url = "https://storage.dosm.gov.my/iowrt/iowrt_3d.parquet"
msic_url = "https://storage.dosm.gov.my/dictionaries/msic.parquet"


# -------------------------
# Helper function
# -------------------------

def clean_col_name(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text


def assign_covid_phase(month):
    if pd.Timestamp("2020-03-01") <= month <= pd.Timestamp("2020-03-01"):
        return "Pre-MCO / MCO Start"
    elif pd.Timestamp("2020-04-01") <= month <= pd.Timestamp("2020-05-01"):
        return "MCO 1.0 / CMCO"
    elif pd.Timestamp("2020-06-01") <= month <= pd.Timestamp("2020-09-01"):
        return "RMCO"
    elif pd.Timestamp("2020-10-01") <= month <= pd.Timestamp("2020-12-01"):
        return "Targeted CMCO"
    elif pd.Timestamp("2021-01-01") <= month <= pd.Timestamp("2021-03-01"):
        return "MCO 2.0"
    elif pd.Timestamp("2021-04-01") <= month <= pd.Timestamp("2021-05-01"):
        return "Mixed Restrictions / MCO 3.0"
    elif pd.Timestamp("2021-06-01") <= month <= pd.Timestamp("2021-06-01"):
        return "Full Lockdown / FMCO"
    elif pd.Timestamp("2021-07-01") <= month <= pd.Timestamp("2021-10-01"):
        return "National Recovery Plan"
    elif pd.Timestamp("2021-11-01") <= month <= pd.Timestamp("2022-03-01"):
        return "Reopening / NRP Phase 4"
    elif month >= pd.Timestamp("2022-04-01"):
        return "Endemic Transition"
    else:
        return "Other"


# -------------------------
# 1. Load datasets
# -------------------------

print("Loading datasets...")

payment = pd.read_csv(payment_url)
covid_age = pd.read_csv(covid_age_url)
retail = pd.read_parquet(retail_url)
msic = pd.read_parquet(msic_url)

print("Payment shape:", payment.shape)
print("COVID age shape:", covid_age.shape)
print("Retail shape:", retail.shape)
print("MSIC shape:", msic.shape)


# -------------------------
# 2. Prepare payment data
# -------------------------

payment["date"] = pd.to_datetime(payment["date"], errors="coerce")
payment["month"] = payment["date"].dt.to_period("M").dt.to_timestamp()

payment_pivot = payment.pivot_table(
    index="month",
    columns="instrument",
    values=["volume", "value"],
    aggfunc="sum"
)

payment_pivot.columns = [
    f"payment_{clean_col_name(instrument)}_{metric}"
    for metric, instrument in payment_pivot.columns
]

payment_pivot = payment_pivot.reset_index()

print("\nPayment pivot shape:", payment_pivot.shape)
print("Payment month range:", payment_pivot["month"].min(), "to", payment_pivot["month"].max())


# -------------------------
# 3. Prepare COVID data
# -------------------------

covid_age["date"] = pd.to_datetime(covid_age["date"], errors="coerce")
covid_age["month"] = covid_age["date"].dt.to_period("M").dt.to_timestamp()

covid_my = covid_age[covid_age["state"] == "Malaysia"].copy()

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

covid_monthly["total_covid_cases_age_known"] = (
    covid_monthly["cases_child"]
    + covid_monthly["cases_adolescent"]
    + covid_monthly["cases_adult"]
    + covid_monthly["cases_elderly"]
)

print("\nCOVID monthly shape:", covid_monthly.shape)
print("COVID month range:", covid_monthly["month"].min(), "to", covid_monthly["month"].max())


# -------------------------
# 4. Merge payment + COVID
# -------------------------

payment_covid = payment_pivot.merge(
    covid_monthly,
    on="month",
    how="inner"
)

payment_covid = payment_covid[
    (payment_covid["month"] >= "2020-03-01")
    & (payment_covid["month"] <= "2022-12-01")
].copy()

payment_covid["covid_phase"] = payment_covid["month"].apply(assign_covid_phase)


# -------------------------
# 5. Create online/offline payment totals
# -------------------------

online_volume_cols = [
    col for col in payment_covid.columns
    if col.startswith("payment_")
    and col.endswith("_volume")
    and ("online" in col or "emoney" in col)
]

online_value_cols = [
    col for col in payment_covid.columns
    if col.startswith("payment_")
    and col.endswith("_value")
    and ("online" in col or "emoney" in col)
]

offline_volume_cols = [
    col for col in payment_covid.columns
    if col.startswith("payment_")
    and col.endswith("_volume")
    and ("f2f" in col or "cheque" in col)
]

offline_value_cols = [
    col for col in payment_covid.columns
    if col.startswith("payment_")
    and col.endswith("_value")
    and ("f2f" in col or "cheque" in col)
]

payment_covid["total_online_payment_volume"] = payment_covid[online_volume_cols].sum(axis=1)
payment_covid["total_online_payment_value"] = payment_covid[online_value_cols].sum(axis=1)

payment_covid["total_offline_payment_volume"] = payment_covid[offline_volume_cols].sum(axis=1)
payment_covid["total_offline_payment_value"] = payment_covid[offline_value_cols].sum(axis=1)

payment_covid["total_payment_volume"] = (
    payment_covid["total_online_payment_volume"]
    + payment_covid["total_offline_payment_volume"]
)

payment_covid["total_payment_value"] = (
    payment_covid["total_online_payment_value"]
    + payment_covid["total_offline_payment_value"]
)

payment_covid["online_volume_share_pct"] = (
    payment_covid["total_online_payment_volume"]
    / payment_covid["total_payment_volume"]
    * 100
)

payment_covid["online_value_share_pct"] = (
    payment_covid["total_online_payment_value"]
    / payment_covid["total_payment_value"]
    * 100
)

payment_covid["online_to_offline_volume_ratio"] = (
    payment_covid["total_online_payment_volume"]
    / payment_covid["total_offline_payment_volume"].replace(0, pd.NA)
)

payment_covid["online_to_offline_value_ratio"] = (
    payment_covid["total_online_payment_value"]
    / payment_covid["total_offline_payment_value"].replace(0, pd.NA)
)

print("\nPayment + COVID shape:", payment_covid.shape)
print("Payment + COVID unique months:", payment_covid["month"].nunique())


# -------------------------
# 6. Prepare retail data
# -------------------------

retail["date"] = pd.to_datetime(retail["date"], errors="coerce")
retail["month"] = retail["date"].dt.to_period("M").dt.to_timestamp()

print("\nRetail raw date range:", retail["month"].min(), "to", retail["month"].max())
print("Retail raw unique months:", retail["month"].nunique())

if "series" in retail.columns:
    retail_abs = retail[retail["series"] == "abs"].copy()
else:
    retail_abs = retail.copy()

retail_abs["group"] = retail_abs["group"].astype(str)
msic["group"] = msic["group"].astype(str)

if "digits" in msic.columns:
    msic["digits"] = msic["digits"].astype(str)
    msic_group = msic[
        (msic["digits"] == "3")
        & (msic["group"] != "---")
    ][["group", "desc_en"]].copy()
else:
    msic_group = msic[["group", "desc_en"]].copy()

msic_group = msic_group.rename(columns={
    "desc_en": "group_desc"
})

retail_abs = retail_abs.merge(
    msic_group,
    on="group",
    how="left"
)

retail_abs = retail_abs[
    (retail_abs["month"] >= "2020-03-01")
    & (retail_abs["month"] <= "2022-12-01")
].copy()

print("\nRetail filtered shape:", retail_abs.shape)
print("Retail filtered unique months:", retail_abs["month"].nunique())


# -------------------------
# 7. Merge retail + payment + COVID
# -------------------------

final_df = retail_abs.merge(
    payment_covid,
    on="month",
    how="inner"
)

final_df = final_df.rename(columns={
    "sales": "retail_sales_rm_million",
    "volume": "retail_volume_index"
})

final_df["retail_sales_billion_rm"] = final_df["retail_sales_rm_million"] / 1000
final_df["online_payment_value_billion_rm"] = final_df["total_online_payment_value"] / 1_000_000_000
final_df["offline_payment_value_billion_rm"] = final_df["total_offline_payment_value"] / 1_000_000_000


# -------------------------
# 8. Validation
# -------------------------

pd.set_option("display.float_format", "{:,.2f}".format)

print("\n================ FINAL VALIDATION ================")
print("Final shape:", final_df.shape)
print("Final number of variables:", final_df.shape[1])
print("Unique months:", final_df["month"].nunique())
print("Month range:", final_df["month"].min(), "to", final_df["month"].max())

print("\nRows per month:")
print(final_df.groupby("month").size())

print("\nRows by COVID phase:")
print(final_df["covid_phase"].value_counts())

print("\nTop 10 retail categories by total sales:")
top_categories = (
    final_df.groupby("group_desc", as_index=False)["retail_sales_rm_million"]
    .sum()
    .sort_values("retail_sales_rm_million", ascending=False)
)
print(top_categories.head(10))

print("\nFirst 10 rows:")
print(final_df[[
    "month",
    "group",
    "group_desc",
    "retail_sales_rm_million",
    "retail_volume_index",
    "covid_phase",
    "total_online_payment_value",
    "online_value_share_pct"
]].head(10))

if final_df["month"].nunique() < 30:
    print("\nWARNING: Unique months are lower than expected. The merge may still be wrong.")
else:
    print("\nValidation passed: monthly dates look correct.")


# -------------------------
# 9. Save final dataset
# -------------------------

output_file = "final_payment_covid_retail_malaysia.csv"
final_df.to_csv(output_file, index=False)

print(f"\nSaved final dataset as: {output_file}")