import pandas as pd

df = pd.read_csv("merged_payment_covid_optionA_malaysia.csv")
df["month"] = pd.to_datetime(df["month"])

# Make display easier to read
pd.set_option("display.float_format", "{:,.2f}".format)

# Total payment value and volume
df["total_payment_value"] = (
    df["total_online_payment_value"] +
    df["total_offline_payment_value"]
)

df["total_payment_volume"] = (
    df["total_online_payment_volume"] +
    df["total_offline_payment_volume"]
)

# Online share as percentage
df["online_value_share_pct"] = (
    df["total_online_payment_value"] / df["total_payment_value"] * 100
)

df["online_volume_share_pct"] = (
    df["total_online_payment_volume"] / df["total_payment_volume"] * 100
)

# Convert big numbers into readable units
df["online_value_billion_rm"] = df["total_online_payment_value"] / 1_000_000_000
df["offline_value_billion_rm"] = df["total_offline_payment_value"] / 1_000_000_000

df["online_volume_million"] = df["total_online_payment_volume"] / 1_000_000
df["offline_volume_million"] = df["total_offline_payment_volume"] / 1_000_000

# Phase summary
phase_summary = df.groupby("covid_phase").agg(
    number_of_months=("month", "count"),
    avg_online_value_billion_rm=("online_value_billion_rm", "mean"),
    avg_offline_value_billion_rm=("offline_value_billion_rm", "mean"),
    avg_online_volume_million=("online_volume_million", "mean"),
    avg_offline_volume_million=("offline_volume_million", "mean"),
    avg_online_value_share_pct=("online_value_share_pct", "mean"),
    avg_online_volume_share_pct=("online_volume_share_pct", "mean"),
).reset_index()

print(phase_summary)