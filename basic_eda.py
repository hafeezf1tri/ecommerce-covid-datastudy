import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("merged_payment_covid_optionA_malaysia.csv")
df["month"] = pd.to_datetime(df["month"])

# Make sure total payment columns exist
df["total_payment_volume"] = (
    df["total_online_payment_volume"] +
    df["total_offline_payment_volume"]
)

df["total_payment_value"] = (
    df["total_online_payment_value"] +
    df["total_offline_payment_value"]
)

df["online_volume_share"] = (
    df["total_online_payment_volume"] / df["total_payment_volume"]
)

df["online_value_share"] = (
    df["total_online_payment_value"] / df["total_payment_value"]
)

phase_summary = df.groupby("covid_phase").agg({
    "month": "count",
    "total_online_payment_volume": "mean",
    "total_online_payment_value": "mean",
    "total_offline_payment_volume": "mean",
    "total_offline_payment_value": "mean",
    "online_volume_share": "mean",
    "online_value_share": "mean",
    "payment_credit_online_value": "mean",
    "payment_debit_online_value": "mean",
    "payment_emoney_value": "mean",
    "payment_credit_f2f_value": "mean",
    "payment_debit_f2f_value": "mean",
    "payment_cheque_value": "mean"
}).reset_index()

phase_summary = phase_summary.rename(columns={
    "month": "number_of_months"
})

print(phase_summary)

plt.figure(figsize=(12, 5))

plt.bar(
    phase_summary["covid_phase"],
    phase_summary["total_online_payment_value"]
)

plt.title("Average Online Payment Value by COVID Phase")
plt.xlabel("COVID Phase")
plt.ylabel("Average Online Payment Value")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()