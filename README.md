## E-Commerce COVID Data Study

This project is part of the TFB3133/TEB3133 Data Visualization assignment on multivariate data analysis and visualization strategy for e-commerce analytics during COVID-19 in Malaysia.

The current dataset combines Malaysian retail sales categories, national payment instrument activity, and national COVID-19 cases by age group. The main build script is `datasetbuild.py`, which produces:

```text
final_payment_covid_retail_malaysia.csv
```

## Final Dataset

The final dataset has 680 rows and 52 variables.

The row grain is:

```text
month x retail category
```

That means the file contains 34 months from March 2020 to December 2022, with 20 retail categories per month.

```text
34 months x 20 categories = 680 rows
```

Important interpretation note: retail variables vary by retail category, but payment and COVID-19 variables are national monthly values. Those national monthly values are repeated across all 20 category rows for the same month.

## Data Sources

The dataset is built from four public data sources:

| Source | File used in script | Main variables contributed |
|---|---|---|
| Malaysia payment instruments | `https://storage.data.gov.my/finsector/payments/instruments.csv` | Payment value and volume by instrument |
| Malaysia COVID-19 age cases | `https://storage.data.gov.my/healthcare/covid_cases_age.csv` | National COVID-19 cases by age group |
| DOSM wholesale and retail trade | `https://storage.dosm.gov.my/iowrt/iowrt_3d.parquet` | Retail sales and volume index by MSIC group |
| DOSM MSIC dictionary | `https://storage.dosm.gov.my/dictionaries/msic.parquet` | Retail category descriptions |

## Variable Groups

The final CSV contains these main variable families:

| Variable group | Count | Examples | Origin |
|---|---:|---|---|
| Retail/category variables | 8 | `series`, `date`, `group`, `group_desc`, `retail_sales_rm_million`, `retail_volume_index`, `retail_sales_billion_rm` | DOSM retail data and MSIC dictionary |
| Raw payment variables | 16 | `payment_credit_online_value`, `payment_debit_f2f_volume`, `payment_emoney_value`, `payment_cheque_volume` | Payment instruments source, pivoted by month |
| COVID-19 age variables | 15 | `cases_child`, `cases_adult`, `cases_18_29`, `cases_60_69`, `total_covid_cases_age_known` | MOH COVID-19 age source, filtered to Malaysia and summed monthly |
| COVID-19 phase variable | 1 | `covid_phase` | Manually assigned in `datasetbuild.py` |
| Engineered payment variables | 12 | `total_online_payment_value`, `online_value_share_pct`, `online_to_offline_volume_ratio`, `offline_payment_value_billion_rm` | Derived from payment instrument columns |

## Dataset Build Process

The build process in `datasetbuild.py` works as follows:

1. Load payment, COVID-19, retail, and MSIC dictionary files.
2. Convert dates to monthly timestamps.
3. Pivot payment instrument data so each month has separate value and volume columns for each payment instrument.
4. Filter COVID-19 data to national Malaysia records and aggregate cases by month.
5. Merge monthly payment and COVID-19 data using `month`.
6. Filter the merged monthly data to March 2020 through December 2022.
7. Assign each month to a COVID-19 policy phase such as `MCO 1.0 / CMCO`, `National Recovery Plan`, or `Endemic Transition`.
8. Engineer online/offline payment totals, shares, and ratios.
9. Filter DOSM retail data to absolute values using `series == "abs"`.
10. Join retail categories to the MSIC dictionary to add `group_desc`.
11. Filter retail data to March 2020 through December 2022.
12. Merge retail category rows with the monthly payment/COVID-19 frame using `month`.
13. Rename retail fields and add billion-RM scaled variables.
14. Save `final_payment_covid_retail_malaysia.csv`.

## Online and Offline Payment Definitions

The builder classifies payment columns using column-name patterns after pivoting:

Online payment columns include instruments whose names contain:

```text
online
emoney
```

Offline payment columns include instruments whose names contain:

```text
f2f
cheque
```

The main engineered payment variables are:

| Variable | Meaning |
|---|---|
| `total_online_payment_volume` | Sum of online and e-money payment volumes |
| `total_online_payment_value` | Sum of online and e-money payment values |
| `total_offline_payment_volume` | Sum of face-to-face and cheque payment volumes |
| `total_offline_payment_value` | Sum of face-to-face and cheque payment values |
| `total_payment_volume` | Online volume plus offline volume |
| `total_payment_value` | Online value plus offline value |
| `online_volume_share_pct` | Online share of total payment volume |
| `online_value_share_pct` | Online share of total payment value |
| `online_to_offline_volume_ratio` | Online payment volume divided by offline payment volume |
| `online_to_offline_value_ratio` | Online payment value divided by offline payment value |

## COVID-19 Phase Labels

`covid_phase` is manually assigned by month in `datasetbuild.py`:

| Phase | Months |
|---|---|
| `Pre-MCO / MCO Start` | March 2020 |
| `MCO 1.0 / CMCO` | April 2020 to May 2020 |
| `RMCO` | June 2020 to September 2020 |
| `Targeted CMCO` | October 2020 to December 2020 |
| `MCO 2.0` | January 2021 to March 2021 |
| `Mixed Restrictions / MCO 3.0` | April 2021 to May 2021 |
| `Full Lockdown / FMCO` | June 2021 |
| `National Recovery Plan` | July 2021 to October 2021 |
| `Reopening / NRP Phase 4` | November 2021 to March 2022 |
| `Endemic Transition` | April 2022 onward |

## Analysis Notes

Because payment and COVID-19 variables are national monthly values repeated across category rows, avoid treating all 680 rows as independent observations when studying relationships between retail sales, payment activity, and COVID-19 intensity.

For month-level correlation, regression, or variable-importance analysis, aggregate retail category rows back to one row per month first. The analysis helper `analysis/_common.py` does this with `build_monthly_frame()`.

Category-level analyses can use the full 680-row dataset when the research question is about differences between retail categories across time.

## Project Files

| Path | Purpose |
|---|---|
| `datasetbuild.py` | Builds the final combined dataset from public source files |
| `final_payment_covid_retail_malaysia.csv` | Final analysis-ready dataset |
| `analysis/00_dataset_audit.py` | Produces basic dataset audit tables and figures |
| `analysis/_common.py` | Shared analysis helpers, including monthly aggregation |
| `analysis/outputs/tables/` | Generated CSV summaries |
| `analysis/outputs/figures/` | Generated visual outputs |

## Python Environment

This project has a local virtual environment in `.venv`.

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Reinstall the data and visualisation stack if needed:

```powershell
python -m pip install -r requirements.txt
```

Run the dataset builder:

```powershell
python datasetbuild.py
```

Run the dataset audit:

```powershell
python analysis/00_dataset_audit.py
```
