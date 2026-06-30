## E-Commerce COVID Data Study

This project is part of the TFB3133/TEB3133 Data Visualization assignment on multivariate data analysis and visualization strategy for e-commerce analytics during COVID-19 in Malaysia. The assignment focuses on exploring high-dimensional data, identifying meaningful relationships among variables, and recommending suitable visualization techniques for a future executive dashboard.

This study uses FPX B2C transaction volume and value as a proxy for Malaysian e-commerce activity, because FPX B2C payments are typically associated with e-commerce purchases and consumer services. The FPX dataset is merged with MOH COVID-19 case data by age group to analyse how pandemic intensity may relate to changes in online transaction behaviour during the COVID-19 period.

The current exploratory workflow loads daily FPX transaction data and MOH COVID-19 age-group case data, keeps national-level COVID records, pivots FPX B2B/B2C metrics into analysis-ready columns, merges both datasets by date, and filters the merged data to the COVID-19 period.

## Python Environment

This project has a local virtual environment in `.venv`.

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Use Python:

```powershell
python --version
python -m pip list
```

Run Streamlit apps:

```powershell
streamlit run app.py
```

Run JupyterLab:

```powershell
jupyter lab
```

Reinstall the data/visualisation stack if needed:

```powershell
python -m pip install -r requirements.txt
```
