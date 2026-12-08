# CardioRisk — VS Code notebook workflow

## Windows PowerShell setup (Python 3.12, 64-bit)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name cardiorisk --display-name "Python (CardioRisk)"
Copy-Item .env.example .env
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. Install VS Code Python and Jupyter extensions; select `.venv` interpreter and `Python (CardioRisk)` kernel.

## R2
Fill `.env` locally and never commit it. Bucket is the bucket name; prefix defaults to `cardiorisk-ai`. Expected objects: `cardiorisk-ai/raw/framingham/framingham.csv`, `cardiorisk-ai/raw/brfss_2022/LLCP2022XPT.zip`, `cardiorisk-ai/processed/brfss_2022/`, `cardiorisk-ai/models/brfss_2022/`.

## Notebook order
00 environment → 01 R2 download → 02 Framingham audit/cleaning → 03 EDA/statistics → 04 logistic baseline → 05 model comparison → 06 calibration/threshold/subgroups → 07 UCI separate benchmark → 08A XPT-to-Parquet ingestion → 08B quality audit → 08C Spark EDA → 08D Spark SQL → 08E survey-weighted point-estimate scaffold.

Do not merge datasets. Keep holdout untouched during model selection. Fit preprocessing inside pipelines. BRFSS requires survey weights, strata, PSU and codebook-based definitions. Research/education only; not diagnosis or clinical decision support.


## Model tracks and interpretation

CardioRisk keeps two distinct targets separate:

- **Future cardiovascular risk:** the Framingham cohort model estimates a 10-year coronary heart disease (CHD) event probability. CHD is broader than myocardial infarction alone. This historical public dataset does not establish current-population clinical validity.
- **Historical heart attack classification:** the BRFSS 2022 track uses the official CDC XPT and the CVDINFR4 item to classify self-reported previous myocardial infarction. Angina/CHD is excluded from the target and predictors. It is not future-event prediction.

The existing Framingham Worker model remains unchanged during development. The calibration audit uses nested stratified cross-validation on the development partition, reports the previously inspected holdout only as an audit diagnostic, and publishes any calibrated export under `models/candidates/` in R2. It never overwrites the live model key automatically.

All outputs are research/portfolio demonstrations, not diagnosis, clinical screening, treatment advice, or a substitute for professional clinical assessment. Do not interpret the displayed probability as an individualized clinical risk estimate.
