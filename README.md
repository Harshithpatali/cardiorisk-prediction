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
Fill `.env` locally and never commit it. Bucket is the bucket name; prefix defaults to `cardiorisk-ai`. Expected objects: `cardiorisk-ai/raw/framingham/framingham.csv`, `cardiorisk-ai/raw/uci/heart+disease.zip`, `cardiorisk-ai/raw/brfss/LLCP2020.XPT`.

## Notebook order
00 environment → 01 R2 download → 02 Framingham audit/cleaning → 03 EDA/statistics → 04 logistic baseline → 05 model comparison → 06 calibration/threshold/subgroups → 07 UCI separate benchmark → 08A XPT-to-Parquet ingestion → 08B quality audit → 08C Spark EDA → 08D Spark SQL → 08E survey-weighted point-estimate scaffold.

Do not merge datasets. Keep holdout untouched during model selection. Fit preprocessing inside pipelines. BRFSS requires survey weights, strata, PSU and codebook-based definitions. Research/education only; not diagnosis or clinical decision support.
