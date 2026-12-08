# CardioRisk Prediction

A reproducible cardiovascular-risk modelling project using Framingham, UCI Heart Disease, and CDC BRFSS.

## Data ingestion

Raw source files are stored in Cloudflare R2 and are never committed to Git. After configuring repository secrets, open **Actions → Download datasets and upload to R2 → Run workflow**.

Required GitHub Actions secrets:

| Secret | Meaning |
|---|---|
| `R2_ACCOUNT_ID` | Cloudflare account ID |
| `R2_ACCESS_KEY_ID` | R2 S3 access key ID |
| `R2_SECRET_ACCESS_KEY` | R2 S3 secret access key |
| `R2_BUCKET` | Existing R2 bucket name |

Optional repository variable: `R2_PREFIX` (defaults to `cardiorisk-ai`).

The workflow downloads and validates source files, computes SHA-256 checksums, and uploads to R2. Existing objects are skipped unless the manual workflow input `overwrite` is enabled.

## R2 object layout

```
cardiorisk-ai/
└── raw/
    ├── framingham/framingham.csv
    ├── uci/heart+disease.zip
    └── brfss/LLCP2020ASC.zip
```

The UCI ZIP is retained intact at ingestion. A later preprocessing step will extract the four processed cohort files separately.

## Target definitions and scientific limitations

- **Framingham:** 10-year coronary heart disease outcome (`TenYearCHD`).
- **UCI Heart Disease:** clinical diagnosis target; preserve Cleveland, Hungary, Switzerland, and VA cohorts separately for benchmarking.
- **BRFSS 2020:** survey-based self-reported disease history and risk factors; this is not a prospective 10-year outcome and must not be described as validation of Framingham's 10-year risk model.

Do not present research model outputs as medical diagnoses. Review source licences and provenance before redistribution.


## Run the analysis notebooks locally

The first profiling notebook is `notebooks/01_data_profiling.ipynb`.

1. Clone the repository and create a virtual environment:
   ```powershell
   git clone https://github.com/Harshithpatali/cardiorisk-prediction.git
   cd cardiorisk-prediction
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install notebook dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements-notebooks.txt
   python -m ipykernel install --user --name cardiorisk-ai --display-name "Python 3 (cardiorisk-ai)"
   ```
3. Copy `.env.example` to `.env` and fill in your R2 credentials locally. Do not commit `.env`.
4. Open the folder in VS Code, install the Microsoft Python and Jupyter extensions, open the notebook, and select the `.venv` / `cardiorisk-ai` kernel.
5. Run the notebook cells from top to bottom.

The notebook reads the R2 object keys under `R2_PREFIX` (default `cardiorisk-ai`) and downloads the raw datasets into `data/raw/`. It creates profiling outputs under `reports/generated/`. Raw data and generated reports are excluded from Git.

**Security:** use an R2 API token scoped only to the required bucket and object read permissions for notebook profiling. Never paste credentials into notebook cells or commit them.
