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
