# CardioRisk AI

A reproducible, testable cardiovascular-risk research project. The first modelling track uses the public Framingham dataset to estimate the dataset's 10-year coronary heart disease outcome (TenYearCHD). It is not a medical diagnosis or a clinical decision tool.

## Project status

- Framingham is the primary development dataset and target.
- UCI Heart Disease cohorts are separate diagnostic benchmarks; they are not pooled with Framingham.
- BRFSS is a separate population-survey analysis; it is not external validation of the Framingham model.
- The initial deliverable is a tested logistic-regression baseline, not a clinically validated risk score.

## Architecture

```text
Cloudflare R2
  └── raw/framingham/framingham.csv
          │
          ▼
  R2 download (GitHub Actions)
          │
          ▼
  Schema and target validation
          │
          ▼
  Stratified train / holdout split
          │
          ├── Training-only 5-fold CV
          ├── Prior-probability dummy baseline
          ▼
  Median imputation + missingness indicators
  + standardization + logistic regression
          │
          ▼
  Untouched holdout metrics
          │
          ▼
  Model artifact + evaluation JSON + model card
          │
          ▼
  Reload / feature-schema / probability smoke test
```

## Repository layout

- src/cardiorisk/: data validation, modelling and CLI.
- tests/: deterministic synthetic-data unit and model smoke tests.
- scripts/download_framingham.py: downloads the private R2 source without exposing credentials.
- .github/workflows/ci.yml: lint and test on pushes and pull requests.
- .github/workflows/train-model.yml: manual real-data training and artifact publication.

## Data storage

Raw datasets are stored in Cloudflare R2 and never committed to Git. The Framingham object key is:

```
<R2_PREFIX>/raw/framingham/framingham.csv
```

Required GitHub Actions secrets for the training workflow: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET. Optional repository variable R2_PREFIX defaults to cardiorisk-ai. The R2 token should be scoped to read-only access for this bucket.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev,r2]"
```

Set the R2 environment variables, then:

```bash
python scripts/download_framingham.py
cardiorisk train --data data/raw/framingham/framingham.csv --output artifacts/model
pytest
```

## Validation strategy

CI uses deterministic synthetic data so pull requests can be tested without private credentials or downloading a large dataset. The manual training workflow uses the real Framingham data from R2 and publishes the trained model and metrics as a GitHub Actions artifact.

The pipeline keeps imputation and scaling inside the sklearn pipeline so they are fitted on training folds only. Cross-validation is restricted to the development partition; the stratified holdout is used once for final reporting. The model is compared with a prior-only dummy baseline. The serialized model is reloaded and checked for feature-order consistency and reproducible probabilities.

## Important limitations

- Random holdout evaluation is not temporal or external validation.
- A public dataset's population, measurement practices and collection period may not represent current patients or other populations.
- The default 0.5 threshold is a reporting convention, not a clinically optimized threshold.
- Calibration, subgroup performance, uncertainty, decision-curve analysis, external validation and prospective validation remain future requirements.
- Do not use this research artifact to diagnose, triage, or recommend treatment.
