# CardioRisk AI — Cloudflare deployment

## Architecture
- Static frontend served by Cloudflare Workers Assets.
- JSON prediction API implemented as a Cloudflare Worker.
- Versioned model JSON stored in the existing `cardiorisk-ai` R2 bucket.
- No Python server, database, paid container, or always-on VM.

## Model publishing
The notebook workflow must first complete successfully and create `models/framingham_tuned_candidate.joblib`. Run `python scripts/export_model_for_worker.py` in the training environment to export a supported tuned estimator to `models/framingham_model.json`, then upload that JSON to R2 at:

`cardiorisk-ai/models/framingham_model.json`

The API returns HTTP 503 until this exact artifact is present. It never substitutes an older baseline.

## Deploy
The GitHub Actions workflow `.github/workflows/deploy-cloudflare.yml` deploys this app when files under `app/` change on `main`, or when manually dispatched.

Configure these repository Actions secrets before deploying:
- `CLOUDFLARE_API_TOKEN`: Cloudflare API token with permission to deploy Workers.
- `CLOUDFLARE_ACCOUNT_ID`: Cloudflare account ID.

The workflow installs Wrangler 4 and runs `wrangler deploy --config wrangler.toml` from this directory. The R2 bucket binding is configured in `wrangler.toml`. Enable the Workers subdomain in Cloudflare if it is not already enabled.

For a local deployment:
```bash
npm install --save-dev wrangler
npx wrangler deploy
```

## API
- `GET /api/health`
- `GET /api/model`
- `POST /api/predict`

The prediction endpoint validates numeric inputs, imputes missing values using training-time medians, applies the saved model preprocessing and returns a probability plus the configured model threshold.

## Safety
Research/portfolio demonstration only. Not a medical device, diagnosis, screening tool, or clinical decision support system.
