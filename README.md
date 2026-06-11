# Chronic Disease & Physical Inactivity Explorer

Single-file Dash application that reproduces the BRFSS `code.R` recoding and modeling pipeline, trains multiple classifiers (Logistic Regression, Random Forest, XGBoost, Neural Network), and optionally generates a Gemini (google-genai) public health narrative.

Prerequisites
- Python 3.9+ recommended (virtualenv created below uses the project `.venv`).

Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run
```bash
# From project root
source .venv/bin/activate
python app.py
```

Open in browser: http://localhost:8050

Notes
- To enable Gemini narrative generation you must configure Google GenAI credentials. Set either an API key via `export GOOGLE_API_KEY=...` or set `GOOGLE_APPLICATION_CREDENTIALS` to a service-account JSON file path.
- If you prefer to run the app behind a production server use `gunicorn`:
```bash
gunicorn app:server -b 0.0.0.0:8050
```

Cloud Run
```bash
# Build and push the container image
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/dash-chronics-sdoh

# Deploy to Cloud Run
gcloud run deploy dash-chronics-sdoh \
	--image gcr.io/YOUR_PROJECT_ID/dash-chronics-sdoh \
	--region YOUR_REGION \
	--platform managed \
	--allow-unauthenticated \
	--set-env-vars BIGQUERY_TABLE=physionet-data-486705.fauzan_staging.LLCP2024 \
	--set-env-vars GOOGLE_API_KEY=YOUR_GEMINI_API_KEY
```

Recommended Cloud Run setup
- Use a dedicated service account with BigQuery Job User and dataset read access.
- Store `GOOGLE_API_KEY` and any BigQuery credential JSON in Secret Manager, then mount or inject them at deploy time instead of hardcoding them.
- If you use a service-account JSON for BigQuery, set `GOOGLE_APPLICATION_CREDENTIALS` to the mounted file path.

Use an existing BigQuery service account
```bash
export PROJECT_ID="physionet-data-486705"
export REGION="us-central1"
export SERVICE_NAME="dash-chronics-sdoh"
export SA_EMAIL="fauzan-ucla@physionet-data-486705.iam.gserviceaccount.com"

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com bigquery.googleapis.com

# Build the container image
gcloud builds submit --tag gcr.io/$PROJECT_ID/$SERVICE_NAME

# Deploy Cloud Run with the existing service account
gcloud run deploy "$SERVICE_NAME" \
	--image gcr.io/$PROJECT_ID/$SERVICE_NAME \
	--region "$REGION" \
	--platform managed \
	--allow-unauthenticated \
	--service-account "$SA_EMAIL" \
	--set-env-vars BIGQUERY_TABLE=physionet-data-486705.fauzan_staging.LLCP2024 \
	--set-env-vars GOOGLE_API_KEY=YOUR_GEMINI_API_KEY \
	--port 8080
```

If Cloud Run cannot access the dataset, grant the service account read access on the BigQuery dataset and keep using the same email above.

If you want, I can also add a small unit test file to validate the cohort-slicing logic programmatically.
