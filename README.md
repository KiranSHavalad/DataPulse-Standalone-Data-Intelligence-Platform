# DataPulse Backend

DataPulse is a FastAPI backend for dataset quality analysis, cleaning, supervised
model training, model registry, prediction, and basic monitoring.

## Architecture and existing functionality

The backend is organized by responsibility:

- `backend/app/api/` contains FastAPI route modules.
- `backend/app/schemas/` contains Pydantic request and response models.
- `backend/app/services/` contains database and application workflows.
- `backend/app/ml_engine/` contains feature preprocessing, training,
  evaluation, drift calculations, and artifact management.
- `backend/app/models/` contains SQLAlchemy database models.
- `backend/migrations/versions/` contains the Alembic migration history.

The existing dataset-analysis and cleaning routes remain in place. The
supervised training pipeline builds preprocessing and estimator pipelines,
compares logistic/forest classifiers or linear/forest regressors, performs
cross-validation on the training split, and evaluates the selected model on a
separate holdout split.

## ML training and evaluation

Classification reports accuracy, balanced accuracy, macro and weighted
precision/recall/F1, per-class results, a confusion matrix, and a classification
report. ROC-AUC, PR-AUC, and log loss are returned when probability outputs and
the evaluation labels make them available. Binary classification treats the
last estimator-ordered class as positive unless `positive_class` is supplied;
this is recorded with the model.

Regression reports MAE, MSE, RMSE, R2, explained variance, MAPE, and residual
statistics. MAPE excludes zero-valued targets and records the excluded count.
The default model-selection metric is macro F1 for classification and R2 for
regression. Threshold tuning is optional and uses out-of-fold predictions from
the training split; the final holdout is not used to select a threshold or
model.

Feature preprocessing is stored in the model pipeline. Unknown categorical
values are ignored by the fitted one-hot encoder. Global feature importance is
reported separately from local explanations; current local explanations are
available for logistic and linear regression models. These describe model
behavior, not causal effects. Random-forest local explanations and SHAP are not
implemented.

Prediction requests are recorded without storing raw input rows. Monitoring
stores aggregate feature summaries, PSI, and a binned approximation of the KS
statistic. Feature drift is a distribution-change signal and does not, by
itself, establish model performance degradation. Actual labels can be attached
to a prediction-history entry to calculate observed metrics and compare them
with holdout metrics.

## API overview

All current API routes use the `/api/v1` prefix. Interactive documentation is
available at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/datasets/upload` | Upload a CSV or XLSX dataset |
| GET | `/datasets` | List datasets |
| GET | `/datasets/{dataset_id}` | Retrieve a dataset |
| DELETE | `/datasets/{dataset_id}` | Delete a dataset |
| POST | `/datasets/{dataset_id}/train` | Train and register a supervised model |
| GET | `/models` | List registered model versions |
| GET | `/models/{model_id}` | Retrieve model metadata and metrics |
| GET | `/models/{model_id}/versions` | List versions for the same dataset and algorithm |
| POST | `/models/{model_id}/predict` | Predict one or more records |
| POST | `/models/{model_id}/activate` | Activate a version for the model name |
| POST | `/models/{model_id}/deactivate` | Deactivate a version |
| DELETE | `/models/{model_id}` | Delete a model and its artifact |
| GET | `/models/{model_id}/monitoring/history` | Paginated prediction/drift history |
| POST | `/models/{model_id}/monitoring/history/{event_id}/feedback` | Attach actual labels |
| POST | `/datasets/{model_id}/predict` | Deprecated prediction-path compatibility alias |
| POST | `/datasets/{dataset_id}/analyze` | Run dataset analysis |
| GET | `/datasets/{dataset_id}/analyses` | List dataset analyses |
| GET | `/analyses/{analysis_id}` | Retrieve an analysis |
| POST | `/datasets/{dataset_id}/clean/preview` | Preview a cleaning pipeline |
| POST | `/datasets/{dataset_id}/clean/export` | Export cleaned data |
| GET | `/datasets/{dataset_id}/cleaning-jobs` | List dataset cleaning history |
| GET | `/datasets/cleaning-jobs/{job_id}` | Retrieve a cleaning job |
| GET | `/datasets/cleaning-jobs/{job_id}/download` | Download cleaned output |

Model list and monitoring history endpoints accept `skip` and `limit`; limits
are capped at 100. Prediction requests accept up to 500 records.

### Train a model

```json
POST /api/v1/datasets/{dataset_id}/train
{
  "target_column": "churn",
  "problem_type": "classification",
  "selection_metric": "f1_macro",
  "tune_threshold": true,
  "positive_class": 1
}
```

`selection_metric` may be omitted to use the problem-type default. For binary
classification, threshold tuning is optional and the prediction threshold
defaults to `0.5` when not tuned. The response includes holdout metrics,
cross-validation summaries, model comparisons, and threshold metadata. Internal
artifact filesystem paths are not returned.

### Predict and record feedback

```json
POST /api/v1/models/{model_id}/predict
{
  "records": [
    {"age": 34, "monthly_spend": 120, "city": "Hubli"}
  ]
}
```

Use the returned `prediction_history_id` to submit the corresponding actual
labels later:

```json
POST /api/v1/models/{model_id}/monitoring/history/{event_id}/feedback
{
  "actual_values": [1]
}
```

The actual-values array must have one item per prediction and can be submitted
only once for each history entry.

## Database model notes

Datasets own analysis runs, cleaning jobs, and registered models. Model
versions are unique within a dataset and algorithm name. Only one version for
that pair may be active at a time. Prediction history is linked to a model and
is deleted with that model. Model deletion stages its artifact before the
database transaction and restores it if the transaction fails.

The newest migration adds model-version uniqueness, a single-active-version
index, and prediction-history/monitoring storage. Existing duplicate version
labels are made unique by relabeling duplicates; model IDs and other historical
fields are retained. Apply migrations after taking the usual database backup.

## Windows PowerShell setup and commands

From `E:\projects\DataPulse-Standalone-Data-Intelligence-Platform`:

```powershell
Set-Location .\backend
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m alembic upgrade head
uvicorn app.main:app --reload
```

Configure `DATABASE_URL` in the local `.env` before starting the application.
Do not commit `.env` or database credentials.

Run the backend tests:

```powershell
Set-Location .\backend
.\venv\Scripts\Activate.ps1
python -m pytest -v
```

## Frontend development

Start the backend in one terminal, then use a second terminal:

```powershell
Set-Location .\frontend
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
npm install --include=optional
npm run dev
```

The frontend reads `VITE_API_URL` from `.env`. During Vite development, `/api`
requests are proxied to that URL's origin, avoiding browser CORS issues. The
default local API URL is `http://127.0.0.1:8000/api/v1`.

The backend permits the local Vite origins and the production Vercel origin
above. Set `CORS_ORIGINS` on the backend host to a comma-separated list of
exact frontend origins (scheme and hostname, without a trailing slash) when
using a different production or preview domain. Redeploy the backend after
changing this setting.

## Security and remaining production work

Uploads are restricted to CSV/XLSX, use generated storage names, and enforce
the configured upload-size limit. Model and dataset deletion validate their
resolved paths against their designated storage roots. The prediction input
limit and training estimator sizes provide basic resource bounds.

This codebase does not yet authenticate requests or enforce per-user dataset
and model ownership. Joblib loading still relies on artifacts created and
controlled by this application; filesystem path validation is not a safe
deserializer for attacker-controlled pickle files. Training timeouts/quotas,
centralized structured exception handling, operational monitoring/retention,
and SHAP support also remain production work. Do not expose the service to
untrusted networks until authentication, authorization, and artifact-loading
controls are completed.
