# MaintAI

MaintAI is a predictive maintenance prototype built around operational sensor readings. The Python workspace preserves and validates the official AI4I source. Two notebooks document source integrity and explore relationships between sensor readings and failure labels on a frozen training partition.

## Set up the Python environment

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then run the following from the repository root. Docker is optional for Phase 1.

```powershell
uv sync --locked --package maintai-ml
```

## Acquire and validate the dataset

```powershell
uv run --locked --package maintai-ml python -m maintai_ml.data prepare
uv run --locked --package maintai-ml python -m maintai_ml.data validate
```

If the shell cannot reach UCI, download its official ZIP from the [dataset page](https://archive.ics.uci.edu/dataset/601/ai4i) and pass the file to `prepare`.

```powershell
uv run --locked --package maintai-ml python -m maintai_ml.data prepare --archive "C:\path\to\official-ai4i.zip"
```

`prepare` preserves the ZIP and CSV under `data/raw/ai4i/` and writes `manifest.json` with the source, DOI, license, and both SHA-256 checksums. It writes the validation summary to `data/processed/ai4i-summary.json`. If a verified snapshot already exists, `prepare` reuses it. `validate` independently rechecks the saved files offline against the pinned CSV SHA-256, the acquisition manifest, and the original schema. A checksum or schema error returns a nonzero exit status.

The pinned original CSV SHA-256 is `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`. The pin represents the bytes verified from the official download. The ZIP, CSV, and generated reports are ignored by Git.

## Explore the dataset and run checks

Execute the [initial notebook](ml/notebooks/01_eda.ipynb) from a clean kernel and save the rendered notebook with its charts and tables under `artifacts/notebooks/`.

```powershell
uv run --locked --package maintai-ml python -m nbconvert --to notebook --execute ml/notebooks/01_eda.ipynb --output-dir artifacts/notebooks
uv run --locked --package maintai-ml ruff check ml
uv run --locked --package maintai-ml pytest -q
```

The official-archive integration test runs when `data/raw/ai4i/ai4i2020.zip` exists. The other tests cover schema validation, checksum rejection, and the offline acquisition instructions independently.

### Initial findings

- The verified CSV has 10,000 rows, 14 columns, and zero missing cells. Each row ID is unique, and all six-input combinations are distinct.
- The dataset has 339 failures (3.39%). Always predicting no failure would produce 96.61% accuracy and catch zero failures. This is why later model comparisons will report minority-class recall, average precision, and F2.
- The published label disagrees with the logical OR of the five failure-mode flags on 27 rows. Validation reports those rows as a data-quality finding and preserves their labels.
- Rotational speed has a median of 1,503 rpm and reaches 2,886 rpm. This high upper tail is a reason to inspect the distribution before proposing any outlier treatment.

## Reproduce the frozen split and detailed EDA

After preparing the official dataset, run the split command and execute the [training-only EDA notebook](ml/notebooks/02_training_eda.ipynb).

```powershell
uv run --locked --package maintai-ml python -m maintai_ml.split
uv run --locked --package maintai-ml python -m nbconvert --to notebook --execute ml/notebooks/02_training_eda.ipynb --output-dir artifacts/notebooks
```

The command verifies the original CSV, regenerates the pinned split, and writes `data/processed/ai4i-split.json`. The manifest binds row IDs to the source checksum and records the seeds, membership checksum, and aggregate class counts. The notebook verifies the manifest and loads only training observations. The [methodology and decision record](docs/ml-methodology.md) describes the splitting method and training findings.

## Train and evaluate the model

After preparing the data and frozen split, run the training command from the project root.

```powershell
uv sync --locked --package maintai-ml
uv run --locked --package maintai-ml python -m maintai_ml.train
```

The run uses five training folds to compare classifiers, fit preprocessing, and tune Random Forest and XGBoost. It uses validation data to choose the probability mapping and maximize F2. The run saves and reloads the frozen pipeline before evaluating the final test partition.

The default output directory is `artifacts/phase3/`. It contains a Joblib pipeline, model manifest, evaluation JSON, CSV and JSON comparison reports, ROC and precision-recall curves, a calibration plot, a confusion matrix, validation permutation importance, and a generated model card. The [model card](docs/model-card.md) records the reference run. Use a new `--output-dir` for an independent reproduction. Load Joblib artifacts only from a trusted local run.

## Generate SHAP explanations

```powershell
uv run --locked --package maintai-ml python -m maintai_ml.explain
```

The command explains the served probability using 32 fixed training observations as background and 128 validation observations for the global summary. It writes the background, a global chart, a local example and chart, and a latency benchmark to `artifacts/phase4/`. Use `--model-dir` for another trusted Phase 3 bundle and a new `--output-dir` to repeat the benchmark.

## Run the local prediction API

Start an isolated PostgreSQL 17 instance on loopback, generate the Phase 3 and Phase 4 artifacts, and run the following from the repository root. The example credentials are for local development. The demo has a seeded identity and is intended for loopback access.

```powershell
docker run --detach --rm --name maintai-postgres --publish 127.0.0.1:55432:5432 --env POSTGRES_DB=maintai --env POSTGRES_USER=maintai --env POSTGRES_PASSWORD=maintai postgres:17
$env:MAINTAI_DATABASE_URL = 'postgresql+psycopg://maintai:maintai@127.0.0.1:55432/maintai'
uv sync --locked --all-packages
uv run --locked --package maintai-api alembic -c backend/alembic.ini upgrade head
uv run --locked --package maintai-api python -m maintai_api.seed
uv run --locked --package maintai-api uvicorn maintai_api.main:app --host 127.0.0.1 --port 8000
```

The API exposes `/docs`, `/api/v1/ready`, `/api/v1/machines`, `/api/v1/predictions`, and `/api/v1/models/performance`. A successful prediction is stored in PostgreSQL. Request `/api/v1/predictions/{id}/explanation` to compute and persist its SHAP explanation. Risk band boundaries are demonstration policy and are configured separately from the model's classification threshold.

## Run the web workspace

With the local API running, start Next.js from `frontend/` and open `http://127.0.0.1:3000`.

```powershell
npm ci
npm run dev
```

The workspace includes the validated prediction form, on-demand SHAP contributions, filterable prediction history, and the actual model performance report. The frontend proxies `/api/v1` to the local API. Set `MAINTAI_API_ORIGIN` before launching or building the frontend to use a different upstream origin.

## Verify the complete demo

Run the API with a migrated, seeded PostgreSQL test database and the trusted model and SHAP artifacts. Then run these checks from `frontend/`. Playwright starts its own Next.js server on port 13000 and writes a demonstration prediction through the real API.

```powershell
npm run lint
npm run typecheck
npx playwright install chromium
npm run test:e2e
```

On Windows, set `MAINTAI_BROWSER_CHANNEL=msedge` to use an installed Microsoft Edge. Set `MAINTAI_SCREENSHOT_DIR` to capture the completed prediction and evaluation screens during the browser run.

## Run the demo with Docker Compose

With trusted Phase 3 and Phase 4 artifacts in place, run `docker compose up --build --wait` from the repository root. Open `http://127.0.0.1:3000` for the web workspace. The [deployment guide](docs/deployment.md) explains port overrides, startup health checks, PostgreSQL backup and recovery, and the cloud deployment prerequisites.

[Architecture](docs/architecture.md) · [API reference](docs/api-reference.md) · [Database design](docs/database-design.md) · [Interview guide](docs/interview-preparation.md)

[Prediction screenshot](docs/screenshots/prediction-workspace.png) · [Model performance screenshot](docs/screenshots/model-performance.png)

The post-MVP roadmap includes authentication and machine assignments, machine administration, batch jobs, fleet analytics, alerts, and maintenance records. Cloud hosting follows access control and deployment approval.

## Dataset attribution and limitations

Stephan Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository, 2020. The dataset is licensed under CC BY 4.0. MIT is the proposed license for the application code. [Dataset DOI and attribution](https://doi.org/10.24432/C5HS5C)

The six operational features describe synthetic observations. The published target is a binary failure label for the supplied observation. The dataset supports learning about classification, class imbalance, calibration, and explainability. Claims about real equipment, remaining useful life, or failure timing would require longitudinal field data and field validation. See the [ML methodology and decision record](docs/ml-methodology.md).
