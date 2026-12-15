# MaintAI architecture

```mermaid
flowchart LR
  Sensor[User enters six sensor readings] --> Web[Next.js local workspace]
  Web -->|Same-origin API proxy| API[FastAPI]
  API -->|Fitted pipeline| Model[Phase 3 Joblib bundle]
  API -->|On-demand probability contributions| SHAP[Phase 4 fixed background]
  API -->|Prediction and saved explanation| DB[(PostgreSQL)]
  UCI[Verified UCI CSV] --> Split[Frozen split]
  Split -->|Training and validation| Train[Training command]
  Train --> Model
  Model --> Eval[Final test report]
  Eval -->|Saved evaluation data| API
```

The model and classification threshold are versioned together. The API applies a separate display risk policy to the served probability and stores the resulting category with each prediction. The model file is loaded once at application startup. Its fingerprint ties SHAP output to the same model version.

```mermaid
erDiagram
  USERS ||--o{ PREDICTIONS : creates
  MACHINES ||--o{ PREDICTIONS : receives
  MODEL_VERSIONS ||--o{ PREDICTIONS : scores
```

Each prediction stores the six readings and the model decision, risk band, source, warnings, and creation timestamp. When requested, the explanation is calculated from the saved readings and persisted with the original prediction. Historical predictions remain linked to their producing model. The seeded demo user lets the MVP verify persistence without public accounts or login flows.
