# MaintAI MVP API

FastAPI serves OpenAPI at `/docs` on the local backend. The web app forwards these `/api/v1` routes through its same-origin proxy. Request bodies and results are JSON.

| Method and route | Behavior |
| --- | --- |
| `GET /api/v1/health` | Reports process liveness. |
| `GET /api/v1/ready` | Checks the seeded identity, database, and registered model checksum. |
| `GET /api/v1/machines` | Lists active demo machines and identifiers. |
| `GET /api/v1/machines/{id}` | Returns the machine record. |
| `POST /api/v1/predictions` | Validates readings, runs the model, and stores the result. |
| `GET /api/v1/predictions` | Lists stored results with `machine_id`, `risk_level`, `offset`, and `limit` filters. |
| `GET /api/v1/predictions/{id}` | Returns a saved prediction. |
| `GET /api/v1/predictions/{id}/explanation` | Computes and persists SHAP from the original readings, or returns the saved explanation. |
| `GET /api/v1/models/performance` | Returns the manifest, actual evaluation results, curves, and model comparison. |

Example request body for a seeded machine:

```json
{
  "machine_id": 1,
  "product_type": "L",
  "air_temperature_k": 301,
  "process_temperature_k": 309,
  "rotational_speed_rpm": 1320,
  "torque_nm": 56,
  "tool_wear_min": 179
}
```

Creation returns HTTP 201 with the probability, predicted class, display risk level, warnings, model version, and timestamp. Invalid payloads return 422. A missing machine or prediction returns 404. A missing dependency returns 503. An uncached historical explanation returns 409 when its original model is unavailable.
