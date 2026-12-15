# MaintAI interview preparation

## Explain the ML design

- **Why use average precision and F2?** The positive class is about 3.4% of AI4I. Average precision measures ranking within that imbalance. F2 favors finding failures when selecting a threshold, and inspection rates show the corresponding cost of false alarms.
- **What prevents leakage?** The source CSV and split are pinned. Identical raw inputs stay together. Preprocessing and any resampling are fitted within training folds. Identifiers and published outcome flags are excluded from model inputs.
- **How did you validate calibration and the threshold?** Fit the sigmoid alternative using training folds. Choose the probability mapping by validation Brier score and the threshold by validation F2. Freeze both before the final test. Discuss what might change with real sensor drift or a different cost ratio.
- **What does the explanation measure?** Exact SHAP compares the served failure probability with a fixed training background and attributes the difference to six raw inputs. Use the measured p95 to discuss why explanations are computed on demand and persisted.

## Explain the system design

- **Why store model versions with predictions?** Historical decisions depend on the model artifact and its classification threshold. Keeping the model version and recorded risk category makes an old prediction reproducible and auditable.
- **Why compute explanations on demand?** Normal predictions need a faster response. The first explanation does additional model calls. Persistence avoids repeating that work during subsequent reviews.
- **What has been validated?** Distinguish unit tests, Playwright runs against the actual API, and PostgreSQL persistence checks. Explain how the local Compose health checks expose readiness through both the API and proxy.
- **What would you change for a production pilot?** Describe user identity and authorization, monitored operating conditions, real longitudinal data, backup drills, and a review of field calibration before interpreting the model as a maintenance decision aid.

Use the measured values in the [model card](model-card.md) and [methodology](ml-methodology.md) when discussing results.
