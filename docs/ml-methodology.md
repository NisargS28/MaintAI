# MaintAI ML methodology and decision record

## Decisions implemented in Phase 1

| Decision | Rationale and trade-off |
| --- | --- |
| Pin and preserve the official CSV | Keeping the ZIP and CSV bytes intact makes it possible to reproduce the input and audit transformations. Hashing extracted content tolerates repackaging of identical source bytes. A changed official CSV requires a deliberate review and a new pin. |
| Use the same verifier for network and local acquisition | A manually downloaded official archive can pass through the same schema and integrity checks when direct network access is restricted. Validation can run offline after acquisition. |
| Retain the published `Machine failure` target | The failure-mode flags allow an integrity audit. Deriving a new label from their logical OR would change the learning objective and irreversibly obscure differences in the original observations if the source were overwritten. |
| Audit duplicate six-input records | Exact duplicates can let an evaluation reward memorization. Keeping matching rows together during a future split preserves their labels and avoids the data loss of deleting duplicate input records. |
| Keep the initial EDA at the dataset and univariate level | Checking types, missingness, marginal distributions, and prevalence establishes an audit trail. Detailed feature-to-target exploration starts after the held-out split is fixed and uses training rows. |

## Decisions to carry into later phases

- **Holdout integrity.** Freeze stratified training, validation, and final test partitions before detailed feature-to-target EDA. Keep identical six-input observations together across partitions and CV folds. Fit preprocessing and any resampling in training folds. Use development data for model selection, calibration, and threshold optimization, then evaluate the frozen pipeline on the final test partition.
- **Feature availability.** Train on product type and the five sensor measurements, plus justified features derived from those inputs. Exclude `UDI`, `Product ID`, and the `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` outcome flags. IDs can expose source order and generation patterns. Outcome flags contain information that is unavailable at prediction time.
- **Model ranking and operating threshold.** Compare models primarily by average precision. Select the classification threshold on validation predictions using F2, which weights recall more heavily than precision. Include F2 in exported evaluation metrics, model comparison reports, the model card, and the future model performance dashboard. Record which split supports each result.
- **Inspection burden.** For a fixed threshold, report missed failures, flagged inspections, and unnecessary inspections per 100 observations. Use `100 × FN / N`, `100 × (TP + FP) / N`, and `100 × FP / N`, respectively, where `N` is the size of the evaluated partition. Validation estimates guide threshold selection. The final test estimate describes the chosen threshold.
- **Risk policy.** Keep the classification threshold in the model artifact and the 20%, 50%, and 75% demonstration risk boundaries in application policy. Test the two independently. This lets a team change how probabilities are displayed without changing the model's binary decision.
- **Explainability latency.** Benchmark warm, single-observation SHAP latency before production API integration. Record prediction-only latency, SHAP p50 and p95, sample size, background size, model version, and hardware. Use the production explanation endpoint to compute and persist requested explanations. The API should explain the served probability, and the UI should describe the contributions as model behavior.

## Interview prompts

- Why pin both provenance and the content hash? Explain how a valid-looking CSV can have different values while passing a schema check.
- Why preserve the published target after detecting disagreements? Explain the difference between an integrity audit and changing the label definition.
- What does the majority baseline teach us about accuracy? Use the actual class counts and contrast accuracy with minority-class recall.
- When can an input or transformation leak information? Explain target-adjacent flags, duplicate records across partitions, and fitting preprocessing outside training folds.
- How would you choose an operating threshold? Walk through F2, the three inspection rates, and the separate risk categories.
