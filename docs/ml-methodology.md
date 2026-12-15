# MaintAI ML methodology and decision record

## Decisions implemented in Phase 1

| Decision | Rationale and trade-off |
| --- | --- |
| Pin and preserve the official CSV | Keeping the ZIP and CSV bytes intact makes it possible to reproduce the input and audit transformations. Hashing extracted content tolerates repackaging of identical source bytes. A changed official CSV requires a deliberate review and a new pin. |
| Use the same verifier for network and local acquisition | A manually downloaded official archive can pass through the same schema and integrity checks when direct network access is restricted. Validation can run offline after acquisition. |
| Retain the published `Machine failure` target | The failure-mode flags allow an integrity audit. Deriving a new label from their logical OR would change the learning objective and irreversibly obscure differences in the original observations if the source were overwritten. |
| Audit duplicate six-input records | Exact duplicates can let an evaluation reward memorization. Keeping matching rows together during a future split preserves their labels and avoids the data loss of deleting duplicate input records. |
| Keep the initial EDA at the dataset and univariate level | Checking types, missingness, marginal distributions, and prevalence establishes an audit trail. Detailed feature-to-target exploration starts after the held-out split is fixed and uses training rows. |

## Phase 2 split and training findings

Use one fold from a five-fold `StratifiedGroupKFold` split for the final test with seed 42. Use one fold from a second five-fold split of the remaining rows for validation with seed 43. Group membership comes from the six inference inputs. Equal input records therefore stay in the same partition even if their labels differ. Stratification preserves rare failures in every partition. A row-level stratified split could put equal input records on both sides, while grouping solely by source row ID would treat matching inputs as unrelated. [Scikit-learn stratified group splitting](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

| Partition | Observations | Published failures | Failure rate |
| --- | ---: | ---: | ---: |
| Training | 6,400 | 217 | 3.39% |
| Validation | 1,600 | 54 | 3.38% |
| Final test | 2,000 | 68 | 3.40% |

These are aggregate class counts used to check stratification. All detailed analyses below use training rows. The manifest contains membership IDs and the dataset checksum, and the code pins the membership checksum. This makes a regenerated split auditable and rejects accidental reassignment of rows.

- **Product type and sample size.** The rate was 3.74% for type L (144 of 3,854), 2.94% for M (56 of 1,908), and 2.66% for H (17 of 638). The H estimate is based on the fewest observations. These are unadjusted associations in the synthetic data.
- **Sensor patterns.** Median torque was 53.1 Nm on failures and 39.7 Nm otherwise. Median tool wear was 161 versus 108 minutes. The median temperature gap was 9.1 K on failures and 9.8 K otherwise. Test the temperature gap, mechanical power, and torque × wear as candidate features during Phase 3.
- **Outlier handling.** Of the 39 training rows outside the torque IQR fences, 36 were labeled failures. Of the 267 outside the rotational-speed fences, 20 were labeled failures. Using the torque fences as a deletion rule would discard 36 labeled failures, so Phase 2 preserves those rows.
- **Label integrity.** There were 19 differences between the published label and the logical OR of the flags in training. Thirteen rows had a flag with target 0, and six had target 1 with no flag. Keep the published target and exclude all outcome flags from model inputs.

The split estimates performance on held-out observations from the AI4I generator. The source lacks machine-level histories and real site boundaries, so it cannot establish performance across machines, time periods, or sites.

## Phase 3 training decisions and results

- **Pipeline.** Select the six raw inputs by name and fit imputation, one-hot encoding, and any scaling within each training fold. Standardize numerical columns for Logistic Regression and the RBF SVM. Compare raw inputs with temperature difference, mechanical power in watts, and torque × wear. The derived quantities describe thermal separation, load at the shaft, and accumulated wear under load.
- **Imbalance.** Compare balanced class weights for estimators that support them and run one Random Forest SMOTENC experiment. The sampler operates inside the training pipeline and handles product type as categorical. Its interpolated numerical vectors can move off the physical relationships among raw and derived features. The unweighted engineered forest scored higher than either imbalance variant in this run. [SMOTENC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)
- **Selection.** The top tuned Random Forest reached training CV average precision of 0.9142, up from 0.9015 untuned and 0.8136 with raw inputs alone. Its mean in-fold training AP of 0.9867 remained above the validation folds' AP. The raw decision tree had a larger gap at 1.0000 versus 0.5111. This comparison motivated regularization and reinforces the need for held-out evaluation. Compare default-rule F2 across models through the exported comparison report.
- **Calibration and threshold.** Native random-forest probabilities had lower validation Brier loss than sigmoid calibration, 0.00580 versus 0.00720, so the run retained them. The validation F2 threshold of 0.344619 caught three more failures at the cost of one additional false alarm compared with 0.5. Validation rates were 0.375 missed failures, 3.25 flagged inspections, and 0.25 unnecessary inspections per 100 observations. The model and threshold were fixed before final test evaluation. [Scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)

The [model card](model-card.md) records the frozen settings and test results. The final test F2 was 0.7751. The final estimate has uncertainty because the synthetic test partition contains only 68 failures.

## Phase 4 probability explanations

Exact SHAP treats the six raw inputs as the players and calls the entire served probability pipeline. The masked product-type codes are decoded to `L`, `M`, or `H` before inference. This keeps the category a single player and lets the existing pipeline recompute mechanical power and the other derived features for every masked input. The baseline is the mean prediction over the fixed training background. Each signed contribution shifts the baseline in probability space, and every explanation was checked to reconstruct the served probability. [SHAP ExactExplainer](https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html)

In the 128-row validation sample, torque had the largest mean absolute contribution, followed by rotational speed and air temperature. An independent background can combine readings that rarely occur together, so the contributions describe model behavior relative to the background. They cannot establish physical causation.

| Single-row operation | Warm p50 | Warm p95 |
| --- | ---: | ---: |
| Prediction only | 10.68 ms | 13.65 ms |
| Exact SHAP explanation | 36.50 ms | 40.63 ms |

The benchmark used 25 validation observations on one Windows CPU process with thread pools limited to one. The first explanation took 105.83 ms. The application will compute explanations through a dedicated endpoint and reuse saved results. Production latency requires a separate measurement on the deployment host.

## Requirements for later phases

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
