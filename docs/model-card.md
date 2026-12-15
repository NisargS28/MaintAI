# MaintAI AI4I model card

## Model and intended use

The reference version `ai4i-v1-cdb8032b5a51` is a Random Forest trained with 80 trees, a minimum leaf size of 4, a minimum split size of 10, and no class weighting. It accepts product type and five operational sensor readings. The fitted pipeline adds temperature difference, mechanical power, and torque × wear. It uses native probabilities and a classification threshold of **0.344619**. UI risk categories are application policy.

The model demonstrates classification of individual synthetic observations. Use the results to explain ranking, threshold trade-offs, and inspection burden. Published failure labels are the target, and the five failure-mode flags and both identifiers are excluded from model inputs. [UCI AI4I dataset](https://doi.org/10.24432/C5HS5C)

## Selection and evaluation

Mean average precision on five training folds selected the model. Validation Brier loss selected the probability mapping. Validation F2 selected the threshold. On validation data, lowering the threshold from 0.5 increased F2 from 0.8523 to 0.8955. It reduced missed failures from nine to six while increasing unnecessary inspections from three to four. The final test set was used after the pipeline and threshold were frozen.

| Metric | Validation | Final test |
| --- | ---: | ---: |
| Observations | 1,600 | 2,000 |
| Failures | 54 | 68 |
| Average precision | 0.9223 | 0.8398 |
| ROC-AUC | 0.9904 | 0.9605 |
| Precision | 92.31% | 89.47% |
| Recall | 88.89% | 75.00% |
| F2 | 0.8955 | 0.7751 |
| Missed failures per 100 | 0.375 | 0.85 |
| Flagged inspections per 100 | 3.25 | 2.85 |
| Unnecessary inspections per 100 | 0.25 | 0.30 |

At the frozen threshold, the final test confusion matrix contained 51 true positives, six false positives, 17 false negatives, and 1,926 true negatives. Inspection rates describe the observed labels and model decisions in this benchmark.

## Limitations and reproducibility

The source data come from a synthetic generator, and the comparison estimates performance on observations from that generator. Calibration and inspection rates on real equipment require field validation. The data lack machine-level histories and future failure times. With 68 test failures, a few mistakes materially change recall.

The [README](../README.md) gives the training command. Each run produces a fitted Joblib pipeline, source and split checksums, dependency versions, model parameters, evaluation JSON, and its own model card. Use Joblib only with trusted local artifacts.
