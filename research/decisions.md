# Why the selected models stayed

[Report register](register.md) · [Android URL results](../url/evaluation/) · [Android SMS results](../sms/evaluation/)

## URL research checkpoint E39

The frozen v2-r2 research dataset contained 419,531 URLs, including 254,323 benign and 165,208 phishing examples. The retained E8 research ensemble weighted LightGBM at 25%, the character-fragment model at 50% and a multiscale character CNN at 25%. Android applies a separate mobile policy.

| Candidate | Recall | False-positive rate | Decision on the reused tuning panel |
|---|---:|---:|---|
| E8 | 89.5917% | 0.9988% | Retain as reference |
| E21 numeric features | 89.7017% | 0.9988% | 19 net extra catches, insufficient for promotion |
| E22 structure-aware fusion | 90.7327% | 0.9951% | Rejected after regression on a benign source |
| E23 revised fusion | 90.8370% | 0.9988% | Same source constraint still failed |
| E27 benign augmentation | 89.5048% | 0.9914% | Lower recall |
| E31 binary cross-entropy | 89.3831% | 0.9988% | Matched control |
| E31 partial AUC | 89.4758% | 0.9988% | Missed the predefined improvement threshold |

On a separate 4,096-row comparison, E8 reached 90.7268% recall, E14 reached 88.9098% and E17 reached 86.9674%. The comparison covered specific encoder configurations. It cannot establish a universal limit for these models.

## URL mobile choice

Cycle 19 fitted a lexical signal on grouped folds. HTTP added 0.4 times this signal to the previous margin. HTTPS averaged the old margin and a 61-input boosted tree. Cycle 20 tried another word classifier for HTTP.

| Reused panel | Catches, 19 → 20 | False warnings, 19 → 20 | Recall, 19 → 20 |
|---|---:|---:|---:|
| 8,000 local | 3,023 → 3,049 | 41 → 39 | 75.58% → 76.23% |
| 3,810 local | 1,436 → 1,450 | 17 → 18 | 75.38% → 76.12% |
| 6,000 local | 2,233 → 2,283 | 21 → 21 | 74.43% → 76.10% |
| 11,244 local | 2,547 → 2,549 | 50 → 51 | 69.69% → 69.74% |
| 11,244 combined | 3,180 → 3,181 | 52 → 53 | 87.00% → 87.03% |
| December subset, 1,297 combined | 634 → 634 | 3 → 3 | 92.15% → 92.15% |

Combined binary accuracy held at 95.31%. The extra classifier added one catch and one false alarm, so Cycle 19 remained the Android selection. In the full Android replay, parsing, policy and abstention handling also mattered. Its combined accuracy was 94.94%. Use that figure when discussing the app.

## SMS selection

| Evidence | Decision |
|---|---|
| [116 and 117](comparisons/desktop-sms.csv) | Compare routine errors and ordinary spam separately. Pooling the two changes warning precision. |
| 119 and 121 | Preserve both portable classifiers for English and Modern Standard Arabic. |
| 122 | Deferring three warnings on an English archive lost two weakly labeled phishing cases while removing one spam alert. Preserve the prior warning priority. |
| 123 | Cautious labeling added 30 correct commercial labels without removing warnings in replay. The broader variant labeled 52 phishing cases and 12 routine cases as commercial. Keep the phishing decisions of 121. |
| [124](comparisons/summary124.csv) | Use separate review and high-risk thresholds. Falling from 135 to five false warnings also lost 914 detections. |
| [125](../sms/evaluation/) | Reuse the weights for Android debug evaluation. Keep automatic alerts opt-in. Carrier reliability and power consumption need more evidence. |
| [127](comparisons/manual127.csv) | Move 30 more phishing cases into manual high risk with four additional false warnings. Preserve the automatic threshold. |

These are transcribed aggregate results from the E39 checkpoint, local Cycle 19 and 20 reports and SMS 122–127 records. The comparisons reuse data. They explain selection and cannot substitute for a fresh blinded evaluation.
