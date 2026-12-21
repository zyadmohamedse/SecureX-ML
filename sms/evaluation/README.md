# SMS · Android graduation build

21 December 2026 · [Detector](https://github.com/zyadmohamedse/securex-app/blob/9cc04c3ab1d2eef1d17b5be29388127ce60e39c1/core/ml/src/debug/kotlin/com/securex/core/ml/sms/Detector124.kt) · [Privacy and build scope](https://github.com/zyadmohamedse/securex-app/blob/9cc04c3ab1d2eef1d17b5be29388127ce60e39c1/docs/adr/0006-sms-analysis-without-model.md) · [Research evidence](https://github.com/zyadmohamedse/SecureX-ML/tree/main/research)

## Stage 127 · Separate manual and automatic decisions

The debug scanner calls Local124.manual when a user submits a message. The opt-in receiver uses SmsAlertPolicy.shouldNotify and the original Local124.run high threshold. Both share the stage 125 integration and unchanged weights. A high manual result can therefore occur without a notification.

| Reused main panel | Manual high | Phishing among high | Phishing caught by review or high | Inconclusive |
|---|---:|---:|---:|---:|
| English | 184 | 176 | 810 / 985 | 2,081 |
| Modern Standard Arabic | 24 | 23 | 273 / 293 | 193 |
| Total | 208 | 199 | 1,083 / 1,278 | 2,274 |

Manual high risk identified 30 more phishing cases and four more false warnings than the automatic threshold. These additional catches were already review cases. Review-or-high recall remained 84.74%. All 14 main-panel low-risk decisions were genuine. The separate challenge caught only 40/500 English and 143/460 Arabic phishing examples at review or high, with one English phishing example assigned low risk. These panels informed selection. They do not establish generalization or live notification performance.

## Earlier integration and alert baseline

Stage 125 integrated the stage 124 text scorer without changing weights or thresholds. The four quantized assets come from experiments 119 and 121. The Android debug implementation loads English or Modern Standard Arabic weights based on script. Mixed-script behavior needs more validation. Release uses the unavailable model binding and retains rules and link checks.

### Stage 124 text scorer replay

| Decision | Cases | TP | FP | FN | TN | Precision | Recall | F1 | Binary accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Review or high risk | 3,507 | 1,083 | 135 | 195 | 2,094 | 88.92% | 84.74% | 86.78% | 90.59% |
| High risk alone | 3,507 | 169 | 5 | 1,109 | 2,224 | 97.13% | 13.22% | 23.28% | 68.23% |

The review threshold caught 810/985 English and 273/293 Arabic phishing cases. It produced 120/2,037 English and 15/192 Arabic false warnings. English included ordinary spam as negatives. Arabic had no spam examples. Of 3,507 inputs, 2,287 returned uncertain and two low risk. Both count as no warning in the first row. High risk alone is the notification eligibility threshold. The measured recall means most phishing examples did not qualify for automatic alerts.

These are scorer decisions on a reused development panel, excluding 85 missing texts. They do not measure the complete manual UI, sender authenticity, independent inbox accuracy or probability of notification delivery. The manual path also considers rules and URL evidence. In a separate previously screened English archive, 402/562 phishing cases were caught. Most labels there were weak.

## Stage 125 Android field checks

The SM-A155F Android 14 debug session reported warm p95 over 240 calls per language of 5.127 ms English and 4.387 ms Arabic. Peak sampled process memory including instrumentation was 135,426 KiB. Synthetic multipart warning latency was 77 ms English and 69 ms Arabic. Opt-out, repeated messages during cooldown and individual permission revocations suppressed alerts. The five-minute cooldown is process-local.

A live carrier attempt after reboot was inconclusive. Arrival at the receiver was unconfirmed. A connected workload measured 3.57 ms incremental CPU per scan. No unplugged battery conclusion is available. Earlier integration testing recorded three app tests and 13 scanner tests passing. Those targeted checks predate this publication commit.

For a separate test install build with `gradlew.bat -Psecurex.smsDeviceTest=true :app:assembleDebug :app:assembleDebugAndroidTest`. Permission tests require a dedicated authorized device.

## Historical desktop results

[Cycle 116 and 117 aggregate counts](https://github.com/zyadmohamedse/securex-app/blob/9cc04c3ab1d2eef1d17b5be29388127ce60e39c1/docs/benchmarks/sms-results.csv) cover earlier research candidates with different inputs and policies. They do not describe the packaged detector.

## Cycle 116 · Completed review

The main historical replay used 2,637 phishing and 4,348 routine English messages, and 748 phishing and 484 routine Modern Standard Arabic messages. The comparison baseline is Cycle 114.

| Language and method | Accuracy | Precision | Recall | F1 | Caught | Routine false alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English baseline | 92.41% | 93.26% | 86.12% | 89.55% | 2,271 | 164 |
| English agreeguard0.8 | 92.43% | 93.30% | 86.12% | 89.57% | 2,271 | 163 |
| Arabic baseline | 87.74% | 99.34% | 80.35% | 88.84% | 601 | 4 |
| Arabic conservative | 87.82% | 99.50% | 80.35% | 88.91% | 601 | 3 |

Each candidate removed one routine false alert. Neither language consistently met both proposed recall and false-alert targets across evaluation panels. The research retained the comparison baseline.

The main table excludes ordinary spam. With the 765 English spam messages included as negatives, agreeguard0.8 raised 306 warnings on spam. Its accuracy was 89.23% and precision was 82.88%. The Arabic main panel contained no spam.

## Cycle 117 · Provisional grouped evaluation

These are internal grouped results available during development. The [CSV](https://github.com/zyadmohamedse/securex-app/blob/9cc04c3ab1d2eef1d17b5be29388127ce60e39c1/docs/benchmarks/sms-results.csv) includes every grouped variant, the baseline and separate spam counts. The evaluation uses historical examples. It does not establish performance on fresh incoming messages.

| Language and method | Accuracy | Precision | Recall | F1 | Routine false alerts | Spam warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English retain | 92.04% | 92.35% | 86.04% | 89.09% | 188 | 115 |
| English inbox | 88.09% | 96.40% | 71.10% | 81.84% | 70 | 53 |
| English routine | 92.40% | 94.06% | 85.25% | 89.44% | 142 | 304 |
| English spam | 91.78% | 93.32% | 84.26% | 88.56% | 159 | 105 |
| Arabic retain | 90.99% | 99.23% | 85.83% | 92.04% | 5 | — |
| Arabic inbox | 90.67% | 99.22% | 85.29% | 91.73% | 5 | — |
| Arabic routine | 87.58% | 99.34% | 80.08% | 88.68% | 4 | — |
| Arabic spam | 87.74% | 99.34% | 80.35% | 88.84% | 4 | — |

Arabic retain caught 41 more phishing examples than baseline with one additional routine false alert. English inbox reduced routine false alerts from 164 to 70 but missed 396 more phishing examples. No deployment decision follows from these comparisons.

### Measurement notes

Source records in the separate SMS workspace are `phase-sms-coverage116.md`, `figures/coverage116-scores.csv` (main) and `figures/reliable117-review.csv` (grouped). Language codes are en for English and msa for Modern Standard Arabic. Percentages in the main columns use phishing and routine messages. Columns beginning with all_ include spam as a negative. Recall uses all phishing examples in the panel.
