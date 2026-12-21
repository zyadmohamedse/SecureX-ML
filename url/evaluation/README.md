# URL detection · Cycle 19

19 December 2026 · [Android integration](https://github.com/zyadmohamedse/securex-app/blob/2527a8c1c405ab5fbc45f033ac622e1e2422b7db/docs/engineering/phase-url-e8-integration.md) · [Packaged model manifest](https://github.com/zyadmohamedse/securex-app/blob/2527a8c1c405ab5fbc45f033ac622e1e2422b7db/core/ml/src/main/assets/e8/manifest.json)

## Android application replay

The Robolectric API 28 evaluation ran parsing, detection, evidence rules and the final policy. Accuracy counts only explicit correct phishing and no-significant-risk verdicts. Other outcomes remain in the denominator. The combined path replayed saved reputation responses.

| Path and version | Correct / total | Accuracy | Phishing caught | Recall | Benign phishing warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local · previous | 6,676 / 8,000 | 83.45% | 2,737 / 4,000 | 68.43% | 52 / 4,000 |
| Local · Cycle 19 | 6,964 / 8,000 | 87.05% | 3,014 / 4,000 | 75.35% | 41 / 4,000 |
| Combined · previous | 10,644 / 11,244 | 94.66% | 3,156 / 3,655 | 86.35% | 61 / 7,589 |
| Combined · Cycle 19 | 10,675 / 11,244 | 94.94% | 3,177 / 3,655 | 86.92% | 52 / 7,589 |

Within the combined panel, Cycle 19 caught 21 more phishing cases and raised nine fewer false phishing warnings. Its false-positive rate was 0.69%. The local and combined panels have different class mixes, so their difference cannot establish the effect of adding reputation.

The separate binary scorer comparison recorded 3,180 catches, 52 false positives, 95.31% accuracy and 87.00% recall. The app replay above also evaluates the surrounding decision flow. Java and Python warning decisions agreed on 29,054 comparisons across four potentially overlapping panels.

## Device measurements

Galaxy A15 SM-A155F, Android 14, enrolled debug build. Timing covers the URL use case from parsing through verdict. It excludes screen rendering, typing, app launch and separate quota refreshes.

| Measurement | Result |
| --- | ---: |
| First local invocation including initialization, one sample | 963.84 ms |
| 240 local scans after 12 warmups, median / p95 | 7.40 / 20.58 ms |
| First online call after local warmup | 983.28 ms |
| Next four online calls, median | 208.36 ms |
| Process memory (PSS), before / highest sampled | 123.79 / 185.15 MiB |

The phone was USB powered for timing and memory. Four warm online observations are insufficient for a general network latency claim. Whole-phone current varied during idle periods, so these measurements do not establish battery cost per scan.

The installed debug APK matched SHA-256 `8a59dd363be40f94636994ea3b2b996440c4ff97498c7da79b2a35ad76884783`. This identifies the measured artifact only. Positive reputation, quota exhaustion and backend failures were exercised with fixtures.

Research records in the separate ML workspace include `cycle19-android.md`, `cycle19-performance.md` and `reports/cycle19-performance.json`. The [app policy tests](https://github.com/zyadmohamedse/securex-app/blob/2527a8c1c405ab5fbc45f033ac622e1e2422b7db/app/src/test/kotlin/com/securex/E8MobilePolicyTest.kt) cover integration behavior. Full dataset replay requires the research inputs.
