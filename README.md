# SecureX ML

**Graduation project · 21 December 2026** · [Android application](https://github.com/zyadmohamedse/securex-app/tree/9cc04c3ab1d2eef1d17b5be29388127ce60e39c1) · [Research decisions](research/decisions.md) · [Confusion matrices](research/README.md) · [Experiment register](research/register.md)

SecureX investigates how much phishing an Android phone can identify locally and how often legitimate content triggers a warning. The Android repository owns the UI, permissions, application policy and tests. This repository preserves the selected scorers, the optional URL reputation service, aggregate evidence and selected research source.

| Evaluation | Cases | Accuracy | Phishing recall | False-positive rate |
|---|---:|---:|---:|---:|
| [URL local · Cycle 19](url/evaluation/) | 8,000 | 87.05% | 75.35% | 1.03% |
| [URL with archived reputation · Cycle 19](url/evaluation/) | 11,244 | 94.94% | 86.92% | 0.69% |
| [SMS review or high · scorer 124](sms/evaluation/) | 3,507 | 90.59% | 84.74% | 6.06% |
| [SMS high only · scorer 124](sms/evaluation/) | 3,507 | 68.23% | 13.22% | 0.22% |

[Stage 127](sms/evaluation/) separates manual review from automatic alerts. Manual high risk caught 199 phishing cases with nine false warnings. The existing automatic threshold still caught 169 with five false warnings. Review-or-high recall stayed at 84.74% on the main panel. The chart and table show the earlier scorer baseline.

The URL panels differ. Their scores cannot isolate the benefit of reputation. The SMS rows share a reused development panel. High risk qualifies for an automatic warning in the opt-in graduation debug build. Most phishing cases missed that threshold. Release uses rules and link checks without the trained SMS detector.

![SMS precision and recall at the two thresholds](research/figures/sms.svg)

*Source — [summary124.csv](research/comparisons/summary124.csv). Precision measures how often a warning was correct. Recall measures how much phishing was caught.*

## Where to look

| Question | Start here |
|---|---|
| How is a link scored? | [Features](url/deployment/E8UrlFeatures.java), [decision policy](url/deployment/E8Policy.java), [model manifest](url/deployment/assets/manifest.json) |
| What leaves the phone? | [Web Risk service and configuration](backend/README.md) |
| How does SMS classification work? | [Local scorer](sms/deployment/Local124.java), [text features](sms/deployment/SmsReviewer.java), [second classifier](sms/deployment/Bridge121.java) |
| How did the models evolve? | [URL research](url/README.md), [SMS research](sms/README.md), [aggregate tables](research/comparisons/) |
| What is the evidence behind each score? | [Dataset and split notes](datasets/README.md), [evaluation method and matrices](research/README.md), [URL device results](url/evaluation/), [SMS device results](sms/evaluation/) |

## Verify this snapshot

Use Python 3.13 and a JDK 17 or newer with java and javac on PATH. Run from the repository root. The backend suite uses loopback and provider fixtures. No cloud credentials are needed.

```sh
python tests/verify.py
python -m unittest backend.test_webrisk_service
```

The checks parse Python sources, verify [asset hashes](checksums.json), recompute reported rates from counts, compile both Java runners and initialize them with zero records. They do not measure predictive performance. For Android build instructions use the linked application repository.

With both repositories checked out side by side, run `python tests/compare_android.py ../securex-app` from this directory. The optional check compares eight Java implementations after normalizing line endings and ten packaged assets byte for byte. Use the linked Android revision for the December snapshot.

The source under src and experiments is a selection of historical implementations. Some imports, private preprocessing workspaces, model checkpoints and original data are intentionally absent. Full retraining and independent dataset replay require those materials. This snapshot supports artifact verification, scorer inspection and independent arithmetic checks.

Further work includes a fresh time-separated evaluation, mixed-language SMS validation, notification delivery on additional carriers and measurements across more devices.
