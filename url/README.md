# URL detection

The app extracts features from the link without opening its destination. A tree model, lexical classifier and character CNN supply local evidence. The mobile policy selects a protocol-specific decision. Optional reputation evidence enters the Android verdict separately.

| Milestone | Research question and implementation |
|---|---|
| E1 | [Logistic regression](src/url_detection/train_e1.py) established a low false-positive baseline. |
| E2 | [LightGBM](src/url_detection/train_e2.py) tested nonlinear combinations of structured features. |
| E3 | [Character CNN](src/url_detection/e3_model.py) learned short character patterns. |
| E4 | [Fusion](src/url_detection/e4_fusion.py) examined complementary scores. |
| E7 | [Hybrid models](src/url_detection/e7_models.py) explored alternate representations. |
| E8 | [Lexical refinement](src/url_detection/train_e8.py) supplied the retained research reference. |
| E10–E39 | [Research register](../research/register.md) covers grouped fusion, transformer trials, evidence review and the stopping decision. |
| Mobile local-3 | [Mobile training](experiments/mobile_train.py) and [replay](experiments/mobile_replay.py) evaluated structural features and protocol differences. |
| Mobile Cycle 19 | [Lexical residuals](experiments/local19.py) used 3–5 character sequences from host and path. Four domain-grouped folds covered 52,456 fitting rows. HTTP incorporated lexical evidence and HTTPS blended a 61-feature model. |
| Mobile Cycle 20 | [Additional text classifier](experiments/local20.py) gained one combined detection with one extra false alert. The Android build retained Cycle 19. |

The E-series numbers and mobile cycles are independent. Local-4 is the shipped URL asset identifier. The [verification code](experiments/local19_verify.py) and [holdout evaluation](experiments/local19_holdout.py) document research procedures. The reserved EdgePhish comparison improved from 1,340 to 1,436 catches and reduced false alerts from 22 to 17. That panel is separate from [Android replay](evaluation/).

[MobileRunner](deployment/MobileRunner.java) accepts the asset folder and ordered tree feature names, then reads one Base64-encoded UTF-8 link per line. Base64 provides no confidentiality. Keep private inputs out of logs and commits. The Android app handles validation, evidence and verdicts.

Historical scripts refer to workspace-only components such as mobile_freeze and url_cycle_cache. They document the original methods. Use the root verification commands for the packaged Java implementation.
