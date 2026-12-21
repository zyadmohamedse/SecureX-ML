# English and Modern Standard Arabic SMS

The [portable implementation](deployment/Local124.java) selects language assets, encodes text and uses the quantized 119 and 121 classifiers alongside context checks. Quantization stores numerical weights compactly. The Android application maps the signal to a verdict alongside rules and links.

| Stage | Question or decision |
|---|---|
| 108–115 | Test source transfer, linkless requests, label ambiguity and false alarms at low prevalence. |
| 116 | [Coverage training](experiments/coverage116_train.py) explored missed cases and ordinary spam. |
| 117 | [Reliability checks](experiments/reliable117.py) evaluated warning quality and routine errors. |
| 118 | [Training](experiments/trust118_train.py) investigated unfamiliar requests. |
| 119 | [Portable classifier](experiments/mobile119_fit.py) compressed a three-class reviewer for local use. |
| 120 | [Context analysis](experiments/context120.py) studied transfer to unfamiliar sources. |
| 121 | [Committee](experiments/committee121.py) and [bridge](experiments/bridge121.py) supplied complementary evidence. |
| 122 | [Frozen comparison](experiments/frozen122.py) found that deferring possible spam also lost phishing detections. |
| 123 | [Dual classification](experiments/dual123.py) examined promotion separation. The selected path retained 121 priority. |
| 124 | [Java runner](deployment/Probe124.java) loads both languages and scores text locally. |
| 125 | Android graduation integration reused 124 unchanged. Manual review includes intermediate risk. Opt-in automatic warnings require high risk. |
| 126 | Diagnostic replay distinguished text predictions, verdict policy and displayed guidance. |
| 127 | Manual review uses Local124.manual. Incoming SMS still uses Local124.run and the original high-risk threshold. |

[Stage 127 counts](../research/comparisons/manual127.csv) cover a reused development panel. The existing Probe124 runner calls run, so it exercises the automatic scoring path. The Android manual scanner can flag more high-risk requests without increasing notification eligibility.

[Measured results and limitations](evaluation/) cover the text replay and device checks. The Java runner expects an asset directory and a binary stream of big-endian 32-bit record count followed by length-prefixed UTF-8 records. Output is one decision byte per record.

Selected historical scripts depend on workspace-only components including mobile119_vectors, candidate122 and private caches. Their outputs are distinct from the Android application. See the [aggregate tables](../research/comparisons/).
