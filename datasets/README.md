# Data provenance and limits

| Track | Evidence retained |
|---|---|
| URL baseline | [Preparation code](../url/src/url_detection/prepare_dataset.py) paired Tranco domain-derived examples with OpenPhish. The early baseline differs from the later frozen v2-r2 research data. Popularity alone cannot establish safety. |
| URL mobile | Domain grouping reduced overlap during fitting. EdgePhish was a separate comparison. The Android local panel contains 4,000 examples per class. Combined replay contains 3,655 phishing and 7,589 benign cases with archived reputation evidence. |
| SMS | The main replay contains 3,022 English cases and 485 Modern Standard Arabic cases. English includes 305 ordinary spam examples as negatives. Arabic includes no spam negatives. 85 unavailable texts were excluded. A separate English archive has mostly weak labels. |

The main SMS panel was reused during development. Repeated comparisons can bias estimates. Source slices can overlap. Avoid adding them together or reporting them as independent samples. No complete per-record provenance or redistribution license is supplied here.

Raw messages, link lists, labels tied to personal records, cached service responses and restricted inputs remain outside this repository. A new evaluation needs authorized data, documented sources and dates, deduplication by domain or message family, a frozen test partition and explicit handling of abstentions. [Schema](../sms/src/securex_sms/schema.py) and [privacy screening](../sms/src/securex_sms/privacy_screening.py) document preparation controls.
