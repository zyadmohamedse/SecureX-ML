# Evidence and selection

[Report index](register.md) · [URL decisions](../url/) · [SMS decisions](../sms/) · [Data boundaries](../datasets/)

## URL application replay

[Recorded totals](comparisons/url.csv) count explicit correct verdicts. The engine can also abstain, so a binary confusion matrix would mislabel some outcomes. These counts group all outcomes other than a phishing warning together.

| Cycle 19 input | Phishing warning | Other outcome |
|---|---:|---:|
| Local phishing | 3,014 | 986 |
| Local benign | 41 | 3,959 |
| Combined phishing | 3,177 | 478 |
| Combined benign | 52 | 7,537 |

For the combined panel, warning precision was 98.39% and F1 was 92.30% (2 × 3,177 divided by 2 × 3,177 + 52 + 478). Accuracy uses the separate explicit correct total of 10,675. Saved reputation responses were replayed. [Device measurements and comparison](../url/evaluation/).

## SMS text scorer

| Actual class | Review or high | No review | High only | Below high |
|---|---:|---:|---:|---:|
| Phishing | 1,083 | 195 | 169 | 1,109 |
| Non-phishing | 135 | 2,094 | 5 | 2,224 |

Review precision was 88.92% and F1 was 86.78%. High-only precision was 97.13% and F1 was 23.28%. Restricting notifications reduced false alarms from 135 to five at the cost of 914 fewer detections. Eligibility does not guarantee delivery.

[Language breakdown](comparisons/final124.csv) uses the main model rows. Add routine false positives and escalated spam to count all false warnings. Other panels can overlap. [Summary](comparisons/summary124.csv) uses all negatives. [Earlier candidates](comparisons/desktop-sms.csv) and [117 review](comparisons/reliable117-review.csv) use different definitions and evaluation populations.

## Reading the results

Precision divides correct warnings by all warnings. Recall divides correct warnings by actual phishing. The false-positive rate divides false warnings by non-phishing cases. F1 is twice the product of precision and recall divided by their sum. SMS binary accuracy counts a quiet non-phishing case as correct, including abstentions. That convention differs from URL explicit verdict accuracy.
