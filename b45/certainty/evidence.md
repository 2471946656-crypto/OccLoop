# B45.1 assumptions, checks and reproduction

[Motion and inference lock](freeze.md) · [B45 environment](../reproduction.md) · [Results](README.md) · [Audit](recheck.json)

## Why a single bad shutter need not exclude the truth

Let Y be the complete mapping from the exit detections to the entrance detections. The exterior observations are shared. For each of six interior times and two noise draws on an uncorrupted carrier, compute a score for each label using the exterior and that one frame only. Freeze fitting before calibration. On each calibration carrier take the maximum **true-label** score over its 12 possibilities. Take q as the 191st smallest of 200 such maxima. Retain any candidate with individual score at most q. For an unavailable branch retain all labels.

For a new clean carrier exchangeable with the 200 calibration carriers, the rank of its maximum among the 201 values with random tie breaking is uniform. Hence all its one-shutter sets simultaneously contain Y with probability at least 191/201, marginal over calibration and the new carrier. Using ≤ can make the result conservative. This is the usual split conformal rank argument applied at the carrier level.

Suppose at least one of the two selected interior images is unchanged, the exteriors and Y are unchanged, and the separate predictors cannot see the other interior image. On the simultaneous coverage event, the unchanged branch contains Y. **The union of the two sets therefore contains Y** for every allowed pair and noise realization despite arbitrary corruption on the other branch. No independence of the corruption itself is needed. This implication is pathwise even without exchangeability. It is checked for all matched T and H carriers. The marginal probability statement needs exchangeability of the latent clean carrier, including its set of available actions. It cannot be extended to a different motion law or common errors affecting both branches.

This guarantee concerns exclusion, not correctness conditional on giving one answer. An uninformative union can be large. Conditioning on an observed calibration sample, a chosen domain, rare failures or singleton status changes the question. For example, on this realization, some clean simultaneous failure fractions exceed 5%. The DP joint threshold on clean data is zero because the order statistic is zero. This helps explain the abundance of wrong singletons after corruption. The decision to replace an existing point estimate only when the union is a singleton has no 95% correctness guarantee.

## Physical filter

For a point moving with acceleration norm ≤ A, the deviation of its position at an interior time from the chord through two surrounding times is ≤ A l r / 2, where l and r are the durations to the endpoints. This follows by integrating the second derivative against the triangular interpolation-error kernel, whose absolute integral is l r / 2. Subtracting each frame's centroid changes the individual bound by at most a factor 4/3 for three targets by the triangle inequality. The same factor applies to speed and measurement bounds. Augment the speed and interpolation bounds with twice the center error, then apply the centering factor. The measured sets must have a bijection to the true centers within the allowed error at each anchor and selected instant.

For each exit hypothesis, minimize the worst normalized residual over all permutations at the selected interior times. A value ≤1 passes necessary constraints and need not identify a physically feasible continuous path. A singleton is correct under the stated assumptions. On T and S the bounds held on 3,010 and 2,960 of 3,600 released pair-draws respectively, with no violations of the necessary condition. The count was zero in J and H. This conditional diagnostic must not be treated as an autonomous certificate in those settings. The separately calibrated physical score in the report uses the gap to the best residual.

## Relation to earlier work

[Split conformal prediction](https://www.stat.berkeley.edu/~ryantibs/papers/conformal-jasa.pdf) and [simultaneous prediction bands](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A35n207.pdf) already use held-out ranks and simultaneous coverage. [MOT-CUP](https://coperception.github.io/MOT-CUP/) explicitly brings conformal uncertainty into tracking and association. [Fault-tolerant sensor fusion](https://people.duke.edu/~mp275/pubs/ivanov_date14.pdf#page=2) already considers the set of values consistent with enough reliable measurements. These precedents preclude broad novelty claims for union, worst-case calibration, tracking with uncertainty or redundancy. The research question here concerns preserving **whole exit permutations** under one corrupt action, simultaneously over a fixed menu, while measuring when the retained labels actually improve point predictions. No priority claim or comparison to those papers' published benchmarks.

## Reproduction

Run from the OccLoop root using the [same environment](../reproduction.md). The design and pre-test scores are in [a0c1e12](https://github.com/2471946656-crypto/OccLoop/tree/a0c1e124a07724ad8be9359cf4a85b01978413d5/b45/certainty). To replay published scores start at the score command. For the optional full regeneration use a separate checkout.

```sh
python b451_grid.py
python b451_bank.py train cal guard
python b451_fit.py
python b451_guard.py fit
python -m unittest test_b451 -v
python b451_bank.py T J H S
python b451_score.py
python b451_guard.py test
python b451_recheck.py
```

[Checksums](SHA256SUMS) cover the numeric artifacts. Files in [bank](bank) store 20 carriers each. In frames and restored, the first 10 entries are exteriors. The next 6 correspond to ticks 4, 5, 6, 10, 11, 12. The last 6 are the second realization. Actual, observed, side, seed, motion, truth, uncertainty flags and masks are generation or evaluation metadata. The paired images, raw masks and carrier orders are retained.

In T/J/H/S.npz the score dimensions are carrier × draw × action × exit permutation. Action 0 uses exterior only, 1…6 use single frames and 7…11 the five pairs in design order. Other fields include validity flags, physical residuals, release masks and the truth code. The supplementary guard files store individual inclusion masks. The [recheck](../../b451_recheck.py) separately counts all 115,200 released union decisions, checks the physical labels and compares H against T pixels. Eight thousand exterior stereo pairs and 2,400 unaffected interior stereo pairs were identical, the other 2,400 differed. There were no warning anchors across the four banks. Camera and label checks are computational audits by the same project, not an independent replication.
