# B45.15j · Calibration and secondary robustness check locked before evaluation

[Registration](https://github.com/2471946656-crypto/OccLoop/blob/9bcf15dba1d2208cad9fcc57e4b1f4b855cb34db/b45/centering/plan.md) · [Fit lock](https://github.com/2471946656-crypto/OccLoop/tree/3140194bdd2a058716adc635f036ea92e2d399fd/b45/centering) · [Original histories](../onset/dev) · [New measurements and uniform images](dev) · [Parameters](calibration.json) · [Checks](../../b4515j_calcheck.py)

These counts are from fitting, not evaluation. The 320 E/D pairs supply 640 histories with no exit frames. The 720 new groups have not yet been imaged. Calibration SHA-256 is `f1879197e56629869f82eb5dba4a840a724c6f82b8b0418a2452dfb30e592053`. All previously selected policies and the preceding development history are locked. Separate optimality, cutoff and selection checks pass.

| Score | Cutoff | Missed of 640 | Percent |
|---|---:|---:|---:|
| global_10 | 0.3460451 | 196 | 30.625 |
| global_13 | 0.4013847 | 166 | 25.938 |
| global_16 | 0.4800148 | 204 | 31.875 |
| global_19 | 0.3622610 | 208 | 32.500 |
| plane_10 | 0.5142432 | 165 | 25.781 |
| plane_13 | 0.6726260 | 134 | 20.938 |
| plane_16 | 0.4434464 | 167 | 26.094 |
| plane_19 | 0.4989049 | 182 | 28.438 |
| edge_median | 0.3739795 | 155 | 24.219 |
| center8 | 0.3382687 | 122 | 19.063 |
| fisher_edge | 1.5800444 | 120 | 18.750 |
| point_edge | 1.1539131 | 126 | 19.688 |
| paired_edge | 2.1045355 | 155 | 24.219 |
| center_edge | 0.5147897 | 119 | 18.594 |
| fisher16 | 1.5978019 | 92 | 14.375 |
| point16 | 1.0976360 | 101 | 15.781 |
| paired16 | 2.5529704 | 160 | 25.000 |
| center16 | 0.4573333 | 93 | 14.531 |

The best development edge scalar is `plane_13`. The selected conventional option is `fisher16`, with 92 development errors against 93 for the new anchored model. This duplicates the original Fisher-16 comparisons in two slots. Keep all 36 primary contrasts. `center8` made 122 errors, `paired` 191 and `fisher` 121. The new objective has not yet shown a reliable advantage.

## Why check all 43 uniform scores?

The uniform selector is `position` (128/640 wrong) because old E/D development histories contain the position cue. The best other uniform model is `signed_fisher` with 303 errors. Both evaluation conditions remove the position cue. Keep the original minimum-error selection, but also report the complete flat-input family so that a single transferable control cannot be hidden behind this selection.

Before any evaluation capture, fix an additional descriptive and simultaneous check. For FD and T, compare `center16` and `fisher16` timing against **every** separately calibrated uniform score. For each released group g, form $X_g=(m_{\rm flat}-m_{\rm ramp})/2$ from the two missed-window counts. Thus $X_g\in[-1,1]$. Under independent groups a one-sided simultaneous 95% lower bound by Hoeffding and the union bound for each of the 172 mean gains is

$$
\bar X-\sqrt{2\log(172/0.05)/648}.
$$

Use the full set, without refitting, and publish every lower bound even if negative. Claim an advantage across this finite set only if **all** 172 lower bounds are positive. Keep the 36 primary comparisons and this supplemental check distinct. This secondary statement has its own familywise coverage. It is conditional on the fixed fitted functions and independence model, does not extend to all possible symmetric readouts and does not score a uniform-input decoder. [Evaluator](../../b4515j_flat.py).
