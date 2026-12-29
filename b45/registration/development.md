# B45.15k · Frozen clean estimates

[Pre-fit correction](https://github.com/2471946656-crypto/OccLoop/blob/5541bacec6d5e383d12c9a301f331a107218ec01/b45/registration/correction.md) · [Protocol](plan.md) · [Inputs](development.npz) · [Fit](calibration.json) · [Independent equations](../../b4515k_calcheck.py)

All results on this page are in-sample. Parameters were fixed before any of the 800 evaluation groups were rendered. Calibration SHA-256 is `dad3e690ff18c8ad12defe3ccf287c0960158906f4f99edf46973d6c7fe59248`. No threshold, prior, controller or hypothesis has been changed following the development run.

The independent implementation solves the unit-response problem as a 17 × 17 constrained system. For the state models it builds the full covariance and obtains log determinants and distances by direct Cholesky factorization. The primary code instead uses a rank-one inverse and determinant calculation. All 640 development inputs have identical choices between implementations. Largest absolute difference among margins, conditional margins, state probabilities and rotation estimates was below $1.8\times10^{-14}$.

| Estimator of the common angular offset | RMS at true zero, radians |
|---|---:|
| Mean of 64 | 0.003980 |
| Median of 64 | 0.003788 |
| Plane 1.3 mean | 0.002440 |
| Fitted linear estimate | 0.001945 |

| Five-pair policy | Misses of 640 on clean development inputs |
|---|---:|
| Fixed A or B | 320 each |
| Earlier Fisher 16 | 92 |
| Point 16 | 101 |
| Midpoint 16 | 93 |
| Aligned learned rate | 101 |
| Original meter | 167 |
| Mean adjustment | 157 |
| Median adjustment | 151 |
| Plane 1.3 adjustment | 129 |
| Fitted adjustment | 111 |
| Four-state mixture | 88 |
| Single covariance | 96 |
| Current exposure mixture | 82 |
| Two stable states only | 90 |

The clean development data already expose a risk. Applying history as a mandatory shift can increase timing errors on an aligned rig. The strongest in-sample count here uses the current exposure with the original trend, ignoring the extra calibration memory. This motivates reporting the costs on C and R even if S improves. The 88 registered tests stay unchanged.
