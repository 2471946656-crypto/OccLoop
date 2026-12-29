# B45.15i · Development lock and explicitly secondary contrasts

[Original plan](https://github.com/2471946656-crypto/OccLoop/blob/24b67b0b212d2097c612762984baecf32f456aae/b45/onset/plan.md) · [Pre-calibration commit](https://github.com/2471946656-crypto/OccLoop/tree/4a2a8eb96615774dc99919e491d82240c2670810/b45/onset) · [Development images](dev) · [Measurements](development.npz) · [Weights and cutoffs](calibration.json) · [Check equations](../../b4515i_calcheck.py)

**No evaluation images have been generated yet.** Checksum for the calibration file is `a411fc5429297a3a548cd260cd419d4c2b38e18bb82760c77aca6dd9c12892a5`. Development comprises 320 new matched E/D groups, 640 labeled prefix decisions or 6,400 gray images. The number of misses is an in-sample count, not a held-out result. Each threshold was independently optimized on all of these development decisions as specified. The point and matched logistic fits have gradient infinity norms below $10^{-11}$. Separate code checked all 26 threshold minima, the two logistic optimality equations, Fisher's equation and both selectors.

| Score | Cutoff | Missed windows / 640 | Percent |
|---|---:|---:|---:|
| abs_fit | 0.472885 | 148 | 23.13 |
| abs_linear | 1.312588 | 280 | 43.75 |
| abs_root | 1.774335 | 261 | 40.78 |
| abs_square | 1.809390 | 302 | 47.19 |
| abs_trim | 1.917377 | 283 | 44.22 |
| abs_clip | 0.810797 | 224 | 35.00 |
| abs_half | 1.247126 | 299 | 46.72 |
| abs_soft | 1.547449 | 262 | 40.94 |
| abs_strong | 1.225903 | 278 | 43.44 |
| abs_median | 1.690694 | 261 | 40.78 |
| abs_secant | 0.955511 | 238 | 37.19 |
| aligned_fit | 0.461438 | 101 | 15.78 |
| aligned_linear | 1.006395 | 238 | 37.19 |
| aligned_root | 0.719431 | 209 | 32.66 |
| aligned_square | 1.828563 | 271 | 42.34 |
| aligned_trim | 1.387272 | 245 | 38.28 |
| aligned_clip | 0.381697 | 163 | 25.47 |
| aligned_half | 0.443557 | 257 | 40.16 |
| aligned_soft | 0.049549 | 206 | 32.19 |
| aligned_strong | 1.147410 | 230 | 35.94 |
| aligned_median | 1.080887 | 226 | 35.31 |
| aligned_secant | 0.975328 | 131 | 20.47 |
| position | 0.488550 | 128 | 20.00 |
| fisher | 0.900374 | 121 | 18.91 |
| point | 0.610184 | 127 | 19.84 |
| paired | 1.671502 | 191 | 29.84 |

The plan selects `abs_clip` as `absbest`. The broader traditional selector `classic` is Fisher. Consequently primary comparisons 3–5 exactly duplicate 6–8, even though they are specified under different names. Keep both and the original denominator of 24. Neither repetition creates new evidence.

The paired head achieved a low loss for comparing two matched histories yet made 191 timing errors when applied to one history at a time. The signed normalized version of the previous fitted meter (`aligned_fit`) was the best of all 26 calibrated scores in development, with 101 mistakes. **We retain the paired head and every original hypothesis even though this intermediate observation is adverse.**

## Secondary analysis registered at development lock

Before generating evaluation data, add a separately labeled analysis for `aligned_fit` using the same held-out predictions. This is a development-selected candidate, outside the original primary family. No policy, threshold, weights, seed, data exclusion or primary score changes. Report its outcomes even on failure. Reuse each held-out decision once and do not refit. The [secondary evaluator](../../b4515i_extension.py) repeats no rendering or training.

The groups, order of populations ED, FD, T, reply, sign and bootstrap criteria are as in the original plan. Set the secondary bootstrap seed to [451595, zero-based index in this second list]. For any combined conclusion use a stricter two-sided threshold of **0.05/50** on all 50 positions, with the duplicates retained. The original 24 also retain their original reporting threshold. A result is favorable only if the test, group frequency, mean and interval agree. A reverse result is flagged in the same way. Use the guard dynamic program `one_guard_dp` as DP and the one-turn-enhanced learned decoder `one_pair` as L.

| Full index | Candidate | Comparator | Outcome |
|---|---|---|---|
| 25–27 | aligned_fit / DP | fisher / DP | Identity |
| 28–30 | aligned_fit / DP | abs_fit / DP | Identity |
| 31–33 | aligned_fit / DP | paired / DP | Identity |
| 34–36 | aligned_fit / DP | aligned_clip / DP | Identity |
| 37–39 | aligned_fit / DP | position / DP | Identity |
| 40–41 | aligned_fit ramp | aligned_fit flat | Timing on FD and T |
| 42–44 | aligned_fit / L | aligned_fit / DP | Identity |
| 45–47 | aligned_fit / L | fisher / DP | Identity |
| 48–50 | aligned_fit / DP | fisher / one_blind | Identity |

The last rival is a hybrid. It uses Fisher for timing, then the prior one-turn-preference learned policy that ignores the status reply, a strong descriptive rival in B45.15h. Its one-bit budget remains available. Results may motivate an independent replication. They do not establish an unconstrained ranking, originality, sensor calibration in hardware or deployment safety.
