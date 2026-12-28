# B45.13 supplemental test | Allow one reversal without discarding a true exit

This is a new test of a failure mechanism seen in the [initial test](https://github.com/2471946656-crypto/OccLoop/tree/1ab2d5a1df0f99c68d090a3c91b10bdd7fa80811/b45/turns). Keep the original conclusions, p threshold and records unchanged. Do not pool the two studies. The new primary question concerns sudden reversals and the protection of candidate identities. It does not repeat or replace the original nominal significance test.

## Intervention

When no calibrated acceleration or slew guarantee is available, only speed and physical diameter may exclude a path. Use the same observed nine stereo sets as before. Remove no carriers or extra frames. Output one identity for every member of the common mask. Measure false exclusions on the candidate set separately from wrong forced choices.

Estimate whether angular history supports a reversal at an unknown time. Fit a constant-rate trajectory and a trajectory whose signed rate can reverse once. Permit an off-grid reversal inside a gap. Score how well the angles fit without consulting the hidden switch. Include a second residual allowing two unequal slopes. Compare three methods on **exactly the same speed and diameter candidates**.

1. Strengthened DP with Cartesian and angular terms. Reselect its 18 possible costs on the expanded development data.
2. The same DP with a nonnegative penalty for reversal-profile mismatch. Select among the same costs with the option of either profile at fixed relative weights. Zero penalty retains the ordinary DP. No externally supplied turn signal.
3. A small ranker adding the profile residuals to the previous 16 features, refit with the original pairwise objective and regularization.

Also retain the original frozen scorer and original frozen DP with and without hard dynamics as external-to-this-fit reference rows. Count empty sets and incorrect singletons as false eliminations even if an ordinary decoder would later guess correctly. Do not change angles, limits or sample masks based on test images.

## Data and evaluation

* Development reuses only the original R and B training and selection groups, and adds 320 training and 160 selection groups from S with fresh seeds. Keep seven paired image conditions, the same development objective and candidate tie rules. J, U, X and L are excluded from fitting and selection. Freeze full code and parameters before building these new test banks.
* Test on **new seeds** for R, B, U, X, S and J. Each has 32 blocks of 20, preselecting 18 per block. J varies the reversal time over the window, changes the tangential speed after braking, and changes the duration of the reversal. It is an unseen motion law. S retains the earlier rapid reversal law. Test L separately on 12 new blocks, with 18 of 20 preselected. L transfers the analytic boundary example to stereo, varying view, orientation and imaging noise at a fixed orbital radius 0.094, angular rate 1.69 rad/s and reversal half-width 0.004 seconds at the entrance. It is an adversarial diagnostic, not a prevalence estimate.
* Primary comparison is the first four conditions per carrier (clean plus a single angular replacement in each possible slot) on S and J with equal weights. First compare the reversal DP with the reselected ordinary DP. Then compare the augmented ranker with the reversal DP. Use two-sided paired sign flips on group error counts at 0.025 per comparison and stratified paired group bootstrap intervals as before. Require a positive net and a passed test before claiming an advantage. Give both laws separately. Also report the original same-budget baselines, stale frames and all-mask sensitivity. Never choose a method using the evaluation family.
* For a proposed replacement to be useful, require no more than 0.10 percentage points of additional error on the four regular families' primary conditions compared with the reselected ordinary DP. This is a descriptive safeguard, not a noninferiority trial. In R/B/U/X/S/J require no removal of a true identity or an eligible reference path by the protected set, no missing records and a simultaneous 95% one-sided upper bound below 1% per law for group-level false elimination across all seven conditions (tail 0.05/6). Show the same counts on L independently, including losses due to invalid hard acceleration and turn assumptions.
* Stop after this fixed test. No additional refits, threshold searches, favorable post-selection or changes to the main study. Keep raw inputs, decisions, negative results and independent checks.
