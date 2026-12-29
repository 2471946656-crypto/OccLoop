# B45.15k · Is the apparent exposure order a change in stereo registration?

[Previous evidence](https://github.com/2471946656-crypto/OccLoop/tree/0e7eb68ac46dcd9fd8465645c069892e2614b7b5/b45/centering) · [Why the exposure times matter](../sampling/proof.md)

## Question before acquiring new images

The signed angle between cameras gives a cue to motion during one exposure. The commanded separation of the two exposure centroids is only 7.5–8.25 ms. A relative rotation of 0.006 radian can imitate most of the motion signal. Can a model use the preceding four pairs to compensate, and recognize when continuing to use the past would be harmful?

The intervention is an in-plane rotational error of known mathematical form, with unknown sign, magnitude and duration for the model. This study does not estimate a full six-degree-of-freedom camera transform. It tests only scheduling in the presence of such error. Every decoder receives the actual chosen images and nominal maps. No data from the correctly registered version of a shifted exposure may be used as a reference by a policy.

## Evaluation

Generate 800 fresh groups with seeds 1464400000 + 100 × block + a permutation of 0 through 19. Verify exclusion against all 21 preceding designs. Before images exist mark 18/20 per block for a common 720-group release list. Pair all variants by group, including a random sign and uniform magnitude between 0.004 and 0.008 radian for the relative angular error $\beta$. Reuse the F/D matched histories and the degraded FT/DT optics of B45.15j. Keep the original physical trajectories, rapidly changing motion, one correlated replacement, directions, dose and noise distributions.

For camera 0 and 1 respectively, render through $H_c R(\pm\beta/2)$ about the work-plane origin when shifted and $H_c$ otherwise. Always supply $H_c$ only. Render both image banks. Combine first four exposures and remaining exposures according to the following factorial design. Exposure, labels and all unrelated nuisance variables must match. Camera perturbations change actual projected pixels, not just reported features.

| History | From entry onwards | Code |
|---|---|---|
| Clean | Clean | C |
| Shifted | Shifted | S |
| Clean | Shifted | J |
| Shifted | Clean | R |

J and R are jumps between exposures. J and S have identical images from entry onward. C and R have identical images from entry onward. C and J share the earlier history as do S and R. Do not supply these relationships or a switch flag to the model. For any input only the five stereo pairs through entry, exposure widths and polarities, times and nominal camera maps may determine the sampling schedule.

Keep the same V003 cameras, nine stereo pairs per trajectory, 0.75 and 1.25 second supplements plus 0.375 or 1.625 s in place of 1 s. Preserve nominal N and fixed early/late diagnostic schedules. One query, same address per clock as before for every strategy. Score the accurate response as primary and integrate a 5% inversion rate as secondary. Use the previously frozen at-most-one-turn residual dynamic program `one_guard_dp` as the shared primary decoder. Keep the previous learned `one_pair` and the strong hybrid `one_blind` that ignores the available answer. Schedule choice alone cannot remove candidates. Keep the original physical test intact.

## Estimators

Fit only from the clean 320 E/D development pairs of B45.15i. Use no previous evaluation sample. For all five exposures measure 16 camera-angle differences $d_i$ with the same eight intensity and eight silhouette choices as B45.15j **before** clipping rates. Work on the principal unoriented angle interval. Let $\ell_i=0.375p_i w_i$ be the signed lag. Fit the angular trend $b$ and alignment factor $g$ from the four earlier measured centers exactly as before. In those frames the motion is steady by construction.

Use the first four residuals $d_i-\ell_i b$ to infer rotation bias. Compare the mean of all 64 numbers, their median, the preselected plane-1.3 channel mean and a fitted linear estimate. For the fitted estimate, average over four frames channelwise, giving $r$. With clean histories once per group, form $M=E[rr^\top]$ and add $0.10\,\mathrm{tr}(M)I/16$ to obtain $A$. Use $\hat\beta=(1^\top A^{-1}r)/(1^\top A^{-1}1)$. No identity or timing labels in this step. Subtract each scalar estimate from all entry differences, divide by signed lag, clip to ±2, align and use the preceding Fisher 16 weights and cutoff unchanged. Include unadjusted Fisher 16, the prior point and midpoint heads, the aligned fitted meter and the original angular meter. Include the true scalar shift correction as a diagnostic only. The latter does not undo changes to projection or image noise.

**Main model.** Form a 17-vector $x=g[d_4,\hat\beta]/\ell_4$ without clipping. Fit clean class means and a pooled equal-weight within-class covariance plus 0.10 times the diagonal of the overall population covariance. For each state h and current lag, add

$$
(0.006g/\ell_4)^2 v_h v_h^\top,\qquad
v_h=[s_{\rm current}\mathbf{1}_{16},s_{\rm past}] .
$$

Each indicator is one for a shifted block and zero otherwise. With the clean fitted means and these covariances, marginalize the four Gaussian likelihoods per class using fixed prior weights (0.45,0.45,0.05,0.05) in C,S,J,R order. Select late when the late class log likelihood is at least the early likelihood. All constants and priors precede fitting. The nonzero-shift distribution in evaluation has a gap around zero, and the evaluation weights the four states equally. Report the mismatch. Report negative log likelihood of the true timing condition, Brier score, predicted probability of change, and area under the ROC curve for change (J or R) versus stability (C or S). The binary change result cannot establish successful four-way classification.

Strong control `linear` uses the same means, covariance, prior, observation and current scale with **one** covariance increment equal to the prior-weighted mean of the four increments. Include `instant`, a 16-dimensional mixture ignoring history bias but retaining the trend. Include `persistent`, the 17-dimensional mixture restricted to C and S with equal weights. Include a diagnostic with the correct state known. No updated cutoff, tuning or further training.

## Decision criteria

For each optic (FD and T) compute within-group errors on the released list. Report C, S, J, R separately, stable (C,S), changes (J,R) and all four equally weighted. Two timing conditions and two opposing worlds give four identities per single-state group. All tests below concern **identity errors**, with accurate reply. The candidate is `mix` with the shared DP except as specified.

1. Versus unadjusted Fisher 16, mean correction, median correction, fitted correction, `linear`, `instant` and `persistent`, in each of C, S, J, R and the four-state average, on each optic. This gives 70 comparisons.
2. Versus `persistent` and `linear` on the changes pooled and the two stable cases pooled. This gives 8 comparisons.
3. With the same `mix` schedule compare `one_pair` against DP and `one_blind` on the four-state average for each optic. This gives 4 comparisons.
4. With unadjusted Fisher 16 compare C against S. With fitted correction compare S against R. With `mix` compare C against S. The left side is the candidate. This gives 6 comparisons.

In all 88 tests use a two-sided exact sign test excluding tied groups at 0.05/88, larger win than loss count, positive mean error reduction and positive lower endpoint of a descriptive 20,000-draw paired group bootstrap (seed [451614, zero-based index]). Use the symmetric rule for harm. Report every result and retain overlaps. No claim of equality from a null result.

Require superiority over unadjusted Fisher in S on both optics for a persistent-bias benefit. For evidence beyond the strong controls require gains on the four-state average against all seven controllers on both optics. For switch-sensitive decisions require gains against `persistent` on pooled J/R on both optics plus change AUROC above 0.5 on both, with the latter descriptive. Report C and R costs even if the pooled comparison succeeds. Do not promote the model to deployment or claim robustness absent separate evidence of non-inferiority.

On every group check prefix matching, timing-window image ambiguity, opposite identities, all answers in set, no invalid input, no lost compatible path and no lost correct exit. Report single and double candidates separately. For each of 48 condition × clock cells require no lost groups and simultaneous one-sided 95% binomial upper bound below 1% using 0.05/48 per cell. Report failures as outcomes. Publish code, design, fit and camera/prediction lock before the single scoring pass. This tests a narrow simulation mechanism. No claim of general online calibration, true occlusion transfer, deployment safety or priority.
