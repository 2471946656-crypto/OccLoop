# B45.15j · Can a single prefix suppress pairwise offsets?

[Motivation](https://github.com/2471946656-crypto/OccLoop/tree/19e8962844bd0a4a45ab5ce86632f4807c4f49a7/b45/onset). In the preceding study the paired model ordered all 648 normal-imaging held-out pairs correctly but only 239 pairs straddled its cutoff. Pure ranking ignores any offset shared by both members of the pair. Register the next study before measuring new features or rendering any new evaluation images. Keep the old negative result.

## Populations and isolation

Use **only** the already public 320 B45.15i development groups to fit new parameters. Retain the same labels E (early) and D (late), based on the simulator. Generate a separate, uniform-weight companion of the entry exposure for those histories with the same camera parameters, trajectory, noise and total dose. No evaluation image from that or any other study may enter training.

Generate 720 fresh groups starting at 1463300000 + 100 × block with a within-block permutation of 0 through 19. Check exclusion against the twenty historical designs. Preselect the same 18 of 20 per block for every method, giving 648 released groups. Use B45.15i's matched-position F and D on both the normal and transfer optics (FD and T). The latter modifies edge profile, gain range, stripe amplitude and noise without retraining. Check identical positions at the first five central instants, identical full exposures for the first four, and entry pixel differences. Do not infer external transfer. Each group spans both optics, two timing conditions, two opposite worlds per condition, and all counterfactual times. Count a group only once per contrast.

Keep the previous V003 cameras, three possible schedules, nine pairs including three supplements, the same single matched status address on the selected clock, accurate execution and accurate status. Score 5% independent status inversion by integration as a secondary check. Only the first five stereo pairs may affect each scheduling action. Keep the 111 frozen downstream strategies, the original physical candidate set, all conditional decisions and the condition-informed timing oracle for diagnosis. A separate uniform-weight pair replaces the entry pair for scheduling diagnostics only. Do not expose either scheduler to both versions. Do not use the uniform diagnostics to claim end-to-end performance under a different decoder.

## Three interventions

**Anchor the paired objective.** Standardize the feature columns as in B45.15i on development data. For each matched pair of rows e,d use difference $a=d-e$ and midpoint $b=(d+e)/2$. Minimize

$$
\frac1{320}\sum_g \left[\log(1+\exp(-a_g^\top w))+\tfrac12(b_g^\top w)^2\right]+0.025\lVert w\rVert^2.
$$

The quadratic term penalizes the variance of pair midpoints, since their global mean is zero. It does not require a second world at inference. Test the original eight history-aligned classical moments, eight new edge readings alone, and the union. For each use the anchored fit, unanchored pair ranking, point logistic and the same shrinkage Fisher discriminant as last time. Retain all old frozen controls, including the calibrated history-aligned learned meter. No tuning the coefficients of the loss.

**Estimate angular motion from silhouette edges.** The two unmarked workpieces are known circular discs of radius .070. Use measured entry centers as initial values, never true centers. In each calibrated view map a local pixel patch into the work plane and assign pixels by nearest initial center. Estimate brightness from the interior. Test both a camera-wide gain and a first-order per-disc shading correction regularized toward that gain. Fit the center for four linear transition spans (1.0, 1.3, 1.6 and 1.9 times the local pixel scale) for each gain type, using a robust four-step Gauss–Newton update. Convert the signed axial angle difference between views into a rate using command polarity and the 0.375 exposure-centroid separation factor. Clip the rate to [−2,2] before aligning to the fitted trend of the first four exposures. No access to shutter taps, true pose, analytic sensor noise or condition. This physics prior is available to all of the new controls. It is specific to the shapes and camera model.

**Equal-dose diagnostic.** In addition to the frozen anchored union evaluated as-is on a flat entry exposure, fit separate flat-input timing controls on the uniform development companions. Include each signed and absolute optical channel, their two 16-channel Fisher discriminants and the corresponding point, paired and anchored models. Select the minimum development timing error among these flat-only strategies. Include the thresholded position extrapolation and both absolute and signed learned angular estimates on flat input. The goal is to distinguish a dependence on asymmetric readout from a failure to recalibrate the compared symmetric sensor. A uniform-frame family does not bound every possible image classifier.

Use the same threshold search, normalization and deterministic tie rules as B45.15i for every score. The best edge-only scalar is chosen among all eight signed channels and their signed median. The stronger selected traditional controller minimizes development timing errors in this order: the original calibrated traditional winner, the selected edge scalar, Fisher on the edges, Fisher on all 16. Ties follow listing order. For flat development break ties in the exact score order locked in code before any fitting. Publish all choices. Hold the plan, code, group IDs and calibration separate from scoring. Publish the locked camera bank and predictions before scoring.

## Primary comparisons

D denotes the at-most-one-turn guarded residual dynamic program `one_guard_dp`. L denotes `one_pair`. The hybrid `one_blind` uses the enhanced learned policy that ignores the available reply. For each row test first FD and then T, using the same groups within each contrast. The candidate is on the left. All rows use D for both sides except where stated.

| Indices | Candidate | Reference |
|---|---|---|
| 1–2 | anchored original 8 | original paired |
| 3–4 | anchored original 8 | original Fisher |
| 5–6 | anchored 16 | paired 16 |
| 7–8 | anchored 16 | anchored original 8 |
| 9–10 | anchored 16 | previous aligned fitted meter |
| 11–12 | anchored 16 | original Fisher |
| 13–14 | anchored 16 | Fisher 16 |
| 15–16 | anchored 16 | point 16 |
| 17–18 | anchored 16 | selected edge scalar |
| 19–20 | anchored 16 | edge Fisher |
| 21–22 | anchored 16 | selected traditional |
| 23–24 | anchored 16 with L | anchored 16 with D |
| 25–26 | anchored 16 with L | selected traditional with one_blind |
| 27–28 | anchored 16 | separately fitted uniform selector, timing error only |
| 29–30 | Fisher 16 | separately fitted uniform selector, timing error only |
| 31–32 | anchored 16 | same anchored 16 on uniform input, timing error only |
| 33–34 | selected edge scalar | previous aligned fitted meter |
| 35–36 | anchored 16 | anchored edge-only model |

Identity comparisons use four equally weighted forced decisions per released group. Timing comparisons use two opportunities per group. Require a positive mean gain, more group wins than losses, a two-sided exact sign p below .05/36 excluding ties and a positive lower endpoint of the descriptive paired group bootstrap (20,000 draws with seed [451604, zero-based contrast index]). Apply the mirror rule to harm. Keep duplicates and adverse findings. Require 1–2 and 5–6 for a consistent midpoint-penalty benefit within the two tested feature sets, 7–8 for additional edge value, 9–22 before claiming superiority over the named alternatives across both optics, 23–24 for a learned decoder benefit, and 27–30 before claiming a timing benefit on both heads versus the specified retrained uniform controls. These are specific comparisons, not universal rankings.

Report full and released counts, missed opportunities, ranking, midpoint spread relative to mean separation, recovered identities and remaining dual candidates. Check every nominal and mistimed pair for exact observational equality with opposite truth, and every well-timed pair for a pixel change. Require no out-of-set answer, invalid input, lost compatible path, removed correct exit or missing decision. Require simultaneous one-sided 95% binomial upper bounds below 1% for group failures in each of 12 condition-clock cells (.05/12). Preserve all originals. No operational replacement, real sensor validation or originality claim.
