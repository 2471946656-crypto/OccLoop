# B45.7 | A physical shutter bound on finite-exposure dual-camera images

Independent synthetic carriers, generated after the clearance proof. Freeze code and masks before scoring. The test measures a sufficient physical condition, actual errors, and the number of decisions made. It is not a new learned model or a deployment trial.

## Shared inputs and budgets

Three identical unmarked workpieces on the V003 projection planes. Horizon 1.8, grid step 0.1, trusted entrance and exit. Declared spacing 0.38, speed limit 0.16, localization allowance 0.020, at most one unflagged interior whole-set replacement. The conservative clearance schedule from [B45.6](../clearance/README.md) asks for ticks 8, 9 and 10. At the same three-shot budget compare 4, 9 and 14. Both have the same outside observations. The half-spacing and endpoint-only bounds would require six and five shots for their respective uniform conditions. This compares sufficient rules, not success thresholds on a particular object.

Use 12 independent blocks of 20 carriers per family and release 18 from each block by a seed permutation fixed before rendering. No retries, score-based exclusions, or post-selection. Paired counterfactuals and different faulty positions share a mask. Use the same illuminations and detector pipeline for paired histories at a given timestamp. Two cameras, three exposure samples, sensor noise, pose and shape variation, small drift, threshold and stereo component fusion. The recorded physical positions, ordering, drift and intervention information are unavailable to the decoder. Ground truth is expressed in detected boundary slot order. Count missing decisions explicitly and as failures at fixed coverage.

## Exact two-shot obstruction

X has two histories of equal weight. A regular triangle rotates through +60 or −60 degrees, stationary near the boundaries. Each sign is within the declared speed and clearance. At the first interior slot show the positive history for both and at the last show the negative for both. Each truth incurs one replacement. Check that the resulting two interior pairs plus both boundaries are byte-identical, including finite exposures. Their required exit permutations must differ. A deterministic rule using these inputs has at least one error per pair. Add the middle frame of the true history and rerun every method. Check the same construction for the alternative schedule. This comparison deliberately changes budget.

## Transfer and stress

R is circular motion near the speed cap. I uses three unequal radii with independent sinusoidal angular perturbations, variable speed and no rigid body assumption. Both satisfy the stated physical bounds analytically. Evaluate clean, a single object replaced by a spurious part, and a whole-frame angular offset. Enumerate each possible faulty interior position independently. Also replay R with time-dependent global calibration rotation that is deliberately outside the localization allowance. Count violations using actual centers in the evaluator. This stress is a falsification of practical robustness, not a test within the theorem.

## Baselines and claims

Use ordinary minimum squared displacement, time-aware second-order dynamic programming, best one-frame deletion for integrated squared speed and for second-order DP, and three disjoint one-interior chains. For fixed-coverage comparisons take the exact majority exit permutation and fall back to the trimmed second-order DP on a tie or missing input. Separately run the conditional bound checker without fallback at the prespecified times. If the upper bound, minimum spacing and localization requirements are actually met and there is at most one fault, any failure to recover the truth with this checker at the planned times is a counterexample. Publish all failures. The physical conditions and measurement errors are evaluator controls, never used for release.

Report disagreements at fixed budget, any error over the three fault sites, and error and coverage for the conditional checker. The primary empirical comparison is majority with fallback versus trimmed second-order DP on R and I for the two single-fault types at times 8, 9 and 10. Use four two-sided exact paired sign tests on any-error carrier outcomes with Holm correction. A practical superiority claim would require fewer vulnerable carriers in all four comparisons after correction and no additional clean failures. Other comparisons are descriptive. Preserve all original simulated paired pixels, extracted positions, schedules, decisions and the unfiltered counts.
