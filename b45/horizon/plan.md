# B45.9 | Fresh two-unit horizon on the same dual-camera geometry

Follow up the previously computed grid row at duration 2.0 where the new sufficient-and-necessary bound and the old sufficient condition differ. B45.7 was examined before this follow-up. This choice of duration is deliberate, not a random operating condition. New seeds and masks, no retraining. Freeze code before generating the new images.

## Prespecified comparisons

Use n=3, D=0.38, V=0.16, ε=0.020, time grid 0 to 2.0 in steps of 0.1. Two reliable boundaries, up to one unknown interior replacement. The B45.8 minimum schedule is [9,10,11]. Compare [5,10,15] at the same budget. The old B45.6 sufficient condition gives [8,9,10,18,19]. Compare it descriptively, disclosing the extra cost. All use the same exterior images, masks and sensor realizations at shared times.

Evaluate fresh constant rotation C near the speed limit and a deforming triangle E with independent angular perturbations on elliptical trajectories. Each has 12 blocks of 20 carriers, 18 released per block via a seeded permutation. Reuse the two 120×160 V003 views, changing shape, exposure, specularity, localization and noise with the carrier. Add a paired stress U on C with a systematic timing delay outside the intended sensor model. Do not use stress data for tuning. Score both release and full sets. No outcome-dependent retries or sample exclusions.

Evaluate the clean case and a coherent angular replacement at each paid interior position, one at a time. The fixed-budget primary observation is whether the **entire group** ever fails on a carrier across the clean and single-fault variants. Report complete predictions on both three-shot schedules from untrimmed matching, acceleration DP, trimmed speed, trimmed acceleration DP and chain majority with fallback as in B45.7. Report the conditional no-fallback method separately. Compare against the old five-shot conditional decoder using worst-over-sites counts and raw denominators. It has two more possible fault sites. Fewer shots means fewer interior samples at a fixed horizon, not lower measured latency.

## Rejection and controls

1. The mathematical prediction is zero incorrect or missing conditional answers on cases meeting the physical and measurement assumptions when using the new three-shot schedule. Reconstruct those assumptions only for scoring. Preserve any failures and inspect every violated premise.
2. The practical question is how many groups receive correct answers with the three and five shot schedules, including when the assumptions fail. Report identities and any-error groups for C, E and U separately. If the new schedule has even one more vulnerable released group than the five-shot schedule in either C or E, do not recommend it as a drop-in substitute. Any tie is descriptive, not an equivalence test.
3. On C and E separately, compare majority with fallback at the new and evenly spaced times using two-sided paired exact sign tests with Holm adjustment across the two motion families. Compare against trimmed DP at the same new times with a second family of two tests. The aliasing stress is intentional. The software must not claim timing superiority on both motions unless both differences are positive and survive correction. No neural claim.
4. Record all time stamps so the sensor budget is auditable. Re-render the pixels, independently verify physical limits and reference assignments, and replay the controls. Preserve all original camera data and all negative outcomes on GitHub.
