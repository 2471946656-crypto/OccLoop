# B45.15i · Does entry blur still help after calibrating the baselines and removing position cues?

[Trigger](https://github.com/2471946656-crypto/OccLoop/tree/e8ddda39454947cda495051e0606a7656b35d964/b45/sampling). The previous controllers shared a threshold of 0.40 rad/s even though their measurement scales differ. The stationary case also deviates slightly from the position predicted by its earlier constant velocity. Do the results survive stronger calibration and removal of this shortcut? Test one lightweight learned scheduling head and separate acquisition, decoding and retention.

## Split, nuisance and causal inputs

Reserve 320 new groups for calibration (IDs 1462000000 + block × 100 + a permutation of 0 through 19) and 720 more for evaluation (start 1462200000). Reject any overlap with earlier designs. Calibration uses the normal E and D prefixes only. No exit, held-out timing reward, matched F, transfer images or later observations enter training. Publish this plan, then code and IDs, then the calibrated parameters and development evidence, then raw evaluation data with all conditional predictions before scoring. Do not select using evaluation outcomes. Use the first complete run.

Every evaluation group has E, F, D, Z under normal imaging and F, D under the B45.14 transfer imaging model (FT, DT). All variants within a group share nuisance draws and count as a single statistical unit. Select the same 18 per 20 at random before rendering (648 groups). Reuse the B45.15h V003 geometry, two opposite worlds, exactly one replacement at .75 or 1.25 s, correct asymmetric exposures, nominal N, early A and late B, one matched status address per chosen schedule, nine stereo pairs including three supplements, and 111 frozen decoders. The primary reply is truthful. Integrate 5% independent report inversion as sensitivity only. Never mix future images from the alternative clocks. Cap all interventions at the original decision budget.

**Position control.** Let u denote the pre-entry speed magnitude. Relative to D's linear prefix, the last center of E lags by .017u radians in the handed coordinate after extrapolating the first four observations. F has E's subsequent motion and blurred entry but remove this lag by shifting its common phase by

$$
-u(d+h/2)[1-S((t+.20)/.16)],\quad d=.012,\quad h=.010,
$$

where $S(x)=3x^2-2x^3$ for x clipped to [0,1]. F and D now share the physical centers at all five prefix times and the first four complete exposures. At entry F remains angularly stationary and D rotates. The correction ends before entry and keeps speed and angular speed in bounds. Check the equalities numerically before interpreting the contrast. Z and E must retain their identical prefixes. Transfer changes edge coverage, signal range, stripe amplitude and noise as in `b4514_bank.integrate(transfer=True)`, with the same cameras, widths, timestamps and positioning errors. This is a sensor stress test within the same simulator.

**Flat diagnostic.** Store a paired alternative of the entry stereo pair integrated with uniform weights and equal total dose. Keep the original prefix through −.25, positions, command metadata, nuisance and learned parameters fixed. Apply the ramp-trained schedulers as-is to that prefix. Evaluate scheduling only. This removes signed asymmetric weighting, can leave symmetric motion blur and induces a sensor change. No flat image is supplied alongside the ramp image to any policy. Separately audit sign sensitivity by reversing only the measured entry signs. No decoder change may be inferred from either diagnostic.

## Frozen decision families

Evaluate 14 inherited schedules (learned, N, A, B, eight traditional meters, median and last secant). Add the following independently calibrated scores. Use the same development loss for every threshold. Low scores choose A. Other scores choose B.

1. Absolute entry rate for the learned meter, eight traditional meters, their signed median and last axial secant.
2. Use an ordinary least-squares angular trend from the first four center-line measurements after unwrapping successive axial differences modulo π. Let `b` be its slope, `p` its prediction for time zero, `h0` the measured entry angle, and `g` the sign of b divided by max(|b|,.4), taking a nonnegative sign at zero. Align each of the 11 signed rates by multiplying by g. Include the separate position score `1 + (h0 - p) g / .017`. No late samples, identifiers, camera seeds, labels, query replies, or timing indices go into these scores.
3. Use the eight aligned traditional rates, standardized by pooled development means and population standard deviations (minimum scale 1e−8), for three linear alternatives. Fisher uses the difference of class means premultiplied by the inverse pooled within-class covariance with normalization 1/640 and diagonal addition .10. Point uses regularized logistic loss with equal class frequencies, an unpenalized intercept and penalty .05 times half the squared norm. Paired uses the same penalty and mean logistic loss on each matched D minus E vector, with no intercept. Discard point's intercept when calibrating a common threshold. Use deterministic double precision Newton updates from zero with gradient and loss checks. These are supervised synthetic scheduling labels. Each learned score has eight inference weights plus its fitted cutoff after folding standardization into the coefficients. The head uses no pretrained angular-rate output.
4. For each score, search midpoints between successive distinct development values plus one lower and one upper constant option (one unit beyond the ends). Minimize the number of E and D timing errors, ties by closest to the midpoint of the two class means, then lower threshold. Freeze `absbest` as the lowest development error among the ten absolute traditional estimates (including median and secant). Freeze `classic` as the lowest among the ten absolute and ten aligned traditional estimates, position and Fisher. Break ties by this order and archived meter order. Publish all candidates. Include a condition-aware clock only after prediction as a diagnostic.

## Endpoints and falsification

Define three equally weighted two-condition cohorts ED (normal), FD (aligned prefix positions) and T (FT and DT). Equal mass per world. All primary contrasts use the released groups and accurate status. `dp` below denotes the inherited `one_guard_dp` with an at-most-one-turn preference and guarded residual DP. Keep all physical candidates in place. In each line use the order shown and, within triples, ED, FD and T.

| Indices | Candidate | Comparator | Outcome |
|---|---|---|---|
| 1–2 | old learned / dp, calibrated absolute learned / dp | absbest / dp | ED identity |
| 3–5 | paired / dp | classic / dp | identity |
| 6–8 | paired / dp | Fisher / dp | identity |
| 9–11 | paired / dp | point / dp | identity |
| 12–14 | paired / dp | calibrated absolute learned / dp | identity |
| 15–17 | paired / one_pair | paired / dp | identity |
| 18–19 | paired / dp | position / dp | FD and T identity |
| 20–21 | paired ramp | paired flat | FD and T missed informative opportunities, two per group |
| 22–24 | paired / one_pair | classic / dp | identity |

A contrast passes only for a positive mean reduction, more winning groups, a two-sided exact sign p below .05/24 on non-ties and a positive lower endpoint of a descriptive paired group bootstrap (20,000 replicates, seed [451594, zero-based comparison index]). Publish adverse results and ties. Also report inverse-direction tests with the same two-sided criterion when the sign, mean and interval agree on harm. The sign test targets frequency, the interval describes the mean. ED comparisons 1–2 address scale calibration. Require 3–8 to claim paired scheduling beats the stronger family across all populations, 9–11 for the value of pairing and 15–17 for learned decoding. Use 18–21 for the position and exposure ablations. Require 22–24 for the specific combined comparison, without generalizing beyond those named controls. A win over a calibration champion alone does not imply a win over all individual traditional methods. No operating policy replacement.

Report raw and released E, D, F, Z, FT, DT, ED, FD, T and EZ. Confirm every causal controller respects the E/Z 25% lower bound and the equality of each nominal and mistimed world pair. Verify that correctly timed pairs show pixel differences. Distinguish missed times (one forced identity error per unresolved pair) from errors after a useful exposure. Require no invalid or absent inputs, lost compatible paths, true exits excluded or out-of-set conditional answers and simultaneous one-sided 95% binomial upper bounds below 1% for any world failing in each of the 18 condition-clock cells (.05/18). A failure stops the corresponding claim. Report all failures. No hardware, external data, new paid resources or tuning on the old or new holdouts.
