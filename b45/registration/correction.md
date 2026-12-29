# Correction before fitting or evaluation

[Original registration](plan.md) · [Original code and IDs](https://github.com/2471946656-crypto/OccLoop/tree/d88a2eed3bfc401972d8b0eff1021ad7c1ae1285/b45/registration) · [E versus F](../onset/method.md)

The first development run stopped on `assert_array_equal` before fitting a parameter or writing a calibration file. I incorrectly assumed the original development E and D histories have identical first four exposures. I checked all eight archived development shards. All 320 pairs have different pixels before entry. Their angular rates agree, but E has a phase lead of $0.017u$ relative to D. Only the **evaluation** F/D construction compensates the phase. No evaluation images have been acquired. The design is unchanged.

Use both development histories symmetrically, with a total weight of 1/320 per independent group in the residual second moment. The corrected estimator for that moment is

$$
M=\frac1{320}\sum_{i=1}^{320}\frac{r_{i,E}r_{i,E}^\top+r_{i,D}r_{i,D}^\top}{2}.
$$

If the original equality assumption were true, this would give the identical estimator. No labels are needed to compute this average. No fit, prior, regularizer, sensor law, evaluation split, threshold or comparison was chosen from outcome data. Keep the failed assertion in the history. An additional test verifies invariance of this step to swapping the two phases and explicitly checks actual development images. The equal-history check still applies to F/D in the separate evaluation.
