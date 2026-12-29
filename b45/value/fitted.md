# B45.15e · Fitted rule before evaluation acquisition

[Registration](https://github.com/2471946656-crypto/OccLoop/blob/6faa4a9e6385a96acdba7df34dc4b1ebd15878c5/b45/value/plan.md) · [Locked code and grid](https://github.com/2471946656-crypto/OccLoop/tree/ee755b4690a0f2191451daec6919efc96f0fed85/b45/value) · [Frozen coefficients](model.json) · [Prior development data](../gain/fit)

Only B45.15d development examples with two physical exits and positive weight were included. There were 7,040 T, 605 R and 370 J input variants from the 960 available carrier groups. These 8,015 variants are dependent within groups. The concentration of ambiguous inputs in T matters for interpretation. Both full and static fits use the identical examples. No new test group has been rendered at this commit.

SHA-256 of the coefficient file is `fbfd9f987d9a1935bf8b73b24fc514e2d60d569356cd3eaabc60c1b9c6bfddbd`. Independent feature and objective reconstruction using the earlier NumPy audit gave the same counts and a maximum absolute gradient below 1.1 × 10⁻¹³ for the four fitted logistic objectives. No validation or test thresholds were selected.
