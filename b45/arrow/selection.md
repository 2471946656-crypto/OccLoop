# B45.14 | Development freeze and interpretation of ties

The [registered scoring program](https://github.com/2471946656-crypto/OccLoop/tree/8b0137d937992b964a1883a2f0ff9ab5bf97bfce) was used unchanged. These are development results. At this freeze no test groups have been rendered. Do not reuse calibration counts as held-out performance.

The ramp arm supplied 2,240 training packets including 20,160 per-shot angular targets. It yielded 1,582 informative packets and 2,814 pairs of paths. Development selection used 1,120 other packets. Both the 58-weight linear path model and its nonlinear alternative made zero selection errors. The fixed first-minimum rule selected the linear model. There are also 72 fitted direction coefficients. The deletion ablation independently selected the linear model.

The conventional search examined 882 candidates. Allowing the same learned angular measurement added 110. There were 32 tied conventional winners and 28 tied additional winners. The prespecified first minimum selects the **same** conventional square-root-intensity meter in both DP searches. Thus these two registered contrasts are redundant. They cannot count as independent evidence or by themselves isolate the learned path score.

To make this explicit, before creating the test banks we freeze an additional audit. Preserve both primary contrasts and all five thresholds. On ramp images, also report the first tied DP explicitly using the fitted angular meter, every tied configuration and the majority vote within each of the conventional and fitted sets. Resolve a tied vote by the respective first winner. The first fitted DP differs from the first conventional DP only in its input meter. None of these audit outcomes may be used to choose a new DP or ranker. Do not claim that learning the path score helped if the first fitted DP or the fixed conventional vote is at least as accurate on the mirror endpoint.

[Model and development counts](model.json) · [Frozen tie order](ties.json) · [Audit code](../../b4514_ties.py)
