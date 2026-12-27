# B15.2 follow-up after ceiling on primary and 2 vs 18 errors on stress

Fresh synthetic RGB streams with batch-correlated texture, specular patches, one-pixel misregistration and noise. Train 155000, select on 156000. Evaluate 157000 and stronger shift 158000 once. Compare retrained learned and uniform encoders with original models and a re-tuned rotation-aware classical family including robust aggregation. Measure entry-write necessity by disabling only the learned write gates at inference. Keep all results regardless of sign. Exploratory.
