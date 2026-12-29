# B45.15g · Frozen code and cohort

[Registered analysis](https://github.com/2471946656-crypto/OccLoop/blob/fb2e2c15c1cedb82c3801ca73bf42f06f65437ef/b45/turncount/plan.md). This commit precedes any scheduled test rendering and binds all methods and group IDs. No parameter fitting.

- [Design](design.npz) SHA-256 `d48e08af2fa8ebed09457a91a9b2074b1c3fa9e1585506a595980941b91d0611`. Ten laws, 640 disjoint groups each, identical 576 releases per law for all methods. [Generation](../../b4515g_bank.py) checks the IDs against seventeen earlier design files. The W parameters are rotation radius, phase, tangential speed, sign, first and second turn centers, ramp half-width, two center coordinates and two drift components.
- [Interval rule](../../b4515g_policy.py) tests 2 constant-sign patterns, 12 more with one change and 30 more with two changes, and an unrestricted interval. The shorter post-entry control allows one change over three steps. Displacement can be zero. No conditioning on which family or fault is present.
- [Eight engineering tests](../../test_b4515g.py) passed using fixtures outside the evaluation seed range, synthetic signs, 600 bounded variable-time reversals and synthetic targets. All earlier estimators and the original paths are unchanged.
- Expected 80 sensor shards, 276,480 source images, 66,560 packets and 14,776,320 conditional choices. For each packet there is still only one query. Separate branches for the two possible replies permit analytical integration, with no repeated observation or label access in inference.
- [Score](../../b4515g_score.py) uses the registered 16 group-level paired tests and 56 numerical safeguards. Wrong advice, missing compatible motion support and physical exclusion are separately counted. The ten-family tail is .005 per law.
