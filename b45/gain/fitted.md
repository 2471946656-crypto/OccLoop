# B45.15d · Fitted parameters before test acquisition

[Plan](https://github.com/2471946656-crypto/OccLoop/blob/a1880fea02de971c77b64d9a6fe35f6242563576/b45/gain/plan.md) · [Code and split lock](https://github.com/2471946656-crypto/OccLoop/tree/4fd2c36f75875de1dd3ba94c8efe438c1da4c9b7/b45/gain) · [Coefficient archive](model.json) · [Training observations](fit/bank) · [Manifest](fit/bound.json)

CPU only. No test images or test scores exist at this commit. Fixed T, R and J groups contributed 13,440 input variants before excluding stress masks and nonresponsive actions. The 7,280 eligible rows come from repeated settings on the 960 development groups. They are not independent observations. The small full selector uses 35 inputs, two intercepts and 70 slopes, on top of the frozen camera and DP stack. Both full-model heads took six Newton updates. Independent reconstruction of features and the six fitted objectives including ablations yielded a maximum absolute gradient below 4.1 × 10⁻¹¹. No parameter or decision thresholds were selected with test information.

`model.json` SHA-256 `5c5cf8b7b8a431f49882c648a9e23e5b4a12c9261fd4c82838870c708ebc0362`. Training manifest SHA-256 `b782f1728048d629fa981dff97dbd42d7a70f95a9c3632a716d0f855ec6ee65d`.
