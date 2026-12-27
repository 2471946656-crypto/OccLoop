# B17 frozen protocol

Full dual RGB, no per-object prompts, supplied count, calibration or lane coordinates at inference. Predict both sets of centers and a partial one-to-one correspondence, including missing and new parts. Synthetic point and identity supervision. 170000 train 1800, 172000 development 300. 173000 (500) held-out mixed sizes, view shifts, 1–4 parts, missing and births. 174000 (500) novel shape and shared distractors. 175000 (500) reserved follow-up. Freeze before test. Same frames and no abstention. Compare neural, memory ablation and development-tuned component plus global assignment rules.

Require all centers within 5 pixels in the top image and exact correspondence with no extra detections. Pair by episode, 10000 bootstrap resamples. Require positive lower 97.5% bounds vs the selected traditional control on both test domains. Report detection-only pass, replacement errors and counts. No claim about real cameras.
