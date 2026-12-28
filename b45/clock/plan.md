# B45.10 | How much clock information avoids extra shutters?

The B45.9 delayed failures are known. This stage is a targeted intervention on exactly those records plus a new delayed elliptical cohort. The time-grid calculations below were derived before this plan, with no new camera exposures yet. Report any failure within assumptions. No automatic inference of true lag from pixels is claimed.

## Timing uncertainty and a possible one-bit control

Use the B45.8 bounded-error model including at most one arbitrary interior replacement. The two boundary timestamps remain exact at 0 and 2. For each carrier all received interior sets actually come from the nominal time minus the same d. The sampling time order must remain strictly increasing under every admissible d. The entire lag set is external information. The policy never sees actual d or its precise estimate.

For a pre-fixed schedule test the B45.8 duration condition on every span of at most three index steps, taking the worst duration over the clock interval. A violation at either end of the interval should yield an ambiguity at that lag. Find a minimum schedule from only the grid and these limits. With D=0.38, V=0.16, ε=0.020 and step 0.1, compare the following budgets.

* Assume no lag, the existing three nominal interior slots 9, 10, 11.
* Only a maximum, 0 ≤ d ≤ 0.45, predicted to need six slots.
* A narrower envelope, 0.30 ≤ d ≤ 0.45, predicted to need four.
* An external one-bit clock reading. The estimate differs from d by at most 0.030. Report low when the estimate is at most 0.35, high otherwise. The certified lag sets are [0.30,0.38] and [0.32,0.45]. Predict schedules 12,13,14 and 13,14,15 respectively. Apply both signs of the full estimation error and zero. This is simulated extra information about the sensor, generated from d for scoring, not an image-only result.

Derive the minimum number of distinct schedule messages for the three-exposure budget by covering the continuous lag interval. Verify the critical estimation tolerance near 0.03558. Compare the schedule solver to enumeration, paying attention to the strict boundary. Demonstrate how numerical comparison near equality is handled.

## Data and metrics

1. Reuse B45.9 U and its exact 216/240 release mask. Preserve its images and pixel measurements at covered times. Render the additional four interior ticks using the same camera, exposure convention, drift model and fault transform. Check every exposed single-frame fault position and the clean record. The selected timing and fault opportunities change across schedules. Do not claim 60 matched recoveries on unchanged inputs.
2. Create 240 unseen delayed B45.9 E motion carriers with independent seeds and a preassigned 18/20 release mask. Delay is independently uniform on [0.30,0.45]. Each schedule uses the same camera, shape and common pixel variants at shared times. Report both full and released counts. No rerolls of carriers.
3. Compare the number of carriers with any wrong or missing conditional answer across all clean and faulty slots for each timing information level. Count measurement and timing premise violations. Report both extremes and the central clock error separately. Keep paired groups together. Include trimmed DP on the exact same three images and information under each one-bit choice. Give it both nominal times and the midpoints of the possible acquisition times as two fixed comparisons. No learned or statistical superiority claim.
4. Any wrong or missing result within the modeled bounds at a guaranteed schedule invalidates the corresponding implementation or derivation. Retain all raw images, computed decisions, masks and verification evidence. No claims about obtaining the clock bit in an actual camera.
