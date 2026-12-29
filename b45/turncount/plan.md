# B45.15g · Can an unknown turn time prevent confident identity mistakes?

[Prior observation](https://github.com/2471946656-crypto/OccLoop/tree/6b63e2367b3538a1c0cd01849e82df97ab3d95aa/b45/speed). Assuming a constant rate on both sides of entry helped one special motion family. It also gave wrong advice on 39 released groups, including seven where the two motion laws agreed on the wrong exit. Test whether an interval constraint on **how often the relative angle reverses** provides safe and useful evidence without fixing the moment or magnitude of a reversal.

## Decision inputs and variants

Use B45.15f's fixed anonymous path screen, per-center position error 0.020, angular bound 1.70 rad/s, step unwrapping check, times, prefix and angular half-widths, with numerical tolerance 1e-9. No new hard exclusions. For each originally surviving path obtain the eight phase intervals after omitting that path's one suspect interior measurement. No law, true slot, identity, generator variables, world, mask, group, response or release flag enters the angular calculation.

For any signs assigned to the seven successive steps, allow any nonnegative displacement up to 1.70 times the elapsed time on a positive step and any nonpositive displacement down to minus this bound on a negative step. Propagate the entire interval by the allowed displacement, intersect with the next measured phase interval and require nonemptiness. Zero motion is allowed under both signs. Accept a path if at least one allowed sequence works. Use these rules:

1. `zero`. Constant sign, variable magnitude.
2. `one`. At most one sign change anywhere. **Primary**.
3. `two`. At most two sign changes.
4. `free`. Any number of changes, same angular speed bound.
5. `post`. At most one change only from entry on, retaining the common prefix and safety checks of the screen.
6. `agree`. Use the B45.15f union suggestion only when `one` recommends the same exit.

Only a single supported exit on an originally two-exit packet can override the forced decision. Otherwise use the parent. Never remove a physical candidate. Cross each of these six rules with `pair`, `local`, `guard_dp`, `anchor`, `peak`, `dp32`, `blind` and `ignore`. Retain all 63 B45.15f methods unmodified. No fitting or tuning. All 111 share the same nominal observations and locked decisions at the two possible values of the **one** reply.

The principal mechanistic prediction is conditional. With valid angular error bounds and a true connector that changes angular direction at most once, a physically retained true path should pass `one` on a safe input. Sampling a single monotone leg and an opposite leg can produce at most one sign change even when the extremum is between observations. This does not establish how often the false exit can be rejected, whether the model beats a similarly enhanced DP, or what happens outside the assumption. Check support of the actual true paths and the separate risk of a wrong forced recommendation.

## Fresh test, no reuse

- Publish this plan, then lock test seeds, code and engineering tests before rendering. Publish lossless sensor shards and both conditional decisions before scoring. No previous test packets will be used for fitting or selection. Only engineering fixtures and the existing frozen estimators are allowed before this test.
- 640 new groups each of T, Q, R, J, L, B, U, S, X and W. Exclude earlier IDs. Common release list for all methods, 18 of every 20 groups. B45.15f V003 stereo images with the same exposure, camera and reply process. Nine pairs per packet including three supplementary pairs. Exactly one shutter-status address shared by all policies at the earliest maximum absolute fitted post-entry rate. Independent symmetric reply error .05 integrated exactly. Also evaluate 0, 1, 10, 25 and 50 percent without changing policies.
- The nine prior families are unmodified. W is a new deliberate two-turn stress test. Two identical discs have center drift as in R, radius of rotation uniform in [.090,.105], tangential speed uniform in [.136,.150], starting direction random. Use equal-speed smooth reversal ramps with half-width .04, centered independently in [.10,.70] and [1.00,1.70] s. These disjoint turns violate the primary single-turn premise but preserve the physical speed and separation bounds. Do not give the number of reversals to any policy.
- T/Q each have two worlds and 16 actual shutter masks. Other families have one world and five masks. Use one unit per packet for raw strata. For merged endpoints, use B45.15f weights of 72 per group with equal mass across available 0/1/2 reversal counts in T/Q and 0/1 elsewhere. All masks within a given count have equal weight, as do all worlds. Triple and quadruple reversals are stress reports only. L1 is L with one shutter reversal. JBS combines the three families with wrong advice in B45.15f. QL is the previous transfer endpoint. W stands alone. Also report TRUX and every raw stratum before and after release.

## Registered comparisons

In order, on the released list:

1. L1, `one_pair` versus `pair` and `one_local` versus `local`.
2. L1, `one_pair` versus `free_pair`, then versus `post_pair`.
3. JBS, `one_pair` versus `either_pair` and `one_local` versus `either_local`.
4. QL, `one_pair` versus `pair`, `one_local`, `one_guard_dp`, `one_anchor`, `one_peak`, `one_dp32` and `one_blind`.
5. W, `two_pair` versus `one_pair`, `two_local` versus `one_local` and `one_pair` versus `pair`.

These are sixteen two-sided paired checks. Require an error decrease, more group wins, exact sign test p < .05/16 on non-ties and positive lower endpoint of the descriptive paired 95% bootstrap interval. Resample whole groups within family 20,000 times, NumPy seed [451574, comparison index starting at zero]. The sign test is about frequency, not effect size. The W comparisons diagnose failure under violated assumptions. Do not select the primary policy by looking at the W answers.

Require tests 1–2 and 5–6 for useful correction across the previously helpful and harmful conditions. Require tests 3–4 to attribute L1 benefit to the turn constraint and history beyond the controls. Require tests 8–13 for learned superiority over matched comparators. Do not promote `one_pair` unless tests 1–13 and 16 pass with all protections below.

- Both `one_pair` and `one_local` may add at most .10 percentage points versus their corresponding unmodified parent in each normal and single-reversal stratum and the two double-reversal strata. Further compare `one_pair` against `ignore` in all normal strata and against `anchor` on T/Q double reversal with the same bound.
- Report safety separately from decision accuracy. Require zero wrong `one` advice on released inputs including W, no lost true identity, no discarded compatible path, no invalid or absent decision and a simultaneous one-sided 95% binomial upper limit below 1% for group loss in each family (tail .05/10). Count a group once on any failure across worlds or masks. Report wrong advice and any unsupported known true paths by family, including W and unreleased controls, irrespective of the outcome.
- All results, including adverse and null outcomes, will be retained. This is local simulation with shared fitted addressing. No new network, device or paid resource.
