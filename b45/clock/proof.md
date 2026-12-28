# How much timing information suffices?

Assume the bounded-error point model and the sharp travel limit in [B45.8](../noise/proof.md). A hardware clock, trigger or other independent source may report information **before** choosing the schedule. It conveys nothing about the motion or identity. Only the two boundary times are exact. The actual times of the nominal interior shutters are all shifted earlier by the same unknown nonnegative lag $d\in[l,u]$, fixed within a record. They remain ordered strictly between the two boundaries for every possible $d$. Position errors are measured against the positions at the actual times. The image arrays do not carry more precise timestamps. The usual marked losses and unmarked replacements affect positions only.

## 1. One prescheduled choice

Let $T$ be the duration, with entrance at zero, and $\tau=B/V$ the strict duration threshold from the noisy-position theorem. This notation presumes a positive travel limit and speed. Zero speed with positive limit needs only the boundaries. At or above the critical error, the stationary obstruction applies.

If $T<\tau$, use the endpoints directly. Otherwise let $0=t_0<t_1<\cdots<t_m<t_{m+1}=T$ be the chosen nominal times and $r=1+h+2b$. For a fixed $d$ the earlier theorem applies to the actual times. A policy must satisfy it for every possible $d$. For every proper gap the maximum duration is

* $t_j-l$ for entrance to interior $j$,
* $t_j-t_i$ for interior $i$ to interior $j$,
* $T-t_i+u$ for interior $i$ to exit.

The maximum is attained at an admissible clock value. If any pair separated by at most $r$ index steps violates the strict time inequality, fix that lag in both rival histories of the earlier construction. The clock tells them apart no better than the measured sets do. Conversely the entire interleaved matching and voting procedure is independent of the true duration of a valid hop. A physical consistency check may use the largest possible hop duration. Thus the criterion is necessary and sufficient for uniform recovery over the stated class.

The durations above are exactly the differences of the virtual list
$$
0,\quad t_1-l,\ldots,t_m-l,\quad T+u-l .
$$
Its full length overestimates $T$, which explains the separate direct comparison. Once the endpoints alone are insufficient, the full span also violates the threshold in the virtual list and nothing changes. Remove from the grid all candidates at or before $u$. The open-interval greedy procedure gives a minimum uniform schedule on the remaining grid. The program checks the ordering and never substitutes virtual time for the actual motion in scoring.

## 2. Fewest clock messages for a fixed shutter budget

A message chooses one precomputed schedule and comes from a noisy estimate $y$ with $|y-d|\le\eta$. All choices and intervals are public. For one candidate with $m\ge r$, first test all pairs of interior times up to $r$ indices apart. These gaps are independent of $d$. If they qualify, the remaining conditions on the true lag reduce to the open interval

$$
A<d<C,\qquad A=t_r-\tau,\qquad C=\min(t_1,t_{m-r+1}-T+\tau).
$$

The first chosen sample must remain after the entrance. This explains the $t_1$ term. The earliest interior point within $r$ steps of exit is $t_{m-r+1}$. With $m<r$ the full span is exposed and cannot qualify. Enumerating all candidate subsets up to the budget gives all validity intervals. The reference code targets small grids. This enumeration cost is separate from the linear-time single-schedule scan.

Condition on the estimate. Its possible true lags are the closed interval $[l,u]\cap[y-\eta,y+\eta]$. For this entire set to lie inside $(A,C)$ the lower constraint on $y$ is vacuous if $A<l$, and otherwise $y>A+\eta$. The upper constraint is vacuous if $C>u$, and otherwise $y<C-\eta$. Discard empty intervals. A controller that succeeds for every possible estimate is exactly a cover of the closed interval $[l-\eta,u+\eta]$ by these open estimate intervals.

Start at the left endpoint and choose among intervals containing that point the one extending furthest right. Its right endpoint is open, so it must itself be covered next unless already beyond the target. Repeating gives the smallest number of schedules. An optimal completion must cover the current first uncovered point, and replacing that interval by the greedy one preserves the previously covered prefix and never shortens the extension. If no interval contains the point, no allowed controller can meet the requirement. Split overlapping neighbors at an interior point of their overlap. For $M$ distinct messages the minimum fixed number of bits is $\lceil\log_2 M\rceil$. The bit count measures extra clock information given all shared assumptions and the codebook. It excludes the cost of acquiring a valid clock estimate.

## 3. A threshold that can be checked by hand

Use $T=2$, grid step 0.1, $r=3$, $n=3$, $D=0.38$, $V=0.16$, $\varepsilon=0.020$. Then $\tau\approx1.1855769349763743$. With three interiors every selected interior time must lie strictly between $T+u-\tau$ and $l+\tau$. With $[l,u]=[0.30,0.45]$ only 1.3 and 1.4 are in that interval. No single three-shot schedule works. Four do, as seen in [schedules.json](schedules.json).

With estimate error at most 0.030, transmit whether $y\le0.35$. If yes, $d\in[0.30,0.38]$ and 1.2, 1.3, 1.4 work. Otherwise $d\in[0.32,0.45]$ and 1.3, 1.4, 1.5 work. Both choices have worst gap 1.18. The same split works whenever $\eta<\tau-1.15$. At equality, $y=0.35$ allows both $d=0.35\pm(\tau-1.15)$. The required open interval becomes $(1.2,1.5)$ and only two interior grid times remain. More bits about that **same estimate** cannot help. A more accurate sensor, a different grid or more exposures could change the result.

This conclusion does not infer a clock bit from the camera images and does not cover per-frame jitter or drift, variable transport delay, inaccurate boundary times, dependence on image-guided feedback, or a timer that reports the lag only after the schedule is chosen.
