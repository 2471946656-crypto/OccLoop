# How close is the exact threshold to a known mean-chord inequality?

This is a check on the scope of the [B45.8 claim](noise/proof.md). The regular polygon and its trigonometric constant have a close precedent. [Exner, Harrell and Loss, Theorem 2.2](https://arxiv.org/pdf/math-ph/0508060#page=4) prove a sharp mean-square chord inequality for closed curves parameterized by arc length. We can use their Fourier multiplier argument with time in place of arc length. We spell this out because the admissible objects need not have constant speed and the loop can retrace itself.

## A short argument for two exact physical explanations

Consider two admissible histories with the same **exact** endpoint sets and different identity maps over a time span $\Delta>0$. Index their paths by the common entrance slots. Compose the first entrance-to-exit map with the inverse of the second, obtaining a permutation of entrance slots. Take any nontrivial cycle of length $k$.

Start at an entrance slot. Follow its first path forward and the second path at the same exit backward. This reaches the next entrance in the cycle. Continue for all $k$ slots. The concatenation $\gamma$ is absolutely continuous and periodic with period $P=2k\Delta$, with speed at most $V$ almost everywhere. At times $t$ and $t+2\Delta$ one sees two distinct centers of the same history at the same physical time. This holds on the backward pieces too. Their distance is at least $D$.

Write $\gamma(t)=\sum_j a_j e^{2\pi i jt/P}$. Parseval and $|\sin(j\pi/k)|\le |j|\sin(\pi/k)$ give

$$
\begin{aligned}
D^2 &\le \frac1P\int_0^P\|\gamma(t+2\Delta)-\gamma(t)\|^2\,dt\\
&=4\sum_j\sin^2(j\pi/k)\|a_j\|^2\\
&\le \left(\frac{P\sin(\pi/k)}{\pi}\right)^2\frac1P\int_0^P\|\gamma'(t)\|^2\,dt\\
&\le \left(\frac{2k\Delta\sin(\pi/k)}{\pi}\right)^2 V^2.
\end{aligned}
$$

Thus **two explanations force** $V\Delta\ge c_kD\ge c_nD$ where $c_k=\pi/(2k\sin(\pi/k))$. The last comparison follows from monotonicity of $x/\sin x$ on $(0,\pi/2]$. Opposite rotations of a regular $n$-gon attain equality. This gives the exact threshold for uniqueness among physically feasible explanations when observations have no localization error.

## What remains to review

* A lower-cost competing assignment can be physically impossible. The loop proof needs two admissible histories. A second assignment alone supplies no backward path with the same speed and clearance bounds. This argument therefore leaves open which cost function recovers the physical assignment and by what margin.
* With noisy measurements the true endpoints of different histories can differ even when their measured sets agree. The same concatenation could jump at the joins. Dividing by a mean speed or assuming unit speed for every part does not fix this issue.
* The [measured-cost argument](noise/proof.md) starts with a single admissible history and compares it with **every** different bijection. It includes adversarial per-center errors at both ends and gives a quantitative cost gap. The corresponding [schedule results](clock/proof.md) also rely on explicit assumptions about timing, missing frames and substitutions.

These distinctions limit the proposed contribution to specific statements whose priority still needs independent review. The relation to mean chords was identified while reviewing the results. The regular-polygon extremizer, Fourier diagonalization, matching algorithm, redundant voting and interval-cover rules should not be presented as inventions of this project.

[Other related work](related.md) · [Project summary](paper.md)
