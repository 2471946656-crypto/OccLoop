# A sharp sampling interval for anonymous points with clearance

[Prespecified claims](plan.md) · [Numerical audits](README.md) · [Implementation](../../b456_clearance.py)

This note gives our derivation. Mathematical validity and priority are separate questions. The accompanying tests cannot prove a universal inequality.

## 1. Physical model and statement

There are $n\ge 2$ absolutely continuous point trajectories in Euclidean space. At almost every time each speed is at most $V$. At **all** times the distance between each pair of distinct centers is at least $D>0$. Simultaneous observations supply exact unordered point sets of constant size. Only the first and last slot correspondence matters. Write

$$
c_k=\frac{\pi}{2k\sin(\pi/k)},\qquad L=V\Delta.
$$

For a time interval of length $\Delta$, let $C$ be the sum of squared displacements of the true pairs. If a different matching of the two sets changes $m$ pairs and has cost $C'$, then

$$
C'-C\ \ge\ m\left(c_nD^2-\frac{L^2}{c_n}\right). \tag{1}
$$

In particular, the minimum-squared-displacement bijection is uniquely correct for $L<c_nD$. Equality at the threshold can produce a tie. No method can guarantee the right answer there over all such motions in dimension at least two. The upper speed may be zero, in which case the motion is stationary.

## 2. Reduction to a cycle

Order both sets by the true identities for the proof only. Split the competing permutation into disjoint cycles. Consider a nontrivial cycle of length $k$ and relabel in cycle order. Normalize time to $[0,1]$ and stack the true positions in $f(s)$. Write $P$ for the cyclic shift taking the last stack $b=f(1)$ to the competing order, and $a=f(0)$. Stack norms below are Euclidean over both indices and coordinates. The cost change on the cycle is

$$
G=\|a-Pb\|^2-\|a-b\|^2=2\,\mathrm{Re}\langle a,(I-P)b\rangle .
$$

Define an action along the true paths

$$
J=\int_0^1\big(\|f'(s)\|^2-c_k^2\|(I-P)f(s)\|^2\big)\,ds
\ \le\ k(L^2-c_k^2D^2).
$$

The upper bound uses exactly $k$ speeds and $k$ separations and includes the two directed differences for a transposition. We establish $J+c_kG\ge 0$ next. It follows that $G\ge k(c_kD^2-L^2/c_k)$. Since $c_k$ decreases as $k$ increases, $c_k\ge c_n$. The expression $cD^2-L^2/c$ increases in $c>0$. Summing over nontrivial cycles gives (1). This argument needs no restriction on acceleration, smooth turns, dimension of the ambient space or separation between different cycles beyond the assumptions given.

## 3. The boundary inequality

Use a unitary discrete Fourier transform along the cycle. Treat each spatial coordinate separately. The constant mode contributes a nonnegative kinetic term and zero cost change. For any nonconstant mode let

$$
\theta=\frac{\ell\pi}{k},\quad 1\le\ell<k,\quad
\lambda=2c_k\sin\theta,\quad q=\lambda/\sin\lambda.
$$

The corresponding eigenvalue of the shift is $e^{2i\theta}$ up to conjugation. Here $\pi/k\le\lambda\le 2c_k\le\pi/2$. For the scalar complex path $u(s)$ in this mode with endpoints $\alpha,\beta$, the action satisfies

$$
\int_0^1(|u'|^2-\lambda^2|u|^2)\,ds
\ \ge\ q\big[\cos\lambda(|\alpha|^2+|\beta|^2)-2\mathrm{Re}(\bar\alpha\beta)\big].
$$

To see this, subtract the function
$u_*(s)=[\alpha\sin(\lambda(1-s))+\beta\sin(\lambda s)]/\sin\lambda$.
The cross term vanishes by integration by parts since $u_*''+\lambda^2u_*=0$ and the residual vanishes at both endpoints. The residual contributes a nonnegative amount by the Dirichlet inequality $\int|w'|^2\ge\pi^2\int|w|^2$, which follows by a sine-series expansion. The remaining boundary term gives the displayed expression.

Adding the mode's contribution to $c_kG$ changes the mixed term inside the square brackets to $-2\mathrm{Re}(\bar\alpha M\beta)$, where

$$
z=c_k/q,\qquad M=1-z+ze^{2i\theta}.
$$

The function $x/\sin x$ increases on $(0,\pi/2]$. Thus $q\ge(\pi/k)/\sin(\pi/k)=2c_k$ and $0<z\le 1/2$. Since $2z\sin\theta=\sin\lambda$,

$$
|M|^2
=1-4z(1-z)\sin^2\theta
\ \le\ 1-4z^2\sin^2\theta
=\cos^2\lambda.
$$

Now $\cos\lambda\ge0$ and $2|\alpha||\beta|\le|\alpha|^2+|\beta|^2$. Each mode therefore contributes a nonnegative amount. This proves the boundary inequality, including $k=2$ where the limiting cosine is zero.

## 4. Sharpness

Place the points on a regular $n$-gon of circumradius $R=D/(2\sin(\pi/n))$. For two points use the endpoints of a diameter. Rotate the whole set through $+\pi/n$ in one experiment and $-\pi/n$ in another. All pair distances are preserved. Each point travels an arc of length $R\pi/n=c_nD$. With enough time each motion obeys the speed limit. The two endpoint sets coincide as unordered sets, but the true permutations differ by one cyclic shift. Both assignments have the same squared cost. The construction is planar and can be embedded in higher dimensions. It applies to point samples without orientation, exposure blur or any other cues. A one-dimensional line with positive separation preserves order and has no such obstruction.

## 5. Multiple shutters and faults

Fix a schedule $t_0<\cdots<t_s$ in advance, including two reliable boundaries. Up to $h$ interior sets may have marked erasures and at most $b$ others may be replaced without notice. Each fault affects at most one timestamp. Put $r=1+h+2b$. Uniform recovery over all the allowed motions and faults is possible **if and only if**

$$
V(t_j-t_i)<c_nD \quad\text{whenever}\quad 1\le j-i\le r. \tag{2}
$$

**Sufficiency is constructive.** Distribute the interior slots in order cyclically among $r$ chains and append both boundary observations to every chain. Any consecutive pair on a chain has index difference at most $r$. Discard the chains containing marked losses. At least $2b+1$ chains remain. At most $b$ of them can contain a replacement. On every other chain (1) gives the correct local maps. Compose maps in order and take a strict majority on the **entire exit permutation**. If there are too few slots to fill the chains then (2) already ensures a direct match between the endpoints. In either case the decoder does not need any intermediate points outside the schedule.

**Necessity.** If (2) fails, pick a violating pair and keep the regular polygon stationary before and after this span. Within it perform the two opposite rotations. Each history is valid and all observations outside its open interior agree. At most $h+2b$ scheduled positions lie inside. Erase at most $h$ of them and split the rest into two parts of size at most $b$. Use the first history on one part and the second on the other. The common observation is consistent with each history under the given budgets. The two endpoint permutations differ. No decoder is guaranteed correct.

**Offline choice from a time grid.** Require at least $r$ selected slots strictly inside each grid interval with $V(t_j-t_i)\ge c_nD$. This also works when one or both grid endpoints are not selected. An under-covered interval extends to enclosing selected endpoints without adding any interior sample. Conversely violating selected endpoints already define an under-covered grid interval. The rightmost greedy cover in [B45.5](../fault/README.md) therefore gives a minimum-cardinality uniform schedule. It requires the grid, $n,V,D,h,b$ only. Online changes to shutter times based on earlier readings are outside the necessity claim.

## 6. Localization error

Suppose a reliable set is in bijection with the actual positions up to per-center Euclidean error $\varepsilon<D/2$. Prepend and append straight segments between the observed and true positions. The minimum separation along the extended path is at least $D-2\varepsilon$ by the triangle inequality. Allocate fractions of a unit time proportional to $\varepsilon,L,\varepsilon$ to the three portions, omitting zero-length portions. The speed in that parameter is bounded by $L+2\varepsilon$. A completely stationary zero-error case is immediate. Applying (1) to this extended path proves the conservative sufficient rule

$$
V(t_j-t_i)+2\varepsilon<c_n(D-2\varepsilon).
$$

Use it on every chain. In the cost-gap bound use the same two substitutions. We have no matching impossibility result for positive error. Failure of this check means the present uniform argument is inconclusive. A calibration error, missed target, rolling shutter or a smaller true clearance can invalidate the premises.

## 7. Two geometric comparisons

The half-spacing rule $L<D/2$ places every target strictly closer to its own start than to any other start. A sharper comparison uses spacing at both endpoints alone. Two feasible matchings containing a differing cycle of length $k$ give a closed alternating polygon with $2k$ vertices. Every edge has length at most $L$, and every two-step chord has length at least $D$. Along a cyclic list of $2k$ vertices, the squared norm of its second-step difference vector is at most $4\cos^2(\pi/(2k))$ times the squared norm of the first-step differences. Indeed the ratio in each nonconstant cyclic Fourier mode is $|1+e^{i\ell\pi/k}|^2$. Thus $L\ge D/(2\cos(\pi/(2k)))\ge D/(2\cos(\pi/(2n)))$. This establishes a competing sufficient criterion for unique **distance-gated** matching. Its straight-line interpolations may violate continuous clearance. Neither of these comparisons needs to assume the motion is sampled more densely between two observations.
