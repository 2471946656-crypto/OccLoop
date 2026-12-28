# Sharp recovery with deterministic localization error

This note strengthens the conservative error allowance in [the exact-position proof](../clearance/proof.md). It states our derivation and the precise quantifiers for review. It does not establish priority.

## 1. Model and result

Let $n\ge2$ anonymous points move in Euclidean space of dimension at least two. The trajectories are absolutely continuous, with speeds at most $V$ almost everywhere and pairwise separation at least $D>0$ throughout. A reliable measurement is an unordered set in bijection with the true positions up to Euclidean error $\varepsilon$ **per point**, including the two boundaries. Errors can depend on the trajectories and be correlated across times and objects. The task is to find which observed exit slot corresponds to each observed entrance slot. No appearance, orientation, labels at intermediate times, velocity or information encoded in the measurement times is available.

Write
$$
\theta=\pi/n,\quad s=\sin\theta,\quad
\varepsilon_*=\frac D{4\cos(\theta/2)}.
$$

If $0\le\varepsilon<\varepsilon_*$, put
$$
p=\frac{2\varepsilon}{D},\quad
\delta=\arcsin(ps),\quad v=\cos\delta,\quad
c=\frac{\theta-2\delta}{2s}.
$$

The critical travel distance is $cD$. For $L=V\Delta$, let $G$ be the sum of squared distances of any competing bijection of the two **measured** sets minus that of the true correspondence. If the two assignments differ on $m$ slots, then

$$
G\ \ge\ m v^2\left(cD^2-\frac{L^2}{c}\right). \tag{1}
$$

Consequently minimum squared-displacement matching is uniquely correct for $L<cD$. For $L\ge cD$ some trajectories and admissible errors have indistinguishable observations with different identities. For $\varepsilon\ge\varepsilon_*$ this can occur even with stationary targets. Both impossibility statements concern uniform recovery, without a probability distribution on the trajectories or errors. A given recording can be easier.

The zero-error case was proved [previously](../clearance/proof.md). Below take $0<\varepsilon<\varepsilon_*$. In particular $0<\delta<\theta/2$, $p<1/(2\cos(\theta/2))\le1/\sqrt{2}$ and $v>p$.

## 2. A cycle inequality with noisy endpoints

Decompose the competing permutation into nontrivial cycles. For a cycle of size $k\le n$, write $P$ for its cyclic shift, $F=I-P$, and $f(t)$ for its stacked true positions in cycle order with time normalized to $[0,1]$. Set $a=f(0), b=f(1)$, and write $A,B$ for the corresponding measured positions in true order. The cost difference on this cycle is
$$
G_k=\|A-PB\|^2-\|A-B\|^2=2\mathrm{Re}\langle A,FB\rangle .
$$
Use the **same constants from n** on every cycle. Define
$$
J=\int_0^1(\|f'\|^2-c^2\|Ff\|^2)\,dt,\qquad
E=\|A-a\|^2+\|B-b\|^2-\frac{p^2}{4}(\|Fa\|^2+\|Fb\|^2).
$$
The physical assumptions give $J\le k(L^2-c^2D^2)$ and $E\le 2k\varepsilon^2-(p^2/4)2kD^2=0$. Here $E$ encodes the error allowance at both endpoints by subtracting a multiple of their true squared separations. With
$$
\alpha=c/v^2,\qquad \beta=2c/(pv),
$$
we will show
$$
J+\beta E+\alpha G_k\ \ge\ 0. \tag{2}
$$
It follows immediately that $\alpha G_k\ge k(c^2D^2-L^2)$, giving (1) after summing the cycles.

## 3. Eliminating the measured variables

Use a unitary Fourier transform around the cycle, separately for each spatial coordinate. Each expression in (2) is a sum over modes. The constant mode contributes only nonnegative kinetic and endpoint terms. In a nonconstant mode the eigenvalue of $P$ is $\zeta=\exp(2\pi i\ell/k)$ and $x=\sin(\pi\ell/k)$ belongs to $[s,1]$. Use the same endpoint symbols for scalar complex coefficients. Put
$$
w=2cx,\qquad q=w/\sin w,\qquad H=v^2-p^2x^2>0.
$$
We have $0<w\le 2c<\pi/2$. For fixed endpoints, the minimum of the action in this mode is
$$
q\big[\cos w(|a|^2+|b|^2)-2\mathrm{Re}(\bar a b)\big].
$$
Indeed, subtract $(a\sin(w(1-t))+b\sin(wt))/\sin w$ and use the Dirichlet inequality on the zero-boundary remainder as in [Section 3 of the exact case](../clearance/proof.md).

The quadratic form on measured coefficients $(A,B)$ has matrix
$$
K=\begin{pmatrix}\beta&\alpha(1-\zeta)\\
\alpha(1-\bar\zeta)&\beta\end{pmatrix}.
$$
It is positive definite since $2\alpha x/\beta=px/v<1$. Minimizing over $A,B$ subtracts $\beta^2(a,b)^* K^{-1}(a,b)$ from the true endpoint form, using column-vector convention. Equivalently, complete the square with linear term $-2\beta\mathrm{Re}(\bar A a+\bar B b)$. The following true endpoint matrix remains after division by $q$,
$$
\begin{pmatrix} d&-M\\-\bar M&d\end{pmatrix},
\qquad
d=\cos w-\frac{px}{v}\left(1+\frac1H\right)\sin w,\qquad
M=1-\frac{\sin w}{2xH}(1-\zeta).
$$
For example, the diagonal before division is $q\cos w+\beta(1-p^2x^2)-\beta v^2/H$. It suffices to show $d\ge0$ and $d^2-|M|^2\ge0$.

## 4. Why the first mode controls all cycles

Let $U=(1+H)/v=v+(1-p^2x^2)/v$. Substituting $|1-\zeta|^2=4x^2$ and $\mathrm{Re}(1-\zeta)=2x^2$ gives
$$
d^2-|M|^2=\frac{2x\sin w}{H}\left[1-pU\cos w-\left(\frac{U^2}{2}-1\right)\frac{\sin w}{x}\right]. \tag{3}
$$

On $[s,1]$, $U$ is decreasing and $U\ge2\sqrt{1-p^2x^2}\ge\sqrt 2$. The functions $\cos(2cx)$ and $\sin(2cx)/x$ are positive and decreasing. For the latter, differentiate and use $\sin z-z\cos z>0$ on $(0,\pi/2]$. Both products subtracted in the bracket are therefore nonnegative and nonincreasing, the first strictly decreasing. At $x=s$ we have $U=2v$ and $w=\theta-2\delta$. Their sum is
$$
\frac{\sin(2\delta)\cos(\theta-2\delta)+\cos(2\delta)\sin(\theta-2\delta)}{s}=1.
$$
Thus (3) vanishes at $s$ and is strictly positive at every larger $x$. At $s$, $d=\cos\theta/\cos(2\delta)\ge0$. If $n=2$ the domain has only this point. Otherwise $d(s)>0$, and by continuity $d$ cannot cross zero where (3) is strictly positive. This proves positive semidefiniteness and hence (2).

## 5. Attaining the ambiguity threshold

Let $R=D/(2s)$ and $e(\phi)=(\cos\phi,\sin\phi)$. Use a regular polygon of radius $R$, or a diameter for two points. Index vertices by their base angle $\phi=2j\theta$. In the positive history move every vertex at constant angular speed from angle $\phi+\delta$ to $\phi+\theta-\delta$. In the negative history move from $\phi-\delta$ to $\phi-\theta+\delta$. Each arc has length $R(\theta-2\delta)=cD$, and spacing remains at least $D$.

At the entrance observe $Rv\, e(\phi)$ for both histories. At the exit observe $Rv\,e(\phi+\theta)$ for the positive history and $Rv\,e(\phi-\theta)$ for the negative one. The pointwise measurement errors are exactly $R\sin\delta=\varepsilon$. Both observed sets agree after a cyclic reindexing at exit, while the true correspondences differ. If the available time is longer, slow down. If $\varepsilon\ge\varepsilon_*$, take $\delta=\theta/2$ in this construction and leave both polygons stationary. Their admissible entrance and exit observations still have different identity explanations.

## 6. Minimum scheduled exposures with faults

With $h$ marked losses and $b$ unmarked whole-set replacements, assume the two boundary sets are reliable within the same error allowance. Let $r=1+h+2b$. For a fixed schedule and $\varepsilon<\varepsilon_*$ the exact uniform condition is
$$
V(t_j-t_i)<cD\quad \text{for every selected pair with }1\le j-i\le r .
$$
Interleave the selected interior times into $r$ chains sharing the boundaries, discard chains with marked losses, and take a strict majority of entire permutations. A fault-free chain uses only uniquely correct assignments by (1). At least $2b+1$ chains survive marked losses, at most $b$ of them corrupted. For necessity, keep the polygon histories stationary outside a violating interval. All earlier measurements can be the common entrance observation and all later ones the common exit observation. Inside the interval, hide the at most $h+2b$ positions by the erasure and two-way split argument of [B45.5](../fault/README.md). For errors at or above the critical value, even additional measurements can all be chosen as the common entrance observation until the exit. No deterministic estimator is uniformly correct.

The rightmost-cover scheduling argument of [B45.6](../clearance/proof.md) now uses the new threshold. This proves the minimum number of distinct interior timestamps on a given grid **for uniform correctness within this model**. The claim need not hold for adaptive timing, motion with known velocity, repeated independent observations, probabilistic error models, additional identity cues, or sensors that localize boundary positions more precisely.
