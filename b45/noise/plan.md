# B45.8 | Is the error allowance sharp?

Exploratory continuation. The [B45.7 outcomes](../rotor/results.json) and the previous idealized archive results are known. A preliminary scalar calculation on several cycle lengths suggested nonnegative modal residuals. It used no new images or experiments. Freeze the stronger conjecture before systematic testing. The definitions of sufficient coverage in B45.6 and B45.7 will remain unchanged.

## Candidate statement

Constant cardinality, Euclidean dimension at least two, physical spacing D > 0 throughout, bounded speed V, fixed timestamps, no persistent visual identity, trusted endpoints subject to the same bounded localization error ε as any reliable set. Each reliable sample contains one observed point per true point with error ≤ ε. Errors may be arbitrary, including both boundaries, and unknown to the observer. Write

$$
\theta=\pi/n,\ s=\sin\theta,\quad
\varepsilon_*=\frac{D}{4\cos(\theta/2)},\quad
\delta=\arcsin(2s\varepsilon/D),\quad c=\frac{\theta-2\delta}{2s},\quad v=\cos\delta .
$$

For ε < ε* hypothesize a lower bound on the observed squared-assignment cost change against any rival that moves m identities,

$$
G\ge m v^2\left(c D^2-\frac{(V\Delta)^2}{c}\right).
$$

The sharp uniform condition would consequently be $V\Delta<cD$. At equality rotate a regular polygon by the remaining angular arc, with two opposite endpoint localization deviations of angle δ and radius shrinkage by v. Above the critical error, try a stationary ambiguity. For multiple shutters, use the same interleaving criterion and mix two histories as in B45.6. Prove the inequality by adding endpoint-error penalties to the cyclic action and eliminating observed variables by a quadratic minimum.

## Falsification protocol

1. Check mode coefficients over k=2,…,n for a range of n and noise levels. At the first mode check the equality analytically. Use high precision near the critical error and independent real-valued block matrices to detect sign or factor errors.
2. Check both sides of the proposed limit, equality and the stationary ambiguity for n=2,…,64. Generate fresh, reproducible irregular paths with multiple turns, nonzero independent localization vectors and targeted errors toward wrong permutations. Test the quantitative gap even outside the sufficient region. Compare the number of required exposures with B45.6 at fixed physical declarations.
3. Reuse the B45.7 carrier settings only as an illustrative bound comparison. For prospective image claims require new masks and a new freeze. No change to historical tests, no guarantee for sensors without a validated localization allowance. Report any counterexample and all unsupported claims.
