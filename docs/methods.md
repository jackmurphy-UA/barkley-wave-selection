# Numerical methods and scope

[Research report](../report/Barkley_Report.pdf) · [Repository guide](../README.md)

## The two edges

Let $q$ denote turbulence intensity and $u$ centerline velocity. In the moving coordinate $\xi=x-st$ the state is $(Q,P,U)$, where $P=Q'$. The spatial equations are

$$
Q'=P, \qquad DP'=(U-\zeta-s)P-f(Q,U), \qquad (U-s)U'=\varepsilon g(Q,U),
$$

with $f(Q,U)=Q[r+U-2-(r+0.1)(Q-1)^2]$ and $g(Q,U)=2-U+2Q(1-U)$. All wave calculations use the branch $U>s$. The signs of the spatial eigenvalues describe approach to an equilibrium in $\xi$. Temporal stability is a separate question.

| File | Calculation |
| --- | --- |
| [model.py](../barkley/model.py) | Reaction terms, equilibria, vector field and general Jacobian |
| [shooting.py](../barkley/shooting.py) | Exploratory initial-value integrations |
| [waves.py](../barkley/waves.py) | Explicit layers, quadrature, collocation and root finding |
| [patch.py](../barkley/patch.py) | Periodic time-dependent PDE simulation |
| [study.py](../barkley/study.py) | Reproduction experiments and CSV export |
| [plots.py](../barkley/plots.py) | Monochrome figures with separate line styles |

## Relation to the earlier shooting study

The [earlier project](https://github.com/jackmurphy-UA/Barkley-Model-of-Fluids) explored connections between the laminar and turbulent equilibria. This folder consolidates the equations used in those experiments with the later wave calculations. Three implementation details matter when comparing outputs.

1. **Upper branch.** Solving $f=0$ away from $Q=0$ gives $q_+(U)=1+\sqrt{(r+U-2)/(r+0.1)}$. The two earlier scripts omitted the square root when recovering the intensity. At $r=1.2$ this gives 1.33859, which fails the equilibrium equations. The corrected state is $T=(1.58188486,0,1.24016698)$, in agreement with the report. The solver finds $U$ directly from $g(q_+(U),U)=0$.
2. **General Jacobian.** Differentiating the right-hand sides with respect to $U$ gives $(P-Q)/D$ in row two and $\varepsilon[g_U/(U-s)-g/(U-s)^2]$ in row three. The terms involving $P$ and $g$ disappear at exact equilibria. The finite-difference test also uses a point where both are nonzero.
3. **Periodic grid.** The earlier PDE prototype left the endpoint derivatives unset and included both endpoints of the grid. The report experiment uses periodic neighbors, one sample per cell and a smooth initial patch in a uniform velocity field $u=2$. It has different parameters and initial conditions.

The shooting command starts $10^{-6}$ from each equilibrium along a unit unstable direction. The sign increases $Q$ at the front and decreases it at the back. At the singular reference pair with positive recovery, both shots reach a state cutoff. This stop limits the integration. It is neither evidence of a completed connection nor a finite-time singularity of the PDE.

## Solving for a common speed

At fixed diffusion, each wave has its own unknown speed. The singular logistic layer and an exponential tail initialize two subintervals joined at zero. The departure displacement lies in the unstable line and the arrival displacement lies in the stable plane. A phase condition fixes $Q(0)=q_+(U_{\rm departure})/2$. This value can differ between the front and back.

SciPy's collocation solver fits the profiles. A bracketed scalar solve on $[0.117,0.143]$ finds the diffusion for which $G=s_b-s_f$ vanishes. The stored profiles use the refined crossing at $\varepsilon=0.01$. Their columns are $\xi,Q,P,U$ in strictly increasing $\xi$ on a nonuniform mesh.

| Mesh | Spatial interval | Starting nodes per half | Residual tolerance |
| --- | --- | ---: | ---: |
| Baseline | $[-8,18/\varepsilon]$ | 180 | $2\times10^{-7}$ |
| Refined | $[-11,26/\varepsilon]$ | 260 | $2\times10^{-8}$ |

Changing the interval, initial mesh and tolerance tests the boundary-value computation. Halving the recovery rate tests the separate first-order expansion. The adjoint integrals use the scaled coordinate $h$ on $[-80,80]$. The coefficients are independent of fitting the full profiles. The error in [convergence.csv](../reference/convergence.csv) is $|D_0+\varepsilon D_1-D_{\mathrm{num}}|$. The first row has no observed order. Each subsequent order is the base-two logarithm of the ratio of consecutive errors.

## Finite-patch simulation

The periodic experiment uses a length of 220, 2,200 cells, 321 saved times through $t=80$ and a probe at $x=60$. A minmod reconstruction and two-stage Runge–Kutta steps evolve the solution. The velocity uses a local Lax–Friedrichs flux. The intensity flux includes the product-rule correction for nonconservative advection and a centered diffusion term.

The snapshot and trace illustrate the transient. To test the width law in Section 7, one would instead prepare a pair of waves at several separations and measure the residual and slope at each transverse crossing. This comparison remains open.
