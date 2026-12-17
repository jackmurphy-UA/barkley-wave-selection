# Wave-speed selection in the Barkley model

**Jack Murphy** · Program in Applied Mathematics, University of Arizona · December 2026

[Read the research report (PDF)](report/Barkley_Report.pdf) · [LaTeX source](report/Barkley_Report.tex) · [Numerical methods](docs/methods.md) · [Reference data](reference/)

When does a turbulent patch in a pipe expand? In the deterministic Barkley model, its upstream and downstream edges can travel at different speeds. This project computes both traveling waves and asks how much the diffusion coefficient must change to make their speeds equal when the centerline velocity responds to turbulence.

At $r=1.2$ and $\zeta=0.79$, the singular approximation puts the two edges in balance at $D_0=0.12861305$. At $\varepsilon=0.01$, the downstream edge pulls ahead. **Reducing diffusion by 1.9038% restores equal speeds.** A first-order calculation using the frozen profiles predicts a 1.9433% decrease.

![Front and back speeds cross at a lower diffusion when the velocity responds. The right panel shows the speed difference multiplied by 1000.](docs/branches.png)

| Calculation | Diffusion | Front speed | Back speed | Back minus front |
| --- | ---: | ---: | ---: | ---: |
| Singular limit | 0.12861305 | 0.66576108 | 0.66576108 | 0 |
| Finite recovery at the original diffusion | 0.12861305 | 0.66465704 | 0.67201825 | 0.00736121 |
| Finite recovery at the new crossing | 0.12616455 | 0.66985716 | 0.66985716 | ≈ 0 |

The front rises from laminar to turbulent flow in increasing downstream position. The back falls in the opposite direction in state space. At equal speed they form a heteroclinic loop in one spatial dynamical system. A finite patch can still change width through interaction between its edges. Section 7 of the report relates that interaction to the periodic initial-value problem.

## Quick start

Run all commands from the directory containing this README. The reference environment uses Python 3.12. The numerical work runs without a graphical display or a TeX installation.

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m barkley speeds
~~~

**macOS or Linux**

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m barkley speeds
~~~

The last command computes the crossing and formal prediction. Look for `gap_at_D0` near 0.00736121 and `D_star` near 0.12616455. If PowerShell restricts activation, use `.\.venv\Scripts\python.exe` in place of `python` after creating the environment.

## Reproduce the paper

~~~bash
python -m barkley reproduce
python tests/check_results.py
~~~

The first command recomputes the tables, both profiles, speed curves and periodic PDE example. It writes to `results/` and replaces existing outputs there. The second command compares the run with [the reference tables](reference/) and checks profile endpoints, sample grids and figure files. For a separate run, use `python -m barkley reproduce --out results/trial` followed by `python tests/check_results.py results/trial`.

| Report | Output in `results/` |
| --- | --- |
| Table 1 and Figure 1 | `spectra.csv`, `figures/equilibria.pdf` |
| Table 2 and Figure 2 | `refinement.csv`, `front.csv`, `back.csv`, `figures/profiles.pdf` |
| Figure 3 and the crossing calculation | `speeds.csv`, `branches.csv`, `figures/branches.pdf` |
| Table 3 | `convergence.csv` |
| Figure 4 | `snapshot.csv`, `probe.csv`, `figures/patch.pdf` |

The four publication figures are also included in [report/figures](report/figures/). To typeset the included paper, use a standard TeX installation with pdfLaTeX. The bibliography is embedded.

~~~bash
cd report
pdflatex Barkley_Report.tex
pdflatex Barkley_Report.tex
cd ..
~~~

The report is a fixed record of the reference experiment. Changing parameters and running the code leaves its figures and typeset numbers intact.

## Other experiments

| Command | Purpose |
| --- | --- |
| `python -m barkley spectrum` | Print the three spatial equilibria and their eigenvalues at the original shooting parameters. Table 1 uses the adjusted crossing. |
| `python -m barkley shoot` | Write exploratory unstable-manifold trajectories to `results/shot_front.csv` and `results/shot_back.csv`. |
| `python -m barkley speeds --epsilon 0.005` | Repeat the speed calculation at another recovery rate. |
| `python -m barkley speeds --refined` | Use the longer interval and tighter tolerance from Table 2. |
| `python -m unittest discover -s tests -v` | Check the model, Jacobian, shooting directions, PDE discretization and wave solver. |

The four recovery rates studied are 0.01, 0.005, 0.0025 and 0.00125. The bracket, initial profiles and plot limits are chosen for this regime. A failed solve elsewhere cannot establish nonexistence.

## Research background

This study extends earlier spatial-dynamics work with **Qiu-Dong Wang**. The [original Barkley repository](https://github.com/jackmurphy-UA/Barkley-Model-of-Fluids) documents the exploratory shooting approach. Here the two waves are computed as separate boundary-value problems. The [methods note](docs/methods.md) explains the changes to the equilibrium, the linearization and the PDE discretization.

The first-order shift is a formal prediction tested against numerical solutions. The local well-posedness and gradient-breakdown work discussed in Section 7 is a separate manuscript in preparation. The code here reproduces the traveling-wave study and the illustrative periodic simulation.

## Citation

Jack Murphy. *Wave-speed selection in the Barkley model*. Math 557A project report, University of Arizona, December 2026. [PDF](report/Barkley_Report.pdf) · [Citation metadata](CITATION.cff)

The model and singular construction follow [Barkley et al. (2015)](https://doi.org/10.1038/nature15701), [Barkley (2016)](https://doi.org/10.1017/jfm.2016.465) and [Engel, Kuehn and de Rijk (2022)](https://doi.org/10.1088/1361-6544/ac9504).
