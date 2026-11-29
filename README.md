# Mechanism-dependent signatures of amplifying feedback in planar cell polarity

Code to reproduce the computational figures in

> E. Alwani, N. A. M. Monk, D. Strutt and A. G. Fletcher. Mechanism-dependent
> signatures of amplifying feedback in planar cell polarity. *Submitted*.

The paper compares three ways in which feedback could amplify planar polarity:
feedback on complex binding and unbinding, on intracellular trafficking, and on
complex degradation. Each is a system of ordinary differential equations on a
one-dimensional ring of cells. The script solves these systems and draws every
figure in the paper that shows simulation results.

## Requirements

Python 3.10 or later, with NumPy, SciPy and Matplotlib. To install them:

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.
No LaTeX installation is needed: the Computer Modern fonts used in the figures
come with Matplotlib.

## Usage

To generate every figure:

```bash
python planar_polarity_figures.py
```

To generate selected figures, give their names:

```bash
python planar_polarity_figures.py fig_onset figS_robustness
```

Each figure is written to `figures/` as a PDF and a PNG file. Generating all of
them takes about 5 to 10 minutes on a laptop, most of it for Figure S5.

| Name                  | Figure | Content                                              |
|-----------------------|--------|------------------------------------------------------|
| `fig_onset`           | 2      | Polarisation in the three models and its onset       |
| `fig_clone_complex`   | 3      | Complex profiles around single and double clones     |
| `fig_clone_unbound`   | 4      | Unbound proteins and read-outs around double clones  |
| `fig_range`           | 5      | Range of non-autonomy against feedback strength      |
| `figS_multistability` | S2     | Multistability of the binding model                  |
| `figS_discriminants`  | S3     | Stability discriminants against feedback strength    |
| `figS_spacetime`      | S4     | Coarsening from a random bias, and a clone's front   |
| `figS_robustness`     | S5     | Robustness of the clone read-outs to partner asymmetry |

Figures 1 and S1 are schematics drawn in the LaTeX source of the paper.

## Code structure

`planar_polarity_figures.py` is a single script with these parts:

- the feedback functions and model equations, with docstrings that give the
  matching equations in the paper and its supplementary material;
- the parameter values of Table 1 of the paper;
- functions that set up clone simulations and compute the read-outs
  (reversed cells, antiphase fraction and unbound asymmetry);
- one function per figure.

## Licence

This code is released under the BSD 3-Clause Licence. See [LICENSE](LICENSE).

## Contact

Alexander Fletcher, School of Mathematical and Physical Sciences, University
of Sheffield (<a.g.fletcher@sheffield.ac.uk>).
