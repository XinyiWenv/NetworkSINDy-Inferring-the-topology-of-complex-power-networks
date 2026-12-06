# NetworkSINDy — minimal code and figures

- `figures/`: the six paper figures.
- `network_sindy.py`: current inference algorithm, with nonnegative final fitting and no upper weight bound.
- `graph_generators.py`, `simulation.py`: original network and trajectory generation functions.
- `direct_methods.py`: comparison estimators (Schmidt et al., DOI: 10.1109/ACCESS.2022.3191665).
- `plot_figures.py` and `plot_data.npz`: regenerate the figures from saved inputs, without running experiments.

Install: `python -m pip install -r requirements.txt`.
Plot: `python plot_figures.py` (creates a new output directory).
The original styling uses Times New Roman and Windows font files.
Inference: `from network_sindy import reconstruct_B`; pass samples-by-nodes arrays `theta`, `omega`, `domega` and known injection vector `P_const`; inertia is one and damping defaults to 0.2.
This compact repository contains figure inputs, not the complete raw experiment archive.
