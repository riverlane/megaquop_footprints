# megaquop_footprints

Stim circuits and Python analysis tools for evaluating surface code memory
footprints under a range of circuit-level noise models, using
[sinter](https://github.com/quantumlib/Stim).

For each noise model the code decodes pre-generated quantum memory circuits
over a range of code distances, fits the exponential error-suppression factor
$\Lambda$, and reports the code distance and physical qubit count needed to
reach a target number of quantum operations (QuOps).

The X- and Z-basis memory results are combined into the per-round probability
of *any* logical failure, $\varepsilon_d = \varepsilon_d^X + \varepsilon_d^Z -
\varepsilon_d^X \varepsilon_d^Z$ (treating the two as independent), and
$\Lambda$ and $p_0$ are fitted to $\varepsilon_d = p_0 \Lambda^{-(d+1)/2}$. A
distance-$d$ code reaches $N$ QuOps when the probability of any logical
failure over a block of $d$ rounds, $1 - (1 - \varepsilon_d)^d$, is at most
$1/N$.

## Citation

If you use this code or data, please cite the accompanying paper (also
available in machine-readable form in [CITATION.cff](CITATION.cff)):

```bibtex
@misc{riverlane2026quantumcomputingmegaquopscale,
      title={Quantum computing at the MegaQuOp scale: lattice surgery resource estimates for a condensed matter application}, 
      author={Christopher Erickson and Annie Ray and Aleksei V. Ivanov and Jonathan Kunjummen and Andreas Juul Bay-Smidt and Joonas Majaniemi and Marius Bothe and Christoph Sünderhauf and Marco Radaelli and Modesto Orozco-Ruiz and Róbert Izsák and Erik G. C. P. van Loon and Ophelia Crawford and Earl T. Campbell and Nick S. Blunt},
      year={2026},
      eprint={2611.41716},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2611.41716}, 
}
```

## Requirements

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) for dependency management and running scripts
- A LaTeX installation on your `PATH` — this is required for plotting, as
  the figures are rendered with Matplotlib's `text.usetex`.

## Getting started

From a fresh clone, create a virtual environment and install all
dependencies automatically with:

```bash
uv sync
```

The repository ships both the pre-generated circuits and the decoding results
behind the published figures, so the figures can be reproduced without
re-running the (expensive) sweep — see [Running](#running).

## Project layout

```
megaquop_footprints/
├── pyproject.toml, uv.lock         # top-level dependency management
└── megaquop-footprints/
    ├── circuits/                   # pre-generated Stim circuits (do not edit)
    ├── config.py                   # all experiment/analysis/plotting parameters
    ├── decoders.py                 # sinter.Decoder wrapper(s) around PyMatching
    ├── simulations.py              # builds sinter.Task objects and runs the decoding sweep
    ├── plotting.py                 # LEP/Lambda fitting and figure generation
    ├── main.py                     # entry point to run the sweep and create figures
    ├── result_data/                # sinter CSV output (published results included)
    └── plots/                      # figure PDFs & metrics txt files
```

All circuits used by the project are pre-generated and live under `circuits/`
— only the distances, bases, physical error rates and noise models that have a
matching `.stim` file there can be selected in `config.py`. The circuit
filenames record the parameters they were generated with, and the concrete
error probabilities are written into the circuits themselves.

The `QMEM_*` quantum memory circuits were generated with Riverlane internal
tooling and are provided as-is. Each filename has the form
`QMEM_d_X:<dx>_d_Z:<dz>_rounds:<r>_basis:<X|Z>_<noise model>_p:<p>.stim`,
giving the X and Z code distances, the number of syndrome extraction rounds,
the logical basis prepared and measured, the noise model and its two-qubit
error rate `p`. Circuits are provided for $d \in \{3, 5, \ldots, 15\}$ at
$p = 10^{-3}$ and $5 \times 10^{-4}$ for all three noise models. The published
results use $d \in \{5, 7, \ldots, 15\}$; the $d = 3$ circuits are included
for completeness.

## Noise models

Three circuit-level noise models are included. In each, the error rate of
every circuit component is a fixed multiple of a single global parameter `p`,
which is the two-qubit gate error rate (`P_ERROR_RANGE` in `config.py`):

| Model            | `p_2Q` | `p_1Q` | `p_idle` | `p_resonator-idle` | `p_meas` | `p_reset` |
| ---------------- | ------ | ------ | -------- | ------------------ | -------- | --------- |
| `SI1000`         | `p`    | `p/10` | `p/10`   | `2p`               | `5p`     | `2p`      |
| `Optimistic`     | `p`    | `p/10` | `p/10`   | `p`                | `p`      | `p`       |
| `SD6` (uniform)  | `p`    | `p`    | `p`      | `0`                | `p`      | `p`       |

- **SI1000** is the superconducting-inspired model of
  [arXiv:2108.10457](https://arxiv.org/abs/2108.10457), dominated by
  measurement and reset noise. It reflects the capabilities of current
  hardware.
- **SD6** is the uniform-depolarising model from the same work, penalising
  every circuit operation equally, and is included as a benchmark for
  comparison against prior results.
- **Optimistic** is SI1000 with measurement fidelity brought to parity with
  the two-qubit gates, used to show how plausible hardware improvements affect
  the required footprints.

The resonator-idle channel applies additional depolarising noise to qubits
that idle while others are being measured or reset; SD6 omits it. Note also
that SI1000 and Optimistic assume a native `CZ` two-qubit gate, whereas SD6
assumes a native `CX`, giving it fewer stages per syndrome extraction cycle.

## Configuring an experiment

Every parameter that controls a run — code distances, bases, physical error
rates, noise models, decoders, shot/error targets, and plotting styling —
lives in [`megaquop-footprints/config.py`](megaquop-footprints/config.py).
Edit this file before running a sweep. The experiment parameters are grouped
into the `CircuitParameters` enum:

- `DISTANCES`: which code distances to simulate (must have matching circuits)
- `BASIS_CHOICES`: which logical memory bases to simulate (`X` and/or `Z`)
- `ROUNDS_MEMORY`: number of memory rounds per shot
- `P_ERROR_RANGE`: which physical error rates to simulate and plot (a
  separate Lambda figure is produced for each value). This defaults to
  `[1e-3]`, the only rate with published results for all three noise models;
  results at `5e-4` are published for `Optimistic` only, and are shown in the
  standalone plot (see [Outputs](#outputs)).
- `NOISE_MODEL_NAMES`: which noise models to compare (one subplot each)

and the remaining top-level constants control the sweep and the analysis:

- `DECODERS`: which decoders to compare (by default, uncorrelated and
  correlated PyMatching)
- `TARGET_ERRORS` / `MAX_SHOTS` / `NUM_WORKERS`: sinter sampling budget and
  resource allocation (`NUM_WORKERS` defaults to the number of CPU cores on
  the local machine)
- `TARGET_QUOPS`: the target QuOps counts for which the minimum required code
  distance is computed and marked on the figures

## Running

From the repository root:

```bash
uv run megaquop-footprints/main.py
```

With no arguments, this runs the decoding sweep followed by plotting.

Each stage can also be run independently:

```bash
uv run megaquop-footprints/main.py sweep   # only run the decoding sweep
uv run megaquop-footprints/main.py plots   # only (re)generate plots from existing results
```

Because the published results are included under `result_data/`, running the
`plots` stage alone regenerates the paper figures directly. The `sweep` stage
resumes from that same file rather than re-collecting shots it already has, so
re-running it only gathers additional statistics.

Be aware that the sweep is expensive — the published data was collected on a
cluster node, with up to 10^7 shots per task at $p = 10^{-3}$ and up to 10^8
shots per task at $p = 5 \times 10^{-4}$. `MAX_SHOTS` is set to 10^8, so
re-running the sweep at $p = 10^{-3}$ will add shots on top of the published
statistics for tasks that stopped at 10^7. It is worth checking
`NUM_WORKERS` in `config.py` suits the machine you run it on, and trimming `DISTANCES` / `NOISE_MODEL_NAMES` if
you only need part of the parameter space.

## Outputs

- `result_data/decoding_results.csv`: raw sinter shot statistics, keyed by
  decoder and task metadata (distance, basis, noise model, physical error
  rate, rounds)
- `plots/lambda_plot_p<p_err>.pdf`: combined (X or Z) logical error rate per
  round vs. code distance, with fitted Lambda curves per decoder, one subplot
  per noise model
- `plots/lambda_plot_p<p_err>_metrics.txt`: per decoder, the `p_0`/`Lambda`
  values (with uncertainties) fitted to the combined X and Z logical error
  rate, the minimum distance required to reach each entry of `TARGET_QUOPS`,
  and the qubit count at that distance; per-basis `p_0`/`Lambda` fits are
  also listed for reference
- `plots/lambda_plot_<noise_model>_p<p_err>.pdf` (and `_metrics.txt`): a
  standalone single-panel Lambda plot for `STANDALONE_NOISE_MODEL` at
  `STANDALONE_P_ERR` over `STANDALONE_DISTANCES`; distances with no observed
  logical errors are shown as upper bounds
- `plots/lattice_surgery_vs_memory.pdf`: two-qubit logical error probability
  vs. code distance for lattice surgery compared against quantum memory (see
  below)

### Lattice surgery comparison

`result_data/lattice_surgery_results.csv` holds sinter shot statistics for
lattice surgery experiments, which `plots` compares against the quantum memory
results in `plots/lattice_surgery_vs_memory.pdf`. These results were produced
by separate simulations; the lattice surgery circuits and the code that
generated them are not included in this repository.

## Contributing

This repository accompanies a paper and is published for reference and
reproducibility; we are not accepting external contributions. Issues reporting
bugs or reproducibility problems are welcome.

## License

MIT, with the Commons Clause license condition — see
[LICENSE.rst](LICENSE.rst).
