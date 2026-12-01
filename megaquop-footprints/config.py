"""
Defines the experiment parameters used for simulations, analysis and plotting.
"""

import os
from enum import Enum
from pathlib import Path

from decoders import PyMatching

#************** Code, noise model and experiment parameters *******************
# All the experiment circuits are pre-generated and can be found in the circuits/
# directory. The possible choices of parameters are listed below: these are used
# in the decoding sweep and the plots.

class CircuitParameters(Enum):
    """
    Class to capture the experiment parameters for quantum memory
    circuits we want to simulate and decode.
    """
    DISTANCES = [5, 7, 9, 11, 13, 15]           # Options: {3, 5, 7, 9, 11, 13, 15}
    BASIS_CHOICES = ["X", "Z"]                  # Options: {"X", "Z"}
    ROUNDS_MEMORY = 1000                        # Options: {1000}
    P_ERROR_RANGE = [1e-3]                      # Options: {1e-3, 5e-4}
    NOISE_MODEL_NAMES = [                       # Options: {"SI1000", "SD6", "Optimistic"}
        "SI1000",
        "SD6",
        "Optimistic",
    ]

#************** Decoder parameters and simulation options *******************

DECODERS = {
    "mwpm": PyMatching(enable_correlations=False),
    "mwpm_corr": PyMatching(enable_correlations=True),
}

TARGET_ERRORS = 1000
MAX_SHOTS = 100_000_000
NUM_WORKERS = os.cpu_count()

#************** File handling parameters ************************************

HERE = Path(__file__).resolve().parent
CIRCUIT_PATH = HERE / "circuits/"
DECODING_RESULT_PATH = HERE / "result_data/"
DECODING_RESULT_NAME = "decoding_results.csv"
LATTICE_SURGERY_RESULT_NAME = "lattice_surgery_results.csv"
PLOT_PATH = HERE / "plots/"
SIG_FIGS_IN_P_ERR = 4   # prevent rounding errors

#************** Plotting and analysis parameters ******************************

MAX_BAYES_FACTOR = 1000

TARGET_QUOPS = [1e6, 1e7]
TARGET_QUOPS_LABELS = {
    1e6: "1 MegaQuOp",
    1e7: "10 MegaQuOps",
}
TARGET_QUOPS_MARKERS = {
    1e6: "*",
    1e7: "P",
}
TARGET_QUOPS_MARKER_SIZE = 4.25

PALETTE = [
    "#006f62",
    "#dc4405",
    "#3ccbda",
    "#ff7500",
    "#cf6f7f",
    "#1d3c34",
]

COLOR_INDEX = {
    "mwpm": PALETTE[0],
    "mwpm_corr": PALETTE[1],
}

MARKER_INDEX = {
    "mwpm": "o",
    "mwpm_corr": "s",
}
LINESTYLE_INDEX = {
    "mwpm": "-",
    "mwpm_corr": "-",
}
# Linestyle for the part of a fitted Lambda curve extrapolated beyond the last
# distance with observed logical errors.
EXTRAPOLATION_LINESTYLE = ":"

# Styling for the lattice surgery vs. quantum memory comparison plot
EXPERIMENT_LABELS = {
    "lattice_surgery": "Lattice surgery",
    "memory": "Memory",
}
EXPERIMENT_COLOR_INDEX = {
    "lattice_surgery": PALETTE[0],
    "memory": PALETTE[1],
}
EXPERIMENT_MARKER_INDEX = {
    "lattice_surgery": "o",
    "memory": "s",
}

TEXT_WIDTH = 7.0       # full page text width (inches)

# The multi-panel Lambda-plot figure (one subplot per noise model) is sized
# to fit within TEXT_WIDTH so it can be included in the paper at full scale.
PANEL_HEIGHT = 3.5
FIGSIZE = (TEXT_WIDTH, PANEL_HEIGHT)

# The single-panel lattice surgery comparison plot fits in one paper column.
LATTICE_SURGERY_FIGSIZE = (TEXT_WIDTH / 2, PANEL_HEIGHT)

# Standalone single-panel Lambda plot (one noise model at one p_err), sized
# to sit centred in a single-column paper without spanning the full width.
STANDALONE_NOISE_MODEL = "Optimistic"
STANDALONE_P_ERR = 5e-4
STANDALONE_DISTANCES = [5, 7, 9, 11, 13]
STANDALONE_FIGSIZE = (0.6 * TEXT_WIDTH, 3.6)
# Follows on from the a)-c) labels of the 3-panel Lambda plot
STANDALONE_PANEL_LABEL = "d)"

# Font sizes for labels, titles etc.
SMALL_FONT_SIZE = 9
MEDIUM_FONT_SIZE = 9
LARGE_FONT_SIZE = 10
PANEL_LABEL_FONT_SIZE = MEDIUM_FONT_SIZE

# Data-point markers are kept small so that the (very tight) error bars on
# each point stay visible rather than being hidden behind the marker.
MARKER_SIZE = 2.5
