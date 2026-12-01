"""
Main file for executing decoding simulations on the pre-generated circuits,
generating plots and extracting figures of merit.
"""

import argparse

from plotting import make_plots
from simulations import run_sweep


def parse_args() -> argparse.Namespace:
    """
    Parse the command selecting which stage(s) to run: `sweep` runs the
    decoding simulations, `plots` generates figures from existing results.
    Running with no command performs both, in that order.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["sweep", "plots"],
        nargs="?",
        default=None,
        help="which stage to run; omit to run the sweep followed by plotting",
    )
    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()

    if args.command in (None, "sweep"):
        run_sweep()
    if args.command in (None, "plots"):
        make_plots()
