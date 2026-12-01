"""
Functions used for running parallel (sinter-based) decoding simulation workloads.
The possible choices of experiment parameters are all defined in `config.py`.
"""

from collections.abc import Iterator

import stim
import sinter

import config


def generate_decoding_tasks() -> Iterator[sinter.Task]:
    """
    Yields stim circuits to be decoded.
    """
    for distance in config.CircuitParameters.DISTANCES.value:
        for basis in config.CircuitParameters.BASIS_CHOICES.value:
            num_rounds = config.CircuitParameters.ROUNDS_MEMORY.value
            base_name = f"QMEM_d_X:{distance}_d_Z:{distance}_rounds:{num_rounds}_basis:{basis}"
            for p_err in config.CircuitParameters.P_ERROR_RANGE.value:
                for noise_model_name in config.CircuitParameters.NOISE_MODEL_NAMES.value:
                    full_name = base_name + f"_{noise_model_name}_p:{p_err:.4f}.stim"
                    stim_circuit = stim.Circuit.from_file(config.CIRCUIT_PATH / full_name)
                    yield sinter.Task(
                        circuit=stim_circuit,
                        detector_error_model=stim_circuit.detector_error_model(decompose_errors=True),
                        json_metadata={
                            'd': distance,
                            'r': config.CircuitParameters.ROUNDS_MEMORY.value,
                            'basis': basis,
                            'noise_model': noise_model_name,
                            'p': round(p_err, config.SIG_FIGS_IN_P_ERR),
                        },
                    )


def run_sweep() -> list[sinter.TaskStats]:
    """
    Sample circuits and decode them with MWPM (correlated and uncorrelated variants).

    Returns:
        The collected statistics, one entry per (task, decoder) combination.
    """
    # sinter does not create the parent directory of its resume file itself.
    config.DECODING_RESULT_PATH.mkdir(parents=True, exist_ok=True)
    samples = sinter.collect(
        num_workers=config.NUM_WORKERS,
        max_shots=config.MAX_SHOTS,
        max_errors=config.TARGET_ERRORS,
        tasks=generate_decoding_tasks(),
        decoders=config.DECODERS.keys(),
        custom_decoders=config.DECODERS,
        save_resume_filepath=config.DECODING_RESULT_PATH / config.DECODING_RESULT_NAME,
        print_progress=True,
    )
    return samples
