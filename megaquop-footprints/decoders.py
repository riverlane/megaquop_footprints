"""
Wraps around MWPM and correlated MWPM, so they can be run within Sinter.
"""

import numpy as np
import pymatching
import sinter
import stim


class CompiledPyMatchingDecoder(sinter.CompiledDecoder):
    """Compiled PyMatching decoder."""

    def __init__(self, matcher: pymatching.Matching, enable_correlations: bool) -> None:
        """Instantiate compiled PyMatching decoder."""
        self.matcher = matcher
        self.enable_correlations = enable_correlations

    def decode_shots_bit_packed(
        self,
        *,
        bit_packed_detection_event_data: np.ndarray,
    ) -> np.ndarray:
        """Forward decode call to underlying PyMatching decoder.

        Returns:
            A numpy array of shape (num_shots, num_obs_bytes) containing predictions.

        """
        predictions = self.matcher.decode_batch(
            shots=bit_packed_detection_event_data,
            bit_packed_shots=True,
            bit_packed_predictions=True,
            enable_correlations=self.enable_correlations,
        )

        if isinstance(predictions, tuple):
            predictions = predictions[0]

        return predictions


class PyMatching(sinter.Decoder):
    """A wrapper around PyMatching decoder."""

    def __init__(self, enable_correlations: bool = False) -> None:  # noqa: FBT001, FBT002
        """Instantiate PyMatching decoder."""
        self.enable_correlations = enable_correlations

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        """Compile PyMatching decoder.

        Returns:
            CompiledPyMatchingDecoder

        """
        matcher = pymatching.Matching.from_detector_error_model(
            dem,
            enable_correlations=self.enable_correlations,
        )

        return CompiledPyMatchingDecoder(matcher, self.enable_correlations)
