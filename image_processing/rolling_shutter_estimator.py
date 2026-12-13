from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class RollingShutterEstimate:
    """Output container for rolling shutter timing estimation."""
    row_readout_time_us: float
    frame_readout_time_us: float
    method: str


class RollingShutterEstimator:
    """Estimate rolling shutter timing parameters from video frames."""

    def __init__(
        self,
        LED_blink_period_time_ms: float,
        frames_to_average: int,
        period_estimation_method: str = "zero-crossing",
    ) -> None:
        """
        ==========================================
        Initialize estimator configuration and internal state.
        ==========================================
        """
        LED_blink_period_time_ms = float(LED_blink_period_time_ms)
        frames_to_average = int(frames_to_average)

        if LED_blink_period_time_ms <= 1.0:
            raise ValueError("period_time_ms must be larger than 1")
        if frames_to_average <= 1:
            raise ValueError("frames_to_average must be larger than 1")

        period_estimation_method = str(period_estimation_method).strip().lower()
        valid_methods = {"zero-crossing", "cross-correlation"}
        if period_estimation_method not in valid_methods:
            raise ValueError("period_estimation_method must be 'zero-crossing' or 'cross-correlation'")

        self.LED_blink_period_time_ms = LED_blink_period_time_ms
        self.frames_to_average = frames_to_average
        self.period_estimation_method = period_estimation_method
        self._last_estimate: Optional[RollingShutterEstimate] = None
        self._collected_period_values = []

    def get_last_estimate(self) -> Optional[RollingShutterEstimate]:
        """
        ==========================================
        Return the most recent estimate, if available.
        ==========================================
        """
        return self._last_estimate

    def calculate_period_via_zero_crossing(self, image: np.ndarray) -> float:
        """
        ==========================================
        Estimate spatial period (in image rows) using zero-crossings.
        This approach is susceptible to noise and non-sinusoidal signals, 
        but it is very fast and simple.
        The image is reduced to a 1D row-intensity profile, detrended,
        and then full-cycle periods are estimated from every second
        zero-crossing distance.
        ==========================================
        """
        if image is None:
            raise ValueError("image must not be None")

        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            raise ValueError("image must be a 2D grayscale or 3D color array")
        if arr.shape[0] < 4 or arr.shape[1] < 2:
            raise ValueError("image is too small to estimate period")

        # Convert to grayscale-like 2D array without extra dependencies.
        if arr.ndim == 3:
            gray = arr.astype(np.float64, copy=False).mean(axis=2)
        else:
            gray = arr.astype(np.float64, copy=False)

        # Build a 1D signal by averaging each row.
        signal = gray.mean(axis=1)
        rows = np.arange(signal.size, dtype=np.float64)

        # Remove linear trend so crossings represent periodic content.
        slope, intercept = np.polyfit(rows, signal, 1)
        detrended = signal - (slope * rows + intercept)
        detrended -= np.mean(detrended)

        amplitude = float(np.max(np.abs(detrended)))
        if amplitude <= 1e-12:
            raise ValueError("signal amplitude is too small for zero-crossing estimation")

        # Find sub-pixel zero crossings with vectorized interpolation.
        y0 = detrended[:-1]
        y1 = detrended[1:]
        idxs = np.arange(y0.size, dtype=np.float64)

        exact_zero_mask = y0 == 0.0
        sign_change_mask = (y0 * y1 < 0.0) & (~exact_zero_mask)

        crossings_exact = idxs[exact_zero_mask]
        sign_change_idxs = np.nonzero(sign_change_mask)[0]
        crossings_interp = idxs[sign_change_idxs] - (
            y0[sign_change_idxs] / (y1[sign_change_idxs] - y0[sign_change_idxs])
        )

        crossings = np.concatenate((crossings_exact, crossings_interp)).astype(np.float64, copy=False)
        crossings.sort()
        if crossings.size < 3:
            raise ValueError("not enough zero crossings to estimate period")

        # Successive crossings represent half-periods; every second is a full period.
        full_periods = crossings[2:] - crossings[:-2]
        full_periods = full_periods[full_periods > 0.0]

        if full_periods.size == 0:
            raise ValueError("failed to derive positive period values from crossings")

        return float(np.median(full_periods))

    def calculate_period_via_cross_correlation(
        self,
        image: np.ndarray,
        template_percent: float = 10.0,
        threshold: float = 0.95,
    ) -> float:
        """
        ==========================================
        Estimate spatial period (in image rows) via sliding cross-correlation.
        This approach is more robust than zero-crossing when the signal is noisy or 
        has non-sinusoidal shape. But it is also more computationally expensive.
        - build row-intensity profile,
        - use the first template_percent as template,
        - compute normalized sliding correlation,
        - threshold and group contiguous peaks,
        - estimate period from consecutive peak distances.
        ==========================================
        """
        if image is None:
            raise ValueError("image must not be None")

        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            raise ValueError("image must be a 2D grayscale or 3D color array")
        if arr.shape[0] < 4 or arr.shape[1] < 2:
            raise ValueError("image is too small to estimate period")

        template_percent = float(template_percent)
        threshold = float(threshold)
        if template_percent <= 0.0 or template_percent >= 100.0:
            raise ValueError("template_percent must be in the range (0, 100)")
        if threshold <= 0.0 or threshold > 1.0:
            raise ValueError("threshold must be in the range (0, 1]")

        if arr.ndim == 3:
            gray = arr.astype(np.float64, copy=False).mean(axis=2)
        else:
            gray = arr.astype(np.float64, copy=False)

        avg_profile = gray.mean(axis=1)
        signal_length = avg_profile.size

        template_length = int(round(signal_length * (template_percent / 100.0)))
        template_length = max(2, min(signal_length - 1, template_length))

        template = avg_profile[:template_length]
        template_zero_mean = template - np.mean(template)
        template_norm = float(np.linalg.norm(template_zero_mean))
        if template_norm <= 1e-12:
            raise ValueError("template variance is too small for cross-correlation")
        template_unit = template_zero_mean / template_norm

        num_shifts = signal_length - template_length + 1
        correlation_results = np.zeros(num_shifts, dtype=np.float64)

        # Build all windows at once and compute normalized correlation vectorized.
        windows = np.lib.stride_tricks.sliding_window_view(avg_profile, template_length)
        windows_zero_mean = windows - windows.mean(axis=1, keepdims=True)
        window_norms = np.linalg.norm(windows_zero_mean, axis=1)
        valid_norms = window_norms > 1e-12
        if np.any(valid_norms):
            numerators = windows_zero_mean[valid_norms] @ template_unit
            correlation_results[valid_norms] = numerators / window_norms[valid_norms]

        peak_mask = correlation_results >= threshold
        if not np.any(peak_mask):
            raise ValueError("not enough correlation peaks found to estimate period")

        transitions = np.diff(peak_mask.astype(np.int8))
        group_starts = np.where(transitions == 1)[0] + 1
        group_ends = np.where(transitions == -1)[0]
        if peak_mask[0]:
            group_starts = np.r_[0, group_starts]
        if peak_mask[-1]:
            group_ends = np.r_[group_ends, peak_mask.size - 1]

        peak_indices = []
        for group_start, group_end in zip(group_starts, group_ends):
            group_slice = correlation_results[group_start:group_end + 1]
            group_max_local_idx = int(np.argmax(group_slice))
            peak_indices.append(int(group_start + group_max_local_idx))

        if len(peak_indices) < 2:
            raise ValueError("not enough correlation peaks found to estimate period")

        periods = np.diff(np.asarray(peak_indices, dtype=np.float64))
        periods = periods[periods > 0.0]
        if periods.size == 0:
            raise ValueError("failed to derive positive period values from correlation peaks")

        mean_period_rows = float(np.mean(periods))
        # print(f"[RollingShutterEstimator] cross-correlation mean period rows: {mean_period_rows}")
        return mean_period_rows

    def estimate_rolling_shutter_time(self, frame: np.ndarray) -> Optional[float]:
        """
        ==========================================
        Consume one frame and return averaged period time when enough frames are collected.
        ==========================================
        """
        if self.period_estimation_method == "cross-correlation":
            period_rows = self.calculate_period_via_cross_correlation(frame)
        else:
            period_rows = self.calculate_period_via_zero_crossing(frame)

        self._collected_period_values.append(float(period_rows))

        if len(self._collected_period_values) < self.frames_to_average:
            return None

        averaged_period_time_ms = float(np.mean(self._collected_period_values))
        self._collected_period_values = []

        estimate = RollingShutterEstimate(
            row_readout_time_us=0.0,
            frame_readout_time_us=frame.shape[0] / (averaged_period_time_ms  / self.LED_blink_period_time_ms),
            method=f"{self.period_estimation_method}-average",
        )
        self._last_estimate = estimate
        return estimate.frame_readout_time_us
