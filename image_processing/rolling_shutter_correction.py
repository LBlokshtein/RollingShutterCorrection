import csv
import json
import math
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, List, Optional, Tuple

import cv2
import numpy as np


class RollingShutterCorrectionValidationError(ValueError):
    """Raised when one or more correction calibration inputs are invalid."""

    def __init__(self, errors: List[str]) -> None:
        """
        ==========================================
        Store all validation errors and format them into the exception message.

        Args:
            errors: Validation failure descriptions to report together.
        ==========================================
        """
        self.errors = errors
        super().__init__("\n".join(f"- {error}" for error in errors))


@dataclass
class RollingShutterDatasetResult:
    """
    ==========================================
    Summary of one offline dataset correction run.
    ==========================================
    """

    output_dir: Path
    total_frames: int
    corrected_frames: int
    skipped_frames: int
    failed_frames: int
    first_problem: Optional[str]
    cancelled: bool
    elapsed_s: float


class RollingShutterCorrection:
    """
    ==========================================
    Load and validate the calibration inputs required for rolling-shutter correction.
    ==========================================
    """

    def __init__(
        self,
        timing_calibration_path: str,
        camera_intrinsics_path: str,
        kalibr_results_dir: str,
    ) -> None:
        """
        ==========================================
        Validate and retain timing, camera-intrinsics, and Kalibr calibration data.
        ==========================================
        """
        timing_path_text = str(timing_calibration_path or "").strip()
        intrinsics_path_text = str(camera_intrinsics_path or "").strip()
        kalibr_dir_text = str(kalibr_results_dir or "").strip()
        self.timing_calibration_path = Path(timing_path_text).expanduser() if timing_path_text else None
        self.camera_intrinsics_path = Path(intrinsics_path_text).expanduser() if intrinsics_path_text else None
        self.kalibr_results_dir = Path(kalibr_dir_text).expanduser() if kalibr_dir_text else None
        self.timing_calibrations: List[dict] = []
        self.camera_intrinsics: dict = {}
        self.kalibr_camera_chain_path: Optional[Path] = None
        self.kalibr_imu_path: Optional[Path] = None
        self.kalibr_resolution: Optional[Tuple[int, int]] = None
        self.kalibr_camera_chain_text = ""
        self.kalibr_imu_text = ""
        self._imu_samples: Deque[Tuple[int, np.ndarray]] = deque(maxlen=4096)
        self._imu_lock = threading.Lock()
        self._camera_to_imu_rotation = np.eye(3, dtype=np.float64)
        self._camera_imu_time_shift_ns = 0
        self.time_offset_ns = 0  # user tuning added on top of the Kalibr shift
        self.last_correction_status = "Ready"

        errors: List[str] = []
        self._load_timing_calibration(errors)
        self._load_camera_intrinsics(errors)
        self._load_kalibr_results(errors)
        if errors:
            raise RollingShutterCorrectionValidationError(errors)
        self._load_runtime_calibration_values()

    @staticmethod
    def _finite_number(value: Any) -> bool:
        """
        ==========================================
        Return whether a value converts to a finite floating-point number.

        Args:
            value: Value to check.
        ==========================================
        """
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _numeric_values(text: str) -> List[float]:
        """
        ==========================================
        Parse numeric values from comma- or whitespace-separated YAML text.

        Args:
            text: Text containing numeric values.

        Returns:
            Parsed floating-point values in source order.
        ==========================================
        """
        try:
            return [float(value) for value in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text)]
        except ValueError:
            return []

    def _load_timing_calibration(self, errors: List[str]) -> None:
        """
        ==========================================
        Load timing records and append path or schema errors to the supplied list.

        Args:
            errors: Mutable collection receiving validation failures.
        ==========================================
        """
        if self.timing_calibration_path is None:
            errors.append("Rolling-shutter timing calibration path was not selected.")
            return
        if not self.timing_calibration_path.is_file():
            errors.append(f"Rolling-shutter timing JSON does not exist: {self.timing_calibration_path}")
            return
        try:
            with self.timing_calibration_path.open("r", encoding="utf-8") as timing_file:
                records = json.load(timing_file)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Cannot read rolling-shutter timing JSON: {exc}")
            return

        if not isinstance(records, list) or not records:
            errors.append("Rolling-shutter timing JSON must contain a non-empty list of calibration records.")
            return

        required = ("width", "height", "fps", "rolling_shutter_readout_time_ms")
        valid_records = []
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                errors.append(f"Timing record {index + 1} must be a JSON object.")
                continue
            missing = [key for key in required if key not in record]
            if missing:
                errors.append(f"Timing record {index + 1} is missing: {', '.join(missing)}.")
                continue
            if any(not self._finite_number(record[key]) for key in required):
                errors.append(f"Timing record {index + 1} has non-numeric or non-finite calibration values.")
                continue
            if any(float(record[key]) <= 0 for key in required):
                errors.append(f"Timing record {index + 1} must have positive width, height, FPS, and readout time.")
                continue
            valid_records.append(record)
        if valid_records:
            self.timing_calibrations = valid_records

    def _load_camera_intrinsics(self, errors: List[str]) -> None:
        """
        ==========================================
        Load camera intrinsics and append path or schema errors to the supplied list.

        Args:
            errors: Mutable collection receiving validation failures.
        ==========================================
        """
        if self.camera_intrinsics_path is None:
            errors.append("Camera intrinsics calibration path was not selected.")
            return
        if not self.camera_intrinsics_path.is_file():
            errors.append(f"Camera intrinsics JSON does not exist: {self.camera_intrinsics_path}")
            return
        try:
            with self.camera_intrinsics_path.open("r", encoding="utf-8") as intrinsics_file:
                data = json.load(intrinsics_file)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Cannot read camera intrinsics JSON: {exc}")
            return

        if not isinstance(data, dict):
            errors.append("Camera intrinsics JSON must contain an object.")
            return

        matrix = data.get("camera_matrix")
        if (
            not isinstance(matrix, list)
            or len(matrix) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in matrix)
            or any(not self._finite_number(value) for row in matrix for value in row)
        ):
            errors.append("Camera intrinsics camera_matrix must be a finite 3x3 numeric matrix.")

        distortion = data.get("distortion_coefficients")
        if isinstance(distortion, list) and len(distortion) == 1 and isinstance(distortion[0], list):
            distortion = distortion[0]
        if (
            not isinstance(distortion, list)
            or len(distortion) < 4
            or any(not self._finite_number(value) for value in distortion)
        ):
            errors.append("Camera intrinsics distortion_coefficients must contain at least four finite numbers.")

        image_size = data.get("image_size")
        if (
            not isinstance(image_size, list)
            or len(image_size) != 2
            or any(not self._finite_number(value) or float(value) <= 0 for value in image_size)
        ):
            errors.append("Camera intrinsics image_size must contain positive width and height values.")

        if not any("camera_matrix" in error or "distortion_coefficients" in error or "image_size" in error for error in errors):
            self.camera_intrinsics = data

    def _load_kalibr_results(self, errors: List[str]) -> None:
        """
        ==========================================
        Locate and validate Kalibr camera-chain and IMU calibration YAML files.

        Args:
            errors: Mutable collection receiving file and schema failures.
        ==========================================
        """
        if self.kalibr_results_dir is None:
            errors.append("Kalibr results folder was not selected.")
            return
        if not self.kalibr_results_dir.is_dir():
            errors.append(f"Kalibr results folder does not exist: {self.kalibr_results_dir}")
            return

        camera_chain_files = sorted(self.kalibr_results_dir.glob("camchain-imucam-*.yaml"))
        if not camera_chain_files:
            camera_chain_files = sorted(self.kalibr_results_dir.glob("camchain*.yaml"))
        imu_files = sorted(self.kalibr_results_dir.glob("imu-*.yaml"))
        if not imu_files:
            imu_files = sorted(self.kalibr_results_dir.glob("imu.yaml"))

        if not camera_chain_files or not imu_files:
            missing_outputs = []
            if not camera_chain_files:
                missing_outputs.append("camchain-imucam YAML")
            if not imu_files:
                missing_outputs.append("IMU calibration YAML")
            errors.append(
                f"Kalibr results folder is missing {', '.join(missing_outputs)}: {self.kalibr_results_dir}"
            )
            return

        self.kalibr_camera_chain_path = camera_chain_files[0]
        self.kalibr_imu_path = imu_files[0]
        try:
            self.kalibr_camera_chain_text = self.kalibr_camera_chain_path.read_text(encoding="utf-8")
            self.kalibr_imu_text = self.kalibr_imu_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"Cannot read Kalibr calibration YAML: {exc}")
            return

        camera_text = self.kalibr_camera_chain_text
        if not re.search(r"(?m)^cam0:\s*$", camera_text):
            errors.append(f"Kalibr camera-chain YAML has no cam0 entry: {self.kalibr_camera_chain_path.name}")
        transform_match = re.search(r"(?ms)^\s*T_cam_imu:\s*\n((?:\s*-\s*\[[^\]]+\]\s*\n?){4})", camera_text)
        if transform_match is None:
            errors.append("Kalibr camera-chain YAML is missing the 4x4 T_cam_imu transform.")
        else:
            rows = re.findall(r"\[([^\]]+)\]", transform_match.group(1))
            if len(rows) != 4 or any(len(self._numeric_values(row)) != 4 for row in rows):
                errors.append("Kalibr T_cam_imu must contain four rows of four numeric values.")
        intrinsics_match = re.search(r"(?m)^\s*intrinsics:\s*\[([^\]]+)\]", camera_text)
        if intrinsics_match is None or len(self._numeric_values(intrinsics_match.group(1))) != 4:
            errors.append("Kalibr camera-chain YAML must contain four camera intrinsics values.")
        resolution_match = re.search(r"(?m)^\s*resolution:\s*\[([^\]]+)\]", camera_text)
        if resolution_match is None or len(self._numeric_values(resolution_match.group(1))) != 2:
            errors.append("Kalibr camera-chain YAML must contain a two-value resolution.")
        shift_match = re.search(r"(?m)^\s*timeshift_cam_imu:\s*([-+\deE.]+)\s*$", camera_text)
        if shift_match is None or not self._finite_number(shift_match.group(1)):
            errors.append("Kalibr camera-chain YAML is missing a finite timeshift_cam_imu value.")

        imu_text = self.kalibr_imu_text
        if not re.search(r"(?m)^imu0:\s*$", imu_text):
            errors.append(f"Kalibr IMU YAML has no imu0 entry: {self.kalibr_imu_path.name}")
        for key in (
            "accelerometer_noise_density",
            "accelerometer_random_walk",
            "gyroscope_noise_density",
            "gyroscope_random_walk",
            "update_rate",
        ):
            match = re.search(rf"(?m)^\s*{key}:\s*([-+\deE.]+)\s*$", imu_text)
            if match is None or not self._finite_number(match.group(1)):
                errors.append(f"Kalibr IMU YAML is missing a valid {key} value.")

    def _load_runtime_calibration_values(self) -> None:
        """
        ==========================================
        Extract the camera-to-IMU rotation, time shift, and resolution from Kalibr YAML.
        ==========================================
        """
        camera_text = self.kalibr_camera_chain_text
        transform_match = re.search(
            r"(?ms)^\s*T_cam_imu:\s*\n((?:\s*-\s*\[[^\]]+\]\s*\n?){4})",
            camera_text,
        )
        if transform_match is None:
            raise RollingShutterCorrectionValidationError(
                ["Kalibr camera-chain YAML is missing the 4x4 T_cam_imu transform."]
            )
        transform_rows = [self._numeric_values(row) for row in re.findall(r"\[([^\]]+)\]", transform_match.group(1))]
        self._camera_to_imu_rotation = np.asarray([row[:3] for row in transform_rows[:3]], dtype=np.float64)

        shift_match = re.search(r"(?m)^\s*timeshift_cam_imu:\s*([-+\deE.]+)\s*$", camera_text)
        if shift_match is None:
            raise RollingShutterCorrectionValidationError(
                ["Kalibr camera-chain YAML is missing a finite timeshift_cam_imu value."]
            )
        self._camera_imu_time_shift_ns = int(round(float(shift_match.group(1)) * 1_000_000_000))
        resolution_match = re.search(r"(?m)^\s*resolution:\s*\[([^\]]+)\]", camera_text)
        if resolution_match is not None:
            resolution_values = self._numeric_values(resolution_match.group(1))
            if len(resolution_values) == 2:
                self.kalibr_resolution = (int(resolution_values[0]), int(resolution_values[1]))

    def load_imu_dataset(self, imu_csv_path: Path) -> int:
        """
        ==========================================
        Replace the IMU buffer with every gyroscope sample from a captured dataset CSV.

        Samples that share a coarse wall-clock timestamp are spread evenly up to the next
        distinct timestamp so the buffer is strictly increasing.

        Args:
            imu_csv_path: Path to the imu_data.csv written by the camera-IMU capture.

        Returns:
            Number of samples loaded.

        Raises:
            ValueError: If the file contains no usable samples.
        ==========================================
        """
        rows = []
        with Path(imu_csv_path).open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.reader(csv_file)
            next(reader, None)
            for row in reader:
                try:
                    values = (int(row[0]), float(row[1]), float(row[2]), float(row[3]))
                except (ValueError, IndexError):
                    continue
                if all(math.isfinite(value) for value in values[1:]):
                    rows.append(values)
        if not rows:
            raise ValueError(f"IMU CSV contains no usable gyroscope samples: {imu_csv_path}")

        timestamps = np.asarray([row[0] for row in rows], dtype=np.int64)
        gyros_imu = np.asarray([row[1:4] for row in rows], dtype=np.float64)
        order = np.argsort(timestamps, kind="stable")
        timestamps = timestamps[order]
        gyros_imu = gyros_imu[order]

        unique, first_index, counts = np.unique(timestamps, return_index=True, return_counts=True)
        if len(unique) > 1:
            last_gap = int(unique[-1] - unique[-2])
            next_unique = np.append(unique[1:], unique[-1] + last_gap)
        else:
            next_unique = unique + 1_000_000
        step = (next_unique - unique).astype(np.float64) / counts
        group = np.repeat(np.arange(len(unique)), counts)
        within = np.arange(len(timestamps)) - first_index[group]
        spread = unique[group] + (within * step[group]).astype(np.int64)

        gyros_camera = gyros_imu @ self._camera_to_imu_rotation.T
        with self._imu_lock:
            self._imu_samples = deque(zip(spread.tolist(), list(gyros_camera)))
        return len(spread)

    def _correct_dataset_frame(
        self,
        image_path: Path,
        output_path: Path,
        cancel_event: Optional[threading.Event],
        include_original: bool = False,
    ) -> Tuple[str, Optional[str]]:
        """
        ==========================================
        Read, correct, and write one dataset frame named by its timestamp in nanoseconds.

        Args:
            image_path: Source image whose stem is the frame arrival timestamp.
            output_path: Destination for the corrected image.
            cancel_event: Optional event that aborts work before the frame starts.
            include_original: Stack the original above the corrected image.

        Returns:
            A status of corrected, skipped, failed, or cancelled, and an optional reason.
        ==========================================
        """
        if cancel_event is not None and cancel_event.is_set():
            return "cancelled", None
        frame = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if frame is None:
            return "failed", f"{image_path.name}: cannot read image"
        try:
            corrected = self.correct_frame(frame, int(image_path.stem))
        except ValueError as exc:
            return "skipped", f"{image_path.name}: {exc}"
        if include_original:
            divider = np.zeros((10, *frame.shape[1:]), dtype=frame.dtype)
            white = np.iinfo(frame.dtype).max
            divider[:, (np.arange(frame.shape[1]) // 10) % 2 == 1] = white
            if frame.ndim == 3 and frame.shape[2] == 4:
                divider[:, :, 3] = white
            corrected = np.concatenate((frame, divider, corrected), axis=0)
        if not cv2.imwrite(str(output_path), corrected):
            return "failed", f"{image_path.name}: cannot write corrected image"
        return "corrected", None

    def correct_dataset(
        self,
        dataset_dir: str,
        time_offset_ms: float = 0.0,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        max_workers: int = 4,
        include_original: bool = False,
    ) -> RollingShutterDatasetResult:
        """
        ==========================================
        Correct every image of a recorded camera-IMU dataset using its logged IMU data.

        Corrected images are written to a new _aligned output folder and named with their
        one-based position in the complete input sequence plus their source timestamp. This
        keeps output numbering stable when a frame is skipped.

        Args:
            dataset_dir: Dataset folder containing images/<timestamp_ns>.png and imu_data.csv.
            time_offset_ms: Extra IMU time offset added to the Kalibr shift; positive samples the IMU later.
            progress_callback: Optional callable receiving (completed, total) after each frame.
            cancel_event: Optional event that stops processing of the remaining frames.
            max_workers: Number of frames processed in parallel.
            include_original: Save original and corrected images together with a divider.

        Returns:
            Counts, output folder, and the first problem encountered.

        Raises:
            RollingShutterCorrectionValidationError: If the dataset folder is incomplete.
        ==========================================
        """
        dataset_path = Path(str(dataset_dir or "").strip()).expanduser()
        images_dir = dataset_path / "images"
        imu_csv_path = dataset_path / "imu_data.csv"
        errors: List[str] = []
        if not dataset_path.is_dir():
            raise RollingShutterCorrectionValidationError([f"Dataset folder does not exist: {dataset_path}"])
        if not imu_csv_path.is_file():
            errors.append(f"Dataset is missing imu_data.csv: {imu_csv_path}")
        image_paths = (
            sorted(
                (path for path in images_dir.glob("*.png") if path.stem.isdigit()),
                key=lambda path: int(path.stem),
            )
            if images_dir.is_dir()
            else []
        )
        if not image_paths:
            errors.append(f"Dataset has no <timestamp_ns>.png images in: {images_dir}")
        if not math.isfinite(float(time_offset_ms)):
            errors.append("Time offset must be a finite number.")
        if errors:
            raise RollingShutterCorrectionValidationError(errors)

        try:
            self.load_imu_dataset(imu_csv_path)
        except (OSError, ValueError) as exc:
            raise RollingShutterCorrectionValidationError([str(exc)]) from exc
        self.time_offset_ns = int(round(float(time_offset_ms) * 1_000_000))

        output_name = f"offset_{float(time_offset_ms):+.1f}ms"
        if include_original:
            output_name += "_comparison"
        output_dir = dataset_path / "rolling_shutter_corrected" / f"{output_name}_aligned"
        corrected_dir = output_dir / "corrected"
        corrected_dir.mkdir(parents=True, exist_ok=True)

        started = time.monotonic()
        total = len(image_paths)
        counts = {"corrected": 0, "skipped": 0, "failed": 0, "cancelled": 0}
        first_problem: Optional[str] = None
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            futures = [
                pool.submit(
                    self._correct_dataset_frame,
                    path,
                    corrected_dir / f"{source_frame_index:04d}_{path.name}",
                    cancel_event,
                    include_original,
                )
                for source_frame_index, path in enumerate(image_paths, start=1)
            ]
            for future in as_completed(futures):
                try:
                    status, message = future.result()
                except Exception as exc:  # worker failure must not abort the whole run
                    status, message = "failed", str(exc)
                counts[status] += 1
                if message and first_problem is None:
                    first_problem = message
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total)

        elapsed = time.monotonic() - started
        result = RollingShutterDatasetResult(
            output_dir=output_dir,
            total_frames=total,
            corrected_frames=counts["corrected"],
            skipped_frames=counts["skipped"],
            failed_frames=counts["failed"],
            first_problem=first_problem,
            cancelled=counts["cancelled"] > 0,
            elapsed_s=elapsed,
        )
        with (output_dir / "correction_settings.json").open("w", encoding="utf-8") as settings_file:
            json.dump(
                {
                    "dataset": str(dataset_path),
                    "time_offset_ms": float(time_offset_ms),
                    "include_original": include_original,
                    "kalibr_time_shift_ms": self._camera_imu_time_shift_ns / 1e6,
                    "kalibr_results_dir": str(self.kalibr_results_dir),
                    "total_frames": total,
                    "corrected_frames": result.corrected_frames,
                    "skipped_frames": result.skipped_frames,
                    "failed_frames": result.failed_frames,
                    "first_problem": first_problem,
                },
                settings_file,
                indent=2,
            )
        return result

    @staticmethod
    def _rotation_matrix(rotation_vector: np.ndarray) -> np.ndarray:
        """
        ==========================================
        Convert an axis-angle rotation vector into a 3x3 rotation matrix.

        Args:
            rotation_vector: Rotation axis multiplied by its angle in radians.

        Returns:
            The corresponding rotation matrix.
        ==========================================
        """
        angle = float(np.linalg.norm(rotation_vector))
        if angle < 1e-12:
            return np.eye(3, dtype=np.float64)
        axis = rotation_vector / angle
        x, y, z = axis
        skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
        return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)

    def _interpolated_gyro(self, timestamp_ns: int, samples: List[Tuple[int, np.ndarray]]) -> np.ndarray:
        """
        ==========================================
        Linearly interpolate angular velocity at a timestamp within buffered samples.

        Args:
            timestamp_ns: Requested monotonic timestamp.
            samples: Ordered timestamp and camera-frame gyro pairs.

        Returns:
            Interpolated 3-axis angular velocity in radians per second.

        Raises:
            ValueError: If samples do not bracket the requested timestamp.
        ==========================================
        """
        timestamps = [sample[0] for sample in samples]
        index = int(np.searchsorted(timestamps, timestamp_ns, side="left"))
        if index < len(samples) and samples[index][0] == timestamp_ns:
            return samples[index][1]
        if index == 0 or index >= len(samples):
            raise ValueError("IMU buffer does not cover the frame readout interval.")
        t0, gyro0 = samples[index - 1]
        t1, gyro1 = samples[index]
        fraction = (timestamp_ns - t0) / float(t1 - t0)
        return gyro0 + fraction * (gyro1 - gyro0)

    def _integrate_row_rotations(
        self,
        row_imu_times: List[int],
        midpoint_imu_time: int,
        samples: List[Tuple[int, np.ndarray]],
    ) -> List[np.ndarray]:
        """
        ==========================================
        Integrate gyro samples once and calculate the rotation for every image row.

        Args:
            row_imu_times: IMU-clock timestamp corresponding to each image row.
            midpoint_imu_time: IMU-clock timestamp used as the corrected-frame reference.
            samples: Ordered timestamp and camera-frame gyro pairs.

        Returns:
            Per-row rotations relative to the frame midpoint.

        Raises:
            ValueError: If buffered IMU samples do not cover the required interval.
        ==========================================
        """
        lower = min(min(row_imu_times), midpoint_imu_time)
        upper = max(max(row_imu_times), midpoint_imu_time)
        sample_times = np.asarray([sample[0] for sample in samples], dtype=np.int64)
        if lower < sample_times[0] or upper > sample_times[-1]:
            raise ValueError("IMU buffer does not cover the frame readout interval.")

        sample_gyros = np.asarray([sample[1] for sample in samples], dtype=np.float64)
        first = int(np.searchsorted(sample_times, lower, side="left"))
        last = int(np.searchsorted(sample_times, upper, side="right"))
        interval_times = sample_times[first:last]
        knots = np.unique(
            np.concatenate(
                (
                    np.asarray(row_imu_times, dtype=np.int64),
                    np.asarray([midpoint_imu_time, lower, upper], dtype=np.int64),
                    interval_times,
                )
            )
        )
        interpolated_gyros = np.column_stack(
            [np.interp(knots, sample_times, sample_gyros[:, axis]) for axis in range(3)]
        )

        cumulative_rotations = [np.eye(3, dtype=np.float64)]
        for index in range(1, len(knots)):
            dt = (int(knots[index]) - int(knots[index - 1])) * 1e-9
            average_gyro = 0.5 * (interpolated_gyros[index - 1] + interpolated_gyros[index])
            cumulative_rotations.append(
                cumulative_rotations[-1] @ self._rotation_matrix(average_gyro * dt)
            )

        midpoint_index = int(np.searchsorted(knots, midpoint_imu_time))
        midpoint_rotation = cumulative_rotations[midpoint_index]
        row_indices = np.searchsorted(knots, np.asarray(row_imu_times, dtype=np.int64))
        return [
            midpoint_rotation.T @ cumulative_rotations[int(row_index)]
            for row_index in row_indices
        ]

    def correct_frame(self, frame: np.ndarray, frame_arrival_timestamp_ns: int) -> np.ndarray:
        """
        ==========================================
        Correct rotational rolling-shutter distortion using timestamped gyro samples.
        ==========================================
        """
        if frame is None or frame.ndim not in (2, 3):
            raise ValueError("frame must be a grayscale or color image array")
        height, width = frame.shape[:2]
        intrinsics_size = self.camera_intrinsics.get("image_size", [])
        if len(intrinsics_size) == 2 and (int(intrinsics_size[0]), int(intrinsics_size[1])) != (width, height):
            raise ValueError(
                f"Frame resolution {width}x{height} does not match camera intrinsics "
                f"{int(intrinsics_size[0])}x{int(intrinsics_size[1])}."
            )
        if self.kalibr_resolution is not None and self.kalibr_resolution != (width, height):
            raise ValueError(
                f"Frame resolution {width}x{height} does not match Kalibr calibration "
                f"{self.kalibr_resolution[0]}x{self.kalibr_resolution[1]}."
            )
        timing_matches = [
            record for record in self.timing_calibrations
            if int(record["width"]) == width and int(record["height"]) == height
        ]
        if not timing_matches:
            raise ValueError(f"No rolling-shutter timing calibration matches frame resolution {width}x{height}.")

        readout_ns = int(round(float(timing_matches[0]["rolling_shutter_readout_time_ms"]) * 1_000_000))
        frame_midpoint_ns = int(frame_arrival_timestamp_ns) - readout_ns // 2
        camera_times = [
            int(frame_arrival_timestamp_ns) - readout_ns
            + int(round((row / max(1, height - 1)) * readout_ns))
            for row in range(height)
        ]
        time_shift_ns = self._camera_imu_time_shift_ns + int(self.time_offset_ns)
        imu_times = [timestamp + time_shift_ns for timestamp in camera_times]
        imu_midpoint_ns = frame_midpoint_ns + time_shift_ns

        with self._imu_lock:
            samples = list(self._imu_samples)
        if len(samples) < 2:
            raise ValueError("Waiting for timestamped IMU samples before the frame readout interval.")
        row_rotations = self._integrate_row_rotations(imu_times, imu_midpoint_ns, samples)

        camera_matrix = np.asarray(self.camera_intrinsics["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(self.camera_intrinsics["distortion_coefficients"], dtype=np.float64).reshape(-1)
        if distortion.size == 5:
            k1, k2, p1, p2, k3 = distortion
        else:
            k1, k2, p1, p2 = distortion[:4]
            k3 = distortion[4] if distortion.size > 4 else 0.0

        fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
        cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
        output_x, output_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        output_pixels = np.stack((output_x, output_y), axis=-1).reshape(-1, 1, 2)
        normalized_points = cv2.undistortPoints(
            output_pixels,
            camera_matrix,
            distortion,
        ).reshape(height, width, 2)
        x_undistorted = normalized_points[:, :, 0]
        y_undistorted = normalized_points[:, :, 1]
        map_x = np.empty((height, width), dtype=np.float32)
        map_y = np.empty((height, width), dtype=np.float32)

        for row, rotation in enumerate(row_rotations):
            rays = np.vstack((x_undistorted[row], y_undistorted[row], np.ones(width)))
            source_rays = rotation.T @ rays
            z = np.where(np.abs(source_rays[2]) < 1e-12, 1e-12, source_rays[2])
            x = source_rays[0] / z
            y = source_rays[1] / z
            radius_sq = x * x + y * y
            radial = 1.0 + k1 * radius_sq + k2 * radius_sq**2 + k3 * radius_sq**3
            x_distorted = x * radial + 2.0 * p1 * x * y + p2 * (radius_sq + 2.0 * x * x)
            y_distorted = y * radial + p1 * (radius_sq + 2.0 * y * y) + 2.0 * p2 * x * y
            map_x[row] = (fx * x_distorted + cx).astype(np.float32)
            map_y[row] = (fy * y_distorted + cy).astype(np.float32)

        corrected = cv2.remap(
            frame,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        self.last_correction_status = "Rotational rolling-shutter correction applied."
        return corrected