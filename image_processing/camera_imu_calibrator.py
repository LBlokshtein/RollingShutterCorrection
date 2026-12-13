import csv
import json
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class CameraImuCaptureSummary:
    """Summary of one completed camera-IMU capture session."""

    output_dir: Path
    image_count: int
    imu_sample_count: int
    duration_s: float


@dataclass
class CameraImuDatasetValidation:
    """Result of validating a camera-IMU dataset folder."""

    dataset_dir: Path
    image_count: int
    imu_sample_count: int


@dataclass
class CameraImuCalibrationResult:
    """Summary of one completed Kalibr camera-to-IMU calibration run."""

    results_dir: Path
    report_text: str
    output_files: List[Path] = field(default_factory=list)


class CameraImuCalibrator:
    """
    ==========================================
    Capture synchronized camera/IMU datasets and prepare camera-to-IMU calibration.
    ==========================================
    """

    def __init__(
        self,
        image_directory: Optional[str] = None,
        imu_log_path: Optional[str] = None,
        camera_intrinsics_path: Optional[str] = None,
        output_root: Optional[str] = None,
    ) -> None:
        """
        ==========================================
        Initialize camera-to-IMU calibration dataset paths.
        ==========================================
        """
        self.image_directory = Path(image_directory) if image_directory else None
        self.imu_log_path = Path(imu_log_path) if imu_log_path else None
        self.camera_intrinsics_path = (
            Path(camera_intrinsics_path) if camera_intrinsics_path else None
        )

        if output_root is None:
            output_root = Path(__file__).resolve().parent.parent / "data" / "camera_imu_datasets"
        self.output_root = Path(output_root)

        self._session_dir: Optional[Path] = None
        self._images_dir: Optional[Path] = None
        self._imu_csv_file = None
        self._imu_csv_writer = None
        self._counts_lock = threading.Lock()
        self._image_count = 0
        self._imu_sample_count = 0
        self._dropped_image_count = 0
        self._session_start_time: Optional[float] = None
        self._is_active = False

        self._image_queue: "queue.Queue" = queue.Queue(maxsize=256)
        self._image_writer_thread: Optional[threading.Thread] = None
        self._image_writer_stop_event = threading.Event()

    @property
    def is_active(self) -> bool:
        """
        ==========================================
        Return True while a capture session is running.
        ==========================================
        """
        return bool(self._is_active)

    @property
    def image_count(self) -> int:
        """
        ==========================================
        Return the number of images saved in the active session.
        ==========================================
        """
        with self._counts_lock:
            return int(self._image_count)

    @property
    def imu_sample_count(self) -> int:
        """
        ==========================================
        Return the number of IMU samples saved in the active session.
        ==========================================
        """
        with self._counts_lock:
            return int(self._imu_sample_count)

    @property
    def dropped_image_count(self) -> int:
        """
        ==========================================
        Return the number of frames dropped because the write queue was full.
        ==========================================
        """
        with self._counts_lock:
            return int(self._dropped_image_count)

    def start_capture_session(self, purpose: str = "camera_imu_calibration") -> Path:
        """
        ==========================================
        Create a timestamped dataset folder, save its purpose, and open its log files.

        Args:
            purpose: Intended use, either camera_imu_calibration or rolling_shutter_test.
        ==========================================
        """
        if self._is_active:
            raise RuntimeError("A capture session is already active.")
        if purpose not in ("camera_imu_calibration", "rolling_shutter_test"):
            raise ValueError(f"Unsupported camera-IMU dataset purpose: {purpose}")

        session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = self.output_root / session_name
        self.output_root.mkdir(parents=True, exist_ok=True)
        suffix = 0
        while True:
            try:
                session_dir.mkdir()
                break
            except FileExistsError:
                suffix += 1
                session_dir = self.output_root / f"{session_name}_{suffix}"
        images_dir = session_dir / "images"
        images_dir.mkdir()
        purpose_labels = {
            "camera_imu_calibration": "Camera-IMU calibration (checkerboard)",
            "rolling_shutter_test": "Rolling-shutter correction test",
        }
        dataset_info = {
            "schema_version": 1,
            "purpose": purpose,
            "purpose_label": purpose_labels[purpose],
            "capture_started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "imu_timing": (
                "imu_data.csv uses ESP32 timestamps mapped to PC wall time from packet receipt times. "
                "A clock drift estimate is used when enough data is available. The mapping retains "
                "an unknown serial delay; raw timestamps are preserved in imu_data_raw.csv."
            ),
        }
        with (session_dir / "dataset_info.json").open("w", encoding="utf-8") as info_file:
            json.dump(dataset_info, info_file, indent=2)

        imu_csv_file = open(session_dir / "imu_data_raw.csv", "w", newline="", encoding="utf-8")
        imu_csv_writer = csv.writer(imu_csv_file)
        imu_csv_writer.writerow(
            ["host_receive_wall_ns", "gyroX_rads", "gyroY_rads", "gyroZ_rads",
             "accX_mps2", "accY_mps2", "accZ_mps2", "host_receive_monotonic_ns",
             "device_timestamp_us", "device_timestamp_version"]
        )

        self._session_dir = session_dir
        self._images_dir = images_dir
        self._imu_csv_file = imu_csv_file
        self._imu_csv_writer = imu_csv_writer
        with self._counts_lock:
            self._image_count = 0
            self._imu_sample_count = 0
            self._dropped_image_count = 0
        self._session_start_time = time.time()
        self._is_active = True

        self._image_writer_stop_event.clear()
        self._image_writer_thread = threading.Thread(target=self._image_writer_loop, daemon=True)
        self._image_writer_thread.start()
        return session_dir

    def log_image(self, frame: np.ndarray, timestamp_ns: Optional[int] = None) -> None:
        """
        ==========================================
        Queue one system-timestamped camera frame for background disk writing.
        ==========================================
        """
        if not self._is_active or self._images_dir is None:
            return

        try:
            # Copy now: the caller's frame buffer may be reused/overwritten right after this call.
            image_timestamp_ns = time.time_ns() if timestamp_ns is None else int(timestamp_ns)
            self._image_queue.put_nowait((image_timestamp_ns, frame.copy()))
        except queue.Full:
            with self._counts_lock:
                self._dropped_image_count += 1

    def _image_writer_loop(self) -> None:
        """
        ==========================================
        Write queued frames to disk on a background thread so capture stays non-blocking.
        ==========================================
        """
        while True:
            try:
                timestamp_ns, frame = self._image_queue.get(timeout=0.2)
            except queue.Empty:
                if self._image_writer_stop_event.is_set() and self._image_queue.empty():
                    return
                continue

            images_dir = self._images_dir
            if images_dir is not None:
                cv2.imwrite(str(images_dir / f"{timestamp_ns}.png"), frame)
                with self._counts_lock:
                    self._image_count += 1

    def log_imu_sample(
        self,
        accX_g: Optional[float],
        accY_g: Optional[float],
        accZ_g: Optional[float],
        gyroX_dps: Optional[float],
        gyroY_dps: Optional[float],
        gyroZ_dps: Optional[float],
        timestamp_ns: Optional[int] = None,
        monotonic_timestamp_ns: Optional[int] = None,
        device_timestamp_us: Optional[int] = None,
        device_timestamp_version: Optional[int] = None,
    ) -> None:
        """
        ==========================================
        Save an IMU sample and its original device and host timestamps.
        ==========================================
        """
        if not self._is_active or self._imu_csv_writer is None:
            return
        if None in (accX_g, accY_g, accZ_g, gyroX_dps, gyroY_dps, gyroZ_dps):
            return

        gravity_mps2 = 9.80665
        deg_to_rad = 3.141592653589793 / 180.0
        self._imu_csv_writer.writerow(
            [
                timestamp_ns,
                gyroX_dps * deg_to_rad,
                gyroY_dps * deg_to_rad,
                gyroZ_dps * deg_to_rad,
                accX_g * gravity_mps2,
                accY_g * gravity_mps2,
                accZ_g * gravity_mps2,
                monotonic_timestamp_ns,
                device_timestamp_us,
                device_timestamp_version,
            ]
        )
        with self._counts_lock:
            self._imu_sample_count += 1

    def stop_capture_session(self) -> CameraImuCaptureSummary:
        """
        ==========================================
        Stop accepting new samples, flush queued images, and return a capture summary.
        ==========================================
        """
        if not self._is_active or self._session_dir is None or self._session_start_time is None:
            raise RuntimeError("No capture session is active.")

        self._is_active = False

        self._image_writer_stop_event.set()
        if self._image_writer_thread is not None:
            self._image_writer_thread.join()
            self._image_writer_thread = None

        if self._imu_csv_file is not None:
            self._imu_csv_file.close()

        with self._counts_lock:
            image_count = self._image_count
            imu_sample_count = self._imu_sample_count

        summary = CameraImuCaptureSummary(
            output_dir=self._session_dir,
            image_count=image_count,
            imu_sample_count=imu_sample_count,
            duration_s=time.time() - self._session_start_time,
        )

        session_dir = self._session_dir
        self._session_dir = None
        self._images_dir = None
        self._imu_csv_file = None
        self._imu_csv_writer = None
        self._finalize_imu_timestamps(session_dir)
        return summary

    @staticmethod
    def _finalize_imu_timestamps(session_dir: Path) -> None:
        """Map device time to PC wall time using receipt times and a drift estimate."""
        raw_path = session_dir / "imu_data_raw.csv"
        with raw_path.open("r", newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            rows = list(reader)

        columns = ["timestamp_ns", "gyroX_rads", "gyroY_rads", "gyroZ_rads",
                   "accX_mps2", "accY_mps2", "accZ_mps2"]
        timestamps = []
        if rows:
            device_times = []
            host_times = []
            wall_times = []
            wall_offsets = []
            previous_device = None
            previous_host = None
            rollover = 0
            version = None
            for row in rows:
                try:
                    device = int(row["device_timestamp_us"])
                    packet_version = int(row["device_timestamp_version"])
                    host = int(row["host_receive_monotonic_ns"])
                    wall = int(row["host_receive_wall_ns"])
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"Missing or invalid IMU timing data in {raw_path}") from exc
                if packet_version not in (1, 2) or (version is not None and packet_version != version):
                    raise ValueError("IMU timestamp protocol changed or is unsupported during capture.")
                version = packet_version
                modulus = (1 << 32) * (1000 if version == 1 else 1)
                if not 0 <= device < modulus:
                    raise ValueError("IMU device timestamp is out of range.")
                if previous_host is not None and host < previous_host:
                    raise ValueError("PC monotonic timestamps moved backwards during capture.")
                if previous_device is not None and device < previous_device:
                    if previous_device - device <= modulus // 2:
                        raise ValueError("IMU timestamp moved backwards; the ESP32 may have restarted.")
                    rollover += modulus
                device_times.append(device + rollover)
                host_times.append(host)
                wall_times.append(wall)
                wall_offsets.append(wall - host)
                previous_device = device
                previous_host = host

            # Compare window medians: Windows' monotonic clock can have ~16 ms ticks.
            host_elapsed = np.asarray([host - host_times[0] for host in host_times], dtype=np.int64)
            host_windows = host_elapsed // 1_000_000_000
            window_ids, window_counts = np.unique(host_windows, return_counts=True)
            starts = np.searchsorted(host_windows, window_ids)
            relative_wall_offsets = np.asarray(
                [value - wall_offsets[0] for value in wall_offsets], dtype=np.int64
            )
            clock_medians = [
                float(np.median(relative_wall_offsets[start:start + count]))
                for start, count in zip(starts, window_counts) if count >= 20
            ]
            if len(clock_medians) >= 2 and max(clock_medians) - min(clock_medians) > 10_000_000:
                raise ValueError("PC wall clock changed during capture; camera and IMU timing cannot be aligned reliably.")

            device_origin_ns = device_times[0] * 1000
            wall_origin_ns = wall_times[0]
            device_elapsed = np.asarray([value * 1000 - device_origin_ns for value in device_times], dtype=np.float64)
            offsets = np.asarray(
                [(wall - wall_origin_ns) - int(elapsed) for wall, elapsed in zip(wall_times, device_elapsed)],
                dtype=np.float64,
            )
            # Use one median per five-second window so packet bursts do not dominate the clock fit.
            windows = (device_elapsed // 5_000_000_000).astype(np.int64)
            centers = []
            medians = []
            window_ids, window_counts = np.unique(windows, return_counts=True)
            minimum_count = max(3, int(np.median(window_counts) / 2))
            starts = np.searchsorted(windows, window_ids)
            for start, count in zip(starts, window_counts):
                if count < minimum_count:
                    continue
                section = slice(start, start + count)
                centers.append(float(np.median(device_elapsed[section])))
                medians.append(float(np.median(offsets[section])))
            drift = 0.0
            if device_elapsed[-1] >= 10_000_000_000 and len(centers) >= 3:
                centered = np.asarray(centers) - np.mean(centers)
                drift = float(np.dot(centered, np.asarray(medians) - np.mean(medians)) / np.dot(centered, centered))
                if abs(drift) > 0.01:
                    raise ValueError("Unable to estimate a plausible ESP32 clock rate from receipt times.")
            offset = float(np.median(offsets - drift * device_elapsed))
            timestamps = [
                wall_origin_ns + int(round(elapsed * (1.0 + drift) + offset))
                for elapsed in device_elapsed
            ]

        temporary_path = session_dir / "imu_data.csv.tmp"
        try:
            with temporary_path.open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target)
                writer.writerow(columns)
                for timestamp, row in zip(timestamps, rows):
                    writer.writerow([timestamp] + [row[column] for column in columns[1:]])
            temporary_path.replace(session_dir / "imu_data.csv")
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def validate_dataset(self, dataset_dir: str) -> CameraImuDatasetValidation:
        """
        ==========================================
        Validate the camera and IMU calibration dataset.
        ==========================================
        """
        dataset_path = Path(dataset_dir)
        if not dataset_path.is_dir():
            raise ValueError(f"Dataset folder does not exist: {dataset_path}")

        images_dir = dataset_path / "images"
        image_paths = sorted(images_dir.glob("*.png")) if images_dir.is_dir() else []
        if not image_paths:
            raise ValueError(f"No PNG images found in: {images_dir}")

        imu_csv_path = dataset_path / "imu_data.csv"
        if not imu_csv_path.is_file():
            raise ValueError(f"Missing imu_data.csv in: {dataset_path}")

        with imu_csv_path.open("r", newline="", encoding="utf-8") as imu_file:
            rows = list(csv.reader(imu_file))
        imu_sample_count = max(0, len(rows) - 1)
        if imu_sample_count == 0:
            raise ValueError(f"No IMU samples found in: {imu_csv_path}")

        return CameraImuDatasetValidation(
            dataset_dir=dataset_path,
            image_count=len(image_paths),
            imu_sample_count=imu_sample_count,
        )

    def export_kalibr_dataset(
        self,
        dataset_dir: str,
        target_cols: int = 10,
        target_rows: int = 7,
        square_size_m: float = 0.03,
    ) -> Path:
        """
        ==========================================
        Export camera and IMU data in a Kalibr-compatible folder.
        ==========================================
        """
        validation = self.validate_dataset(dataset_dir)
        dataset_path = validation.dataset_dir
        export_dir = dataset_path / "kalibr_export"
        cam0_dir = export_dir / "cam0"
        export_dir.mkdir(parents=True, exist_ok=True)
        cam0_dir.mkdir(parents=True, exist_ok=True)

        for image_path in (dataset_path / "images").glob("*.png"):
            shutil.copy2(image_path, cam0_dir / image_path.name)

        with (dataset_path / "imu_data.csv").open("r", newline="", encoding="utf-8") as source:
            rows = list(csv.reader(source))
        with (export_dir / "imu0.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(["timestamp", "omega_x", "omega_y", "omega_z", "alpha_x", "alpha_y", "alpha_z"])
            writer.writerows(rows[1:])

        (export_dir / "target.yaml").write_text(
            "target_type: 'checkerboard'\n"
            f"targetCols: {int(target_cols)}\n"
            f"targetRows: {int(target_rows)}\n"
            f"rowSpacingMeters: {float(square_size_m)}\n"
            f"colSpacingMeters: {float(square_size_m)}\n",
            encoding="utf-8",
        )
        (export_dir / "imu.yaml").write_text(
            "accelerometer_noise_density: 0.006\n"
            "accelerometer_random_walk: 0.0002\n"
            "gyroscope_noise_density: 0.0004\n"
            "gyroscope_random_walk: 0.000004\n"
            "rostopic: /imu0\n"
            "update_rate: 200.0\n",
            encoding="utf-8",
        )

        if self.camera_intrinsics_path is None or not self.camera_intrinsics_path.is_file():
            raise ValueError("Camera intrinsics calibration file is required before running Kalibr.")
        with self.camera_intrinsics_path.open("r", encoding="utf-8") as intrinsics_file:
            intrinsics = json.load(intrinsics_file)
        matrix = intrinsics["camera_matrix"]
        distortion = intrinsics["distortion_coefficients"]
        distortion = distortion[0] if distortion and isinstance(distortion[0], list) else distortion
        image_size = intrinsics["image_size"]
        (export_dir / "camchain.yaml").write_text(
            "cam0:\n"
            "  rostopic: /cam0/image_raw\n"
            "  camera_model: pinhole\n"
            f"  intrinsics: [{matrix[0][0]}, {matrix[1][1]}, {matrix[0][2]}, {matrix[1][2]}]\n"
            "  distortion_model: radtan\n"
            f"  distortion_coeffs: [{distortion[0]}, {distortion[1]}, {distortion[2]}, {distortion[3]}]\n"
            f"  resolution: [{image_size[0]}, {image_size[1]}]\n",
            encoding="utf-8",
        )
        return export_dir

    def run_calibration(
        self,
        dataset_dir: str,
        target_cols: int = 10,
        target_rows: int = 7,
        square_size_m: float = 0.03,
        docker_image: str = "stereolabs/kalibr:latest",
        docker_executable: str = "docker",
        timeout_s: float = 1800.0,
    ) -> CameraImuCalibrationResult:
        """
        ==========================================
        Export the dataset and run Kalibr camera-to-IMU calibration in Docker.
        ==========================================
        """
        if not Path(docker_executable).exists() and shutil.which(docker_executable) is None:
            raise RuntimeError(f"Docker executable was not found: {docker_executable}")
        export_dir = self.export_kalibr_dataset(dataset_dir, target_cols, target_rows, square_size_m)
        volume = f"{export_dir.resolve()}:/data"
        docker_runtime = ["-w", "/data", "-e", "MPLBACKEND=Agg", "-e", "QT_QPA_PLATFORM=offscreen"]

        bag_command = [
            docker_executable, "run", "--rm", *docker_runtime, "-v", volume, docker_image,
            "kalibr_bagcreater", "--folder", "/data", "--output-bag", "/data/dataset.bag",
        ]
        bag_result = subprocess.run(bag_command, capture_output=True, text=True, timeout=timeout_s)
        if bag_result.returncode != 0:
            raise RuntimeError(f"Kalibr bag creation failed:\n{bag_result.stdout[-2000:]}\n{bag_result.stderr[-2000:]}")

        calibration_command = [
            docker_executable, "run", "--rm", *docker_runtime, "-v", volume, docker_image,
            "kalibr_calibrate_imu_camera",
            "--bag", "/data/dataset.bag",
            "--cam", "/data/camchain.yaml",
            "--imu", "/data/imu.yaml",
            "--target", "/data/target.yaml",
            "--dont-show-report",
        ]
        calibration_result = subprocess.run(
            calibration_command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )

        results_dir = Path(dataset_dir) / "kalibr_results"
        results_dir.mkdir(parents=True, exist_ok=True)
        output_files: List[Path] = []
        for result_file in export_dir.iterdir():
            if result_file.is_file():
                destination = results_dir / result_file.name
                shutil.copy2(result_file, destination)
                output_files.append(destination)

        if calibration_result.returncode != 0 and not output_files:
            raise RuntimeError(
                f"Kalibr camera-IMU calibration failed:\n"
                f"{calibration_result.stdout[-2000:]}\n{calibration_result.stderr[-2000:]}"
            )

        report_text = calibration_result.stdout[-6000:]
        if calibration_result.returncode != 0:
            report_text = (
                "Kalibr produced calibration output, but exited with a report-generation warning.\n\n"
                f"{report_text}\n{calibration_result.stderr[-2000:]}"
            )

        return CameraImuCalibrationResult(
            results_dir=results_dir,
            report_text=report_text,
            output_files=output_files,
        )

    def load_result(self) -> dict:
        """
        ==========================================
        Load a future camera-to-IMU calibration result.
        ==========================================
        """
        raise NotImplementedError("Camera-IMU calibration result loading is not implemented yet.")
