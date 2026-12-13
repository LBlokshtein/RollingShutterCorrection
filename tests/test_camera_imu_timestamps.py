import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_processing.camera_imu_calibrator import CameraImuCalibrator


class CameraImuTimestampTests(unittest.TestCase):
    def test_capture_maps_microseconds_with_drift_and_rollover(self):
        with tempfile.TemporaryDirectory() as directory:
            calibrator = CameraImuCalibrator(output_root=directory)
            session = calibrator.start_capture_session()
            modulus = 1 << 32
            start_us = modulus - 15_000_000
            mono_origin = 100_000_000_000
            wall_origin = 1_796_000_000_000_000_000
            for i in range(301):
                elapsed_us = i * 100_000
                latency_ns = 2_000_000 if i % 10 else 8_000_000
                elapsed_ns = elapsed_us * 1000 + elapsed_us // 10
                calibrator.log_imu_sample(
                    1, 0, 0, 0, 1, 0,
                    timestamp_ns=wall_origin + elapsed_ns + latency_ns,
                    monotonic_timestamp_ns=mono_origin + elapsed_ns + latency_ns,
                    device_timestamp_us=(start_us + elapsed_us) % modulus,
                    device_timestamp_version=2,
                )
            calibrator.stop_capture_session()
            with (session / "imu_data.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 301)
            first = int(rows[0]["timestamp_ns"])
            last = int(rows[-1]["timestamp_ns"])
            self.assertAlmostEqual((last - first) / 1e9, 30.003, delta=0.00005)
            self.assertAlmostEqual((first - wall_origin) / 1e6, 2.0, delta=0.1)
            self.assertAlmostEqual(float(rows[0]["accX_mps2"]), 9.80665)
            self.assertTrue((session / "imu_data_raw.csv").is_file())

    def test_legacy_millisecond_rollover(self):
        with tempfile.TemporaryDirectory() as directory:
            calibrator = CameraImuCalibrator(output_root=directory)
            session = calibrator.start_capture_session()
            for i, timestamp_us in enumerate(((2**32 - 1) * 1000, 0, 1000)):
                calibrator.log_imu_sample(
                    0, 0, 0, 0, 0, 0,
                    timestamp_ns=1_700_000_000_000_000_000 + i * 1_000_000,
                    monotonic_timestamp_ns=100_000_000 + i * 1_000_000,
                    device_timestamp_us=timestamp_us,
                    device_timestamp_version=1,
                )
            calibrator.stop_capture_session()
            with (session / "imu_data.csv").open(newline="", encoding="utf-8") as f:
                timestamps = [int(row["timestamp_ns"]) for row in csv.DictReader(f)]
            self.assertEqual([timestamps[1] - timestamps[0], timestamps[2] - timestamps[1]],
                             [1_000_000, 1_000_000])

    def test_device_restart_fails_without_publishing_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            calibrator = CameraImuCalibrator(output_root=directory)
            session = calibrator.start_capture_session()
            for i, device in enumerate((100_000, 10_000)):
                calibrator.log_imu_sample(
                    0, 0, 0, 0, 0, 0,
                    timestamp_ns=1_700_000_000_000_000_000 + i * 1000,
                    monotonic_timestamp_ns=100_000_000 + i * 1000,
                    device_timestamp_us=device,
                    device_timestamp_version=2,
                )
            with self.assertRaisesRegex(ValueError, "restarted"):
                calibrator.stop_capture_session()
            self.assertTrue((session / "imu_data_raw.csv").is_file())
            self.assertFalse((session / "imu_data.csv").exists())

    def test_missing_device_time_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            calibrator = CameraImuCalibrator(output_root=directory)
            session = calibrator.start_capture_session()
            calibrator.log_imu_sample(0, 0, 0, 0, 0, 0, timestamp_ns=123)
            with self.assertRaisesRegex(ValueError, "timing data"):
                calibrator.stop_capture_session()
            self.assertFalse((session / "imu_data.csv").exists())

    def test_wall_clock_change_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            calibrator = CameraImuCalibrator(output_root=directory)
            session = calibrator.start_capture_session()
            for i in range(100):
                elapsed_ns = i * 50_000_000
                calibrator.log_imu_sample(
                    0, 0, 0, 0, 0, 0,
                    timestamp_ns=1_700_000_000_000_000_000 + elapsed_ns + (20_000_000 if i >= 60 else 0),
                    monotonic_timestamp_ns=100_000_000 + elapsed_ns,
                    device_timestamp_us=elapsed_ns // 1000,
                    device_timestamp_version=2,
                )
            with self.assertRaisesRegex(ValueError, "wall clock"):
                calibrator.stop_capture_session()
            self.assertFalse((session / "imu_data.csv").exists())

    def test_coarse_monotonic_clock_does_not_look_like_wall_clock_change(self):
        with tempfile.TemporaryDirectory() as directory:
            calibrator = CameraImuCalibrator(output_root=directory)
            session = calibrator.start_capture_session()
            for i in range(1200):
                elapsed_ns = i * 2_500_000
                calibrator.log_imu_sample(
                    0, 0, 0, 0, 0, 0,
                    timestamp_ns=1_700_000_000_000_000_000 + elapsed_ns,
                    monotonic_timestamp_ns=100_000_000 + (elapsed_ns // 16_000_000) * 16_000_000,
                    device_timestamp_us=elapsed_ns // 1000,
                    device_timestamp_version=2,
                )
            calibrator.stop_capture_session()
            with (session / "imu_data.csv").open(newline="", encoding="utf-8") as f:
                timestamps = [int(row["timestamp_ns"]) for row in csv.DictReader(f)]
            self.assertEqual(timestamps[-1] - timestamps[0], 1199 * 2_500_000)

    def test_export_contains_only_kalibr_columns_and_mapped_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            intrinsics = Path(directory) / "intrinsics.json"
            intrinsics.write_text(json.dumps({
                "camera_matrix": [[100, 0, 5], [0, 100, 5], [0, 0, 1]],
                "distortion_coefficients": [[0, 0, 0, 0, 0]],
                "image_size": [10, 10],
            }), encoding="utf-8")
            calibrator = CameraImuCalibrator(output_root=directory, camera_intrinsics_path=str(intrinsics))
            session = calibrator.start_capture_session()
            calibrator.log_image(np.zeros((10, 10, 3), dtype=np.uint8), timestamp_ns=100)
            for i in range(2):
                calibrator.log_imu_sample(
                    0, 0, 0, 0, 0, 0,
                    timestamp_ns=1_700_000_000_000_000_000 + i * 3_000_000,
                    monotonic_timestamp_ns=100_000_000 + i * 3_000_000,
                    device_timestamp_us=100 + i * 2500,
                    device_timestamp_version=2,
                )
            calibrator.stop_capture_session()
            export_dir = calibrator.export_kalibr_dataset(str(session))
            with (export_dir / "imu0.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual([len(row) for row in rows], [7, 7, 7])
            self.assertEqual(int(rows[2][0]) - int(rows[1][0]), 2_500_000)


if __name__ == "__main__":
    unittest.main()
