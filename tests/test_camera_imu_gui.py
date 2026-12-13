import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from GUI.main_gui import MainWindow


class CameraImuGuiTests(unittest.TestCase):
    def test_user_guide_opens_in_markdown_reader(self):
        window = SimpleNamespace()
        with patch("GUI.main_gui.QDialog") as dialog_class, \
             patch("GUI.main_gui.QVBoxLayout"), \
             patch("GUI.main_gui.QTextBrowser") as text_browser_class:
            MainWindow.show_user_guide(window)

        markdown = text_browser_class.return_value.document.return_value.setMarkdown.call_args.args[0]
        self.assertIn("# User Guide", markdown)
        self.assertIn("Estimate rolling-shutter readout time", markdown)
        dialog_class.return_value.exec_.assert_called_once_with()

    def test_calibration_panel_opens_without_a_camera(self):
        window = SimpleNamespace(
            current_camera=None,
            device_path=None,
            rolling_shutter_correction_group=Mock(),
            controls_group=Mock(),
            camera_imu_calibration_group=Mock(),
            _blink_widget=Mock(),
        )
        MainWindow.enter_camera_imu_calibration_mode(window)
        window.camera_imu_calibration_group.show.assert_called_once_with()
        window.controls_group.hide.assert_called_once_with()

    def test_dataset_calibration_starts_without_a_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            intrinsics = Path(directory) / "camera_intrinsics_calibration.json"
            intrinsics.write_text("{}", encoding="utf-8")
            calibrator = Mock()
            calibrator.is_active = False
            calibrator.output_root = Path(directory)
            calibrator.validate_dataset.return_value = SimpleNamespace(image_count=3, imu_sample_count=10)
            window = SimpleNamespace(
                current_camera=None,
                device_path=None,
                _camera_imu_calibrator=calibrator,
                latest_camera_calibration_path=None,
                rolling_shutter_data_handler=SimpleNamespace(data_dir=directory),
                camera_imu_status_label=Mock(),
                camera_imu_calibration_group=Mock(),
                _run_camera_imu_calibration_worker=Mock(),
            )
            with patch("GUI.main_gui.QFileDialog.getExistingDirectory", return_value=directory), \
                 patch("GUI.main_gui.threading.Thread") as thread:
                MainWindow._on_calibrate_camera_imu_from_dataset(window)
            calibrator.validate_dataset.assert_called_once_with(directory)
            self.assertEqual(thread.call_args.kwargs["args"], (directory, str(intrinsics)))
            thread.return_value.start.assert_called_once_with()

    def test_recording_still_requires_camera(self):
        calibrator = Mock()
        calibrator.is_active = False
        window = SimpleNamespace(
            current_camera=None,
            _camera_imu_calibrator=calibrator,
            camera_imu_capture_btn=Mock(),
            rolling_shutter_capture_btn=Mock(),
            camera_imu_status_label=Mock(),
            rolling_shutter_capture_status_label=Mock(),
        )
        with patch("GUI.main_gui.QMessageBox.warning") as warning:
            MainWindow._on_toggle_camera_imu_capture(window, "camera_imu_calibration")
        warning.assert_called_once()
        calibrator.start_capture_session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
