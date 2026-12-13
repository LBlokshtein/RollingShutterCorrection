import os
import sys
import threading
import queue
import json
import shutil
import time
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QAction,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QPushButton,
    QWidget,
    QMessageBox,
    QScrollArea,
    QGroupBox,
    QCheckBox,
    QSlider,
    QLineEdit,
    QPlainTextEdit,
    QTextBrowser,
    QSizePolicy,
    QFileDialog,
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer, QUrl
from PyQt5.QtGui import QTextDocument
from image_processing import CameraIntrinsicsCalibrator
from image_processing.camera_imu_calibrator import CameraImuCalibrator
from image_processing.rolling_shutter_correction import (
    RollingShutterCorrection,
    RollingShutterCorrectionValidationError,
)

from image_processing.rolling_shutter_estimator import RollingShutterEstimator
from image_processing.rolling_shutter_data_handler import RollingShutterDataHandler
from image_processing.esp32_port_scanner import ESP32PortScanner, Esp32ProbeResult, Esp32Packet
from image_processing.esp32_packet_reader import ESP32PacketReader
from app import (
    AppController,
    AppEvent,
    Esp32DiscoveryCompletedEvent,
    Esp32DiscoveryErrorEvent,
    Esp32DiscoveryStartedEvent,
    Esp32ReaderErrorEvent,
    Esp32ReaderPacketTelemetryEvent,
    Esp32ReaderModeChangedEvent,
    Esp32ReaderStartedEvent,
    Esp32ReaderStartingEvent,
    Esp32ReaderStoppedEvent,
)


class CameraDialog(QDialog):
    def __init__(self, camera_infos, parent=None):
        """
        ==========================================
        Initialize the camera selection dialog.
        ==========================================
        """
        super().__init__(parent)
        self.setWindowTitle("Select Camera")
        self.setModal(True)
        self.setFixedSize(350, 230)
        self.camera_infos = camera_infos
        self.formats_cache = {}
        layout = QVBoxLayout()
        label = QLabel("Connected Cameras:")
        layout.addWidget(label)
        self.combo = QComboBox()
        self.cameras = [c.name if hasattr(c, 'name') else str(c) for c in camera_infos]
        self.combo.addItems(self.cameras)
        layout.addWidget(self.combo)

        # Cache formats and ranges for each camera (by index)
        self.ranges_cache = {}
        for idx, cam in enumerate(camera_infos):
            # Try to get formats and ranges attributes, fallback to empty list/dict
            formats = getattr(cam, 'formats', [])
            ranges = getattr(cam, 'ranges', {})
            self.formats_cache[idx] = formats
            self.ranges_cache[idx] = ranges

        # Add format dropdown
        self.format_label = QLabel("Select Format:")
        layout.addWidget(self.format_label)
        self.format_combo = QComboBox()
        layout.addWidget(self.format_combo)

        # Populate formats for the initially selected camera
        self.update_formats(0)
        self.combo.currentIndexChanged.connect(self.update_formats)

        # Add RGB24 conversion checkbox
        from PyQt5.QtWidgets import QCheckBox
        self.rgb24_checkbox = QCheckBox("Request RGB24 conversion (force RGB output)")
        self.rgb24_checkbox.setChecked(False)
        layout.addWidget(self.rgb24_checkbox)

        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self.accept)
        layout.addWidget(self.ok_button)
        self.setLayout(layout)

    def request_rgb24(self):
        """
        ==========================================
        Return True if RGB24 conversion is requested.
        ==========================================
        """
        return self.rgb24_checkbox.isChecked()

    def update_formats(self, camera_index):
        """
        ==========================================
        Update the format combo box for the selected camera.
        ==========================================
        """
        self.format_combo.clear()
        formats = self.formats_cache.get(camera_index, [])
        if not formats:
            self.format_combo.addItem("No formats available")
        else:
            # Show as WxH @ FPS (PixelFormat)
            for fmt in formats:
                if hasattr(fmt, 'width') and hasattr(fmt, 'height') and hasattr(fmt, 'fps') and hasattr(fmt, 'pixel_format'):
                    label = f"{fmt.width}x{fmt.height} @ {fmt.fps} ({fmt.pixel_format})"
                else:
                    label = str(fmt)
                self.format_combo.addItem(label)


class MainWindow(QMainWindow):
    frame_update_signal = pyqtSignal(bool, object, object)
    rolling_shutter_progress_signal = pyqtSignal(int, int)
    rolling_shutter_result_signal = pyqtSignal(float)
    rolling_shutter_error_signal = pyqtSignal(str)
    esp32_discovery_completed_signal = pyqtSignal(object)
    esp32_discovery_error_signal = pyqtSignal(str)
    esp32_reader_started_signal = pyqtSignal(str, str)
    esp32_reader_packet_signal = pyqtSignal(object)
    esp32_reader_error_signal = pyqtSignal(str)
    esp32_reader_stopped_signal = pyqtSignal(str)
    camera_imu_calibration_finished_signal = pyqtSignal(object)
    camera_imu_calibration_error_signal = pyqtSignal(str)
    rolling_shutter_dataset_progress_signal = pyqtSignal(int, int)
    rolling_shutter_dataset_finished_signal = pyqtSignal(object, str)
    _format_changed_signal = pyqtSignal(bool)

    def __init__(self, camera, app_controller: Optional[AppController] = None):
        """
        ==========================================
        Initialize the main application window and layout.
        ==========================================
        """
        super().__init__()
        self.camera = camera
        self._app_controller = app_controller
        self.rolling_shutter_estimator: Optional[RollingShutterEstimator] = None
        self.rolling_shutter_data_handler = RollingShutterDataHandler()
        self.latest_camera_calibration_result = None
        self.latest_camera_calibration_path = None
        self._persistent_status_text = ""
        self._persistent_status_label = QLabel("")
        self.device_path = None
        self.setWindowTitle("Rolling Shutter Correction App")
        self.setGeometry(100, 100, 1100, 700)
        self.statusBar().addPermanentWidget(self._persistent_status_label, 1)

        # Main split layout: video area on the left, camera controls on the right.
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)

        self.video_container = QWidget()
        self.video_layout = QVBoxLayout(self.video_container)
        self.video_layout.setContentsMargins(0, 0, 0, 0)

        self.video_stage = QWidget()
        self.video_stage_layout = QVBoxLayout(self.video_stage)
        self.video_stage_layout.setContentsMargins(0, 0, 0, 0)

        self.video_label = QLabel("Camera stream will appear here.")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(0, 0)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_stage_layout.addWidget(self.video_label)

        self.fps_label = QLabel(".NET FPS: -- | Received: -- | Displayed: --", self.video_stage)
        self.fps_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.fps_label.setStyleSheet("font-size: 10pt; color: #333; background: rgba(255,255,255,0.7); padding: 2px 6px;")
        self.fps_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.fps_label.move(8, 8)
        self.fps_label.adjustSize()
        self.fps_label.raise_()

        self.video_layout.addWidget(self.video_stage, stretch=1)
        self.main_layout.addWidget(self.video_container, stretch=3)

        self.controls_scroll_area = QScrollArea()
        self.controls_scroll_area.setWidgetResizable(True)
        self.controls_scroll_area.setFixedWidth(460)
        self.controls_scroll_area.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.controls_widget = QWidget()
        self.controls_layout = QVBoxLayout(self.controls_widget)
        self.controls_scroll_area.setWidget(self.controls_widget)
        self.main_layout.addWidget(self.controls_scroll_area)

        self.controls_group = QGroupBox("Camera Controls")
        self.controls_group_layout = QVBoxLayout(self.controls_group)
        self.controls_layout.addWidget(self.controls_group)

        self.camera_imu_calibration_group = QGroupBox("Camera-IMU Calibration Controls")
        self.camera_imu_calibration_layout = QVBoxLayout(self.camera_imu_calibration_group)
        self.controls_layout.addWidget(self.camera_imu_calibration_group)
        self.camera_imu_calibration_group.hide()

        self.rolling_shutter_correction_group = QGroupBox("Rolling Shutter Correction")
        self.rolling_shutter_correction_layout = QVBoxLayout(self.rolling_shutter_correction_group)
        self.controls_layout.addWidget(self.rolling_shutter_correction_group)
        self.rolling_shutter_correction_group.hide()

        self.current_format_label = QLabel("Current format: N/A")
        self.current_format_label.setWordWrap(True)
        self.controls_group_layout.addWidget(self.current_format_label)

        self.format_button = QPushButton("Camera Format Options")
        self.format_button.setEnabled(False)
        self.format_button.clicked.connect(self.show_camera_format_options)
        self.controls_group_layout.addWidget(self.format_button)

        self.reset_settings_button = QPushButton("Reset Settings")
        self.reset_settings_button.setEnabled(False)
        self.reset_settings_button.clicked.connect(self.show_reset_settings_options)
        self.controls_group_layout.addWidget(self.reset_settings_button)

        self.auto_title = QLabel("Auto/Manual Controls")
        self.controls_group_layout.addWidget(self.auto_title)
        self.auto_controls_widget = QWidget()
        self.auto_controls_layout = QVBoxLayout(self.auto_controls_widget)
        self.auto_controls_layout.setContentsMargins(0, 0, 0, 0)
        self.controls_group_layout.addWidget(self.auto_controls_widget)

        self.property_title = QLabel("Property Controls")
        self.controls_group_layout.addWidget(self.property_title)
        self.property_controls_widget = QWidget()
        self.property_controls_layout = QVBoxLayout(self.property_controls_widget)
        self.property_controls_layout.setContentsMargins(0, 0, 0, 0)
        self.controls_group_layout.addWidget(self.property_controls_widget)

        self.capture_image_button = QPushButton("Capture Image")
        self.capture_image_button.setEnabled(False)
        self.capture_image_button.clicked.connect(self._on_capture_image_action)
        self.controls_group_layout.addWidget(self.capture_image_button)

        self._build_camera_imu_calibration_controls()
        self._build_rolling_shutter_correction_controls()

        self.controls_layout.addStretch(1)

        self.auto_mode_checkboxes = {}
        self.property_sliders = {}
        self.property_slider_labels = {}
        self._updating_property_sliders = set()

        self.current_camera = None
        self._last_frame_time = None
        self._frame_count = 0
        self._displayed_count = 0
        self._last_fps_update = None
        self._received_fps = 0.0
        self._displayed_fps = 0.0
        self._dotnet_fps_value = None

        self._rolling_shutter_frames_remaining = 0
        self._rolling_shutter_total_frames_target = 0
        self._rolling_shutter_dialog_ref: Optional[QDialog] = None
        self._rolling_shutter_status_label_ref: Optional[QLabel] = None
        self._rolling_shutter_result_label_ref: Optional[QLabel] = None
        self._rolling_shutter_lock = threading.Lock()
        self._rolling_shutter_dataset_thread: Optional[threading.Thread] = None
        self._rolling_shutter_dataset_cancel_event = threading.Event()
        self._rolling_shutter_run_id = 0
        self._rolling_shutter_frame_queue = queue.Queue(maxsize=2)
        self._rolling_shutter_worker_stop_event = threading.Event()
        self._rolling_shutter_worker_thread: Optional[threading.Thread] = None
        self._rolling_shutter_retry_budget_remaining = 0

        self._esp32_scanner = ESP32PortScanner(baudrate=115200, serial_timeout_s=0.05, probe_window_s=0.2)
        self._esp32_scan_stop_event = threading.Event()
        self._esp32_scan_thread: Optional[threading.Thread] = None
        self._esp32_scan_action: Optional[QAction] = None
        self._esp32_reader_start_action: Optional[QAction] = None
        self._esp32_reader_stop_action: Optional[QAction] = None
        self._esp32_reader: Optional[ESP32PacketReader] = None
        self._esp32_reader_poll_timer = QTimer(self)
        self._esp32_reader_poll_timer.setInterval(60)
        self._esp32_reader_poll_timer.timeout.connect(self._poll_esp32_reader_packets)
        self._esp32_reader_started_announced = False
        self._esp32_reader_packets_seen = 0
        self._esp32_last_reported_mode = "UNKNOWN"
        self._esp32_reader_connected_port: Optional[str] = None
        self._esp32_latest_led_blink_period_ms: Optional[int] = None
        self._esp32_reader_is_running = False
        self._esp32_data_view_dialog_ref: Optional[QDialog] = None
        self._esp32_data_view_text_ref: Optional[QPlainTextEdit] = None
        self._esp32_data_view_last_status: Optional[str] = None
        self._camera_calibration_images_folder: Optional[str] = None
        self._camera_calibration_image_paths: List[str] = []
        self._camera_imu_calibrator = CameraImuCalibrator()
        self._camera_imu_capture_purpose: Optional[str] = None
        self._controller_event_timer = QTimer(self)
        self._controller_event_timer.setInterval(40)
        self._controller_event_timer.timeout.connect(self._drain_controller_events)

        self._create_menu()

        # Connect the signal to the GUI update slot
        self.frame_update_signal.connect(self._update_video_frame_gui)
        self.rolling_shutter_progress_signal.connect(self._on_rolling_shutter_progress)
        self.rolling_shutter_result_signal.connect(self._on_rolling_shutter_result)
        self.rolling_shutter_error_signal.connect(self._on_rolling_shutter_error)
        self.esp32_discovery_completed_signal.connect(self._on_esp32_discovery_completed)
        self.esp32_discovery_error_signal.connect(self._on_esp32_discovery_error)
        self.esp32_reader_started_signal.connect(self._on_esp32_reader_started)
        self.esp32_reader_packet_signal.connect(self._on_esp32_reader_packet)
        self.esp32_reader_error_signal.connect(self._on_esp32_reader_error)
        self.esp32_reader_stopped_signal.connect(self._on_esp32_reader_stopped)
        self.camera_imu_calibration_finished_signal.connect(self._on_camera_imu_calibration_finished)
        self.camera_imu_calibration_error_signal.connect(self._on_camera_imu_calibration_error)
        self.rolling_shutter_dataset_progress_signal.connect(self._on_rolling_shutter_dataset_progress)
        self.rolling_shutter_dataset_finished_signal.connect(self._on_rolling_shutter_dataset_finished)
        self._format_changed_signal.connect(self._on_format_changed)

        if self._app_controller is None:
            QTimer.singleShot(200, lambda: self._start_esp32_discovery(origin="Startup", show_popup_on_found=False, show_not_found_popup=False))
        else:
            self._controller_event_timer.start()

    def start_controller_startup_sequence(self):
        """
        ==========================================
        Kick off controller-managed startup discovery after the window is visible.
        ==========================================
        """
        if self._app_controller is None:
            return
        self._set_status_message("Startup ESP32 discovery started...", 0)
        self._app_controller.start_startup_sequence()

    def _create_menu(self):
        """
        ==========================================
        Create the application menu bar and top-level menus.
        ==========================================
        """
        menubar = self.menuBar()
        camera_menu = menubar.addMenu("Camera")
        image_processing_menu = menubar.addMenu("Image Processing")
        self._esp32_menu = menubar.addMenu("ESP32")
        self._esp32_menu.aboutToShow.connect(self._sync_esp32_menu_actions)
        help_menu = menubar.addMenu("Help")

        select_action = QAction("Select Camera", self)
        select_action.triggered.connect(self.show_camera_dialog)
        camera_menu.addAction(select_action)

        format_action = QAction("Camera Format Options", self)
        format_action.triggered.connect(self.show_camera_format_options)
        camera_menu.addAction(format_action)

        reset_action = QAction("Reset Settings", self)
        reset_action.triggered.connect(self.show_reset_settings_options)
        camera_menu.addAction(reset_action)

        capture_settings_action = QAction("Capture Image Location", self)
        capture_settings_action.triggered.connect(self.show_capture_image_settings)
        camera_menu.addAction(capture_settings_action)

        self.calculate_rs_time_action = QAction("Calculate rolling shutter time", self)
        self.calculate_rs_time_action.setEnabled(False)
        self.calculate_rs_time_action.triggered.connect(self.calculate_rolling_shutter_time)
        image_processing_menu.addAction(self.calculate_rs_time_action)

        calibrate_camera_action = QAction("Calibrate camera", self)
        calibrate_camera_action.triggered.connect(self.browse_camera_calibration_images)
        image_processing_menu.addAction(calibrate_camera_action)

        calibrate_camera_imu_action = QAction("Calibrate Camera to IMU", self)
        calibrate_camera_imu_action.triggered.connect(self.enter_camera_imu_calibration_mode)
        image_processing_menu.addAction(calibrate_camera_imu_action)

        apply_rolling_shutter_action = QAction("Rolling shutter correction", self)
        apply_rolling_shutter_action.triggered.connect(self.enter_rolling_shutter_correction_mode)
        image_processing_menu.addAction(apply_rolling_shutter_action)

        self._esp32_reader_start_action = QAction("Connect ESP32", self)
        self._esp32_reader_start_action.triggered.connect(self.start_esp32_reader)
        self._esp32_menu.addAction(self._esp32_reader_start_action)

        self._esp32_reader_stop_action = QAction("Stop ESP32 Reader", self)
        self._esp32_reader_stop_action.setEnabled(False)
        self._esp32_reader_stop_action.triggered.connect(self.stop_esp32_reader)
        self._esp32_menu.addAction(self._esp32_reader_stop_action)

        self._esp32_data_view_action = QAction("View ESP32 Data", self)
        self._esp32_data_view_action.triggered.connect(self.show_esp32_data_view)
        self._esp32_menu.addAction(self._esp32_data_view_action)

        user_guide_action = QAction("User Guide", self)
        user_guide_action.triggered.connect(self.show_user_guide)
        help_menu.addAction(user_guide_action)

    def show_user_guide(self):
        """
        ==========================================
        Display the Markdown user guide and its local images in a scrollable window.
        ==========================================
        """
        guide_path = Path(__file__).resolve().parent.parent / "docs" / "USER_GUIDE.md"
        try:
            guide_markdown = guide_path.read_text(encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(
                self,
                "User Guide Unavailable",
                f"Could not read the user guide at {guide_path}:\n{exc}",
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Rolling Shutter Correction - User Guide")
        dialog.resize(960, 720)
        layout = QVBoxLayout(dialog)

        guide_view = QTextBrowser(dialog)
        guide_view.setOpenExternalLinks(True)
        guide_font = guide_view.font()
        guide_font.setPointSize(12)
        guide_view.setFont(guide_font)
        guide_view.document().setDefaultFont(guide_font)
        guide_view.document().setBaseUrl(
            QUrl.fromLocalFile(str(guide_path.parent.resolve()) + os.sep)
        )
        guide_view.document().setMarkdown(
            guide_markdown,
            QTextDocument.MarkdownDialectGitHub,
        )
        layout.addWidget(guide_view)
        dialog.exec_()

    def _set_status_message(self, message: str, timeout_ms: int = 5000):
        """
        ==========================================
        Show persistent ESP32 status text in the application status bar.
        ==========================================
        """
        _ = timeout_ms
        self._persistent_status_text = str(message)
        self._persistent_status_label.setText(self._persistent_status_text)

    def _set_esp32_scan_action_enabled(self, enabled: bool):
        """
        ==========================================
        Enable or disable the unified ESP32 connect action based on reader state.
        ==========================================
        """
        if self._esp32_reader_start_action is None:
            return
        if bool(enabled) and self._esp32_reader_is_running:
            self._esp32_reader_start_action.setEnabled(False)
            return
        self._esp32_reader_start_action.setEnabled(bool(enabled))

    def _set_esp32_reader_actions(self, running: bool):
        """
        ==========================================
        Toggle Connect/Stop ESP32 menu actions for current run state.
        ==========================================
        """
        self._esp32_reader_is_running = bool(running)
        if self._esp32_reader_start_action is not None:
            self._esp32_reader_start_action.setEnabled(not bool(running))
        if self._esp32_reader_stop_action is not None:
            self._esp32_reader_stop_action.setEnabled(bool(running))

    def _sync_esp32_menu_actions(self):
        """
        ==========================================
        Refresh ESP32 menu items from the latest known reader state when Devices opens.
        ==========================================
        """
        if self._app_controller is not None:
            self._drain_controller_events()

        self._set_esp32_reader_actions(running=self._esp32_reader_is_running)

    def start_esp32_reader(self):
        """
        ==========================================
        Connect to ESP32 by scanning and then starting the continuous reader.
        ==========================================
        """
        if self._app_controller is not None:
            self._app_controller.request_esp32_discovery(origin="Manual", auto_start_reader=True)
            return

        if self._esp32_reader is not None and self._esp32_reader.is_running():
            self._set_status_message("ESP32 reader is already running.", 5000)
            self._set_esp32_reader_actions(running=True)
            return

        self._start_esp32_discovery(origin="Manual", show_popup_on_found=False, show_not_found_popup=False)

    def stop_esp32_reader(self):
        """
        ==========================================
        Stop continuous ESP32 reader and release COM port resources.
        ==========================================
        """
        if self._app_controller is not None:
            self._app_controller.stop_esp32_reader()
            return

        reader = self._esp32_reader
        if reader is None:
            self._set_esp32_reader_actions(running=False)
            return

        reader.stop(timeout_s=1.0)
        self._esp32_reader_poll_timer.stop()
        self._esp32_reader_connected_port = None
        self._set_esp32_reader_actions(running=False)
        self._set_status_message("ESP32 reader stopped.", 5000)
        self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)

    def _poll_esp32_reader_packets(self):
        """
        ==========================================
        Poll queued ESP32 packets and forward updates to GUI signals.
        ==========================================
        """
        reader = self._esp32_reader
        if reader is None:
            self._esp32_reader_poll_timer.stop()
            self._set_esp32_reader_actions(running=False)
            return

        if not self._esp32_reader_started_announced:
            connected_port = reader.get_connected_port()
            if connected_port is not None:
                self._esp32_reader_started_announced = True
                self.esp32_reader_started_signal.emit(str(connected_port), str(reader.get_current_mode()))

        for _ in range(24):
            packet = reader.get_packet(timeout_s=0.0)
            if packet is None:
                break
            self.esp32_reader_packet_signal.emit(packet)

        if reader.is_running():
            return

        self._esp32_reader_poll_timer.stop()
        self._set_esp32_reader_actions(running=False)
        error_text = reader.get_last_error()
        if error_text:
            self.esp32_reader_error_signal.emit(str(error_text))
        else:
            self.esp32_reader_stopped_signal.emit("ESP32 reader stopped.")

    def _on_esp32_reader_started(self, port_name: str, mode_text: str):
        """
        ==========================================
        Notify user when continuous ESP32 packet reader is connected.
        ==========================================
        """
        self._esp32_last_reported_mode = str(mode_text)
        self._esp32_reader_connected_port = str(port_name)
        self._set_status_message(f"ESP32 connected on {port_name} | Mode: {mode_text}", 0)
        self._refresh_esp32_data_view_status()

    def _on_esp32_reader_packet(self, packet: Esp32Packet):
        """
        ==========================================
        Handle incoming ESP32 packets and surface periodic status updates.
        ==========================================
        """
        self._esp32_reader_packets_seen += 1
        packet_mode = str(packet.mode)
        previous_mode = str(self._esp32_last_reported_mode)
        if packet_mode == "LED" and packet.blink_period_ms is not None:
            self._esp32_latest_led_blink_period_ms = int(packet.blink_period_ms)
        if packet_mode != previous_mode:
            self._esp32_last_reported_mode = packet_mode
            port = self._esp32_reader_connected_port or "?"
            self._set_status_message(f"ESP32 connected on {port} | Mode: {packet_mode}", 0)
        self._update_esp32_data_view_from_packet(
            mode_text=packet_mode,
            accX=packet.accX_g,
            accY=packet.accY_g,
            accZ=packet.accZ_g,
            gyroX=packet.gyroX_dps,
            gyroY=packet.gyroY_dps,
            gyroZ=packet.gyroZ_dps,
        )
        if packet_mode == "IMU_6_AXIS" and self._camera_imu_calibrator.is_active:
            self._camera_imu_calibrator.log_imu_sample(
                accX_g=packet.accX_g,
                accY_g=packet.accY_g,
                accZ_g=packet.accZ_g,
                gyroX_dps=packet.gyroX_dps,
                gyroY_dps=packet.gyroY_dps,
                gyroZ_dps=packet.gyroZ_dps,
                timestamp_ns=packet.host_receive_wall_timestamp_ns,
                monotonic_timestamp_ns=packet.host_receive_timestamp_ns,
                device_timestamp_us=packet.timestamp_us,
                device_timestamp_version=packet.timestamp_version,
            )

    def _on_esp32_reader_error(self, error_text: str):
        """
        ==========================================
        Notify user when continuous ESP32 reader fails or disconnects.
        ==========================================
        """
        self._esp32_reader_connected_port = None
        self._set_status_message(str(error_text), 0)
        self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)

    def _on_esp32_reader_stopped(self, message_text: str):
        """
        ==========================================
        Notify user when continuous ESP32 reader stops cleanly.
        ==========================================
        """
        self._esp32_reader_connected_port = None
        self._set_status_message(str(message_text), 0)
        self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)

    _ESP32_DATA_VIEW_NOT_CONNECTED = "ESP32 not connected"
    _ESP32_DATA_VIEW_LED_NO_IMU = "ESP32 in LED mode, no IMU data availaible"

    def show_esp32_data_view(self):
        """
        ==========================================
        Open a non-modal ESP32 data window, or raise it if already visible.
        ==========================================
        """
        if self._esp32_data_view_dialog_ref is not None and self._esp32_data_view_dialog_ref.isVisible():
            self._esp32_data_view_dialog_ref.raise_()
            self._esp32_data_view_dialog_ref.activateWindow()
            return

        dialog = QDialog(self)
        dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        dialog.setWindowTitle("View ESP32 Data")
        dialog.setModal(False)
        dialog.resize(720, 420)

        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(dialog)
        text.setReadOnly(True)
        text.setLineWrapMode(QPlainTextEdit.NoWrap)
        layout.addWidget(text)

        def on_dialog_finished(_):
            self._esp32_data_view_dialog_ref = None
            self._esp32_data_view_text_ref = None
            self._esp32_data_view_last_status = None

        dialog.finished.connect(on_dialog_finished)
        self._esp32_data_view_dialog_ref = dialog
        self._esp32_data_view_text_ref = text
        self._esp32_data_view_last_status = None
        dialog.show()
        self._refresh_esp32_data_view_status()

    def _build_camera_imu_calibration_controls(self):
        """
        ==========================================
        Construct the Camera-IMU calibration side panel controls.
        ==========================================
        """
        info_label = QLabel(
            "Create a Kalibr dataset or load an existing dataset to run camera-to-IMU calibration."
        )
        info_label.setWordWrap(True)
        self.camera_imu_calibration_layout.addWidget(info_label)

        self.camera_imu_capture_btn = QPushButton("Start Capturing Dataset")
        calibrate_btn = QPushButton("Calibrate Camera to IMU from Dataset")
        self.camera_imu_status_label = QLabel("Status: Ready")
        self.camera_imu_status_label.setWordWrap(True)

        self.camera_imu_calibration_layout.addWidget(self.camera_imu_capture_btn)
        self.camera_imu_calibration_layout.addWidget(calibrate_btn)
        self.camera_imu_calibration_layout.addWidget(self.camera_imu_status_label)

        self.camera_imu_capture_btn.clicked.connect(
            lambda: self._on_toggle_camera_imu_capture("camera_imu_calibration")
        )
        calibrate_btn.clicked.connect(self._on_calibrate_camera_imu_from_dataset)

        back_btn = QPushButton("Back to Camera Controls")
        back_btn.clicked.connect(self.exit_camera_imu_calibration_mode)
        self.camera_imu_calibration_layout.addWidget(back_btn)

    def _build_rolling_shutter_correction_controls(self):
        """
        ==========================================
        Construct the rolling-shutter calibration path selection panel.
        ==========================================
        """
        settings = self._load_rolling_shutter_correction_settings()
        default_timing_path = Path(__file__).parent.parent / "data" / "rolling_shutter_calibration.json"
        saved_timing_path = str(settings.get("rolling_shutter_calibration_path", ""))
        if default_timing_path.is_file():
            timing_path = str(default_timing_path)
        else:
            timing_path = saved_timing_path

        intrinsics_label = QLabel("Camera intrinsics JSON")
        self.rolling_shutter_intrinsics_path_edit = QLineEdit(
            str(settings.get("camera_intrinsics_path", ""))
        )
        self.rolling_shutter_intrinsics_path_edit.setReadOnly(True)
        intrinsics_browse_btn = QPushButton("Browse...")
        intrinsics_browse_btn.clicked.connect(self._browse_rolling_shutter_intrinsics)

        intrinsics_row = QHBoxLayout()
        intrinsics_row.addWidget(self.rolling_shutter_intrinsics_path_edit)
        intrinsics_row.addWidget(intrinsics_browse_btn)

        kalibr_label = QLabel("Kalibr results folder")
        self.rolling_shutter_kalibr_path_edit = QLineEdit(
            str(settings.get("kalibr_results_dir", ""))
        )
        self.rolling_shutter_kalibr_path_edit.setReadOnly(True)
        kalibr_browse_btn = QPushButton("Browse...")
        kalibr_browse_btn.clicked.connect(self._browse_rolling_shutter_kalibr_results)

        kalibr_row = QHBoxLayout()
        kalibr_row.addWidget(self.rolling_shutter_kalibr_path_edit)
        kalibr_row.addWidget(kalibr_browse_btn)

        timing_label = QLabel("Rolling-shutter timing calibration JSON")
        self.rolling_shutter_timing_path_edit = QLineEdit(timing_path)
        self.rolling_shutter_timing_path_edit.setReadOnly(True)
        timing_browse_btn = QPushButton("Browse...")
        timing_browse_btn.clicked.connect(self._browse_rolling_shutter_timing_calibration)

        timing_row = QHBoxLayout()
        timing_row.addWidget(self.rolling_shutter_timing_path_edit)
        timing_row.addWidget(timing_browse_btn)

        dataset_label = QLabel("Recorded camera-IMU dataset folder (offline correction)")
        self.rolling_shutter_dataset_path_edit = QLineEdit(str(settings.get("dataset_dir", "")))
        self.rolling_shutter_dataset_path_edit.setReadOnly(True)
        dataset_browse_btn = QPushButton("Browse...")
        dataset_browse_btn.clicked.connect(self._browse_rolling_shutter_dataset)

        dataset_row = QHBoxLayout()
        dataset_row.addWidget(self.rolling_shutter_dataset_path_edit)
        dataset_row.addWidget(dataset_browse_btn)

        offset_label = QLabel("Extra IMU time offset [ms] (added to the Kalibr shift)")
        self.rolling_shutter_time_offset_edit = QLineEdit(str(settings.get("time_offset_ms", "0")))

        self.rolling_shutter_dataset_button = QPushButton("Correct recorded dataset")
        self.rolling_shutter_dataset_button.clicked.connect(self._on_process_rolling_shutter_dataset)
        self.rolling_shutter_include_original_checkbox = QCheckBox("Include original")

        self.rolling_shutter_capture_btn = QPushButton("Start Capturing Dataset")
        self.rolling_shutter_capture_btn.clicked.connect(
            lambda: self._on_toggle_camera_imu_capture("rolling_shutter_test")
        )
        self.rolling_shutter_capture_status_label = QLabel("Capture status: Ready")
        self.rolling_shutter_capture_status_label.setWordWrap(True)
        self.rolling_shutter_status_label = QLabel("Status: Ready")
        self.rolling_shutter_status_label.setWordWrap(True)
        back_btn = QPushButton("Back to Camera Controls")
        back_btn.clicked.connect(self.exit_rolling_shutter_correction_mode)

        calibration_box = QGroupBox("Calibration inputs")
        calibration_layout = QVBoxLayout(calibration_box)
        calibration_layout.addWidget(intrinsics_label)
        calibration_layout.addLayout(intrinsics_row)
        calibration_layout.addWidget(kalibr_label)
        calibration_layout.addLayout(kalibr_row)
        calibration_layout.addWidget(timing_label)
        calibration_layout.addLayout(timing_row)

        capture_box = QGroupBox("Dataset capture")
        capture_layout = QVBoxLayout(capture_box)
        capture_layout.addWidget(self.rolling_shutter_capture_btn)
        capture_layout.addWidget(self.rolling_shutter_capture_status_label)

        dataset_box = QGroupBox("Recorded dataset correction (offline)")
        dataset_layout = QVBoxLayout(dataset_box)
        dataset_layout.addWidget(dataset_label)
        dataset_layout.addLayout(dataset_row)
        dataset_layout.addWidget(offset_label)
        dataset_layout.addWidget(self.rolling_shutter_time_offset_edit)
        dataset_action_row = QHBoxLayout()
        dataset_action_row.addWidget(self.rolling_shutter_dataset_button)
        dataset_action_row.addWidget(self.rolling_shutter_include_original_checkbox)
        dataset_layout.addLayout(dataset_action_row)

        self.rolling_shutter_correction_layout.addWidget(calibration_box)
        self.rolling_shutter_correction_layout.addWidget(capture_box)
        self.rolling_shutter_correction_layout.addWidget(dataset_box)
        self.rolling_shutter_correction_layout.addStretch(1)
        self.rolling_shutter_correction_layout.addWidget(self.rolling_shutter_status_label)
        self.rolling_shutter_correction_layout.addWidget(back_btn)

    @staticmethod
    def _rolling_shutter_correction_settings_path() -> Path:
        """
        ==========================================
        Return the JSON path used to remember selected correction calibration paths.
        ==========================================
        """
        return Path(__file__).parent.parent / "data" / "rolling_shutter_correction_settings.json"

    @staticmethod
    def _load_rolling_shutter_correction_settings() -> Dict[str, str]:
        """
        ==========================================
        Load saved correction calibration paths, or return blank defaults.
        ==========================================
        """
        try:
            with MainWindow._rolling_shutter_correction_settings_path().open("r", encoding="utf-8") as settings_file:
                settings = json.load(settings_file)
            if isinstance(settings, dict):
                return {
                    "camera_intrinsics_path": str(settings.get("camera_intrinsics_path", "")),
                    "kalibr_results_dir": str(settings.get("kalibr_results_dir", "")),
                    "rolling_shutter_calibration_path": str(
                        settings.get("rolling_shutter_calibration_path", "")
                    ),
                    "dataset_dir": str(settings.get("dataset_dir", "")),
                    "time_offset_ms": str(settings.get("time_offset_ms", "0")),
                }
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "camera_intrinsics_path": "",
            "kalibr_results_dir": "",
            "rolling_shutter_calibration_path": "",
            "dataset_dir": "",
            "time_offset_ms": "0",
        }

    def _save_rolling_shutter_correction_settings(self) -> None:
        """
        ==========================================
        Persist the currently selected calibration paths for the next launch.
        ==========================================
        """
        settings_path = self._rolling_shutter_correction_settings_path()
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings = {
            "camera_intrinsics_path": self.rolling_shutter_intrinsics_path_edit.text().strip(),
            "kalibr_results_dir": self.rolling_shutter_kalibr_path_edit.text().strip(),
            "rolling_shutter_calibration_path": self.rolling_shutter_timing_path_edit.text().strip(),
            "dataset_dir": self.rolling_shutter_dataset_path_edit.text().strip(),
            "time_offset_ms": self.rolling_shutter_time_offset_edit.text().strip(),
        }
        with settings_path.open("w", encoding="utf-8") as settings_file:
            json.dump(settings, settings_file, indent=2)

    def _browse_rolling_shutter_intrinsics(self):
        """
        ==========================================
        Select and persist a camera intrinsics calibration JSON file.
        ==========================================
        """
        selected_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Camera Intrinsics Calibration",
            self.rolling_shutter_intrinsics_path_edit.text() or str(Path(__file__).parent.parent / "data"),
            "JSON Files (*.json);;All Files (*)",
        )
        if selected_path:
            self.rolling_shutter_intrinsics_path_edit.setText(selected_path)
            self._save_rolling_shutter_correction_settings()

    def _browse_rolling_shutter_kalibr_results(self):
        """
        ==========================================
        Select and persist a Kalibr result folder.
        ==========================================
        """
        selected_path = QFileDialog.getExistingDirectory(
            self,
            "Select Kalibr Results Folder",
            self.rolling_shutter_kalibr_path_edit.text() or str(Path(__file__).parent.parent / "data"),
        )
        if selected_path:
            self.rolling_shutter_kalibr_path_edit.setText(selected_path)
            self._save_rolling_shutter_correction_settings()

    def _browse_rolling_shutter_timing_calibration(self):
        """
        ==========================================
        Select and persist a rolling-shutter timing calibration JSON file.
        ==========================================
        """
        selected_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Rolling-Shutter Timing Calibration",
            self.rolling_shutter_timing_path_edit.text() or str(Path(__file__).parent.parent / "data"),
            "JSON Files (*.json);;All Files (*)",
        )
        if selected_path:
            self.rolling_shutter_timing_path_edit.setText(selected_path)
            self._save_rolling_shutter_correction_settings()

    def _browse_rolling_shutter_dataset(self):
        """
        ==========================================
        Select and persist a recorded camera-IMU dataset folder.
        ==========================================
        """
        selected_path = QFileDialog.getExistingDirectory(
            self,
            "Select Recorded Camera-IMU Dataset Folder",
            self.rolling_shutter_dataset_path_edit.text()
            or str(Path(__file__).parent.parent / "data" / "camera_imu_datasets"),
        )
        if selected_path:
            self.rolling_shutter_dataset_path_edit.setText(selected_path)
            self._save_rolling_shutter_correction_settings()

    def _on_process_rolling_shutter_dataset(self):
        """
        ==========================================
        Start offline correction of the selected dataset, or cancel a running one.
        ==========================================
        """
        if self._rolling_shutter_dataset_thread is not None:
            self._rolling_shutter_dataset_cancel_event.set()
            self.rolling_shutter_dataset_button.setEnabled(False)
            self.rolling_shutter_status_label.setText("Cancelling dataset correction...")
            return
        dataset_dir = self.rolling_shutter_dataset_path_edit.text().strip()
        if not dataset_dir:
            QMessageBox.warning(self, "No Dataset Selected", "Select a recorded camera-IMU dataset folder first.")
            return
        try:
            time_offset_ms = float(self.rolling_shutter_time_offset_edit.text().strip() or "0")
        except ValueError:
            QMessageBox.warning(self, "Invalid Time Offset", "The extra IMU time offset must be a number in milliseconds.")
            return
        try:
            correction = RollingShutterCorrection(
                timing_calibration_path=self.rolling_shutter_timing_path_edit.text().strip(),
                camera_intrinsics_path=self.rolling_shutter_intrinsics_path_edit.text().strip(),
                kalibr_results_dir=self.rolling_shutter_kalibr_path_edit.text().strip(),
            )
        except RollingShutterCorrectionValidationError as exc:
            QMessageBox.critical(
                self,
                "Invalid Rolling Shutter Calibration Inputs",
                "Please fix the following issues:\n\n" + "\n".join(f"• {error}" for error in exc.errors),
            )
            return

        self._save_rolling_shutter_correction_settings()
        self._rolling_shutter_dataset_cancel_event = threading.Event()
        thread = threading.Thread(
            target=self._rolling_shutter_dataset_worker,
            args=(
                correction, dataset_dir, time_offset_ms, self._rolling_shutter_dataset_cancel_event,
                self.rolling_shutter_include_original_checkbox.isChecked(),
            ),
            daemon=True,
        )
        self._rolling_shutter_dataset_thread = thread
        self.rolling_shutter_dataset_button.setText("Cancel dataset correction")
        self.rolling_shutter_include_original_checkbox.setEnabled(False)
        self.rolling_shutter_status_label.setText("Loading dataset...")
        thread.start()

    def _rolling_shutter_dataset_worker(
        self,
        correction: RollingShutterCorrection,
        dataset_dir: str,
        time_offset_ms: float,
        cancel_event: threading.Event,
        include_original: bool,
    ) -> None:
        """
        ==========================================
        Run offline dataset correction off the GUI thread and report the outcome by signal.
        ==========================================
        """
        try:
            result = correction.correct_dataset(
                dataset_dir,
                time_offset_ms,
                progress_callback=self.rolling_shutter_dataset_progress_signal.emit,
                cancel_event=cancel_event,
                include_original=include_original,
            )
        except RollingShutterCorrectionValidationError as exc:
            self.rolling_shutter_dataset_finished_signal.emit(None, "\n".join(f"• {error}" for error in exc.errors))
            return
        except Exception as exc:
            self.rolling_shutter_dataset_finished_signal.emit(None, str(exc))
            return
        self.rolling_shutter_dataset_finished_signal.emit(result, "")

    def _on_rolling_shutter_dataset_progress(self, done: int, total: int) -> None:
        """
        ==========================================
        Show how many dataset frames have been processed.
        ==========================================
        """
        self.rolling_shutter_status_label.setText(f"Correcting dataset: {done}/{total} frames")

    def _on_rolling_shutter_dataset_finished(self, result: Any, error_text: str) -> None:
        """
        ==========================================
        Restore the panel and show the offline correction summary or failure reason.
        ==========================================
        """
        self._rolling_shutter_dataset_thread = None
        self.rolling_shutter_dataset_button.setText("Correct recorded dataset")
        self.rolling_shutter_dataset_button.setEnabled(True)
        self.rolling_shutter_include_original_checkbox.setEnabled(True)
        if result is None:
            self.rolling_shutter_status_label.setText("Dataset correction failed")
            QMessageBox.critical(self, "Dataset Correction Failed", error_text)
            return

        state = "cancelled" if result.cancelled else "finished"
        self.rolling_shutter_status_label.setText(
            f"Dataset correction {state}: {result.corrected_frames}/{result.total_frames} frames corrected"
        )
        lines = [
            f"Corrected: {result.corrected_frames} of {result.total_frames} frames in {result.elapsed_s:.1f} s",
            f"Skipped (no IMU coverage or calibration mismatch): {result.skipped_frames}",
            f"Failed (read/write error): {result.failed_frames}",
        ]
        if result.first_problem:
            lines.append(f"First problem: {result.first_problem}")
        lines.append(f"\nOutput folder:\n{result.output_dir}")
        QMessageBox.information(
            self,
            "Dataset Correction Cancelled" if result.cancelled else "Dataset Correction Finished",
            "\n".join(lines),
        )

    @staticmethod
    def _display_frame_on_video_label(label: QLabel, frame: Any) -> None:
        """
        ==========================================
        Scale and display one BGR frame in a video QLabel.
        ==========================================
        """
        import numpy as np
        from PyQt5.QtGui import QImage, QPixmap

        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        if frame.ndim == 2:
            frame_rgb = np.repeat(frame[:, :, None], 3, axis=2)
        else:
            frame_rgb = np.ascontiguousarray(frame[:, :, ::-1])
        height, width, channels = frame_rgb.shape
        image = QImage(
            frame_rgb.data,
            width,
            height,
            channels * width,
            QImage.Format_RGB888,
        )
        pixmap = QPixmap.fromImage(image)
        label_size = label.size()
        if pixmap.width() > label_size.width() or pixmap.height() > label_size.height():
            pixmap = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.FastTransformation)
        label.setPixmap(pixmap)

    def _on_toggle_camera_imu_capture(self, purpose: str):
        """
        ==========================================
        Start or stop a camera-IMU dataset capture session from the sidebar button.
        ==========================================
        """
        calibrator = self._camera_imu_calibrator
        capture_button = (
            self.rolling_shutter_capture_btn
            if purpose == "rolling_shutter_test"
            else self.camera_imu_capture_btn
        )
        other_button = (
            self.camera_imu_capture_btn
            if purpose == "rolling_shutter_test"
            else self.rolling_shutter_capture_btn
        )
        status_label = (
            self.rolling_shutter_capture_status_label
            if purpose == "rolling_shutter_test"
            else self.camera_imu_status_label
        )
        if not calibrator.is_active:
            if self.current_camera is None:
                QMessageBox.warning(self, "No Camera Selected", "Select and open a camera before capturing a dataset.")
                return
            session_dir = calibrator.start_capture_session(purpose=purpose)
            self._camera_imu_capture_purpose = purpose
            other_button.setEnabled(False)
            capture_button.setText("Stop Capturing Dataset")
            status_label.setText(
                f"Status: Recording {purpose.replace('_', ' ')} to {session_dir} | Images: 0, IMU: 0"
            )
            return

        if self._camera_imu_capture_purpose != purpose:
            return
        try:
            summary = calibrator.stop_capture_session()
        except (ValueError, OSError) as exc:
            QMessageBox.critical(
                self, "IMU Timing Error",
                f"Could not finalize IMU timestamps: {exc}\n\nThe raw IMU data has been preserved.",
            )
            return
        finally:
            self._camera_imu_capture_purpose = None
            other_button.setEnabled(True)
            capture_button.setText("Start Capturing Dataset")
            status_label.setText("Status: Ready")
        if purpose == "rolling_shutter_test":
            self.rolling_shutter_dataset_path_edit.setText(str(summary.output_dir))
        QMessageBox.information(
            self,
            "Capture Session Summary",
            (
                f"Images captured: {summary.image_count}\n"
                f"IMU samples captured: {summary.imu_sample_count}\n"
                f"Duration: {summary.duration_s:.1f} s\n"
                f"Saved to: {summary.output_dir}"
            ),
        )

    def _on_calibrate_camera_imu_from_dataset(self):
        """
        ==========================================
        Select a dataset folder and start Kalibr calibration in a worker thread.
        ==========================================
        """
        if self._camera_imu_calibrator.is_active:
            QMessageBox.warning(self, "Capture Active", "Stop the current dataset capture before calibrating.")
            return
        intrinsics_path = self.latest_camera_calibration_path
        if intrinsics_path is None:
            candidate_path = Path(self.rolling_shutter_data_handler.data_dir) / "camera_intrinsics_calibration.json"
            if candidate_path.is_file():
                intrinsics_path = str(candidate_path)
        if intrinsics_path is None:
            QMessageBox.warning(self, "Camera Intrinsics Required", "Run camera intrinsics calibration first.")
            return

        dataset_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Camera-IMU Dataset Folder",
            str(self._camera_imu_calibrator.output_root),
        )
        if not dataset_dir:
            return

        try:
            validation = self._camera_imu_calibrator.validate_dataset(dataset_dir)
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Camera-IMU Dataset", str(exc))
            return

        self.camera_imu_status_label.setText(
            f"Status: Calibrating {validation.image_count} images and "
            f"{validation.imu_sample_count} IMU samples..."
        )
        self.camera_imu_calibration_group.setEnabled(False)
        threading.Thread(
            target=self._run_camera_imu_calibration_worker,
            args=(dataset_dir, intrinsics_path),
            daemon=True,
        ).start()

    def _run_camera_imu_calibration_worker(self, dataset_dir: str, intrinsics_path: str):
        """
        ==========================================
        Run Docker-based Kalibr calibration away from the Qt GUI thread.
        ==========================================
        """
        try:
            calibrator = CameraImuCalibrator(
                camera_intrinsics_path=intrinsics_path,
            )
            docker_executable = self.find_docker_executable()
            result = calibrator.run_calibration(dataset_dir=dataset_dir, docker_executable=docker_executable)
            self.camera_imu_calibration_finished_signal.emit(result)
        except Exception as exc:
            self.camera_imu_calibration_error_signal.emit(str(exc))

    @staticmethod
    def find_docker_executable() -> str:
        """
        ==========================================
        Locate the Docker executable on the system.
        ==========================================
        """
        # 1. Check if 'docker' is in system PATH (works for users who set up PATH)
        docker_path = shutil.which("docker")
        if docker_path:
            return docker_path

        # 2. Check standard Windows Per-User installation path dynamically
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            per_user_path = Path(local_app_data) / "Programs" / "DockerDesktop" / "resources" / "bin" / "docker.exe"
            if per_user_path.exists():
                return str(per_user_path)

        # 3. Check System-Wide installation path
        system_path = Path(r"C:\Program Files\Docker\Docker\resources\bin\docker.exe")
        if system_path.exists():
            return str(system_path)

        raise FileNotFoundError(
            "Could not automatically locate docker.exe. "
            "Please ensure Docker Desktop is installed and running."
        )

    def _on_camera_imu_calibration_finished(self, result):
        """
        ==========================================
        Show the completed Kalibr calibration summary.
        ==========================================
        """
        self.camera_imu_calibration_group.setEnabled(True)
        report_path = Path(result.results_dir) / "kalibr_report.txt"
        report_path.write_text(result.report_text, encoding="utf-8")
        self.camera_imu_status_label.setText(
            f"Status: Results saved to {result.results_dir} | Report: {report_path.name}"
        )

        dialog = QDialog(self)
        dialog.setWindowTitle("Camera-IMU Calibration Complete")
        dialog.resize(900, 650)
        layout = QVBoxLayout(dialog)

        summary_label = QLabel(
            f"Results saved to:\n{result.results_dir}\n\nFull report saved to:\n{report_path}"
        )
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        report_text = QPlainTextEdit(dialog)
        report_text.setReadOnly(True)
        report_text.setLineWrapMode(QPlainTextEdit.NoWrap)
        report_text.setPlainText(result.report_text)
        layout.addWidget(report_text)

        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button)
        dialog.exec_()

    def _on_camera_imu_calibration_error(self, error_text: str):
        """
        ==========================================
        Show a clear failure reason when Kalibr calibration fails.
        ==========================================
        """
        self.camera_imu_calibration_group.setEnabled(True)
        self.camera_imu_status_label.setText("Status: Calibration failed")
        QMessageBox.critical(self, "Camera-IMU Calibration Failed", str(error_text))

    def _blink_widget(self, widget: QWidget, count: int = 2, interval_ms: int = 150):
        """
        ==========================================
        Flash/blink a group box or widget to draw user attention when controls change.
        ==========================================
        """
        highlight_style = (
            "QGroupBox { border: 2px solid #0078d7; background-color: #f0f8ff; } "
            "QGroupBox::title { color: #0078d7; font-weight: bold; }"
        )
        normal_style = ""

        for i in range(count):
            delay_on = i * 2 * interval_ms
            delay_off = (i * 2 + 1) * interval_ms
            QTimer.singleShot(delay_on, lambda w=widget, s=highlight_style: w.setStyleSheet(s))
            QTimer.singleShot(delay_off, lambda w=widget, s=normal_style: w.setStyleSheet(s))

    def enter_camera_imu_calibration_mode(self):
        """
        ==========================================
        Switch right sidebar from Camera Controls to Camera-IMU Calibration Controls.
        ==========================================
        """
        self.rolling_shutter_correction_group.hide()
        self.controls_group.hide()
        self.camera_imu_calibration_group.show()
        self._blink_widget(self.camera_imu_calibration_group)

    def exit_camera_imu_calibration_mode(self):
        """
        ==========================================
        Switch right sidebar from Camera-IMU Calibration Controls back to Camera Controls.
        ==========================================
        """
        self.camera_imu_calibration_group.hide()
        self.rolling_shutter_correction_group.hide()
        self.controls_group.show()
        self._blink_widget(self.controls_group)

    def enter_rolling_shutter_correction_mode(self):
        """
        ==========================================
        Replace Camera Controls with Rolling Shutter Correction settings.
        ==========================================
        """
        self.camera_imu_calibration_group.hide()
        self.controls_group.hide()
        self.rolling_shutter_correction_group.show()
        self._blink_widget(self.rolling_shutter_correction_group)

    def exit_rolling_shutter_correction_mode(self):
        """
        ==========================================
        Return from Rolling Shutter Correction settings to Camera Controls.
        ==========================================
        """
        self.rolling_shutter_correction_group.hide()
        self.camera_imu_calibration_group.hide()
        self.controls_group.show()
        self._blink_widget(self.controls_group)

    def _is_esp32_data_view_open(self) -> bool:
        """
        ==========================================
        Return True when the ESP32 data window is currently visible.
        ==========================================
        """
        dialog = self._esp32_data_view_dialog_ref
        return bool(dialog is not None and dialog.isVisible() and self._esp32_data_view_text_ref is not None)

    def _is_esp32_reader_connected(self) -> bool:
        """
        ==========================================
        Return True when an ESP32 reader session is active and a port is known.
        ==========================================
        """
        return bool(self._esp32_reader_is_running and self._esp32_reader_connected_port)

    def _append_esp32_data_view_line(self, text: str) -> None:
        """
        ==========================================
        Append one log line to the ESP32 data window when it is open.
        ==========================================
        """
        if not self._is_esp32_data_view_open():
            return
        widget = self._esp32_data_view_text_ref
        if widget is None:
            return
        widget.appendPlainText(str(text))
        scrollbar = widget.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _append_esp32_data_view_status(self, message: str) -> None:
        """
        ==========================================
        Append a status message once until a different status is shown.
        ==========================================
        """
        if not self._is_esp32_data_view_open():
            return
        if self._esp32_data_view_last_status == message:
            return
        self._esp32_data_view_last_status = message
        self._append_esp32_data_view_line(message)

    def _refresh_esp32_data_view_status(self) -> None:
        """
        ==========================================
        Write the current ESP32 connection/mode status into the data window.
        ==========================================
        """
        if not self._is_esp32_reader_connected():
            self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)
            return
        if str(self._esp32_last_reported_mode) == "LED":
            self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_LED_NO_IMU)

    @staticmethod
    def _format_esp32_imu_data_line(
        accX: Optional[float],
        accY: Optional[float],
        accZ: Optional[float],
        gyroX: Optional[float],
        gyroY: Optional[float],
        gyroZ: Optional[float],
        timestamp: Optional[datetime] = None,
    ) -> str:
        """
        ==========================================
        Format one timestamped IMU log line with per-axis Acc and Gyro values.
        ==========================================
        """
        stamp = (timestamp or datetime.now()).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        format_value = lambda value: "N/A" if value is None else f"{value:.2f}"
        return (
            f"{stamp}  Acc[g] X={format_value(accX)} Y={format_value(accY)} Z={format_value(accZ)}  "
            f"Gyro[dps] X={format_value(gyroX)} Y={format_value(gyroY)} Z={format_value(gyroZ)}"
        )

    def _update_esp32_data_view_from_packet(
        self,
        mode_text: str,
        accX: Optional[float] = None,
        accY: Optional[float] = None,
        accZ: Optional[float] = None,
        gyroX: Optional[float] = None,
        gyroY: Optional[float] = None,
        gyroZ: Optional[float] = None,
    ) -> None:
        """
        ==========================================
        Append IMU samples or LED status to the ESP32 data window.
        ==========================================
        """
        if not self._is_esp32_data_view_open():
            return
        mode_name = str(mode_text)
        if mode_name == "IMU_6_AXIS":
            self._esp32_data_view_last_status = "IMU_6_AXIS"
            self._append_esp32_data_view_line(
                self._format_esp32_imu_data_line(
                    accX=accX,
                    accY=accY,
                    accZ=accZ,
                    gyroX=gyroX,
                    gyroY=gyroY,
                    gyroZ=gyroZ,
                )
            )
            return
        if mode_name == "LED":
            self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_LED_NO_IMU)

    def scan_for_esp32(self):
        """
        ==========================================
        Backward-compatible alias for connecting to ESP32.
        ==========================================
        """
        self.start_esp32_reader()

    def _drain_controller_events(self):
        """
        ==========================================
        Consume pending controller events and apply UI updates in GUI thread.
        ==========================================
        """
        controller = self._app_controller
        if controller is None:
            self._controller_event_timer.stop()
            return

        for _ in range(64):
            event = controller.pop_event(timeout_s=0.0)
            if event is None:
                break
            self._handle_controller_event(event)

    def _handle_controller_event(self, event: AppEvent):
        """
        ==========================================
        Route one app-controller event into view-only status/action updates.
        ==========================================
        """
        if isinstance(event, Esp32DiscoveryStartedEvent):
            self._set_esp32_scan_action_enabled(False)
            self._set_status_message(f"{event.origin} ESP32 discovery started...", 0)
            return

        if isinstance(event, Esp32DiscoveryCompletedEvent):
            if int(event.hit_count) > 0:
                self._set_esp32_scan_action_enabled(False)
                if self._esp32_reader_stop_action is not None:
                    self._esp32_reader_stop_action.setEnabled(False)
                self._set_status_message(
                    f"ESP32 found on {event.first_port} | Mode: {event.first_mode} - starting reader...",
                    0,
                )
            else:
                self._set_status_message("ESP32 discovery: no device found.", 0)
                self._set_esp32_reader_actions(running=False)
                self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)
            return

        if isinstance(event, Esp32DiscoveryErrorEvent):
            self._set_esp32_scan_action_enabled(True)
            self._set_esp32_reader_actions(running=False)
            self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)
            self._set_status_message(str(event.error_text), 0)
            return

        if isinstance(event, Esp32ReaderStartingEvent):
            self._set_esp32_scan_action_enabled(False)
            self._set_esp32_reader_actions(running=True)
            self._set_status_message("Starting ESP32 reader...", 0)
            return

        if isinstance(event, Esp32ReaderStartedEvent):
            self._esp32_reader_connected_port = str(event.port_name)
            self._esp32_last_reported_mode = str(event.mode_text)
            self._set_esp32_scan_action_enabled(False)
            self._set_esp32_reader_actions(running=True)
            self._set_status_message(f"ESP32 connected on {event.port_name} | Mode: {event.mode_text}", 0)
            self._refresh_esp32_data_view_status()
            return

        if isinstance(event, Esp32ReaderModeChangedEvent):
            self._esp32_last_reported_mode = str(event.mode_text)
            port_name = str(event.port_name) if event.port_name is not None else (self._esp32_reader_connected_port or "?")
            self._set_status_message(f"ESP32 connected on {port_name} | Mode: {event.mode_text}", 0)
            if str(event.mode_text) == "LED":
                self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_LED_NO_IMU)
            return

        if isinstance(event, Esp32ReaderPacketTelemetryEvent):
            self._esp32_last_reported_mode = str(event.mode_text)
            if str(event.mode_text) == "LED" and event.blink_period_ms is not None:
                self._esp32_latest_led_blink_period_ms = int(event.blink_period_ms)
            self._update_esp32_data_view_from_packet(
                mode_text=str(event.mode_text),
                accX=event.accX,
                accY=event.accY,
                accZ=event.accZ,
                gyroX=event.gyroX,
                gyroY=event.gyroY,
                gyroZ=event.gyroZ,
            )
            if str(event.mode_text) == "IMU_6_AXIS" and self._camera_imu_calibrator.is_active:
                self._camera_imu_calibrator.log_imu_sample(
                    accX_g=event.accX,
                    accY_g=event.accY,
                    accZ_g=event.accZ,
                    gyroX_dps=event.gyroX,
                    gyroY_dps=event.gyroY,
                    gyroZ_dps=event.gyroZ,
                    timestamp_ns=event.host_receive_wall_timestamp_ns,
                    monotonic_timestamp_ns=event.host_receive_timestamp_ns,
                    device_timestamp_us=event.device_timestamp_us,
                    device_timestamp_version=event.device_timestamp_version,
                )
            return

        if isinstance(event, Esp32ReaderErrorEvent):
            self._esp32_reader_connected_port = None
            self._set_esp32_reader_actions(running=False)
            self._set_status_message(str(event.error_text), 0)
            self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)
            return

        if isinstance(event, Esp32ReaderStoppedEvent):
            self._esp32_reader_connected_port = None
            self._set_esp32_reader_actions(running=False)
            self._set_status_message(str(event.message_text), 0)
            self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)
            return

    def _start_esp32_discovery(self, origin: str, show_popup_on_found: bool, show_not_found_popup: bool):
        """
        ==========================================
        Start background ESP32 discovery worker with UI notification options.
        ==========================================
        """
        thread = self._esp32_scan_thread
        if thread is not None and thread.is_alive():
            self._set_status_message("ESP32 discovery is already running.", 3000)
            return

        self._esp32_scan_stop_event.clear()
        self._set_esp32_scan_action_enabled(False)
        self._set_status_message(f"{origin} ESP32 discovery started...", 3000)

        self._esp32_scan_thread = threading.Thread(
            target=self._esp32_discovery_worker_loop,
            args=(str(origin), bool(show_popup_on_found), bool(show_not_found_popup)),
            daemon=True,
        )
        self._esp32_scan_thread.start()

    def _esp32_discovery_worker_loop(self, origin: str, show_popup_on_found: bool, show_not_found_popup: bool):
        """
        ==========================================
        Scan COM ports and emit discovery results back to GUI thread.
        ==========================================
        """
        try:
            results = self._esp32_scanner.scan_ports_once(stop_event=self._esp32_scan_stop_event)
            payload: Dict[str, Any] = {
                "origin": str(origin),
                "show_popup_on_found": bool(show_popup_on_found),
                "show_not_found_popup": bool(show_not_found_popup),
                "results": results,
            }
            self.esp32_discovery_completed_signal.emit(payload)
        except Exception as exc:
            self.esp32_discovery_error_signal.emit(f"ESP32 discovery failed: {exc}")

    @staticmethod
    def _format_discovery_hits(hits: List[Esp32ProbeResult]) -> str:
        """
        ==========================================
        Format detected ESP32 ports and modes for user-facing messages.
        ==========================================
        """
        if not hits:
            return ""
        return "\n".join([f"{hit.port}: mode={hit.mode}" for hit in hits])

    def _on_esp32_discovery_completed(self, payload: Dict[str, Any]):
        """
        ==========================================
        Process discovery results and notify user about detected devices.
        ==========================================
        """
        results = payload.get("results", []) if isinstance(payload, dict) else []
        if not isinstance(results, list):
            results = []

        hits = [item for item in results if isinstance(item, Esp32ProbeResult) and item.protocol_detected]
        origin = str(payload.get("origin", "Scan")) if isinstance(payload, dict) else "Scan"
        show_popup_on_found = bool(payload.get("show_popup_on_found", True)) if isinstance(payload, dict) else True
        show_not_found_popup = bool(payload.get("show_not_found_popup", False)) if isinstance(payload, dict) else False

        if hits:
            first_hit = hits[0]
            self._set_esp32_scan_action_enabled(False)
            if self._esp32_reader_stop_action is not None:
                self._esp32_reader_stop_action.setEnabled(False)
            self._set_status_message(
                f"ESP32 found on {first_hit.port} | Mode: {first_hit.mode} — starting reader...",
                0,
            )
            return

        self._set_status_message(f"ESP32 discovery: no device found.", 0)
        self._set_esp32_scan_action_enabled(True)
        self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)
        if show_not_found_popup:
            QMessageBox.information(self, "ESP32 Discovery", "No ESP32 protocol device was detected.")

    def _on_esp32_discovery_error(self, error_text: str):
        """
        ==========================================
        Handle discovery worker failures and surface them in the UI.
        ==========================================
        """
        self._set_esp32_scan_action_enabled(True)
        self._set_esp32_reader_actions(running=False)
        self._set_status_message(str(error_text), 7000)
        self._append_esp32_data_view_status(self._ESP32_DATA_VIEW_NOT_CONNECTED)
        QMessageBox.warning(self, "ESP32 Discovery Error", str(error_text))

    def _stop_esp32_discovery_worker(self):
        """
        ==========================================
        Stop running ESP32 discovery worker thread during teardown.
        ==========================================
        """
        thread = self._esp32_scan_thread
        if thread is None:
            return

        self._esp32_scan_stop_event.set()
        if threading.current_thread() is not thread:
            thread.join(timeout=0.5)

        if not thread.is_alive():
            self._esp32_scan_thread = None

    def calculate_rolling_shutter_time(self):
        """
        ==========================================
        Handle menu action to calculate rolling shutter time.
        ==========================================
        """
        # Reuse the existing estimator dialog if it is still open.
        if self._rolling_shutter_dialog_ref is not None and self._rolling_shutter_dialog_ref.isVisible():
            self._rolling_shutter_dialog_ref.raise_()
            self._rolling_shutter_dialog_ref.activateWindow()
            return

        dialog = QDialog(self)
        dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        dialog.setWindowTitle("Calculate rolling shutter time")
        dialog.setModal(False)
        dialog.setFixedSize(420, 330)

        layout = QVBoxLayout(dialog)

        period_label = QLabel("LED blink period time [ms]")
        period_input = QLineEdit()
        period_input.setPlaceholderText("e.g. 8.3")
        period_source_label = QLabel("Period source: manual input")
        period_source_label.setStyleSheet("color: #666;")

        frames_label = QLabel("Frames to average")
        frames_input = QLineEdit()
        frames_input.setText("100")
        frames_input.setPlaceholderText("e.g. 100")

        if self._esp32_last_reported_mode == "LED" and self._esp32_latest_led_blink_period_ms is not None:
            period_input.setText(str(self._esp32_latest_led_blink_period_ms))
            period_source_label.setText("Period source: LED MCU (ESP32 packet)")

        method_label = QLabel("Period estimation method")
        method_combo = QComboBox()
        method_combo.addItem("Zero Crossing", "zero-crossing")
        method_combo.addItem("Cross Correlation", "cross-correlation")

        validation_label = QLabel("Both values must be numbers larger than 1.")
        validation_label.setStyleSheet("color: #666;")

        status_label = QLabel("Status: Idle")
        result_label = QLabel("Estimated rolling shutter readout time [ms]: --")

        layout.addWidget(period_label)
        layout.addWidget(period_input)
        layout.addWidget(period_source_label)
        layout.addWidget(frames_label)
        layout.addWidget(frames_input)
        layout.addWidget(method_label)
        layout.addWidget(method_combo)
        layout.addWidget(validation_label)
        layout.addWidget(status_label)
        layout.addWidget(result_label)

        button_row = QHBoxLayout()
        start_btn = QPushButton("Start")
        start_btn.setEnabled(False)
        cancel_btn = QPushButton("Cancel")
        button_row.addWidget(start_btn)
        button_row.addWidget(cancel_btn)
        layout.addLayout(button_row)

        def parse_inputs():
            period_text = period_input.text().strip()
            frames_text = frames_input.text().strip()

            try:
                period_value = float(period_text)
            except Exception:
                return False, None, None

            try:
                frames_value_numeric = float(frames_text)
            except Exception:
                return False, None, None

            # Frames-to-average must be a whole number.
            if not frames_value_numeric.is_integer():
                return False, None, None

            frames_value = int(frames_value_numeric)
            is_valid = period_value > 1.0 and frames_value > 1
            return is_valid, period_value, frames_value

        def update_start_enabled_state():
            is_valid, _, _ = parse_inputs()
            start_btn.setEnabled(bool(is_valid))

        def on_start():
            is_valid, period_value, frames_value = parse_inputs()
            if not is_valid:
                QMessageBox.warning(self, "Invalid Input", "Both values must be numbers larger than 1.")
                return

            try:
                selected_method = str(method_combo.currentData())
                estimator = RollingShutterEstimator(
                    LED_blink_period_time_ms=period_value,
                    frames_to_average=frames_value,
                    period_estimation_method=selected_method,
                )
            except Exception as e:
                QMessageBox.critical(self, "Estimator Error", f"Failed to estimate rolling shutter time: {e}")
                return

            with self._rolling_shutter_lock:
                self._rolling_shutter_run_id += 1
                self.rolling_shutter_estimator = estimator
                self._rolling_shutter_total_frames_target = frames_value
                self._rolling_shutter_frames_remaining = frames_value
                self._rolling_shutter_retry_budget_remaining = frames_value

            self._ensure_rolling_shutter_worker_running()
            self._clear_rolling_shutter_queue()
            status_label.setText(
                f"Status: Collecting frames... ({self._rolling_shutter_frames_remaining}/{self._rolling_shutter_total_frames_target})"
            )
            result_label.setText("Estimated rolling shutter readout time [ms]: --")

        period_input.textChanged.connect(update_start_enabled_state)
        frames_input.textChanged.connect(update_start_enabled_state)
        start_btn.clicked.connect(on_start)
        cancel_btn.clicked.connect(dialog.reject)
        update_start_enabled_state()

        def on_dialog_finished(_):
            with self._rolling_shutter_lock:
                self._rolling_shutter_frames_remaining = 0
                self._rolling_shutter_retry_budget_remaining = 0
            self._rolling_shutter_dialog_ref = None
            self._rolling_shutter_status_label_ref = None
            self._rolling_shutter_result_label_ref = None
            self._stop_rolling_shutter_worker()

        self._rolling_shutter_dialog_ref = dialog
        self._rolling_shutter_status_label_ref = status_label
        self._rolling_shutter_result_label_ref = result_label
        dialog.finished.connect(on_dialog_finished)

        dialog.show()

    @staticmethod
    def _classify_calibration_quality(reprojection_error: float, images_used: int) -> str:
        """
        ==========================================
        Classify calibration quality from reprojection error and image count.
        ==========================================
        """
        error_value = float(reprojection_error)
        used = int(images_used)

        if error_value <= 0.5 and used >= 10:
            return "Good"
        if error_value <= 1.0 and used >= 6:
            return "Acceptable"
        return "Poor"

    def browse_camera_calibration_images(self):
        """
        ==========================================
        Let user pick calibration images, run calibration, and show quality.
        ==========================================
        """
        initial_directory = self._camera_calibration_images_folder
        if not initial_directory:
            initial_directory = str(Path.home())

        selected_files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select calibration images",
            initial_directory,
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All Files (*)",
        )

        if not selected_files:
            return

        self._camera_calibration_image_paths = [str(path) for path in selected_files]
        self._camera_calibration_images_folder = str(Path(selected_files[0]).parent)
        self._set_status_message(
            f"Calibration images selected: {len(self._camera_calibration_image_paths)} files",
            0,
        )

        # Default checkerboard settings: 9x6 inner corners, unit square size.
        # Adjust these values to match your actual checkerboard target.
        checkerboard_cols = 10
        checkerboard_rows = 7
        square_size = 1.0

        try:
            calibrator = CameraIntrinsicsCalibrator(
                checkerboard_rows=checkerboard_rows,
                checkerboard_cols=checkerboard_cols,
                square_size=square_size,
            )
            result = calibrator.calibrate_from_images(self._camera_calibration_image_paths)
        except Exception as e:
            QMessageBox.critical(
                self,
                "Camera Calibration Error",
                f"Calibration failed: {e}",
            )
            return

        quality_label = self._classify_calibration_quality(
            reprojection_error=result.reprojection_error,
            images_used=result.images_used,
        )

        # Persist the calibration result in the shared data folder, next to the rolling shutter calibration data.
        self.latest_camera_calibration_result = result
        camera_calibration_path = os.path.join(self.rolling_shutter_data_handler.data_dir, "camera_intrinsics_calibration.json")
        self.latest_camera_calibration_path = camera_calibration_path
        CameraIntrinsicsCalibrator.save_result(result, camera_calibration_path)

        k = result.camera_matrix
        dist = result.distortion_coefficients.flatten()
        dist_text = ", ".join([f"{float(v):.6f}" for v in dist[:8]])

        message = (
            f"Calibration completed.\n\n"
            f"Quality: {quality_label}\n"
            f"Reprojection error: {result.reprojection_error:.4f} px\n"
            f"Images used: {result.images_used}\n"
            f"Image size: {result.image_size[0]} x {result.image_size[1]}\n\n"
            f"Camera matrix K:\n"
            f"[{k[0,0]:.4f}, {k[0,1]:.4f}, {k[0,2]:.4f}]\n"
            f"[{k[1,0]:.4f}, {k[1,1]:.4f}, {k[1,2]:.4f}]\n"
            f"[{k[2,0]:.4f}, {k[2,1]:.4f}, {k[2,2]:.4f}]\n\n"
            f"Distortion coeffs (first up to 8):\n{dist_text}\n\n"
            f"Checkerboard used: {checkerboard_cols}x{checkerboard_rows} inner corners, "
            f"square_size={square_size}\n\n"
            f"Saved to: {camera_calibration_path}"
        )

        QMessageBox.information(self, "Camera Calibration Result", message)
        self._set_status_message(
            f"Calibration complete | Quality: {quality_label} | Error: {result.reprojection_error:.4f}px | Saved to {camera_calibration_path}",
            0,
        )

    def show_camera_dialog(self):
        """
        ==========================================
        Show the camera selection dialog and open the selected camera.
        ==========================================
        """
        # Use the passed-in camera manager or class to get connected cameras, formats, and ranges
        try:
            camera_infos = self.camera.get_connected_cameras(get_formats=True, get_ranges=True)
        except Exception:
            camera_infos = []
        if not camera_infos:
            QMessageBox.warning(self, "No Cameras", "No cameras are connected.")
            return
        dialog = CameraDialog(camera_infos, self)
        dialog.setWindowModality(Qt.ApplicationModal)
        # Center the dialog in the main window
        parent_geom = self.geometry()
        dialog.move(
            parent_geom.center().x() - dialog.width() // 2,
            parent_geom.center().y() - dialog.height() // 2
        )
        if dialog.exec_() == QDialog.Accepted:
            cam_idx = dialog.combo.currentIndex()
            fmt_idx = dialog.format_combo.currentIndex()
            rgb24 = dialog.request_rgb24()
            cam_info = camera_infos[cam_idx]
            # Defensive: check formats
            if not cam_info.formats or fmt_idx < 0 or fmt_idx >= len(cam_info.formats):
                QMessageBox.warning(self, "Format Error", "No valid format selected.")
                return
            camera_format = cam_info.formats[fmt_idx]
            device_path = cam_info.path
            # Open the camera
            try:
                # Close any existing camera before opening a new one.
                if self.current_camera is not None:
                    try:
                        self.camera.close()
                    except Exception:
                        pass
                # Set the frame callback to our handler (update_video_frame)
                self.camera.set_frame_callback(self.update_video_frame)
                self.camera.open(device_path, camera_format, request_rgb24_conversion=rgb24)
                self.current_camera = self.camera
                self.device_path = device_path
            except Exception as e:
                QMessageBox.critical(self, "Camera Open Error", f"Failed to open camera: {e}")
                return

            self.format_button.setEnabled(True)
            self.reset_settings_button.setEnabled(True)
            self.calculate_rs_time_action.setEnabled(True)
            self.capture_image_button.setEnabled(True)
            self._refresh_current_format_label()
            self._refresh_auto_mode_controls()
            self._refresh_property_value_controls()

            # Reset FPS counters
            from time import time
            self._last_frame_time = time()
            self._last_fps_update = time()
            self._frame_count = 0
            self._displayed_count = 0
            self._received_fps = 0.0
            self._displayed_fps = 0.0

    @staticmethod
    def _format_to_display_text(camera_format):
        """
        ==========================================
        Format camera mode details into a user-friendly string.
        ==========================================
        """
        return (
            f"{camera_format.width} x {camera_format.height} @ "
            f"{float(camera_format.fps):.2f} FPS ({camera_format.pixel_format})"
        )

    def _set_format_status_color(self, color_name):
        """
        ==========================================
        Apply status color to current format label.
        ==========================================
        """
        self.current_format_label.setStyleSheet(f"color: {color_name};")

    def _refresh_current_format_label(self, format_change_succeeded=None):
        """
        ==========================================
        Refresh current format text and status color.
        ==========================================
        """
        current_format = getattr(self.camera, "current_format", None) if self.camera is not None else None
        if self.camera is None or current_format is None:
            self.current_format_label.setText("Current format: N/A")
            self._set_format_status_color("black")
            return

        label_text = f"Current format: {self._format_to_display_text(current_format)}"
        pixel_format = str(getattr(current_format, "pixel_format", "") or "").strip().upper()
        if pixel_format in ("MJPG", "MJPEG") and hasattr(self.camera, "get_active_mjpg_decoder_name"):
            decoder_name = self.camera.get_active_mjpg_decoder_name()
            if decoder_name is not None:
                label_text = f"{label_text}\nDecoder: {decoder_name}"

        self.current_format_label.setText(label_text)
        if format_change_succeeded is True:
            self._set_format_status_color("green")
        elif format_change_succeeded is False:
            self._set_format_status_color("red")
        else:
            self._set_format_status_color("black")

    def _clear_layout(self, layout):
        """
        ==========================================
        Remove all widgets from a Qt layout.
        ==========================================
        """
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    @staticmethod
    def _as_float(value, default_value=0.0):
        """
        ==========================================
        Convert values from camera range objects to float safely.
        ==========================================
        """
        try:
            return float(value)
        except Exception:
            return float(default_value)

    def _get_property_range_for_name(self, property_name):
        """
        ==========================================
        Find property range using case-insensitive name matching.
        ==========================================
        """
        if self.camera is None:
            return None, None

        ranges = getattr(self.camera, "property_ranges", {}) or {}
        for name, camera_range in ranges.items():
            if str(name).lower() == str(property_name).lower():
                return name, camera_range
        return None, None

    def _refresh_auto_mode_controls(self):
        """
        ==========================================
        Rebuild auto/manual controls from camera property ranges.
        ==========================================
        """
        self._clear_layout(self.auto_controls_layout)
        self.auto_mode_checkboxes = {}

        if self.camera is None:
            return

        ranges = getattr(self.camera, "property_ranges", {}) or {}
        supported = []
        for name, camera_range in ranges.items():
            if bool(getattr(camera_range, "property_supported", False)) and bool(getattr(camera_range, "auto_supported", False)):
                supported.append((name, camera_range))

        if not supported:
            self.auto_controls_layout.addWidget(QLabel("No auto/manual controls available"))
            return

        for property_name, camera_range in sorted(supported, key=lambda x: str(x[0]).lower()):
            checkbox = QCheckBox(f"{property_name} Auto")
            checkbox.setChecked(bool(getattr(camera_range, "is_auto", False)))
            checkbox.toggled.connect(
                lambda checked, n=property_name, cb=checkbox: self._on_auto_mode_toggle(n, checked, cb)
            )
            self.auto_controls_layout.addWidget(checkbox)
            self.auto_mode_checkboxes[str(property_name)] = checkbox

    def _on_auto_mode_toggle(self, property_name, requested_auto_on, checkbox):
        """
        ==========================================
        Handle user toggling of one auto/manual property checkbox.
        ==========================================
        """
        if self.camera is None:
            return

        try:
            success, is_auto_enabled = self.camera.set_property_auto_mode(str(property_name), bool(requested_auto_on))
        except Exception:
            success, is_auto_enabled = False, bool(not requested_auto_on)

        checkbox.blockSignals(True)
        checkbox.setChecked(bool(is_auto_enabled))
        checkbox.blockSignals(False)

        self._set_format_status_color("green" if success else "red")
        self._refresh_property_value_controls()

    def _refresh_property_value_controls(self):
        """
        ==========================================
        Rebuild property sliders from camera property ranges.
        ==========================================
        """
        self._clear_layout(self.property_controls_layout)
        self.property_sliders = {}
        self.property_slider_labels = {}
        self._updating_property_sliders = set()

        if self.camera is None:
            self.property_controls_layout.addWidget(QLabel("Property controls not available"))
            return

        ranges = getattr(self.camera, "property_ranges", {}) or {}
        supported = []
        for name, camera_range in ranges.items():
            if bool(getattr(camera_range, "property_supported", False)):
                supported.append((name, camera_range))

        if not supported:
            self.property_controls_layout.addWidget(QLabel("Property controls not available"))
            return

        for property_name, camera_range in sorted(supported, key=lambda x: str(x[0]).lower()):
            display_name = str(property_name)
            label = QLabel(display_name)
            self.property_controls_layout.addWidget(label)

            min_value = self._as_float(getattr(camera_range, "min", 0), 0)
            max_value = self._as_float(getattr(camera_range, "max", 0), 0)
            step_value = self._as_float(getattr(camera_range, "step", 1), 1)
            if step_value <= 0:
                step_value = 1.0
            current_value = self._as_float(getattr(camera_range, "current", min_value), min_value)

            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(int(round(min_value)))
            slider.setMaximum(int(round(max_value)))
            slider.setSingleStep(int(max(1, round(step_value))))
            slider.setPageStep(int(max(1, round(step_value))))
            slider.setValue(int(round(current_value)))
            slider.valueChanged.connect(lambda value, n=display_name: self._on_property_slider_change(n, value))

            is_auto = bool(getattr(camera_range, "auto_supported", False) and getattr(camera_range, "is_auto", False))
            slider.setEnabled(not is_auto)
            self.property_controls_layout.addWidget(slider)

            value_label = QLabel(
                f"Min: {int(round(min_value))}    Max: {int(round(max_value))}    Value: {int(round(current_value))}"
            )
            self.property_controls_layout.addWidget(value_label)

            self.property_sliders[display_name] = slider
            self.property_slider_labels[display_name] = value_label

    def _on_property_slider_change(self, property_name, raw_value):
        """
        ==========================================
        Handle property slider movement and apply snapped values.
        ==========================================
        """
        if self.camera is None:
            return

        property_key = str(property_name)
        if property_key in self._updating_property_sliders:
            return

        _, selected_range = self._get_property_range_for_name(property_name)
        if selected_range is None:
            return

        min_value = self._as_float(getattr(selected_range, "min", 0), 0)
        max_value = self._as_float(getattr(selected_range, "max", 0), 0)
        step_value = self._as_float(getattr(selected_range, "step", 1), 1)
        if step_value <= 0:
            step_value = 1.0

        raw_numeric = float(raw_value)
        snapped_value = min_value + round((raw_numeric - min_value) / step_value) * step_value
        snapped_value = max(min_value, min(max_value, snapped_value))
        target_value = int(round(snapped_value))

        try:
            success, actual_value = self.camera.set_property_value(str(property_name), target_value)
        except Exception:
            success, actual_value = False, target_value

        actual_value = int(round(self._as_float(actual_value, target_value)))

        slider = self.property_sliders.get(property_key)
        if slider is not None:
            self._updating_property_sliders.add(property_key)
            slider.setValue(actual_value)
            self._updating_property_sliders.discard(property_key)

        value_label = self.property_slider_labels.get(property_key)
        if value_label is not None:
            value_label.setText(
                f"Min: {int(round(min_value))}    Max: {int(round(max_value))}    Value: {int(round(actual_value))}"
            )

        self._set_format_status_color("green" if success else "red")

    @staticmethod
    def _show_reset_failure_message(parent, action_title, success_count, total_count):
        """
        ==========================================
        Show one aggregated failure message for reset operations.
        ==========================================
        """
        failed_count = max(0, int(total_count) - int(success_count))

        if int(total_count) <= 0:
            message = f"{action_title} failed: no supported properties were available to reset."
        elif int(success_count) <= 0:
            message = f"{action_title} failed: 0/{int(total_count)} properties were reset."
        else:
            message = (
                f"{action_title} partially failed: "
                f"{int(success_count)}/{int(total_count)} succeeded, {failed_count} failed."
            )

        QMessageBox.critical(parent, "Reset Failed", message)

    def show_reset_settings_options(self):
        """
        ==========================================
        Show reset actions dialog for properties and property flags.
        ==========================================
        """
        if self.camera is None:
            return

        dialog = QDialog(self)
        dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        dialog.setWindowTitle("Reset Settings")
        dialog.setModal(True)
        dialog.setFixedSize(420, 170)

        layout = QVBoxLayout(dialog)
        title = QLabel("Choose reset action")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        reset_properties_btn = QPushButton("Reset Properties")
        reset_flags_btn = QPushButton("Reset Property Flags")
        close_btn = QPushButton("Close")

        layout.addWidget(reset_properties_btn)
        layout.addWidget(reset_flags_btn)
        layout.addWidget(close_btn)

        def on_reset_properties():
            try:
                all_success, reset_count, total_supported = self.camera.reset_all_properties_to_default_values()
            except Exception:
                all_success, reset_count, total_supported = False, 0, 0

            if all_success:
                reset_properties_btn.setText("Reset Properties - Success")
                reset_properties_btn.setEnabled(False)
                self._set_format_status_color("green")
                self._refresh_property_value_controls()
                return

            self._set_format_status_color("red")
            self._refresh_property_value_controls()
            self._show_reset_failure_message(self, "Reset Properties", reset_count, total_supported)

        def on_reset_flags():
            try:
                all_success, updated_count, total_auto_supported = self.camera.reset_all_property_flags()
            except Exception:
                all_success, updated_count, total_auto_supported = False, 0, 0

            if all_success:
                reset_flags_btn.setText("Reset Property Flags - Success")
                reset_flags_btn.setEnabled(False)
                self._set_format_status_color("green")
                self._refresh_auto_mode_controls()
                self._refresh_property_value_controls()
                return

            self._set_format_status_color("red")
            self._refresh_auto_mode_controls()
            self._refresh_property_value_controls()
            self._show_reset_failure_message(self, "Reset Property Flags", updated_count, total_auto_supported)

        reset_properties_btn.clicked.connect(on_reset_properties)
        reset_flags_btn.clicked.connect(on_reset_flags)
        close_btn.clicked.connect(dialog.accept)

        dialog.exec_()

    def show_camera_format_options(self):
        """
        ==========================================
        Show available formats and allow switching to a different one.
        ==========================================
        """
        if self.camera is None or self.device_path is None:
            return

        try:
            available_formats = self.camera.get_camera_formats(self.device_path) or []
        except Exception:
            available_formats = []

        if not available_formats:
            available_formats = getattr(self.camera, "available_formats", []) or []
        else:
            self.camera.available_formats = available_formats

        if not available_formats:
            QMessageBox.warning(self, "Camera Format Options", "No formats are available for the current camera.")
            return

        current_format = getattr(self.camera, "current_format", None)

        dialog = QDialog(self)
        dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        dialog.setWindowTitle("Camera Format Options")
        dialog.setModal(True)
        dialog.setFixedSize(460, 200)
        layout = QVBoxLayout(dialog)

        current_text = "Current format: "
        if current_format is not None:
            current_text += self._format_to_display_text(current_format)
        else:
            current_text += "Unknown"

        current_label = QLabel(current_text)
        current_label.setWordWrap(True)
        layout.addWidget(current_label)

        combo_formats = QComboBox()
        display_formats = [self._format_to_display_text(fmt) for fmt in available_formats]
        combo_formats.addItems(display_formats)
        layout.addWidget(combo_formats)

        request_rgb24_checkbox = QCheckBox("Request RGB24")
        request_rgb24_checkbox.setChecked(bool(getattr(self.camera, "_request_rgb24_conversion", False)))
        layout.addWidget(request_rgb24_checkbox)

        if current_format is not None:
            for idx, fmt in enumerate(available_formats):
                if fmt == current_format:
                    combo_formats.setCurrentIndex(idx)
                    break

        button_row = QHBoxLayout()
        apply_btn = QPushButton("Apply")
        close_btn = QPushButton("Close")
        button_row.addWidget(apply_btn)
        button_row.addWidget(close_btn)
        layout.addLayout(button_row)

        def on_apply():
            selected_idx = combo_formats.currentIndex()
            if selected_idx < 0:
                dialog.accept()
                return

            target_format = available_formats[selected_idx]
            request_rgb24 = request_rgb24_checkbox.isChecked()
            dialog.accept()
            self._set_format_status_color("black")

            def apply_format_in_background():
                try:
                    format_changed = bool(
                        self.camera.set_format(target_format, request_rgb24_conversion=bool(request_rgb24))
                    )
                except Exception:
                    format_changed = False

                self._format_changed_signal.emit(format_changed)

            threading.Thread(target=apply_format_in_background, daemon=True).start()

        apply_btn.clicked.connect(on_apply)
        close_btn.clicked.connect(dialog.accept)

        dialog.exec_()


    def update_video_frame(self, success, frame):
        """
        ==========================================
        Frame callback: schedule GUI update for new frame (thread-safe).
        ==========================================
        """
        self.frame_update_signal.emit(success, frame, time.time_ns())

    def _ensure_rolling_shutter_worker_running(self):
        """
        ==========================================
        Start rolling shutter worker thread when needed.
        ==========================================
        """
        thread = self._rolling_shutter_worker_thread
        if thread is not None and thread.is_alive():
            return

        self._rolling_shutter_worker_stop_event.clear()
        self._rolling_shutter_worker_thread = threading.Thread(
            target=self._rolling_shutter_worker_loop,
            daemon=True,
        )
        self._rolling_shutter_worker_thread.start()

    def _stop_rolling_shutter_worker(self):
        """
        ==========================================
        Stop rolling shutter worker thread when it is not needed.
        ==========================================
        """
        thread = self._rolling_shutter_worker_thread
        if thread is None:
            return

        self._rolling_shutter_worker_stop_event.set()
        self._clear_rolling_shutter_queue()
        try:
            self._rolling_shutter_frame_queue.put_nowait((-1, None))
        except queue.Full:
            pass

        if threading.current_thread() is not thread:
            thread.join(timeout=0.3)

        if not thread.is_alive():
            self._rolling_shutter_worker_thread = None

    def _clear_rolling_shutter_queue(self):
        """
        ==========================================
        Drop any pending estimator frames from previous runs.
        ==========================================
        """
        while True:
            try:
                self._rolling_shutter_frame_queue.get_nowait()
            except queue.Empty:
                break

    def _rolling_shutter_worker_loop(self):
        """
        ==========================================
        Consume estimator frames in a background thread.
        ==========================================
        """
        while not self._rolling_shutter_worker_stop_event.is_set():
            run_id, frame = self._rolling_shutter_frame_queue.get()

            if run_id == -1:
                continue

            with self._rolling_shutter_lock:
                if run_id != self._rolling_shutter_run_id:
                    continue
                estimator = self.rolling_shutter_estimator
                if estimator is None or self._rolling_shutter_frames_remaining <= 0:
                    continue

            try:
                period_result_ms = estimator.estimate_rolling_shutter_time(frame)
            except Exception as e:
                should_emit_error = False
                error_text = ""
                with self._rolling_shutter_lock:
                    if run_id != self._rolling_shutter_run_id:
                        continue

                    if self._rolling_shutter_retry_budget_remaining > 0:
                        self._rolling_shutter_retry_budget_remaining = max(
                            0,
                            self._rolling_shutter_retry_budget_remaining - 1,
                        )
                    else:
                        self._rolling_shutter_frames_remaining = 0
                        should_emit_error = True

                    if self._rolling_shutter_retry_budget_remaining <= 0:
                        self._rolling_shutter_frames_remaining = 0
                        should_emit_error = True
                        error_text = (
                            f"Rolling shutter estimation failed after retry budget was exhausted: {e}"
                        )

                if should_emit_error:
                    self.rolling_shutter_error_signal.emit(error_text)
                continue

            emit_progress = False
            remaining = 0
            total = 0
            emit_result = False

            with self._rolling_shutter_lock:
                if run_id != self._rolling_shutter_run_id:
                    continue

                self._rolling_shutter_frames_remaining = max(0, self._rolling_shutter_frames_remaining - 1)
                remaining = self._rolling_shutter_frames_remaining
                total = self._rolling_shutter_total_frames_target
                emit_progress = period_result_ms is None

                if period_result_ms is not None:
                    self._rolling_shutter_frames_remaining = 0
                    emit_result = True

            if emit_progress:
                self.rolling_shutter_progress_signal.emit(int(remaining), int(total))
            if emit_result:
                self.rolling_shutter_result_signal.emit(float(period_result_ms))

    def _on_rolling_shutter_progress(self, remaining: int, total: int):
        """
        ==========================================
        Update estimator dialog progress from worker thread signals.
        ==========================================
        """
        if (
            self._rolling_shutter_dialog_ref is not None
            and self._rolling_shutter_status_label_ref is not None
            and self._rolling_shutter_dialog_ref.isVisible()
        ):
            self._rolling_shutter_status_label_ref.setText(f"Status: Collecting frames... ({remaining}/{total})")

    def _on_rolling_shutter_result(self, period_result_ms: float):
        """
        ==========================================
        Update estimator dialog result from worker thread signals.
        ==========================================
        """
        try:
            current_format = getattr(self.camera, "current_format", None) if self.camera is not None else None
            width = getattr(current_format, "width", None) if current_format is not None else None
            height = getattr(current_format, "height", None) if current_format is not None else None
            fps = getattr(current_format, "fps", None) if current_format is not None else None
            pixel_format = getattr(current_format, "pixel_format", None) if current_format is not None else None

            period_estimation_method = None
            led_blink_period_ms = None
            if self.rolling_shutter_estimator is not None:
                period_estimation_method = getattr(self.rolling_shutter_estimator, "period_estimation_method", None)
                led_blink_period_ms = getattr(self.rolling_shutter_estimator, "LED_blink_period_time_ms", None)

            self.rolling_shutter_data_handler.upsert_measurement(
                camera_path=self.device_path,
                width=width,
                height=height,
                fps=fps,
                pixel_format=pixel_format,
                period_estimation_method=period_estimation_method,
                led_blink_period_ms=led_blink_period_ms,
                rolling_shutter_readout_time_ms=period_result_ms,
            )
        except Exception:
            pass

        if (
            self._rolling_shutter_dialog_ref is not None
            and self._rolling_shutter_status_label_ref is not None
            and self._rolling_shutter_dialog_ref.isVisible()
        ):
            self._rolling_shutter_status_label_ref.setText("Status: Completed")
        if (
            self._rolling_shutter_dialog_ref is not None
            and self._rolling_shutter_result_label_ref is not None
            and self._rolling_shutter_dialog_ref.isVisible()
        ):
            self._rolling_shutter_result_label_ref.setText(
                f"Estimated rolling shutter readout time [ms]: {period_result_ms:.6f}"
            )
        self._stop_rolling_shutter_worker()

    def _on_rolling_shutter_error(self, error_text: str):
        """
        ==========================================
        Update estimator dialog status when worker estimation fails.
        ==========================================
        """
        if (
            self._rolling_shutter_dialog_ref is not None
            and self._rolling_shutter_status_label_ref is not None
            and self._rolling_shutter_dialog_ref.isVisible()
        ):
            self._rolling_shutter_status_label_ref.setText(f"Status: Error ({error_text})")
        self._stop_rolling_shutter_worker()

    def _on_format_changed(self, format_changed: bool):
        self._refresh_current_format_label(format_changed)
        self._refresh_auto_mode_controls()
        self._refresh_property_value_controls()

    def closeEvent(self, event):
        """
        ==========================================
        Stop worker thread before closing the main window.
        ==========================================
        """
        if self._controller_event_timer.isActive():
            self._controller_event_timer.stop()
        if self._app_controller is not None:
            self._app_controller.shutdown()
        self.stop_esp32_reader()
        self._stop_esp32_discovery_worker()
        self._rolling_shutter_dataset_cancel_event.set()
        self._stop_rolling_shutter_worker()
        if self._esp32_data_view_dialog_ref is not None:
            self._esp32_data_view_dialog_ref.close()
        super().closeEvent(event)

    def capture_image(self, file_path: str) -> bool:
        """
        ==========================================
        Capture an image from the current video frame and save it to the specified file path.

        Args:
            file_path (str): Absolute path (including filename) to write the image to.

        Returns:
            bool: True if the image was written successfully, False otherwise.
        ==========================================
        """
        if self.camera is None:
            return False
        success, frame = self.camera.get_frame()
        if not success or frame is None:
            return False
        import cv2
        return bool(cv2.imwrite(file_path, frame))

    # ==========================================
    # Capture image settings helpers
    # ==========================================

    @staticmethod
    def _capture_settings_path() -> Path:
        """
        ==========================================
        Return the path to the capture settings JSON file.
        ==========================================
        """
        return Path(__file__).parent.parent / "data" / "capture_settings.json"

    @staticmethod
    def _load_capture_settings() -> dict:
        """
        ==========================================
        Load capture settings from JSON. Returns empty dict if missing or malformed.
        ==========================================
        """
        settings_path = MainWindow._capture_settings_path()
        try:
            with open(settings_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _save_capture_settings(settings: dict) -> bool:
        """
        ==========================================
        Save capture settings dict to JSON. Returns True on success.
        ==========================================
        """
        settings_path = MainWindow._capture_settings_path()
        try:
            settings_path.parent.mkdir(parents=True, exist_ok=True)
            with open(settings_path, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2)
            return True
        except Exception:
            return False

    @staticmethod
    def _get_capture_save_folder() -> Path:
        """
        ==========================================
        Return the configured capture save folder, creating it if it does not exist.
        Falls back to ~/Desktop/rolling_shutter_correction_images if not configured.
        ==========================================
        """
        settings = MainWindow._load_capture_settings()
        folder_str = settings.get("save_folder", "")
        if folder_str:
            folder = Path(folder_str)
        else:
            folder = Path.home() / "Desktop" / "rolling_shutter_correction_images"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _on_capture_image_action(self):
        """
        ==========================================
        Capture the current frame and save it to the configured folder.
        ==========================================
        """
        try:
            folder = self._get_capture_save_folder()
        except Exception as e:
            self._set_status_message(f"Capture failed: could not resolve save folder ({e})", 0)
            return

        filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        file_path = str(folder / filename)

        ok = self.capture_image(file_path)
        if ok:
            self._set_status_message(f"Image saved: {file_path}", 0)
        else:
            self._set_status_message("Capture failed: no frame available or write error.", 0)

    def show_capture_image_settings(self):
        """
        ==========================================
        Show dialog to configure the folder where captured images are saved.
        ==========================================
        """
        settings = self._load_capture_settings()
        current_folder = settings.get("save_folder", "")
        if not current_folder:
            current_folder = str(Path.home() / "Desktop" / "rolling_shutter_correction_images")

        dialog = QDialog(self)
        dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        dialog.setWindowTitle("Capture Image Location")
        dialog.setModal(True)
        dialog.setFixedSize(500, 130)

        layout = QVBoxLayout(dialog)

        folder_label = QLabel("Save captured images to:")
        layout.addWidget(folder_label)

        folder_row = QHBoxLayout()
        folder_edit = QLineEdit(current_folder)
        folder_edit.setReadOnly(True)
        browse_btn = QPushButton("Browse...")
        folder_row.addWidget(folder_edit)
        folder_row.addWidget(browse_btn)
        layout.addLayout(folder_row)

        button_row = QHBoxLayout()
        save_btn = QPushButton("Save")
        cancel_btn = QPushButton("Cancel")
        button_row.addWidget(save_btn)
        button_row.addWidget(cancel_btn)
        layout.addLayout(button_row)

        def on_browse():
            chosen = QFileDialog.getExistingDirectory(
                dialog,
                "Select Save Folder",
                folder_edit.text(),
            )
            if chosen:
                folder_edit.setText(chosen)

        def on_save():
            chosen_path = folder_edit.text().strip()
            if chosen_path:
                self._save_capture_settings({"save_folder": chosen_path})
                self._set_status_message(f"Capture folder set to: {chosen_path}", 0)
            dialog.accept()

        browse_btn.clicked.connect(on_browse)
        save_btn.clicked.connect(on_save)
        cancel_btn.clicked.connect(dialog.reject)

        dialog.exec_()

    def _update_video_frame_gui(
        self,
        success,
        frame,
        frame_arrival_wall_timestamp_ns,
    ):
        """
        ==========================================
        Update the GUI with the new video frame.
        ==========================================
        """
        import time
        if not success or frame is None:
            return
        now = time.time()
        try:
            self._frame_count += 1
            # Assume frame is a numpy array (H, W, 3) in RGB
            import numpy as np
            from PyQt5.QtGui import QImage, QPixmap
            if frame.dtype != np.uint8:
                frame = frame.astype(np.uint8)

            with self._rolling_shutter_lock:
                should_enqueue = (
                    self.rolling_shutter_estimator is not None
                    and self._rolling_shutter_frames_remaining > 0
                )
                run_id = self._rolling_shutter_run_id

            if should_enqueue:
                # Keep GUI smooth: enqueue non-blocking and drop frame if worker is busy.
                estimator_frame = frame.copy()
                try:
                    self._rolling_shutter_frame_queue.put_nowait((run_id, estimator_frame))
                except queue.Full:
                    pass

            if self._camera_imu_calibrator.is_active:
                self._camera_imu_calibrator.log_image(frame, timestamp_ns=frame_arrival_wall_timestamp_ns)
                status_label = (
                    self.rolling_shutter_capture_status_label
                    if self._camera_imu_capture_purpose == "rolling_shutter_test"
                    else self.camera_imu_status_label
                )
                status_label.setText(
                    f"Status: Recording... Images: {self._camera_imu_calibrator.image_count}, "
                    f"IMU: {self._camera_imu_calibrator.imu_sample_count}"
                )

            self._display_frame_on_video_label(self.video_label, frame)

            self._displayed_count += 1
        except Exception as e:
            # Optionally log or show error
            pass
        self._update_fps_label()


    def _update_fps_label(self):
        """
        ==========================================
        Update the FPS label with current stats.
        ==========================================
        """
        import time
        now = time.time()
        # Update every 1s
        if self._last_fps_update is None:
            self._last_fps_update = now
        elapsed = now - self._last_fps_update
        if elapsed >= 1:
            self._received_fps = self._frame_count / elapsed
            self._displayed_fps = self._displayed_count / elapsed
            # Periodically fetch .NET FPS and store in self._dotnet_fps_value
            if self.camera is not None:
                try:
                    dotnet_fps = float(self.camera.get_current_fps())
                    self._dotnet_fps_value = dotnet_fps if dotnet_fps > 0 else None
                except Exception:
                    self._dotnet_fps_value = None
            else:
                self._dotnet_fps_value = None
            dotnet_text = '--' if self._dotnet_fps_value is None else f"{self._dotnet_fps_value:.2f}"
            self.fps_label.setText(f".NET FPS: {dotnet_text} | Received: {self._received_fps:.2f} | Displayed: {self._displayed_fps:.2f}")
            self.fps_label.adjustSize()
            self._last_fps_update = now
            self._frame_count = 0
            self._displayed_count = 0

def run_gui(camera_manager, app_controller: Optional[AppController] = None):
    """
    ==========================================
    Launch the main GUI application.
    ==========================================
    """
    app = QApplication(sys.argv)
    window = MainWindow(camera_manager, app_controller=app_controller)
    window.show()
    if app_controller is not None:
        QTimer.singleShot(200, window.start_controller_startup_sequence)
    sys.exit(app.exec_())

