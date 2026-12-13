import json
import os
from datetime import datetime
from typing import Dict, List, Optional


class RollingShutterDataHandler:
    """Handle storage and retrieval of rolling shutter calibration records."""

    def __init__(self, project_root: Optional[str] = None) -> None:
        """
        ==========================================
        Initialize handler paths for calibration data.
        ==========================================
        """
        if project_root is None:
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

        self.project_root = project_root
        self.data_dir = os.path.join(self.project_root, "data")
        self.file_path = os.path.join(self.data_dir, "rolling_shutter_calibration.json")

    def _ensure_data_dir(self) -> None:
        """
        ==========================================
        Ensure data directory exists.
        ==========================================
        """
        os.makedirs(self.data_dir, exist_ok=True)

    def _load_records(self) -> List[Dict]:
        """
        ==========================================
        Load all calibration records from JSON file.
        ==========================================
        """
        if not os.path.exists(self.file_path):
            return []

        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
            if isinstance(data, list):
                return [record for record in data if isinstance(record, dict)]
        except Exception:
            return []

        return []

    def _save_records(self, records: List[Dict]) -> None:
        """
        ==========================================
        Save all calibration records to JSON file.
        ==========================================
        """
        self._ensure_data_dir()
        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(records, file, indent=2)

    @staticmethod
    def _is_same_entry(left: Dict, right: Dict) -> bool:
        """
        ==========================================
        Check whether two records refer to the same camera setup.
        ==========================================
        """
        return (
            left.get("camera_path") == right.get("camera_path")
            and left.get("width") == right.get("width")
            and left.get("height") == right.get("height")
            and left.get("fps") == right.get("fps")
            and left.get("pixel_format") == right.get("pixel_format")
            and left.get("period_estimation_method") == right.get("period_estimation_method")
        )

    def upsert_measurement(
        self,
        camera_path: Optional[str],
        width: Optional[int],
        height: Optional[int],
        fps: Optional[float],
        pixel_format: Optional[str],
        period_estimation_method: Optional[str],
        led_blink_period_ms: Optional[float],
        rolling_shutter_readout_time_ms: float,
    ) -> Dict:
        """
        ==========================================
        Add or replace one calibration record for the current setup.
        ==========================================
        """
        record = {
            "camera_path": camera_path,
            "width": int(width) if width is not None else None,
            "height": int(height) if height is not None else None,
            "fps": float(fps) if fps is not None else None,
            "pixel_format": str(pixel_format) if pixel_format is not None else None,
            "period_estimation_method": str(period_estimation_method) if period_estimation_method is not None else None,
            "led_blink_period_ms": float(led_blink_period_ms) if led_blink_period_ms is not None else None,
            "rolling_shutter_readout_time_ms": float(rolling_shutter_readout_time_ms),
            "updated_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }

        records = self._load_records()
        replaced = False

        for index, existing in enumerate(records):
            if self._is_same_entry(existing, record):
                records[index] = record
                replaced = True
                break

        if not replaced:
            records.append(record)

        self._save_records(records)
        return record

    def find_measurement(
        self,
        camera_path: Optional[str],
        width: Optional[int],
        height: Optional[int],
        fps: Optional[float],
        pixel_format: Optional[str],
        period_estimation_method: Optional[str],
    ) -> Optional[Dict]:
        """
        ==========================================
        Find one pre-recorded calibration record for the setup.
        ==========================================
        """
        target = {
            "camera_path": camera_path,
            "width": int(width) if width is not None else None,
            "height": int(height) if height is not None else None,
            "fps": float(fps) if fps is not None else None,
            "pixel_format": str(pixel_format) if pixel_format is not None else None,
            "period_estimation_method": str(period_estimation_method) if period_estimation_method is not None else None,
        }

        for record in self._load_records():
            if self._is_same_entry(record, target):
                return record

        return None

    def list_measurements(self) -> List[Dict]:
        """
        ==========================================
        Return all stored calibration records.
        ==========================================
        """
        return self._load_records()
