import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class CameraCalibrationResult:
    """Container for camera intrinsics calibration outputs."""

    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    rotation_vectors: List[np.ndarray]
    translation_vectors: List[np.ndarray]
    image_size: Tuple[int, int]
    reprojection_error: float
    images_used: int

    def to_dict(self) -> Dict:
        """
        ==========================================
        Convert calibration output into JSON-serializable dictionary.
        ==========================================
        """
        return {
            "camera_matrix": self.camera_matrix.tolist(),
            "distortion_coefficients": self.distortion_coefficients.tolist(),
            "rotation_vectors": [vector.tolist() for vector in self.rotation_vectors],
            "translation_vectors": [vector.tolist() for vector in self.translation_vectors],
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "reprojection_error": float(self.reprojection_error),
            "images_used": int(self.images_used),
        }


class CameraIntrinsicsCalibrator:
    """Calibrate camera intrinsics (K matrix + distortion) from checkerboard images."""

    def __init__(
        self,
        checkerboard_rows: int,
        checkerboard_cols: int,
        square_size: float = 1.0,
    ) -> None:
        """
        ==========================================
        Initialize checkerboard geometry for OpenCV camera calibration.
        checkerboard_rows and checkerboard_cols are INNER corner counts.
        ==========================================
        """
        checkerboard_rows = int(checkerboard_rows)
        checkerboard_cols = int(checkerboard_cols)
        square_size = float(square_size)

        if checkerboard_rows <= 1 or checkerboard_cols <= 1:
            raise ValueError("checkerboard_rows and checkerboard_cols must be larger than 1")
        if square_size <= 0.0:
            raise ValueError("square_size must be larger than 0")

        self.checkerboard_rows = checkerboard_rows
        self.checkerboard_cols = checkerboard_cols
        self.square_size = square_size
        self._corner_subpix_criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            1e-3,
        )

    def _create_object_points_template(self) -> np.ndarray:
        """
        ==========================================
        Build one checkerboard point grid in real-world coordinates.
        ==========================================
        """
        object_points = np.zeros(
            (self.checkerboard_rows * self.checkerboard_cols, 3),
            dtype=np.float32,
        )
        grid = np.mgrid[0:self.checkerboard_cols, 0:self.checkerboard_rows].T.reshape(-1, 2)
        object_points[:, :2] = grid.astype(np.float32) * np.float32(self.square_size)
        return object_points

    @staticmethod
    def _compute_reprojection_error(
        object_points: Sequence[np.ndarray],
        image_points: Sequence[np.ndarray],
        rotation_vectors: Sequence[np.ndarray],
        translation_vectors: Sequence[np.ndarray],
        camera_matrix: np.ndarray,
        distortion_coefficients: np.ndarray,
    ) -> float:
        """
        ==========================================
        Compute average per-image reprojection error in pixels.
        ==========================================
        """
        if len(object_points) == 0:
            return 0.0

        total_error = 0.0
        for object_pts, image_pts, r_vec, t_vec in zip(
            object_points,
            image_points,
            rotation_vectors,
            translation_vectors,
        ):
            projected_points, _ = cv2.projectPoints(
                object_pts,
                r_vec,
                t_vec,
                camera_matrix,
                distortion_coefficients,
            )
            error_l2 = cv2.norm(image_pts, projected_points, cv2.NORM_L2)
            total_error += error_l2 / max(1, len(projected_points))

        return float(total_error / len(object_points))

    def calibrate_from_images(self, image_paths: Iterable[str]) -> CameraCalibrationResult:
        """
        ==========================================
        Run checkerboard-based camera calibration from image file paths.
        Returns camera matrix K, distortion coefficients, and quality metrics.
        ==========================================
        """
        paths = [str(path) for path in image_paths if str(path).strip()]
        if not paths:
            raise ValueError("image_paths must contain at least one valid path")

        object_points_template = self._create_object_points_template()
        object_points_list: List[np.ndarray] = []
        image_points_list: List[np.ndarray] = []
        image_size: Optional[Tuple[int, int]] = None

        pattern_size = (self.checkerboard_cols, self.checkerboard_rows)

        for image_path in paths:
            image = cv2.imread(image_path)
            if image is None:
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image_size = (gray.shape[1], gray.shape[0])

            # Boost contrast to overcome low light and glare
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_enhanced = clahe.apply(gray)

            # Save the enhanced version next to the original image for inspection/debugging
            # enhanced_path = os.path.splitext(image_path)[0] + "_gray_enhanced.png"
            # cv2.imwrite(enhanced_path, gray_enhanced)

            # Add CALIB_CB_FAST_CHECK flag
            flags = (
                cv2.CALIB_CB_ADAPTIVE_THRESH
                + cv2.CALIB_CB_NORMALIZE_IMAGE
                + cv2.CALIB_CB_FAST_CHECK
            )

            found, corners = cv2.findChessboardCorners(
                gray_enhanced,
                pattern_size,
                flags=flags,
            )
            if not found:
                continue

            refined_corners = cv2.cornerSubPix(
                gray,
                corners,
                winSize=(11, 11),
                zeroZone=(-1, -1),
                criteria=self._corner_subpix_criteria,
            )

            object_points_list.append(object_points_template.copy())
            image_points_list.append(refined_corners)

        if len(object_points_list) < 3:
            raise ValueError(
                "not enough valid checkerboard detections; at least 3 images with detectable corners are required"
            )
        if image_size is None:
            raise ValueError("unable to determine image size from provided paths")

        _, camera_matrix, distortion_coefficients, rotation_vectors, translation_vectors = cv2.calibrateCamera(
            object_points_list,
            image_points_list,
            image_size,
            None,
            None,
        )

        reprojection_error = self._compute_reprojection_error(
            object_points=object_points_list,
            image_points=image_points_list,
            rotation_vectors=rotation_vectors,
            translation_vectors=translation_vectors,
            camera_matrix=camera_matrix,
            distortion_coefficients=distortion_coefficients,
        )

        return CameraCalibrationResult(
            camera_matrix=camera_matrix,
            distortion_coefficients=distortion_coefficients,
            rotation_vectors=list(rotation_vectors),
            translation_vectors=list(translation_vectors),
            image_size=image_size,
            reprojection_error=reprojection_error,
            images_used=len(object_points_list),
        )

    def calibrate_from_directory(
        self,
        directory_path: str,
        patterns: Sequence[str] = ("*.png", "*.jpg", "*.jpeg", "*.bmp"),
    ) -> CameraCalibrationResult:
        """
        ==========================================
        Collect calibration images from a directory and calibrate camera intrinsics.
        ==========================================
        """
        directory_path = str(directory_path)
        if not os.path.isdir(directory_path):
            raise ValueError(f"directory does not exist: {directory_path}")

        collected_paths: List[str] = []
        for pattern in patterns:
            collected_paths.extend(glob.glob(os.path.join(directory_path, str(pattern))))

        collected_paths = sorted(set(collected_paths))
        if not collected_paths:
            raise ValueError("no calibration images found in directory for the provided patterns")

        return self.calibrate_from_images(collected_paths)

    @staticmethod
    def save_result(result: CameraCalibrationResult, output_path: str) -> None:
        """
        ==========================================
        Save calibration result to a JSON file.
        ==========================================
        """
        output_path = str(output_path)
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(result.to_dict(), file, indent=2)
