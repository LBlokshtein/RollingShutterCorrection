# User Guide

This guide covers setup, the main application controls, each calibration and correction workflow, generated files, and common problems.

## 1. Install and launch

### Prerequisites

- Windows with a Python installation compatible with the device's `DirectShow_Wrapper`.
- Python packages listed in the repository's [`requirements.txt`](../requirements.txt), including `DirectShow_Wrapper` via `python-camera-manager-directshow`.
- The camera connected and recognized by the wrapper.
- For ESP32 features, the device must expose a serial COM port and send the packet format recognized by this project.
- Docker Desktop, running, for the camera-to-IMU calibration step only.

Create and activate a virtual environment, then install the project dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The camera wrapper's source is also available at [DirectShowLibWrapper on GitHub](https://github.com/LBlokshtein/DirectShowLibWrapper). Docker Desktop is not a Python dependency and is needed only when running camera-to-IMU calibration with Kalibr.

### Start the application

Run from the project root so project-relative `data/` paths resolve as expected:

```powershell
python main.py
```

The main window shows the camera preview on the left and controls on the right. At startup, the app begins ESP32 discovery in the background. Select a camera from **Camera > Select Camera**; choose one of the listed formats and optionally request RGB24 conversion. Camera property controls are available when the selected camera exposes them.

## 2. Connect and inspect the ESP32

1. Connect the device and ensure its COM port is available.
2. Use **ESP32 > Connect ESP32** if it has not connected automatically. The application scans available serial ports and looks for a valid project protocol frame.
3. Use **ESP32 > View ESP32 Data** to inspect incoming telemetry.
4. The telemetry can report `LED` mode (including an LED blink period) or `IMU_6_AXIS` mode (accelerometer and gyroscope values).
5. To stop the reader, choose **ESP32 > Stop ESP32 Reader**.

If discovery fails, close any other software that may own the COM port, reconnect the device, and retry. The scanner uses 115200 baud and expects valid framed packets; a port existing by itself does not mean the expected protocol was detected.

**Screen position for all workflows:** Keep the physical screen lowered except during the rolling-shutter timing measurement in section 3. Raise it only for that measurement, then lower it again when finished. This applies to camera-intrinsics calibration (section 4), camera/IMU capture (section 5), and all other camera/ESP32 workflows.

## 3. Estimate rolling-shutter readout time

This workflow uses the repeating brightness bands caused by a blinking LED in the live image.

1. Select the camera and a stable video format.
2. Raise the device screen into frame-time mode, as shown below. This raised position is only for rolling-shutter readout-time measurement; lower it again when finished.

   ![The calibration device with its screen raised for frame-time mode.](images/setup/frame-time-mode-screen-raised.png)

3. Set the camera exposure so the blinking pattern appears as distinct alternating light and dark stripes. Reduce the exposure time as needed, using manual exposure if the camera provides an auto/manual control. The examples below show the progression:

   | Exposure much too long | Still too long | Suitable exposure |
   | --- | --- | --- |
   | ![Exposure is much too long: the image appears nearly uniform blue.](images/calibration/exposure-way-too-long-solid-blue.png) | ![Exposure is still too long: the bands are blurred and wave-like, with some rows partly illuminated.](images/calibration/exposure-still-too-long-blurred-bands.png) | ![Suitable exposure: distinct alternating light and dark stripes are visible.](images/calibration/exposure-correct-distinct-stripes.png) |

   *If the image is nearly uniform blue, shorten the exposure. If the bands look wave-like or blurred and rows are partly lit, shorten it further. The target is a clear pattern of separate light and dark stripes.*

4. Aim the camera at the blinking screen and keep the camera and setup stable while measuring.
5. Open **Image Processing > Calculate rolling shutter time**.
6. Enter the LED blink period in milliseconds. If ESP32 LED telemetry is connected and in `LED` mode, the application fills this value from the device packet; otherwise enter it manually.
7. Choose the number of frames to average (default: 100) and an estimation method:
   - **Zero Crossing** is faster and works best with a clear, smooth repeating pattern.
   - **Cross Correlation** is more computationally expensive and can be more tolerant of noisy or non-sinusoidal patterns.
8. Select **Start** and wait for the requested frames to be processed. The result is shown in milliseconds.

On successful estimation, the app stores or replaces the calibration record in `data/rolling_shutter_calibration.json`. Records are distinguished by camera path, width, height, frame rate, pixel format, and estimation method. Use the same camera setup and format for measurements you intend to compare.

## 4. Calibrate camera intrinsics

Camera intrinsics describe the camera matrix and lens distortion. They are separate from rolling-shutter timing and camera-to-IMU calibration.
Keep the device screen lowered for this workflow; raise it only during the rolling-shutter timing measurement in section 3.

   ![The characterization device with its screen lowered for six-axis IMU mode.](images/setup/screen-lowered-six-axis-mode.png)

1. Capture clear images of a checkerboard at different positions, tilts, and distances. Ensure corners are in focus and visible.
2. Use the same camera resolution intended for the later calibration/correction workflow.
3. In the app, select **Image Processing > Calibrate camera** and choose the checkerboard images.
4. The current GUI expects **10 columns by 7 rows of inner checkerboard corners**. This pattern size is fixed in the current implementation. The example target below has 11 by 8 squares, producing the required 10 by 7 inner corners.

   ![Example checkerboard target with 11 columns by 8 rows of squares, or 10 by 7 inner corners.](images/calibration/checkerboard-target-example.png)

5. Review the reported image count and reprojection error. The result is saved to `data/camera_intrinsics_calibration.json`.

The intrinsics calibration code requires at least three images with detectable checkerboard corners. Calibration images that do not match the expected corner pattern are ignored; if fewer than three valid images remain, calibration fails. The intrinsics routine uses a unit square size because the absolute square size does not determine the pixel-space intrinsics.

## 5. Capture and calibrate camera to IMU

This workflow records a checkerboard camera/IMU dataset and invokes Kalibr in Docker to estimate the camera-to-IMU transform and clock shift.

### Capture a calibration dataset

1. Complete camera-intrinsics calibration first. The app uses the latest result or `data/camera_intrinsics_calibration.json`.
2. Lower the device screen for six-axis IMU mode, as shown below. The raised-screen position is only for frame-time/readout-time measurement.
3. Select/open the camera and connect the ESP32 in six-axis IMU mode.
4. Choose **Image Processing > Calibrate Camera to IMU** to open the camera/IMU controls.
5. Put the checkerboard in view and move/rotate the camera-device assembly through varied orientations while capturing. Use the target shown above: **11 by 8 squares (10 by 7 inner corners)**. Measure the physical square side before running Kalibr: the exporter currently assumes **30 mm**. If the squares are not 30 mm, update the exporter's `square_size_m` value before calibrating; the target's metric size affects the calibration.
6. Choose **Start Capturing Dataset**, allow the motion sequence to run, then choose **Stop Capturing Dataset**.
7. The capture is saved under a timestamped folder in `data/camera_imu_datasets/`. The completion message reports image and IMU sample counts.

Avoid moving the checkerboard independently of the camera in a way that does not produce informative camera/IMU motion. Ensure the IMU is streaming throughout the capture. If timestamp finalization fails, the raw IMU log is retained, but `imu_data.csv` is not published as a valid aligned dataset.

### Run Kalibr

1. Ensure Docker Desktop is running and can pull/run the configured Kalibr image if it is not already available.
2. In the camera/IMU controls, choose **Calibrate Camera to IMU from Dataset**.
3. Select the recorded dataset folder and wait for the worker to finish.
4. Kalibr-compatible inputs are exported to that dataset's `kalibr_export/` folder. Results are copied to `kalibr_results/`.

The exporter currently sets the checkerboard to 10 by 7 inner corners and 0.03 m square spacing. Confirm the square measurement matches this assumption before using the Kalibr results. The calibration command uses the `stereolabs/kalibr:latest` Docker image. Calibration can take a while; keep Docker available until it completes.

## 6. Capture a dataset for offline correction

Offline correction uses timestamped images and timestamp-aligned IMU samples. It does not process a folder of arbitrary video files.

1. Complete the camera-intrinsics, camera-to-IMU, and rolling-shutter timing workflows first.
2. Select/open the camera and connect the ESP32 in `IMU_6_AXIS` mode.
3. Open **Image Processing > Rolling shutter correction**.
4. In **Dataset capture**, choose **Start Capturing Dataset**.
5. Record a representative motion sequence, then stop capture.
6. The capture folder is created in `data/camera_imu_datasets/` and is automatically selected in the correction panel after stopping.

The dataset should contain `images/<timestamp_ns>.png` and `imu_data.csv`. The timestamps in image names are host wall-clock nanoseconds; the capture process maps ESP32 timestamps onto the host clock and retains the original packet timing in `imu_data_raw.csv`.

## 7. Correct a recorded dataset

The correction is rotational, row-wise rolling-shutter compensation based on gyroscope measurements.

1. Open **Image Processing > Rolling shutter correction**.
2. Set the three calibration inputs:
   - **Camera intrinsics JSON**: normally `data/camera_intrinsics_calibration.json`.
   - **Kalibr results folder**: a folder containing a Kalibr camera-chain YAML and IMU YAML, normally the dataset's `kalibr_results/`.
   - **Rolling-shutter timing calibration JSON**: normally `data/rolling_shutter_calibration.json`.
3. Select the recorded camera/IMU dataset folder. It must include `images/` and `imu_data.csv`.
4. Leave **Extra IMU time offset [ms]** at `0` to use Kalibr's time shift as-is. Adjust only when deliberately testing a small timing correction; the entered offset is added to the Kalibr shift, and positive values sample later IMU times.
5. Optionally select **Include original** to save an image with the source above the corrected image.
6. Choose **Correct recorded dataset**. The button changes to a cancel action while processing.
7. Review corrected, skipped, and failed frame counts and the output folder when processing finishes.

Outputs are written beside the source dataset under:

```text
<dataset>/rolling_shutter_corrected/offset_<signed-offset>ms_aligned/corrected/
```

When **Include original** is selected, the output folder includes `_comparison` in its name, and each output image stacks the original and corrected versions. A `correction_settings.json` summary is also written. Frames without sufficient IMU coverage or with a calibration/resolution mismatch may be skipped.

## 8. Other camera controls

- **Camera > Camera Format Options** changes the active format where supported.
- **Camera > Reset Settings** offers camera-property and property-flag reset actions.
- **Camera > Capture Image Location** sets the folder for still-image capture.
- **Capture Image** saves the current frame to the configured location.
- The preview overlay reports the camera wrapper's FPS and received/displayed frame rates.

Controls and available formats depend on the selected camera and the capabilities exposed by `DirectShow_Wrapper`.

## 9. Code and data map

| Path | Responsibility |
| --- | --- |
| `main.py` | Application entry point; creates the camera manager, controller, and GUI. |
| `GUI/main_gui.py` | Main window, camera controls, workflow panels, background task coordination, and user feedback. |
| `app/app_controller.py` | Background ESP32 discovery/reader orchestration and event queue. |
| `app/app_events.py` | Immutable event types passed from the controller to the GUI. |
| `image_processing/esp32_port_scanner.py` | Serial-port probing and ESP32 frame validation/parsing. |
| `image_processing/esp32_packet_reader.py` | Continuous packet reading and conversion of IMU raw values to physical units. |
| `image_processing/camera_intrinsics_calibrator.py` | Checkerboard-based OpenCV intrinsics calibration and JSON export. |
| `image_processing/camera_imu_calibrator.py` | Dataset capture, IMU timestamp alignment, Kalibr input export, and Docker invocation. |
| `image_processing/rolling_shutter_estimator.py` | LED-band period estimation using zero crossings or cross-correlation. |
| `image_processing/rolling_shutter_data_handler.py` | Read/write rolling-shutter timing calibration records. |
| `image_processing/rolling_shutter_correction.py` | Calibration validation, IMU loading, and per-frame dataset correction. |
| `tests/` | Focused tests for ESP32 packets, timestamp alignment, and camera/IMU GUI flow. |
| `main.spec` | PyInstaller build configuration. |

### Generated data at a glance

| File/folder | Contents |
| --- | --- |
| `data/rolling_shutter_calibration.json` | List of timing measurements keyed by camera setup and estimator method. |
| `data/camera_intrinsics_calibration.json` | Camera matrix, distortion, image size, and calibration metrics. |
| `data/camera_imu_datasets/<session>/images/` | Captured PNG frames named with host timestamps in nanoseconds. |
| `data/camera_imu_datasets/<session>/imu_data.csv` | IMU samples with host-aligned nanosecond timestamps and SI-unit axes. |
| `data/camera_imu_datasets/<session>/imu_data_raw.csv` | Raw host/device timing and sensor values retained during capture. |
| `data/camera_imu_datasets/<session>/kalibr_export/` | Kalibr-ready camera, IMU, target, and bag inputs. |
| `data/camera_imu_datasets/<session>/kalibr_results/` | Calibration YAML and related files used by correction. |
| `<session>/rolling_shutter_corrected/` | Corrected frame outputs and correction settings. |

Captured data and calibration files can be large and are needed to reproduce results. Back them up before cleaning or replacing the `data/` directory.

## 10. Run tests and build

Run the unit tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

The project includes a PyInstaller spec. Install PyInstaller separately with `python -m pip install pyinstaller`, then build from the project root:

```powershell
pyinstaller main.spec
```

The spec explicitly collects `DirectShow_Wrapper` resources. Test the packaged build on a machine with the supported camera setup. `requirements.txt` lists runtime dependencies; it does not pin package versions.

## 11. Troubleshooting

| Symptom | Checks |
| --- | --- |
| `ModuleNotFoundError: DirectShow_Wrapper` | Confirm the project virtual environment is active, then run `python -m pip install -r requirements.txt` from the project root. This installs `python-camera-manager-directshow`. If the error persists, verify Python/Windows compatibility or consult [DirectShowLibWrapper on GitHub](https://github.com/LBlokshtein/DirectShowLibWrapper). |
| No camera is listed | Check Windows camera access, device connection, wrapper installation, and whether another application has opened the camera. |
| ESP32 is not detected | Confirm the COM port appears in Windows, close other serial monitor software, and verify firmware sends the packet protocol expected by the app at 115200 baud. |
| ESP32 connects but no IMU samples are captured | Confirm telemetry is in `IMU_6_AXIS` mode and that incoming packets include all six axes and timestamps. |
| Camera intrinsics calibration fails | Use sharp, well-lit checkerboard images with the expected 10-by-7 inner-corner pattern; provide at least three images where corners are detected. |
| Camera/IMU capture cannot be calibrated | Check that `imu_data.csv` exists and has samples, the intrinsics JSON is valid, the board geometry matches 10 by 7 inner corners at 30 mm spacing, and Docker Desktop is running. |
| Offline correction rejects calibration inputs | Confirm the timing JSON is a non-empty list, intrinsics JSON has matrix/distortion/image-size values, and the Kalibr folder contains camera-chain and IMU YAML files. |
| Many frames are skipped | Check that image resolution matches the Kalibr camera-chain resolution and that IMU timestamps cover each frame's readout interval. |
| Camera/IMU capture cannot finalize timestamps | The raw log is preserved as `imu_data_raw.csv`. Check for an ESP32 restart, unsupported timestamp-version changes, missing device timestamps, or a PC wall-clock adjustment during capture. |

