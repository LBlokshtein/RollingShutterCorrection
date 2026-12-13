# Rolling Shutter Correction

Python based windows desktop application with GUI for camera configuration, rolling-shutter timing measurement, camera/IMU calibration, and offline image correction.

The application is built with Python and PyQt5. Camera access is provided by `DirectShow_Wrapper`; ESP32 telemetry is read over a serial COM port.

New to the project? Start with the [step-by-step User Guide](docs/USER_GUIDE.md). It walks you through setup and hardware preparation, camera and ESP32 use, calibration, rolling-shutter timing measurement, and correcting a dataset, with screenshots and troubleshooting along the way. You can also open it inside the app from **Help > User Guide**.

## Requirements

**Important: this is not a software-only or plug-and-play project.** To capture new rolling-shutter timing or camera/IMU data, you will need to build and wire the physical characterization rig described in [Rolling Shutter Characterization](https://github.com/LBlokshtein/Rolling_Shutter_Characterization). The hardware repository provides the buldo f materials (BOM), build information, firmware, and wiring/pinout details. Plan for a separate hardware assembly and wiring task before starting these workflows.

![Annotated characterization rig showing the UVC camera, ICM-20602 IMU, ESP32-WROOM-32D, 8-bit LED bar, shared ground, and switch.](docs/images/setup/characterization-rig-annotated.png)

*The UVC camera's built-in LED ring is not used by this project; the separate 8-bit LED bar is used for timing measurement. See [Rolling Shutter Characterization](https://github.com/LBlokshtein/Rolling_Shutter_Characterization) for the full hardware and wiring details.*

The physical rig is needed to collect new timing and camera/IMU data. If you already have a compatible dataset and the required calibration files, you can use the offline correction workflow without building the rig.

- Windows and a Python environment compatible with the installed camera wrapper.
- Python dependencies are listed in [`requirements.txt`](requirements.txt), including the `DirectShow_Wrapper` camera dependency. The wrapper source is also available at [DirectShowLibWrapper on GitHub](https://github.com/LBlokshtein/DirectShowLibWrapper).
- Docker Desktop (running) for camera-to-IMU calibration with Kalibr. Docker is not needed for camera preview, timing estimation, or offline correction from already-created Kalibr results.

## What it can do

- Preview a connected camera and change supported camera formats and properties.
- Discover an ESP32 and use the data from ESP32 for LED mode or six-axis mode.
- Estimate rolling-shutter readout time from a blinking LED pattern in the live camera image.
- Calibrate camera intrinsics from checkerboard images.
- Capture camera/IMU datasets and run camera-to-IMU calibration with Kalibr in Docker.
- Correct the images in a recorded camera/IMU dataset using the timing, intrinsics, and Kalibr calibration files.

### Why rolling shutter distorts a frame

A rolling-shutter sensor reads the image one row at a time, so different rows are captured at slightly different times. Camera rotation during readout shifts the scene between rows, making straight objects appear slanted. Motion during each row's exposure produces blur.

In the animation below the camera rotates to the right, so the object appears to move left. A rolling shutter does not capture the whole frame at once: it reads one line at a time, top first (red line; pale orange below it has not been captured yet). By the time the bottom lines are read, the object has moved further left, so each line freezes it at a different position and
the rectangle comes out slanted. The soft left/right edges are motion blur: each line integrates light over its exposure time while the object moves, smearing it horizontally. Dashed outline: the object's true shape. The correction in this project removes the geometric slant; the blur is lost information and stays.
![Animation of a rotating camera and a rolling-shutter scan: the object appears slanted, with horizontal motion blur.](docs/images/rolling-shutter-slant-blur.gif)

*Conceptual illustration: the red line marks the row currently being read, and the dashed outline shows the object's original shape. This is not a captured frame from the application.*

### How this project corrects it

The project measures the camera's rolling-shutter readout time, calibrates the camera intrinsics and camera-to-IMU relationship, and records timestamped gyroscope data. For each image row, the correction code uses the row's capture time and integrated gyroscope rotation to remap pixels toward the frame's midpoint orientation.

This corrects rotational rolling-shutter distortion in recorded datasets. It does not remove motion blur or correct distortion caused by scene translation or independently moving objects.

### Real correction results

These are real comparison frames from the application. Each image shows the original capture and its corrected result.
Raw on top, corrected on the bottom.

[Watch the full comparison video (MP4)](docs/videos/real-correction-comparison.mp4).

<video controls width="720">
  <source src="https://raw.githubusercontent.com/LBlokshtein/RollingShutterCorrection/main/docs/videos/real-correction-comparison.mp4" type="video/mp4">
  <a href="docs/videos/real-correction-comparison.mp4">Open the video</a>
</video>

| Frame 51 | Frame 246 | Frame 343 |
| --- | --- | --- |
| ![Frame 51: original above, corrected below](docs/images/results/correction-frame-0051.png) | ![Frame 246: original above, corrected below](docs/images/results/correction-frame-0246.png) | ![Frame 343: original above, corrected below](docs/images/results/correction-frame-0343.png) |

*In each comparison, the original is above the divider and the corrected frame is below. Motion blur remains, because correcting motion blur is outside the scope of this project. In the original, notice the slanted, distorted shapes caused by camera motion and rolling shutter. In the corrected frame, the objects are back to their true shape, because each image row has been shifted horizontally to compensate for the rolling-shutter delay — the lower the row, the larger the shift. The black triangles at the edges are areas that no captured row maps into after
shifting.*


## Run from source

From the project directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

Docker Desktop is needed only for camera-to-IMU calibration with Kalibr. See the [setup section of the User Guide](docs/USER_GUIDE.md#1-install-and-launch).


The [User Guide](docs/USER_GUIDE.md#9-code-and-data-map) describes how these parts fit together.

## Potential Future Development
1. Use the IMU to estimate the deconvolution kernel size and reduce motion blur
2. Improve IMU-to-camera calibration timing (right now it is very close, but could be better)
3. Work on removing the rolling shutter effect caused by vertical camera motion (up/down motion instead of right/left)