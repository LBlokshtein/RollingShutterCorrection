import sys
from pathlib import Path

# Import the PyQt GUI launcher
from GUI.main_gui import run_gui
from DirectShow_Wrapper.camera.camera_manager import Camera
from app import AppController


def main():
    """
    ==========================================
    Main entry point: create camera manager and launch the GUI.
    ==========================================
    """
    # Launch the main GUI
    # Create camera manager and launch the main GUI
    camera = Camera()
    app_controller = AppController()
    run_gui(camera, app_controller=app_controller)


if __name__ == "__main__":
    """
    ==========================================
    Run the main function if this script is executed directly.
    ==========================================
    """
    main()