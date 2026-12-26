"""Repair overlapping OpenCV wheels in the disposable CI image before test imports."""

import importlib.metadata
import subprocess
import sys


def main():
    # All variants write to cv2. The image contains transitive regular/headless
    # wheels, so a satisfied contrib requirement alone does not repair its files.
    version = importlib.metadata.version("opencv-contrib-python")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "uninstall",
            "-y",
            "opencv-python",
            "opencv-python-headless",
            "opencv-contrib-python-headless",
            "opencv-contrib-python",
        ],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", f"opencv-contrib-python=={version}"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-c", "import cv2; assert callable(cv2.omnidir.initUndistortRectifyMap)"],
        check=True,
    )


if __name__ == "__main__":
    main()
