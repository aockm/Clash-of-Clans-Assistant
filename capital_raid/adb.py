from __future__ import annotations

import subprocess
import time

import cv2
import numpy as np


class AdbDevice:
    def __init__(self, serial: str | None, reference_size: tuple[int, int]) -> None:
        self.serial = serial
        self.reference_size = reference_size
        self._actual_size = reference_size

    def _adb(self, *args: str, timeout: float = 15) -> subprocess.CompletedProcess:
        command = ["adb"]
        if self.serial:
            command += ["-s", self.serial]
        command += list(args)
        return subprocess.run(command, capture_output=True, timeout=timeout, check=True)

    def screenshot(self) -> np.ndarray:
        result = self._adb("exec-out", "screencap", "-p", timeout=20)
        frame = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("ADB 截图解码失败")
        self._actual_size = (frame.shape[1], frame.shape[0])
        if self._actual_size != self.reference_size:
            frame = cv2.resize(frame, self.reference_size, interpolation=cv2.INTER_AREA)
        return frame

    def _point(self, x: int, y: int) -> tuple[str, str]:
        aw, ah = self._actual_size
        rw, rh = self.reference_size
        return str(round(x * aw / rw)), str(round(y * ah / rh))

    def tap(self, x: int, y: int) -> None:
        px, py = self._point(x, y)
        self._adb("shell", "input", "tap", px, py)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
        p1 = self._point(x1, y1)
        p2 = self._point(x2, y2)
        self._adb("shell", "input", "swipe", *p1, *p2, str(duration_ms))

    def long_press(self, x: int, y: int, seconds: float) -> None:
        """相同坐标 swipe 无法连续下兵，必须分开注入 DOWN/UP。"""
        px, py = self._point(x, y)
        self._adb("shell", "input", "motionevent", "DOWN", px, py)
        try:
            time.sleep(seconds)
        finally:
            self._adb("shell", "input", "motionevent", "UP", px, py)
