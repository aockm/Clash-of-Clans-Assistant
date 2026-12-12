from __future__ import annotations

import subprocess
import time

import cv2
import numpy as np


class AdbDevice:
    """只依赖 adb 的最小设备封装。

    坐标统一用 1600×720 的视频帧坐标；touch_scale 用来补偿游戏自身
    的触控分辨率（本机游戏按 1024 宽渲染，点击需要放大 1600/1024）。
    """

    def __init__(self, serial: str | None, reference_size: tuple[int, int],
                 touch_scale: float = 1.0) -> None:
        self.serial = serial
        self.reference_size = reference_size
        self.touch_scale = touch_scale
        self._actual_size = reference_size

    def _adb(self, *args: str, timeout: float = 20) -> subprocess.CompletedProcess:
        command = ["adb"]
        if self.serial:
            command += ["-s", self.serial]
        command += list(args)
        return subprocess.run(command, capture_output=True, timeout=timeout, check=True)

    def screenshot(self) -> np.ndarray:
        result = self._adb("exec-out", "screencap", "-p")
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
        px = x * aw / rw * self.touch_scale
        py = y * ah / rh * self.touch_scale
        return str(round(px)), str(round(py))

    def tap(self, x: int, y: int) -> None:
        px, py = self._point(x, y)
        self._adb("shell", "input", "tap", px, py)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
        p1 = self._point(x1, y1)
        p2 = self._point(x2, y2)
        self._adb("shell", "input", "swipe", *p1, *p2, str(duration_ms))

    def key_back(self) -> None:
        self._adb("shell", "input", "keyevent", "4")

    def clear_field(self, presses: int = 24) -> None:
        """全选到行尾再连按删除：一条命令下发，避免和后续输入抢顺序。"""
        self._adb("shell", "input", "keyevent", "123", *["67"] * presses)

    def input_text(self, value: str) -> None:
        """adb 的设备 shell 会把 # 当注释，这里转义成字面字符。"""
        self._adb("shell", "input", "text", value.replace("#", "\\#"))

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
