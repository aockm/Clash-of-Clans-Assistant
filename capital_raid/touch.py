from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


class ScrcpyTouch:
    """双指缩放走 scrcpy 控制通道：adb 的 input 命令只能注入单指。"""

    def __init__(self, serial: str | None) -> None:
        self.serial = serial
        self._ctrl = None
        self._broken = False

    def _ensure(self):
        if self._ctrl is not None or self._broken:
            return self._ctrl
        try:
            from wetest.scrcpy import AndroidDevice, LauncherConfig
            from wetest.scrcpy.core._control import CtrlConnection

            device = AndroidDevice(
                serial=self.serial,
                launcher_config=LauncherConfig(max_size=1280, bit_rate=8_000_000),
            )
            self._ctrl = CtrlConnection(device)
            logger.info("scrcpy 控制通道已就绪（支持双指缩放）：%s", self._ctrl.screen_info)
        except Exception:
            logger.exception("scrcpy 控制通道不可用，本次跳过缩放")
            self._broken = True
        return self._ctrl

    def pinch(self, center: list[int], start_gap: int, end_gap: int,
              steps: int = 10) -> bool:
        """两指沿水平方向从 start_gap 张到 end_gap；间距变大＝放大画面。"""
        ctrl = self._ensure()
        if ctrl is None:
            return False
        from wetest.scrcpy.const import Action

        cx, cy = center
        half = start_gap / 2
        try:
            ctrl.touch(cx - half, cy, Action.DOWN, touch_id=0)
            ctrl.touch(cx + half, cy, Action.DOWN, touch_id=1)
            step = (end_gap - start_gap) / 2 / steps
            for _ in range(steps):
                half += step
                ctrl.touch(cx - half, cy, Action.MOVE, touch_id=0)
                ctrl.touch(cx + half, cy, Action.MOVE, touch_id=1)
                time.sleep(0.03)
            ctrl.touch(cx - half, cy, Action.UP, touch_id=0)
            ctrl.touch(cx + half, cy, Action.UP, touch_id=1)
        except Exception:
            logger.exception("双指缩放失败，跳过缩放")
            self._broken = True
            return False
        logger.info("双指缩放完成：间距 %d → %d，中心 %s", start_gap, end_gap, list(center))
        return True
