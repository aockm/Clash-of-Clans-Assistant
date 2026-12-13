from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import vision
from .adb import AdbDevice

try:
    from capital_raid.touch import ScrcpyTouch
except Exception:  # scrcpy 不可用时只跳过“双指放大”兜底
    ScrcpyTouch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CapitalSkipped(Exception):
    """找不到飞艇入口或没有可贡献的金币，按“该账号跳过都城升级”处理。"""


class CapitalUpgrader:
    """加入部落后：村庄 → 点左下角飞艇进都城 → 点“部落都城” → 第一项升级 → 贡献金币。"""

    def __init__(self, adb: AdbDevice, config: dict,
                 ensure_village: Callable[[], None]) -> None:
        self.adb = adb
        self.cfg = config
        self.ensure_village = ensure_village
        self.entry = config["entry"]
        self.view = config["view"]
        self.timeout = float(config.get("timeout", 12))
        self.template = cv2.imread(str(self._template_path()), cv2.IMREAD_COLOR)
        if self.template is None:
            raise CapitalSkipped(f"读不到飞艇模板：{self.cfg['template']}")

    def run(self) -> None:
        self.ensure_village()
        self._enter_capital()
        try:
            contributed = self._contribute_until_empty()
        except Exception:
            self._close_and_leave()
            raise
        self._close_and_leave()
        if contributed == 0:
            raise CapitalSkipped("该账号没有可贡献的都城金币")
        logger.info("都城升级步骤完成，共贡献 %d 次", contributed)

    # ---------- 进都城 ----------
    def _enter_capital(self) -> None:
        if vision.capital_visible(self.adb.screenshot()):
            logger.info("已经在部落都城视图，跳过找飞艇")
            return
        point = self._find_airship()
        logger.info("找到都城飞艇：(%d, %d)，点击进入", *point)
        self.adb.tap(*point)
        self._wait(vision.capital_visible, "进入部落都城")

    def _find_airship(self) -> tuple[int, int]:
        """先看当前视角 → 按方向拖地图 → 沿海岸横扫 → 最后双指放大再看。"""
        found = self._match(self.adb.screenshot())
        if found is not None:
            return found

        found = self._pan(self.entry["swipe"],
                          max(0, int(self.entry.get("looks", 5)) - 1), "拖动地图再找")
        if found is not None:
            return found

        sweep = self.entry.get("sweep")
        if sweep:
            found = self._pan(tuple(sweep), int(self.entry.get("sweeps", 3)),
                              "沿海岸横向找")
            if found is not None:
                return found

        found = self._zoom_and_look()
        if found is not None:
            return found
        raise CapitalSkipped("拖动地图后没找到部落都城飞艇（可能大本营不足 6 级或部落在打突袭）")

    def _pan(self, swipe: tuple[int, int, int, int] | list[int], times: int,
             description: str) -> tuple[int, int] | None:
        x1, y1, x2, y2 = swipe
        swipe_ms = int(self.entry.get("swipe_ms", 700))
        wait = float(self.entry.get("pan_wait", 2.0))
        for attempt in range(times):
            logger.info("%s（%d/%d）", description, attempt + 1, times)
            self.adb.swipe(x1, y1, x2, y2, swipe_ms)
            time.sleep(wait)
            found = self._match(self.adb.screenshot())
            if found is not None:
                return found
        return None

    def _zoom_and_look(self) -> tuple[int, int] | None:
        """双指放大画面（adb 只能单指，得走 scrcpy 控制通道），放完再匹配一次。"""
        zoom = self.entry.get("zoom") or {}
        if not zoom or ScrcpyTouch is None:
            return None
        touch = ScrcpyTouch(self.adb.serial)
        center = list(zoom.get("center", [800, 360]))
        start_gap, end_gap = zoom.get("gap", [100, 700])
        for attempt in range(int(zoom.get("times", 1))):
            if not touch.pinch(center, start_gap, end_gap):
                return None
            time.sleep(1.5)
            logger.info("双指放大后重新找飞艇（%d）", attempt + 1)
            found = self._match(self.adb.screenshot())
            if found is not None:
                return found
        return None

    def _match(self, frame: np.ndarray) -> tuple[int, int] | None:
        """多尺度匹配：每个账号的镜头缩放不一定相同。"""
        best_score = 0.0
        best_point = None
        threshold = float(self.entry.get("threshold", 0.75))
        for scale in self.entry.get("scales", [1.0]):
            template = self.template
            if abs(float(scale) - 1.0) > 1e-3:
                template = cv2.resize(self.template, None, fx=float(scale),
                                      fy=float(scale), interpolation=cv2.INTER_AREA)
            if template.shape[0] >= frame.shape[0] or template.shape[1] >= frame.shape[1]:
                continue
            result = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(result)
            if score > best_score:
                height, width = template.shape[:2]
                best_score = score
                best_point = (location[0] + width // 2, location[1] + height // 2)
        if best_score < threshold:
            return None
        return best_point

    # ---------- 贡献金币 ----------
    def _contribute_until_empty(self) -> int:
        """一轮贡献 250 不够就继续：升级完成后第一项会换下一个项目，再点开接着投。

        返回实际贡献次数；0 表示该账号没有都城金币可投。
        """
        rounds = int(self.cfg.get("rounds", 8))
        contributed = 0
        for _ in range(rounds):
            frame = self.adb.screenshot()
            if not vision.capital_dialog(frame):
                self._open_first_item()
                self.adb.tap(*self.view["upgrade"])
                self._wait(vision.capital_dialog, "出现升级确认弹窗")
                frame = self.adb.screenshot()
            if not vision.capital_contribute_enabled(frame):
                break
            logger.info("第 %d 次贡献都城金币", contributed + 1)
            self.adb.tap(*self.view["contribute"])
            contributed += 1
            time.sleep(2.0)
        else:
            logger.warning("达到单账号贡献上限 %d 次，停止贡献", rounds)
        return contributed

    def _open_first_item(self) -> None:
        """点“部落都城”再点列表第一行；列表没弹出来就重试一次。"""
        for attempt in range(2):
            self.adb.tap(*self.view["label"])
            time.sleep(1.8)
            self.adb.tap(*self.view["first_item"])
            try:
                self._wait(vision.capital_upgrade_panel, "打开建筑升级面板")
                return
            except TimeoutError:
                if attempt == 1:
                    raise
                logger.info("没打开升级面板，重试一次")

    def _close_and_leave(self) -> None:
        for _ in range(3):
            if not vision.capital_dialog(self.adb.screenshot()):
                break
            self.adb.tap(*self.view["close_dialog"])
            time.sleep(1.2)
        for _ in range(3):
            self.adb.tap(*self.view["back_home"])
            time.sleep(2.5)
            if not vision.capital_visible(self.adb.screenshot()):
                logger.info("已返回主村庄")
                return
        logger.warning("没确认回到主村庄，后续步骤按现场继续")

    # ---------- 工具 ----------
    def _wait(self, predicate: Callable[[np.ndarray], bool], description: str) -> None:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if predicate(self.adb.screenshot()):
                logger.info("%s", description)
                return
            time.sleep(0.8)
        raise TimeoutError(f"等待{description}超时（{self.timeout:.0f} 秒）")

    def _template_path(self) -> Path:
        path = Path(self.cfg["template"])
        return path if path.is_absolute() else PROJECT_ROOT / path
