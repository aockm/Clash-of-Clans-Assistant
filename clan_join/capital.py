from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import vision
from .adb import AdbDevice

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
        """默认视角看不到飞艇就按配置方向拖地图，每拖一次重新模板匹配。"""
        x1, y1, x2, y2 = self.entry["swipe"]
        looks = int(self.entry.get("looks", 5))
        for attempt in range(looks):
            found = self._match(self.adb.screenshot())
            if found is not None:
                return found
            if attempt == looks - 1:
                break
            logger.info("当前视角没看到飞艇，拖动地图再找（%d/%d）", attempt + 1, looks - 1)
            self.adb.swipe(x1, y1, x2, y2, int(self.entry.get("swipe_ms", 700)))
            time.sleep(float(self.entry.get("pan_wait", 2.0)))
        raise CapitalSkipped("拖动地图后没找到部落都城飞艇（可能大本营不足 6 级或部落在打突袭）")

    def _match(self, frame: np.ndarray) -> tuple[int, int] | None:
        result = cv2.matchTemplate(frame, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if score < float(self.entry.get("threshold", 0.6)):
            return None
        height, width = self.template.shape[:2]
        return location[0] + width // 2, location[1] + height // 2

    # ---------- 升级第一项 ----------
    def _upgrade_first_item(self) -> None:
        self._open_first_item()
        self.adb.tap(*self.view["upgrade"])
        self._wait(vision.capital_dialog, "出现升级确认弹窗")
        if not vision.capital_contribute_enabled(self.adb.screenshot()):
            self._close_and_leave()
            raise CapitalSkipped("该账号没有可贡献的都城金币")
        logger.info("点“贡献”，把该账号的都城金币投进第一项升级")
        self.adb.tap(*self.view["contribute"])
        time.sleep(1.5)
        self._close_and_leave()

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
