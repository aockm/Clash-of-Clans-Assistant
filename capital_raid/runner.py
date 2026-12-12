from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np

from .adb import AdbDevice
from . import vision

logger = logging.getLogger(__name__)


class RaidError(RuntimeError):
    pass


class EntryNotFound(RaidError):
    """找不到都城入口：大本营不足 6 级、非突袭周末或次数已结束。"""


class RaidRunner:
    def __init__(self, device: AdbDevice, config: dict) -> None:
        self.device = device
        self.config = config

    def run(self) -> bool:
        """完成一场突袭返回 True；当前账号次数用完返回 False。"""
        frame = self.device.screenshot()
        battle = self.config["battle"]
        if vision.result_visible(frame, self.config["raid"]["result_button"]):
            logger.info("检测到结算页，直接返回")
            self._return_home()
        elif vision.battle_visible(frame, battle["card_start"], battle["card_pitch"]):
            logger.info("检测到已进入战场，直接开始部署")
            self._deploy(frame)
            self._wait_result_and_return()
            return True

        if not self._enter_raid_map():
            return False
        self._start_attack()
        frame = self._wait_battle()
        self._deploy(frame)
        self._wait_result_and_return()
        logger.info("本轮部落都城突袭完成")
        return True

    def _wait(self, predicate: Callable[[np.ndarray], bool], timeout: float,
              description: str) -> np.ndarray:
        deadline = time.monotonic() + timeout
        latest = self.device.screenshot()
        while time.monotonic() < deadline:
            latest = self.device.screenshot()
            if predicate(latest):
                logger.info("%s", description)
                return latest
            time.sleep(2)
        raise RaidError(f"等待{description}超时（{timeout:.0f} 秒）；不重启游戏")

    def _enter_raid_map(self) -> bool:
        entry = self.config["entry"]
        x1, y1, x2, y2, duration = entry["swipe"]
        logger.info("拖动主村庄地图，寻找左下角都城气球")
        self.device.swipe(x1, y1, x2, y2, duration)
        time.sleep(2)
        frame = self.device.screenshot()
        attack_entry = vision.attack_entry(frame, entry["search_roi"])
        if attack_entry is None:
            raise EntryNotFound("未找到都城气球或无法识别次数；大本营不足 6 级时没有此入口")
        count, balloon = attack_entry
        if count <= 0:
            logger.info("本轮突袭次数已用完")
            return False
        logger.info("剩余突袭次数：%d；气球点击点：%s", count, balloon)
        self.device.tap(*balloon)
        self._wait(vision.own_capital_visible, 30, "进入我方部落都城")
        self.device.tap(*self.config["raid"]["own_map_button"])
        self._wait(vision.enemy_map_visible, 30, "进入敌方突袭地图")
        return True

    def _start_attack(self) -> None:
        raid = self.config["raid"]
        for scroll in range(raid["district_scrolls"] + 1):
            frame = self._find_target(raid)
            if frame is not None:
                if not vision.confirm_ready(frame, raid["confirm_button"]):
                    raise RaidError("部队未满或进攻按钮不可用，不点击灰色按钮")
                logger.info("军队已就绪，确认进攻；耐心等待战场加载")
                self.device.tap(*raid["confirm_button"])
                return
            if scroll < raid["district_scrolls"]:
                logger.info("本屏没有可进攻目标，向下划动继续找（%d/%d）",
                            scroll + 1, raid["district_scrolls"])
                self.device.swipe(raid["map_x"], raid["map_swipe_bottom"],
                                  raid["map_x"], raid["map_swipe_top"], 600)
                time.sleep(raid["scroll_interval"])
        raise RaidError(f"向下扫描 {raid['district_scrolls']} 次后仍没有可进攻目标")

    def _find_target(self, raid: dict) -> np.ndarray | None:
        """在突袭地图上逐点试：面板“进攻”变红就确认，打不开弹窗就换下一个。"""
        if vision.attack_button_ready(self.device.screenshot(), raid["attack_button"]):
            logger.info("当前选中的目标可进攻")
            frame = self._open_confirm(raid)
            if frame is not None:
                return frame
        for point in self._scan_points(raid):
            self.device.tap(*point)
            time.sleep(0.4)
            if not vision.attack_button_ready(self.device.screenshot(),
                                              raid["attack_button"]):
                continue
            logger.info("目标点 %s 的进攻按钮已变红", point)
            frame = self._open_confirm(raid)
            if frame is not None:
                return frame
        return None

    def _open_confirm(self, raid: dict) -> np.ndarray | None:
        self.device.tap(*raid["attack_button"])
        try:
            return self._wait(
                lambda f: vision.confirm_ready(f, raid["confirm_button"]),
                6, "进攻确认弹窗就绪")
        except RaidError:
            logger.info("确认弹窗未出现，继续找下一个目标")
            return None

    def _scan_points(self, raid: dict):
        x1, x2 = raid["scan_x"]
        y1, y2 = raid["scan_y"]
        for x in range(x1, x2 + 1, raid["scan_step"]):
            for y in range(y1, y2 + 1, raid["scan_step"]):
                yield x, y

    def _wait_battle(self) -> np.ndarray:
        battle = self.config["battle"]
        return self._wait(
            lambda f: vision.battle_visible(f, battle["card_start"], battle["card_pitch"]),
            self.config["raid"]["load_timeout"], "敌方战场加载完成")

    def _deploy(self, frame: np.ndarray) -> None:
        battle = self.config["battle"]
        start = battle["card_start"]
        pitch = battle["card_pitch"]
        centers = [(start[0] + i * pitch, start[1]) for i in range(battle["card_slots"])]
        slots = [i for i, center in enumerate(centers) if vision.card_present(frame, center)]
        if not slots:
            raise RaidError("未识别到可用兵种或法术卡")
        logger.info("识别到 %d 张可用卡：%s", len(slots), slots)

        first = slots[0]
        self.device.tap(*centers[first])
        time.sleep(0.6)
        selected = self.device.screenshot()
        point = None
        for candidate in battle["candidates"]:
            before = vision.card_badge(selected, centers[first])
            logger.info("校验白线内侧候选下兵点：%s", candidate)
            self.device.tap(*candidate)
            time.sleep(0.8)
            selected = self.device.screenshot()
            if vision.badge_changed(before, vision.card_badge(selected, centers[first])):
                point = candidate
                logger.info("有效下兵区域确认：%s；后续所有卡共用此点", point)
                break
        if point is None:
            raise RaidError("候选点均不在可下兵区域，停止部署")

        for slot in slots:
            if not vision.card_present(self.device.screenshot(), centers[slot]):
                continue
            self.device.tap(*centers[slot])
            time.sleep(0.5)
            for attempt in range(battle["max_holds_per_card"]):
                logger.info("卡槽 %d 单点长按部署（%d/%d）", slot, attempt + 1,
                            battle["max_holds_per_card"])
                self.device.long_press(*point, battle["hold_seconds"])
                time.sleep(1)
                if not vision.card_present(self.device.screenshot(), centers[slot]):
                    break
            else:
                logger.warning("卡槽 %d 长按后仍有剩余，保留现场并继续下一卡", slot)

    def _wait_result_and_return(self) -> None:
        raid = self.config["raid"]
        self._wait(lambda f: vision.result_visible(f, raid["result_button"]),
                   self.config["battle"]["result_timeout"], "战斗结算")
        self._return_home()

    def _return_home(self) -> None:
        raid = self.config["raid"]
        self.device.tap(*raid["result_button"])
        self._wait(vision.enemy_map_visible, raid["return_timeout"], "返回突袭地图")
        self.device.tap(*raid["map_button"])
        self._wait(vision.own_capital_visible, raid["return_timeout"], "返回我方都城")
        self.device.tap(*raid["map_button"])
        time.sleep(3)
        logger.info("已返回主村庄")
