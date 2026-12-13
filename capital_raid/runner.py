from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np

from .adb import AdbDevice
from .touch import ScrcpyTouch
from . import vision

logger = logging.getLogger(__name__)


class RaidError(RuntimeError):
    pass


class EntryNotFound(RaidError):
    """找不到都城入口：大本营不足 6 级、非突袭周末或次数已结束。"""


class AttackRejected(RaidError):
    """点确认进攻后仍留在突袭地图：该账号本周末没有可进攻次数。"""


class RaidRunner:
    def __init__(self, device: AdbDevice, config: dict) -> None:
        self.device = device
        self.config = config
        self.touch = ScrcpyTouch(device.serial)

    def run(self) -> bool:
        """打到本账号次数用完才回我方都城；一场都没打返回 False。"""
        self._dismiss_raid_end()
        frame = self.device.screenshot()
        battle = self.config["battle"]
        attacked = False
        if vision.result_visible(frame, self.config["raid"]["result_button"]):
            logger.info("检测到结算页，先回到突袭地图")
            self._back_to_map()
            attacked = True
        elif vision.battle_visible(frame, battle["card_start"], battle["card_pitch"]):
            logger.info("检测到已进入战场，直接开始部署")
            self._deploy(frame)
            self._wait_result()
            self._back_to_map()
            attacked = True
        elif not vision.enemy_map_visible(frame):
            if not self._enter_raid_map():
                return False
        else:
            logger.info("检测到已在敌方突袭地图，直接继续进攻")

        if self._attack_until_empty():
            attacked = True
        self._leave_raid()
        logger.info("本轮部落都城突袭完成")
        return attacked

    def _dismiss_raid_end(self) -> bool:
        """突袭结束后会弹“恭喜 / 最新进度”面板，点“下次突袭”才能继续。"""
        raid = self.config["raid"]
        dismissed = False
        for _ in range(3):
            if not vision.raid_end_visible(self.device.screenshot(), raid["next_raid_box"]):
                return dismissed
            logger.info("出现突袭结束弹窗，点击“下次突袭”")
            self.device.tap(*raid["next_raid_button"])
            time.sleep(1.8)
            dismissed = True
        return dismissed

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
        attack_entry = self._find_balloon(entry)
        if attack_entry is None:
            raise EntryNotFound(
                "拖动地图后没找到都城气球：可能不是突袭周末，或大本营等级不足 6 级")
        count, balloon = attack_entry
        if count is None:
            logger.warning("识别到都城气球但次数读不出来，先进都城再按地图上的剩余次数判断")
        elif count <= 0:
            logger.info("本轮突袭次数已用完（气球上显示 %d）", count)
            return False
        else:
            logger.info("剩余突袭次数：%d；气球点击点：%s", count, balloon)
        self.device.tap(*balloon)
        self._wait(vision.own_capital_visible, 30, "进入我方部落都城")
        self.device.tap(*self.config["raid"]["own_map_button"])
        self._wait(vision.enemy_map_visible, 30, "进入敌方突袭地图")
        self._dismiss_raid_end()
        return True

    def _find_balloon(self, entry: dict):
        """默认视角 → 双指缩到最小 → 两个方向各拖一次，逐级找都城气球。

        气球在基地左下角，多数布局默认就能看到；只朝一个方向拖会把入口拖出画面。
        """
        attempts = entry.get("find_attempts", 3)
        zoom = entry.get("zoom", 2)
        x1, y1, x2, y2, duration = entry["swipe"]

        def look(tag: str):
            self.device.screenshot()          # 丢掉拖动惯性没停的模糊帧
            time.sleep(0.4)
            found = vision.attack_entry(self.device.screenshot(), entry["search_roi"], zoom)
            logger.info("%s：%s", tag,
                        "没看到红色次数标记" if found is None else
                        (f"次数 {found[0]}" if found[0] is not None
                         else "有标记但数字读不出"))
            return found

        found = look("默认视角找都城气球")
        if found and found[0] is not None:
            return found
        unread = found

        pinch = entry.get("pinch", {})
        if pinch:
            gap = pinch.get("gap", [320, 90])
            if self.touch.pinch(pinch.get("center", [800, 360]), gap[0], gap[1]):
                time.sleep(1.5)
                found = look("缩小画面后找都城气球")
                if found and found[0] is not None:
                    return found
                unread = found or unread

        moves = [("往回拖", x2, y2, x1, y1), ("往前拖", x1, y1, x2, y2)]
        for index in range(max(0, attempts - 1)):
            name, sx, sy, ex, ey = moves[index % len(moves)]
            logger.info("%s寻找左下角都城气球（%d/%d）", name, index + 1, attempts - 1)
            self.device.swipe(sx, sy, ex, ey, duration)
            time.sleep(2.5)
            found = look(name)
            if found and found[0] is not None:
                return found
            unread = found or unread
        return unread

    def _start_attack(self) -> None:
        raid = self.config["raid"]
        for scroll in range(raid["district_scrolls"] + 1):
            frame = self._find_target(raid)
            if frame is not None:
                if not vision.confirm_ready(frame, raid["confirm_button"]):
                    raise RaidError("部队未满或进攻按钮不可用，不点击灰色按钮")
                logger.info("军队已就绪，确认进攻；耐心等待战场加载")
                self._confirm_attack(raid)
                return
            if scroll < raid["district_scrolls"]:
                logger.info("本屏没有可进攻目标，向下划动继续找（%d/%d）",
                            scroll + 1, raid["district_scrolls"])
                self.device.swipe(raid["map_x"], raid["map_swipe_bottom"],
                                  raid["map_x"], raid["map_swipe_top"], 600)
                time.sleep(raid["scroll_interval"])
        raise RaidError(f"向下扫描 {raid['district_scrolls']} 次后仍没有可进攻目标")

    def _confirm_attack(self, raid: dict) -> None:
        """点确认进攻后要确认真进了战场：弹窗关掉却仍在地图，说明这次进攻被拒。"""
        button = raid["confirm_button"]
        battle = self.config["battle"]
        for attempt in range(1, 4):
            self.device.tap(*button)
            time.sleep(2.5)
            frame = self.device.screenshot()
            if (vision.battle_visible(frame, battle["card_start"], battle["card_pitch"])
                    or vision.result_visible(frame, raid["result_button"])):
                return
            if not vision.confirm_ready(frame, button):
                # 底部选区面板还在、进攻按钮还红 = 弹窗被关掉但没进战场，这次进攻被拒
                if (vision.enemy_map_visible(frame)
                        and vision.attack_button_ready(frame, raid["attack_button"])):
                    raise AttackRejected(
                        "点确认进攻后仍停在突袭地图，本账号没有可进攻次数"
                        "（突袭周末开始后才加入部落的成员本周末不能进攻）")
                return
            logger.info("确认进攻没生效（%d/3），重试", attempt)
        raise RaidError("连续点击确认进攻都没有进入战场")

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

    def _wait_result(self) -> None:
        raid = self.config["raid"]
        self._wait(lambda f: vision.result_visible(f, raid["result_button"]),
                   self.config["battle"]["result_timeout"], "战斗结算")

    def _attack_until_empty(self) -> bool:
        """在突袭地图上一场接一场打，直到右侧剩余次数徽章消失。"""
        raid = self.config["raid"]
        for index in range(raid["max_rounds"]):
            try:
                self._start_attack()
            except AttackRejected as exc:
                logger.warning("%s；结束本账号突袭", exc)
                return index > 0
            frame = self._wait_battle()
            self._deploy(frame)
            self._wait_result()
            self._back_to_map()
            if not self._attack_left():
                logger.info("进攻次数已用完")
                return True
        logger.warning("达到单账号 %d 场上限，停止进攻", raid["max_rounds"])
        return True

    def _attack_left(self) -> bool:
        """刚回到地图时右侧按钮还没画出来，多给几次机会再判断次数用完。"""
        raid = self.config["raid"]
        badge = raid["count_badge_box"]
        digits = raid["count_box"]
        for attempt in range(1, 4):
            time.sleep(1.5)
            frame = self.device.screenshot()
            if not vision.count_badge_present(frame, badge):
                logger.info("右侧没有剩余次数徽章（%d/3）", attempt)
                continue
            count = vision.raid_count(frame, digits)
            if count is not None:
                logger.info("剩余进攻次数：%d", count)
                return count > 0
            logger.info("徽章在但数字没读出来（%d/3）", attempt)
        logger.info("按剩余次数已用完处理，返回我方都城")
        return False

    def _back_to_map(self) -> None:
        """结算页 → 敌方突袭地图（这里能看到剩余次数，打完再决定是否继续）。"""
        raid = self.config["raid"]
        self.device.tap(*raid["result_button"])
        self._wait(vision.enemy_map_visible, raid["return_timeout"], "返回突袭地图")
        self._dismiss_raid_end()

    def _leave_raid(self) -> None:
        raid = self.config["raid"]
        self.device.tap(*raid["map_button"])
        self._wait(vision.own_capital_visible, raid["return_timeout"], "返回我方都城")
        self.device.tap(*raid["map_button"])
        time.sleep(3)
        self._dismiss_raid_end()
        logger.info("已返回主村庄")
