from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np

from . import vision
from .adb import AdbDevice
from .capital import CapitalSkipped, CapitalUpgrader

logger = logging.getLogger(__name__)


class JoinFailed(Exception):
    """流程中途找不到预期页面时抛出，调用方按“该账号失败”处理。"""


class ClanJoinRunner:
    """单账号加入部落：村庄 → 信息页 → 部落 → 搜索部落 → 输入标签 → 搜到的部落。"""

    def __init__(self, adb: AdbDevice, config: dict) -> None:
        self.adb = adb
        self.cfg = config
        self.tag = str(config.get("clan", {}).get("tag", "")).strip()
        self.leave_current = bool(config.get("clan", {}).get("leave_current", True))
        self.panel = config["panel"]
        self.search = config["search"]
        self.clan_page = config["clan_page"]
        self.dialog = config["dialog"]
        self.capital = config.get("capital") or {}
        timing = config.get("timing", {})
        self.wait = float(timing.get("wait", 1.4))
        self.panel_wait = float(timing.get("panel_wait", 2.2))
        self.timeout = float(timing.get("page_timeout", 10))
        self.back_interval = float(timing.get("back_interval", 1.2))

    # ---------- 对外入口 ----------
    def run(self) -> str:
        """返回 joined / already / blocked，失败抛 JoinFailed。"""
        if not self.tag.startswith("#"):
            raise JoinFailed(f"部落标签必须以 # 开头：{self.tag}")
        self.ensure_village()
        self.open_clan_search()
        self.search_tag()
        self.open_first_result()
        result = self.handle_action()
        if self.capital.get("enabled"):
            self.upgrade_capital(result)
        return result

    def upgrade_capital(self, join_result: str) -> None:
        """加入成功（或本来就在该部落）后进都城点第一项升级并贡献金币。"""
        if join_result == "blocked":
            logger.info("账号当前不能加入该部落，跳过都城升级")
            return
        try:
            CapitalUpgrader(self.adb, self.capital, self.ensure_village).run()
        except CapitalSkipped as exc:
            logger.warning("跳过都城升级：%s", exc)
        except Exception as exc:
            logger.warning("都城升级步骤失败：%s", exc)

    # ---------- 各步骤 ----------
    def ensure_village(self) -> None:
        """关掉残留的面板/弹窗回到主村庄；返回键在主村庄只会弹退出确认，不会退游戏。"""
        for _ in range(6):
            frame = self.adb.screenshot()
            if vision.dialog_visible(frame):
                self.adb.key_back()
                time.sleep(self.back_interval)
                continue
            if not vision.panel_open(frame):
                return
            self.adb.key_back()
            time.sleep(self.back_interval)
        logger.warning("未能确认回到主村庄，继续尝试后续步骤")

    def open_clan_search(self) -> None:
        for attempt in range(1, 4):
            if attempt > 1:
                self.ensure_village()
            self.adb.tap(*self.panel["village_button"])
            time.sleep(self.panel_wait)
            if not vision.panel_open(self.adb.screenshot()):
                logger.warning("第 %d 次没打开信息页，重试", attempt)
                continue
            self.adb.tap(*self.panel["clan_tab"])
            time.sleep(self.wait)
            self.dismiss_language_dialog()
            self.adb.tap(*self.search["tab"])
            time.sleep(self.wait)
            if vision.search_page(self.adb.screenshot()):
                return
            logger.warning("第 %d 次没进到搜索部落页，重试", attempt)
        raise JoinFailed("进不去部落搜索页")

    def dismiss_language_dialog(self) -> None:
        """首次进部落页会弹“请先选择您使用的语言”，点应用继续。"""
        for _ in range(3):
            if not vision.dialog_visible(self.adb.screenshot()):
                return
            self.adb.tap(*self.panel["language_apply"])
            time.sleep(self.wait)

    def search_tag(self) -> None:
        self.adb.tap(*self.search["input"])
        time.sleep(0.8)
        self.adb.clear_field()
        time.sleep(0.4)
        self.adb.input_text(self.tag)
        time.sleep(0.8)
        self.adb.key_back()          # 收起键盘，露出搜索按钮
        time.sleep(0.8)
        if not vision.search_page(self.adb.screenshot()):
            raise JoinFailed("输入标签后离开了搜索页")
        self.adb.tap(*self.search["button"])
        if not self._wait_for(vision.results_visible):
            raise JoinFailed(f"搜索 {self.tag} 没有结果")

    def open_first_result(self) -> None:
        self.adb.tap(*self.search["first_result"])
        if not self._wait_for(vision.clan_page_visible):
            raise JoinFailed("没打开部落信息页")

    def handle_action(self) -> str:
        state = vision.action_state(self.adb.screenshot())
        if state == "red":
            logger.info("按钮是红色“退出”，账号已经在这个部落里，跳过")
            return "already"
        if state == "gray":
            logger.info("加入按钮是灰色，说明当前不能加入该部落，跳过")
            return "blocked"
        self.adb.tap(*self.clan_page["action_button"])
        time.sleep(self.wait)
        if vision.dialog_visible(self.adb.screenshot()):
            if not self.leave_current:
                logger.info("弹出“退出当前部落”确认框，配置为不退出，点取消")
                self.adb.tap(*self.dialog["cancel"])
                time.sleep(self.wait)
                return "blocked"
            logger.info("弹出“退出当前部落”确认框，点确定继续加入")
            self.adb.tap(*self.dialog["confirm"])
            time.sleep(max(self.wait, 2.5))
        logger.info("已提交加入 %s", self.tag)
        return "joined"

    # ---------- 工具 ----------
    def _wait_for(self, predicate: Callable[[np.ndarray], bool]) -> bool:
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if predicate(self.adb.screenshot()):
                return True
            time.sleep(0.8)
        return False
