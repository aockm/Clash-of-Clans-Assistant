import logging
import time
from pathlib import Path

import cv2
import numpy as np

from bot.states.base import GameState, StateHandler

logger = logging.getLogger(__name__)


class FallbackHandler(StateHandler):
    """处理 UNKNOWN / 弹窗等意外状态：尝试点掉弹窗；连续未知过久则重启游戏。"""

    state = GameState.POPUP

    MAX_ATTEMPTS = 5
    RESTART_AFTER = 45.0   # 连续 UNKNOWN 超过该时长（秒）则重启游戏
    BATTLE_RESTART_AFTER = 190.0  # 战斗中（已落兵）的容忍时长：一场最多 3 分钟
    RESTART_WAIT = 30.0    # 重启后等待游戏加载的时长，期间不再次重启
    LEAGUE_LOAD_GRACE = 600.0  # 联赛点完“进攻”到进战场的加载窗口，期间不重启游戏

    # 依次尝试：奖励/提示弹窗的“继续”（含升大本确认后那张“在您升级之前……”提示）
    DISMISS_TEMPLATES = ("popup_continue_btn", "upgrade_before_continue_btn")
    # 各种大弹窗（联赛提升、部落都城战报…）右上角都是同一个红色叉号：
    # 认不出画面时先找它点掉，比给每种弹窗单独做模板划算
    CLOSE_BTN = "popup_close_red"
    CLOSE_INTERVAL = 1.5   # 同一个叉号点过之后至少等这么久再点下一次

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._attempts = 0
        self._unknown_since: float | None = None
        self._restart_until = 0.0
        self._close_at = 0.0
        self._close_tried = False

    def reset(self) -> None:
        self._attempts = 0
        self._unknown_since = None
        self._close_at = 0.0
        self._close_tried = False

    def on_enter(self, frame: np.ndarray) -> GameState | None:
        now = time.time()
        if now < self._restart_until:
            return None
        if self._league_loading(now):
            # 联赛点完“进攻”正在加载进战场：这时重启游戏等于白扔一次进攻，
            # 老老实实等到战斗画面上来（或联赛自己的等待窗口超时）
            self._unknown_since = None
            return None
        self._attempts += 1
        for name in self.DISMISS_TEMPLATES:
            m = self.ctx.matcher.match(frame, name, threshold=0.85)
            if m:
                self.ctx.actions.tap(*m.center)
                self._unknown_since = None
                return None
        # 先找弹窗右上角的红色叉号点掉；点完还认不出画面前，不急着发邮件
        if not self._close_tried and self._tap_close(frame, now):
            self._unknown_since = None
            return None
        # 加载/动画中会连续出现 UNKNOWN；超过阈值说明游戏可能崩了/被切后台，重启它。
        # 但战斗已经落兵时不能重启——那会把整场战斗直接废掉，而一场最多 3 分钟，
        # 老老实实等它打完更划算
        in_battle = bool(self.ctx.flags.get("deployed"))
        limit = self.BATTLE_RESTART_AFTER if in_battle else self.RESTART_AFTER
        if self._unknown_since is None:
            self._unknown_since = now
            return None
        if now - self._unknown_since < limit:
            return None

        # 没有红叉可点（或点了也没用）且一直认不出画面：这时候才发告警邮件并重启
        self._dump_unknown(
            frame, f"连续 {now - self._unknown_since:.0f} 秒未识别出游戏画面，已重启游戏。")
        logger.warning("连续 %.0f 秒未识别出游戏画面（%s），重启游戏",
                       now - self._unknown_since,
                       "战斗中，等战斗结束超时" if in_battle else "非战斗")
        self._restart_game()
        self._unknown_since = None
        self._close_tried = False
        self._restart_until = now + self.RESTART_WAIT
        return None

    def _tap_close(self, frame: np.ndarray, now: float) -> bool:
        """先找弹窗右上角的红色叉号点掉，点完还是认不出画面才发告警邮件。

        这类弹窗内容五花八门（联赛等级提升、部落都城战报等），但关闭按钮
        都是同一个红色叉号。先搜画面上部（弹窗都在上方），再搜整屏兜底。
        """
        if now - self._close_at < self.CLOSE_INTERVAL:
            return False
        h, w = frame.shape[:2]
        for roi in ((0, 0, w, int(h * 0.2)), None):
            m = self.ctx.matcher.match(frame, self.CLOSE_BTN, roi=roi,
                                       threshold=0.85)
            if not m:
                continue
            logger.info("未识别画面上找到红色关闭按钮 %s（%.2f），点击关闭",
                        m.center, m.score)
            self.ctx.actions.tap(*m.center)
            self._close_at = now
            self._close_tried = True
            time.sleep(0.6)
            latest = self.ctx.frames.get_latest()
            state = None if latest is None else self.ctx.classifier.classify(latest).state
            if state is None or state in (GameState.UNKNOWN, GameState.POPUP):
                logger.warning("点掉红叉后画面仍是%s，发告警邮件",
                               "未知画面" if state is None else state.name)
                self._dump_unknown(frame, "点掉弹窗红叉后画面仍无法识别。")
            else:
                logger.info("点掉红叉后画面识别为 %s", state.name)
            return True
        return False

    def _league_loading(self, now: float) -> bool:
        """联赛刚点完“进攻”，正处在加载进战场的窗口里。"""
        flags = self.ctx.flags
        if not flags.get("league_attack_confirmed"):
            return False
        since = flags.get("league_army_since")
        return since is not None and now - since < self.LEAGUE_LOAD_GRACE

    def _dump_unknown(self, frame: np.ndarray, reason: str) -> None:
        """把认不出来的画面存到 logs/，并邮件告警，方便事后查是什么页面。"""
        path = Path("logs") / f"unknown_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        try:
            cv2.imwrite(str(path), frame)
            logger.warning("未识别画面已保存：%s", path)
        except Exception:
            logger.exception("保存未识别画面失败")
            path = None
        notifier = getattr(self.ctx, "notifier", None)
        if notifier is not None:
            account = getattr(self.ctx, "account_name", None) or "?"
            notifier.send(
                "出现未识别画面",
                f"账号 {account} {reason}\n截图：{path}",
                attachments=[path] if path else None,
            )

    def _restart_game(self) -> None:
        pkg = self.ctx.config.device.game_package
        self.ctx.adb.force_stop_app(pkg)
        time.sleep(1.0)
        self.ctx.adb.launch_app(pkg)
