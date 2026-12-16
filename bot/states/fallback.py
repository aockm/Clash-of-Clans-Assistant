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
    BLACK_MEAN = 8.0       # 整帧平均亮度低于它基本就是熄屏/锁屏抓到的纯黑帧
    WAKE_COOLDOWN = 5.0    # 唤醒设备的间隔，别每帧都发 adb 命令

    # 依次尝试：奖励/提示弹窗的“继续”（含升大本确认后那张“在您升级之前……”提示）
    DISMISS_TEMPLATES = ("popup_continue_btn", "upgrade_before_continue_btn")
    # 各种大弹窗（联赛提升、部落都城战报…）右上角都是同一个红色叉号
    CLOSE_BTN = "popup_close_red"
    CLOSE_WAIT = 10.0      # 点掉红叉后等多久再判断画面是否恢复
    # 新加入的部落第一次打开聊天会弹“聊天准则”，只有“我了解”这个绿色按钮
    CHAT_RULES_DIALOG = "chat_rules_dialog"
    CHAT_RULES_OK = "chat_rules_ok_btn"
    CHAT_RULES_COOLDOWN = 2.0

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._attempts = 0
        self._unknown_since: float | None = None
        self._restart_until = 0.0
        self._wake_at = 0.0
        self._chat_rules_at = 0.0

    def reset(self) -> None:
        self._attempts = 0
        self._unknown_since = None

    def on_enter(self, frame: np.ndarray) -> GameState | None:
        now = time.time()
        if now < self._restart_until:
            return None
        if self._dark_screen(frame, now):
            return None
        if self._league_loading(now):
            # 联赛点完“进攻”正在加载进战场：这时重启游戏等于白扔一次进攻，
            # 老老实实等到战斗画面上来（或联赛自己的等待窗口超时）
            self._unknown_since = None
            return None
        self._attempts += 1
        if self._accept_chat_rules(frame, now):
            return None
        for name in self.DISMISS_TEMPLATES:
            m = self.ctx.matcher.match(frame, name, threshold=0.85)
            if m:
                self.ctx.actions.tap(*m.center)
                self._unknown_since = None
                return None
        # 加载/动画中会连续出现 UNKNOWN；超过阈值说明游戏可能崩了/被切后台，重启它。
        # 但战斗已经落兵时不能重启——那会把整场战斗直接废掉，而一场最多 3 分钟，
        # 老老实实等它打完更划算
        in_battle = bool(self.ctx.flags.get("deployed"))
        limit = self.BATTLE_RESTART_AFTER if in_battle else self.RESTART_AFTER
        if self._unknown_since is None:
            self._unknown_since = now
        elif now - self._unknown_since >= limit:
            # 告警重启之前最后试一次点红叉：点掉了且画面恢复就不告警
            recovered, after = self._try_close(frame)
            if recovered:
                self._unknown_since = None
                return None
            self._dump_unknown(frame, after)
            logger.warning("连续 %.0f 秒未识别出游戏画面（%s），重启游戏",
                           now - self._unknown_since,
                           "战斗中，等战斗结束超时" if in_battle else "非战斗")
            self._restart_game()
            self._unknown_since = None
            self._restart_until = now + self.RESTART_WAIT
        return None

    def _dark_screen(self, frame: np.ndarray, now: float) -> bool:
        """整帧全黑说明设备熄屏/锁屏了：先唤醒解锁。

        这种时候所有模板都匹配不到，重启游戏也白搭（屏幕还是黑的），
        所以不能按普通 UNKNOWN 处理，唤醒后把计时清零重新等画面。
        """
        if frame is None or float(frame.mean()) >= self.BLACK_MEAN:
            return False
        self._unknown_since = None
        if now - self._wake_at >= self.WAKE_COOLDOWN:
            self._wake_at = now
            logger.warning("画面全黑（多半是熄屏/锁屏），唤醒设备继续识别")
            try:
                self.ctx.adb.wake()
            except Exception:
                logger.exception("唤醒设备失败")
        return True

    def _accept_chat_rules(self, frame: np.ndarray, now: float) -> bool:
        """新加入部落第一次开聊天会弹“聊天准则”，点“我了解”接受即可。

        这个弹窗盖住整个聊天面板，也没有红叉，认不出来会一直被当成 UNKNOWN。
        """
        if not self.ctx.matcher.match(frame, self.CHAT_RULES_DIALOG, threshold=0.85):
            return False
        if now - self._chat_rules_at < self.CHAT_RULES_COOLDOWN:
            return True
        btn = self.ctx.matcher.match(frame, self.CHAT_RULES_OK, threshold=0.85)
        if btn is None:
            return True
        self._chat_rules_at = now
        self._unknown_since = None
        logger.info("点击聊天准则弹窗的“我了解”")
        self.ctx.actions.tap(*btn.center)
        return True

    def _try_close(self, frame: np.ndarray
                   ) -> tuple[bool, np.ndarray | None]:
        """告警前先试试点掉弹窗右上角的红色叉号，等 10 秒看画面能不能认出来。

        这类弹窗内容五花八门（联赛等级提升、部落都城战报…），但关闭按钮
        都是同一个红色叉号。返回 (是否恢复, 等待后的新帧)：
        恢复时新帧为 None；没找到红叉时两张都空；点掉 10 秒后仍认不出来时
        把等待后的帧带回去，告警邮件里能和点击前的图一起发。
        """
        h, w = frame.shape[:2]
        m = (self.ctx.matcher.match(frame, self.CLOSE_BTN,
                                    roi=(0, 0, w, int(h * 0.2)), threshold=0.85)
             or self.ctx.matcher.match(frame, self.CLOSE_BTN, threshold=0.85))
        if not m:
            return False, None
        logger.warning("未识别画面上找到红色关闭按钮 %s（%.2f），点击后等 %.0f 秒再判断",
                       m.center, m.score, self.CLOSE_WAIT)
        self.ctx.actions.tap(*m.center)
        time.sleep(self.CLOSE_WAIT)
        latest = self.ctx.frames.get_latest()
        if latest is None:
            return False, None
        state = self.ctx.classifier.classify(latest).state
        logger.info("点掉红叉 %.0f 秒后画面识别为 %s", self.CLOSE_WAIT, state.name)
        if state in (GameState.UNKNOWN, GameState.POPUP):
            return False, latest
        return True, None

    def _league_loading(self, now: float) -> bool:
        """联赛刚点完“进攻”，正处在加载进战场的窗口里。"""
        flags = self.ctx.flags
        if not flags.get("league_attack_confirmed"):
            return False
        since = flags.get("league_army_since")
        return since is not None and now - since < self.LEAGUE_LOAD_GRACE

    def _dump_unknown(self, frame: np.ndarray,
                      after: np.ndarray | None = None) -> None:
        """把认不出来的画面存到 logs/，并邮件告警，方便事后查是什么页面。

        点过红叉的情况会存两张：点击前的弹窗画面和等待 10 秒后仍认不出的
        画面，两张都作为附件发出去。
        """
        stamp = time.strftime('%Y%m%d_%H%M%S')
        day = time.strftime('%Y%m%d')
        paths: list[Path] = []
        for tag, img in (("", frame), ("_after", after)):
            if img is None:
                continue
            path = Path("logs") / f"unknown_{day}/unknown_{stamp}{tag}.jpg"
            try:
                # cv2.imwrite 不会自己建目录，目录不存在时会静默返回 False，
                # 所以先建好 unknown_<日期>/，再检查写入结果
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), img):
                    logger.error("未识别画面写入失败：%s", path)
                    continue
                logger.warning("未识别画面已保存：%s", path)
                paths.append(path)
            except Exception:
                logger.exception("保存未识别画面失败")
        notifier = getattr(self.ctx, "notifier", None)
        if notifier is None:
            return
        account = getattr(self.ctx, "account_name", None) or "?"
        shots = "、".join(str(p) for p in paths) if paths else "（无）"
        notifier.send(
            "出现未识别画面",
            f"账号 {account} 连续未识别出游戏画面，已重启游戏。\n"
            f"截图：{shots}" + ("\n（两张为点击红叉前 / 点击后 10 秒）"
                               if len(paths) > 1 else ""),
            attachments=paths or None,
        )

    def _restart_game(self) -> None:
        pkg = self.ctx.config.device.game_package
        self.ctx.adb.force_stop_app(pkg)
        time.sleep(1.0)
        self.ctx.adb.launch_app(pkg)
