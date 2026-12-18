import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from bot.account_store import AccountStore
from bot.config import Config
from bot.device.adb_manager import AdbManager
from bot.device.coordinate import CoordinateMapper
from bot.device.fallback_capture import FallbackCapture
from bot.device.frame_buffer import FrameBuffer
from bot.device.scrcpy_session import ScrcpySession
from bot.device.touch_injector import ScrcpyTouch
from bot.features.attacker import Attacker
from bot.features.account_switcher import AccountSwitcher
from bot.features.clan_war import ClanWar
from bot.features.clan_war_league import ClanWarLeague
from bot.features.deployer import Deployer
from bot.features.finisher import Finisher
from bot.features.reward import RewardCollector
from bot.features.upgrader import Upgrader
from bot.notifier import EmailNotifier
from bot.run_log import append_round_log, start_run_log
from bot.safety.randomizer import SafeActions
from bot.safety.session_control import SessionControl
from bot.states.classifier import StateClassifier
from bot.states.base import GameState
from bot.states.fallback import FallbackHandler
from bot.states.navigator import Navigator
from bot.uploader import R2Uploader
from bot.vision.edge_detector import RedZoneEdgeDetector
from bot.vision.event_reward import pick_reward
from bot.vision.loot_meter import LootMeter
from bot.vision.ocr_engine import OcrEngine
from bot.vision.template_matcher import TemplateMatcher

logger = logging.getLogger(__name__)


def next_slot_delay(cfg, now: float | None = None) -> float:
    """距离下一个启动点还有多少秒。

    启动点从当天 0 点起每 interval_minutes 分钟一个，再整体后移
    “当天日期 % 10”分钟（day_offset），避免所有机器都在整点抢同一批对手。
    """
    now = time.time() if now is None else now
    lt = time.localtime(now)
    midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
    offset = (lt.tm_mday % 10) * 60 if cfg.day_offset else 0
    interval = cfg.interval_minutes * 60
    first = midnight + offset
    if now < first:
        return first - now
    steps = int((now - first) // interval) + 1
    return first + steps * interval - now


def _config_for_log(config: Config) -> Config:
    """日志用的配置副本：R2/邮箱凭证打码，日志文件里不落真实密钥。"""
    safe = copy.deepcopy(config)
    safe.r2.access_key = "***" if safe.r2.access_key else ""
    safe.r2.secret_key = "***" if safe.r2.secret_key else ""
    safe.email.auth_code = "***" if safe.email.auth_code else ""
    return safe


@dataclass
class GameContext:
    """贯穿各层的共享上下文。"""
    config: Config
    frames: FrameBuffer
    adb: AdbManager
    matcher: TemplateMatcher
    ocr: OcrEngine
    edge_detector: RedZoneEdgeDetector
    classifier: StateClassifier
    navigator: Navigator
    actions: SafeActions
    flags: dict[str, Any] = field(default_factory=dict)
    touch: ScrcpyTouch | None = None  # scrcpy 多点触控（双指缩放）
    store: AccountStore | None = None      # 账号状态存储（Redis）
    account_name: str | None = None        # 当前登录账号名
    session: Any = None                    # 当前会话控制（特性里提前收工用）
    notifier: Any = None                   # 异常告警（EmailNotifier）


class Orchestrator:
    """主调度器：装配各层，驱动 感知→分类→决策→执行 主循环。"""

    HOME_BTN = (64, 520)   # 搜索页左下角“回营”按钮（视频坐标）
    DESTROYED_BASE_TIP = "destroyed_base_dialog"  # “此战争基地已经被摧毁”确认弹窗
    DESTROYED_CONFIRM_BTN = "popup_confirm_btn"   # 该弹窗里的绿色“确定”按钮
    CONN_LOST_DIALOG = "connection_lost_dialog"   # “连接中断”弹窗
    CONN_RETRY_BTN = "connection_retry_btn"       # 弹窗里的“重试”
    HERO_HINT_BUBBLE = "hero_hint_bubble"         # 英雄引导对话气泡
    CONN_RETRY_LIMIT = 3          # 连续点“重试”这么多次仍连不上，就强杀重进游戏
    CONN_RETRY_COOLDOWN = 6.0     # 两次点“重试”的最小间隔（留时间重连）
    UNKNOWN_WARN_INTERVAL = 10.0  # 画面持续无法识别时，每隔这么久打一条 warning
    IDLE_CHECK_INTERVAL = 900.0   # 等待下一轮期间，检查建筑完工的间隔（秒）
    LOOT_FULL_WAR_WAIT = 120.0    # 资源满了但还有联赛/部落战要打时，最多为它们等多久
    IDLE_WORKER_SWEEP = 60.0      # 切号前发现有空闲工人时，检查升级的时长上限（秒）
    LOADING_BRIGHTNESS = 235.0    # 加载页接近纯白：灰度均值高于该值视为加载中
    LOADING_TIMEOUT = 600.0       # 加载卡住超过该时长（秒）就重启游戏（联赛点进攻到进战场要留足 10 分钟）
    FRAME_MAX_AGE = 3.0           # 视频帧超过这么久没更新就当作流断了，改用 adb 截图
    EVENT_OCR_INTERVAL = 1.5      # 活动奖励弹窗的 OCR 兜底，至少隔这么久才跑一次

    # ---- 开部落战 ----
    WAR_ENDED_BADGE = "war_ended_badge"        # 主村庄左下角战争按钮上的“已结束”
    WAR_START_BTN = "war_start_btn"            # 战争结算页右下角“发起战争！”
    WAR_START_CONFIRM_BTN = "war_start_confirm_btn"  # 确认弹窗里的“发起战争！”
    WAR_APPLY_BTN = "war_apply_btn"            # 确认弹窗左边的“发送对战报名”
    WAR_APPLY_CONFIRM_TIP = "war_apply_confirm_tip"  # “发送对战报名至部落聊天？”
    WAR_APPLY_THUMB = "war_apply_thumb"        # 聊天报名消息上的绿色大拇指（未报名）
    WAR_APPLY_THUMB_DONE = "war_apply_thumb_done"  # 已报名时的大拇指（弹起状态）
    CHAT_CLOSE_BTN = "chat_close_btn"          # 地球上面的橙色“<”：关闭部落聊天
    WAR_ROSTER_PANEL = "war_roster_panel"      # “选择参战人员”面板标题
    WAR_START_PANEL_BTN = "war_start_panel_btn"  # 参战人员面板右下角“发起战争！”
    WAR_ENDED_POPUP = "league_war_ended"       # 进战争页时弹的“战争已结束”
    CONFIRM_OK_BTN = "popup_confirm_btn"       # 弹窗里的绿色“确定”
    CLAN_ENTRY_BTN = "main_village_clan_btn"   # 主村庄左下角“部落”按钮
    ON_VILLAGE_BTN = "main_village_attack_btn"  # 主村庄左下角“进攻”按钮（判是否在村庄）
    WAR_START_WAIT = 120.0        # 单个账号开战流程最长跑多久（秒）
    WAR_START_IDLE = 20.0         # 开战流程这么久都没找到一个能点的按钮就放弃（比如战争还在打）
    WAR_START_STEP_GAP = 2.0      # 开战流程里两次点击的最小间隔（等页面切换）

    def __init__(self, config: Config) -> None:
        level = logging.DEBUG if config.debug else config.log_level
        logging.basicConfig(level=level,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        if not config.debug:
            # wetest.scrcpy 库自建 logger 并固定为 DEBUG，会绕过根 logger 的级别，
            # 逐帧打印“Parsed image size”。run 模式下抬到 WARNING 静音掉。
            scrcpy_logger = logging.getLogger("wetest.scrcpy")
            scrcpy_logger.setLevel(logging.WARNING)
            for h in scrcpy_logger.handlers:
                h.setLevel(logging.WARNING)
        self.config = config
        self.run_log_path = start_run_log(level)
        logger.info("本次运行日志：%s", self.run_log_path)
        logger.debug("配置：%r", _config_for_log(config))
        self._last_state = None
        self._last_state_log_at = 0.0
        self._unknown_since: float | None = None
        self._unknown_warn_at = 0.0
        self._war_check_at = 0.0
        self._startup_checked = False   # 启动时“游戏已在前台要不要重启”只判一次

        frames = FrameBuffer(config.device.frame_buffer_size)
        adb = AdbManager(config.device.serial)
        self.mapper = CoordinateMapper.from_device_size(adb.screen_size(),
                                                        config.device.scrcpy_max_size)
        mapper = self.mapper
        matcher = TemplateMatcher(config.templates_dir)
        ocr = OcrEngine()
        classifier = StateClassifier(matcher, config.safety.confirm_frames)
        actions = SafeActions(adb, mapper, config.safety.click_jitter_px,
                              config.safety.action_delay_range)

        self.ctx = GameContext(
            config=config, frames=frames, adb=adb, matcher=matcher, ocr=ocr,
            edge_detector=RedZoneEdgeDetector(), classifier=classifier,
            navigator=Navigator(), actions=actions,
            store=AccountStore(config.redis),
        )
        self.notifier = EmailNotifier(config.email)
        self.ctx.notifier = self.notifier
        self.loot_meter = LootMeter()

        self.scrcpy = ScrcpySession(config.device.serial,
                                    config.device.scrcpy_max_size,
                                    config.device.scrcpy_bit_rate, frames)
        self.fallback_capture = FallbackCapture(adb)
        self.fallback_handler = FallbackHandler(self.ctx)
        self.session = SessionControl(config.safety.max_attacks_per_session)
        self.ctx.session = self.session
        self.reward = RewardCollector(self.ctx)
        self.switcher = AccountSwitcher(self.ctx, self._grab_frame, self.reward)
        self.uploader = R2Uploader(config.r2)

        # 奖励优先：宝箱/胜利之星弹窗可能盖在任何画面上，先收掉再做别的
        self.upgrader = Upgrader(self.ctx)
        self.clan_war = ClanWar(self.ctx)
        self.league = ClanWarLeague(self.ctx)
        # 部落联赛/部落战在升级/常规进攻之前：开启时从主村庄优先走战争流程
        self.features = [self.reward, self.league, self.clan_war, self.upgrader,
                         Attacker(self.ctx), Deployer(self.ctx),
                         Finisher(self.ctx)]

        self._debug_dir = self._make_debug_dir() if config.debug else None
        self._debug_seq = 0
        self._debug_saved_at = 0.0

    @staticmethod
    def _make_debug_dir() -> Path:
        path = Path("screenshots/debug") / time.strftime("%Y%m%d_%H%M%S")
        path.mkdir(parents=True, exist_ok=True)
        logger.info("debug 模式：画面存到 %s", path)
        return path

    def _grab_frame(self):
        # 视频流断掉后缓冲里会一直留着最后一帧（画面已经不动了），
        # 这时必须退回 adb 截图，否则会一直对着冻结画面做判断
        if (self.ctx.frames.get_latest() is None
                or self.ctx.frames.age > self.FRAME_MAX_AGE):
            shot = self._to_video_space(self.fallback_capture.capture())
            if shot is not None:
                return shot
        return self.ctx.frames.get_latest()

    def _to_video_space(self, frame):
        """adb 截图是设备原始分辨率（如 1600×720），先缩到视频帧空间再识别。

        模板都是按 1280×576 视频帧裁的，尺寸不一致时匹配分数会掉到 0.3 以下，
        而“连接中断”这类弹窗恰恰容易在视频流卡住、退回 adb 截图时出现。
        """
        size = getattr(self.mapper, "video_size", None)
        if frame is None or not size:
            return frame
        w, h = size
        if frame.shape[1] == w and frame.shape[0] == h:
            return frame
        return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

    def run(self) -> None:
        logger.info("Orchestrator starting")
        try:
            self.scrcpy.start()
            self._sync_coordinate_space(self.scrcpy.wait_first_frame(timeout=30))
            self.ctx.touch = ScrcpyTouch(self.ctx.adb.device.serial)
        except Exception:
            logger.exception("scrcpy 启动失败，将回退到 adb screencap")
        try:
            self._run_rounds()
        finally:
            self.scrcpy.stop()
        logger.info("Session finished")

    def _run_rounds(self) -> None:
        """反复跑整轮：第一次立即开始，之后每到启动点开新一轮。

        跑到启动点时如果还在跑，就让当前轮跑完，不中途重启。
        """
        while True:
            round_start = time.time()
            self.ctx.adb.wake()
            if self._ensure_game_running():
                self._maybe_start_war()
                last = self._run_accounts()
                self._maintain_finished_accounts()
            else:
                logger.error("多次尝试仍无法启动游戏，本轮跳过")
                last = None
            self._release_device(last)
            accounts = self.config.accounts
            append_round_log(round_start, time.time(),
                             len(accounts.names) if accounts.enabled
                             and accounts.names else 1, last)
            if not self.config.schedule.enabled:
                return
            self._wait_next_round()

    def _wait_next_round(self) -> None:
        """等下一个启动点。等待期切成小段，每段结束检查一次 Redis 里的建筑完工。

        一轮间隔动辄一两个小时，建筑早就升级完了，工人却一直空着；
        所以在等待中插入完工检查，有建筑好了就进游戏把工人用掉。
        """
        while True:
            delay = next_slot_delay(self.config.schedule)
            if delay <= 1.0:
                return
            chunk = min(delay, self.IDLE_CHECK_INTERVAL)
            slot = time.time() + delay
            logger.info("本轮结束，等待 %.0f 分钟后启动下一轮（%s）", delay / 60,
                        time.strftime("%H:%M", time.localtime(slot)))
            time.sleep(chunk)
            if chunk >= delay:
                return
            self._upgrade_finished_accounts()
            if time.time() >= slot:
                # 空闲检查跑过了启动点：立刻开跑，别等下一个点把这轮整轮跳过
                logger.info("空闲检查超过启动点，立即开始本轮")
                return

    def _upgrade_finished_accounts(self) -> None:
        """空闲期检查：Redis 里有建筑完工的账号，进游戏把空出来的工人用掉。"""
        accounts = self.config.accounts
        store = self.ctx.store
        if store is None or not accounts.enabled or not accounts.names:
            return
        finished = [n for n in accounts.names if store.finished_buildings(n)]
        if not finished:
            logger.debug("空闲检查：暂无建筑完工")
            return
        logger.info("空闲检查：%s 有建筑完工，进入游戏升级", "、".join(finished))
        if not self._ensure_game_running():
            logger.warning("空闲检查：游戏启动失败，等下一轮再试")
            return
        for name in finished:
            self._process_account(name, (0, 0), upgrade_only=True)
        self._release_device(reason="空闲检查结束")

    def _release_device(self, current: str | None = None,
                        reason: str = "本轮结束") -> None:
        """本轮收工：先补截当天还没截的监控图，再退出游戏并锁屏。"""
        self._capture_monitor_pending(current)
        pkg = self.config.device.game_package
        logger.info("%s，退出游戏并锁屏", reason)
        try:
            self.ctx.adb.force_stop_app(pkg)
            time.sleep(1.0)
            self.ctx.adb.sleep()
        except Exception:
            logger.exception("退出游戏/锁屏失败")

    def _ensure_game_running(self, timeout: float = 60.0) -> bool:
        """确保游戏在前台并已加载；未启动则拉起，加载失败则强杀重试。

        程序启动时如果游戏已经在前台，按 device.restart_on_start 决定要不要先
        强杀重进一次：上一轮可能停在战斗页/弹窗上，重启能回到干净的主村庄。
        """
        pkg = self.config.device.game_package
        if not self._startup_checked:
            self._startup_checked = True
            if (self.config.device.restart_on_start
                    and self.ctx.adb.current_package() == pkg):
                logger.info("启动时游戏已在前台，按配置强制重启一次")
                self.ctx.adb.force_stop_app(pkg)
                time.sleep(2.0)
        for attempt in range(3):
            self.ctx.adb.wake()
            current = self.ctx.adb.current_package()
            if current == pkg:
                logger.info("游戏已在前台")
            else:
                logger.info("游戏未在前台（当前 %s），启动 %s（第 %d 次）",
                            current, pkg, attempt + 1)
                self.ctx.adb.launch_app(pkg)
            if self._wait_game_ready(timeout):
                return True
            logger.warning("游戏未在 %.0f 秒内就绪，强制重启重试", timeout)
            self.ctx.adb.force_stop_app(pkg)
            time.sleep(2.0)
        return False

    def _wait_game_ready(self, timeout: float) -> bool:
        """等待画面落到某个可识别状态；顺带关掉“欢迎回来”弹窗。

        系统弹窗（如 ColorOS 的系统更新提示）会把游戏画面盖住：截图仍是游戏，
        但点击全被吞掉。所以前台包名不是游戏时先按返回键关掉它。
        """
        pkg = self.config.device.game_package
        deadline = time.time() + timeout
        while time.time() < deadline:
            current = self.ctx.adb.current_package()
            if current is not None and current != pkg:
                logger.warning("前台不是游戏（%s），尝试关掉系统弹窗", current)
                frame = self._grab_frame()
                m = (self.ctx.matcher.match(frame, "ota_later_btn", threshold=0.85)
                     if frame is not None else None)
                if m:
                    logger.info("点击系统更新弹窗的“稍后提醒”")
                    self.ctx.actions.tap(*m.center)
                    time.sleep(1.5)
                    continue
                self.ctx.adb.key_back()
                time.sleep(1.5)
                if self.ctx.adb.current_package() != pkg:
                    self.ctx.adb.launch_app(pkg)
                    time.sleep(3.0)
                continue
            frame = self._grab_frame()
            if frame is None:
                time.sleep(1.0)
                continue
            state = self.ctx.classifier.classify(frame).state
            if state.name not in ("UNKNOWN", "POPUP"):
                logger.info("游戏已就绪，状态 %s", state.name)
                return True
            m = self.ctx.matcher.match(frame, "welcome_continue_btn",
                                       threshold=0.90)
            if m:
                logger.info("关闭“欢迎回来”弹窗")
                self.ctx.actions.tap(*m.center)
                time.sleep(1.0)
                continue
            time.sleep(1.0)
        return False

    def _run_accounts(self) -> str | None:
        """多账号轮换：每个号都切过去读一次真实状态，再决定是否进攻。

        不再根据 Redis 里的历史状态提前跳过账号——那会导致资源状态长期不更新；
        每次都切换一次，靠 _loot_full/_record_account_state 用实时画面刷新数据。

        返回最后停在哪个账号上（本轮收工截图时不用再切一次）。
        """
        accounts = self.config.accounts
        names: list[str | None] = [None]
        if accounts.enabled and accounts.names:
            names = list(accounts.names)

        for name in names:
            self._process_account(name, self._session_attacks())
        return next((n for n in reversed(names) if n), None)

    # ---- 开部落战：上一场结束后用有权限的账号发起新一场 ----

    def _maybe_start_war(self) -> None:
        """本轮开始时看一眼能不能开部落战，能开就切到有权限的账号开战。

        判断只看主村庄左下角那个战争按钮有没有显示“已结束”（上一场打完了，
        可以开新一场）。按钮上的红色数字跟开战无关，那是“这个号能不能攻击”，
        由部落战特性自己判断。
        """
        cfg = self.config.war_start
        if not cfg.enabled or not cfg.accounts:
            return
        now = time.time()
        if now - self._war_check_at < cfg.interval_minutes * 60:
            return
        frame = self._grab_frame()
        if frame is None:
            return
        # 阈值 0.78：切到别的账号后进村子，这枚按钮的底图/高亮会变，
        # 实测同一个“已结束”只有 0.84~0.85，卡 0.85 会时灵时不灵
        if not self.ctx.matcher.match(frame, self.WAR_ENDED_BADGE, threshold=0.78):
            # 没有“已结束”：这一轮不用折腾（也不记时间）
            return
        self._war_check_at = now
        logger.info("开部落战：左下角战争按钮显示“已结束”，可以开新一场")
        for name in cfg.accounts:
            if self._start_war_with(name):
                return
        logger.warning("开部落战：%s 都没能发起战争，下一轮再试",
                       "、".join(cfg.accounts))

    def _start_war_with(self, name: str) -> bool:
        """切到有开战权限的账号，走完整开战流程（发报名 → 聊天点赞 → 发起战争）。"""
        logger.info("开部落战：切换到有开战权限的账号 %s", name)
        if self.switcher.switch_to(name) is None:
            logger.warning("开部落战：切换到账号 %s 失败，换下一个账号", name)
            return False
        self.ctx.account_name = name
        self.ctx.flags.clear()
        if self._run_war_start(name):
            return True
        # 这个号没能开战（权限不够/页面不一样）：退回村庄，换下一个账号
        self._back_to_village()
        return False

    def _run_war_start(self, name: str) -> bool:
        """开战流程：已结束 → 发起战争 → 发送对战报名 → 聊天点赞 → 关聊天 → 发起战争 → 选人确认。

        1. 主村庄点“已结束”战争按钮，进战争结算页；
        2. 结算页点右下角“发起战争！”弹出“部落对战”确认框；
        3. 点左边的“发送对战报名”，弹“发送对战报名至部落聊天？”，点“确定”；
        4. 游戏自动打开部落聊天，点报名消息上的绿色大拇指（自己报名参战）；
        5. 点地球上面的橙色“<”把聊天关掉；
        6. 再点确认框右边的“发起战争！”，弹出“选择参战人员”；
        7. 点面板右下角“发起战争！”正式开战。
        """
        flags = self.ctx.flags
        deadline = time.time() + self.WAR_START_WAIT
        last_tap = 0.0
        idle_since = time.time()
        while time.time() < deadline:
            frame = self._grab_frame()
            if frame is None:
                time.sleep(1.0)
                continue
            now = time.time()
            if now - last_tap < self.WAR_START_STEP_GAP:
                time.sleep(0.5)
                continue
            # 一直没找到能点的按钮（战争还在打、或者这个号没权限）：早点收工别耗着
            if now - idle_since > self.WAR_START_IDLE:
                logger.info("开部落战：%.0f 秒内没找到可点的开战按钮，这个号跳过"
                            "（已结束=%.2f 发起战争=%.2f 报名框=%.2f）",
                            self.WAR_START_IDLE,
                            self._tpl_score(frame, self.WAR_ENDED_BADGE),
                            self._tpl_score(frame, self.WAR_START_BTN),
                            self._tpl_score(frame, self.WAR_START_CONFIRM_BTN))
                return False
            m = self.ctx.matcher

            # 参战人员面板：点右下角“发起战争！”正式开战
            if m.match(frame, self.WAR_ROSTER_PANEL, threshold=0.85):
                btn = m.match(frame, self.WAR_START_PANEL_BTN, threshold=0.85)
                if btn is None:
                    time.sleep(1.0)
                    continue
                logger.info("开部落战：参战人员面板点“发起战争！”")
                self.ctx.actions.tap(*btn.center)
                last_tap = idle_since = now
                if self._wait_roster_closed():
                    logger.info("开部落战：账号 %s 已发起战争，返回村庄", name)
                    self._back_to_village()
                    return True
                logger.warning("开部落战：点了“发起战争！”但参战面板没关，可能没开成")
                return False

            # “发送对战报名至部落聊天？”：点绿色“确定”
            if m.match(frame, self.WAR_APPLY_CONFIRM_TIP, threshold=0.85):
                ok = m.match(frame, self.CONFIRM_OK_BTN, threshold=0.90)
                if ok:
                    logger.info("开部落战：确认“发送对战报名”")
                    self.ctx.actions.tap(*ok.center)
                    last_tap = idle_since = now
                    flags["war_start_applied_at"] = now
                continue

            # 部落聊天打开着：先看自己报名没有，报完就点橙色“<”关掉聊天
            if m.match(frame, self.CHAT_CLOSE_BTN, threshold=0.85):
                if m.match(frame, self.WAR_APPLY_THUMB_DONE, threshold=0.85):
                    if not flags.get("war_start_voted"):
                        logger.info("开部落战：已经报过名了，不再点大拇指")
                        flags["war_start_voted"] = True
                    close = m.match(frame, self.CHAT_CLOSE_BTN, threshold=0.85)
                    logger.info("开部落战：关闭部落聊天")
                    self.ctx.actions.tap(*close.center)
                    last_tap = idle_since = now
                    flags["war_start_chat_closed"] = True
                    continue
                thumb = m.match(frame, self.WAR_APPLY_THUMB, threshold=0.85)
                if thumb and now - flags.get("war_start_thumb_at", 0.0) > 5.0:
                    # 大拇指是“报名/取消报名”的开关，点第二次会退出报名，
                    # 所以画面还没刷新时（5 秒内）不再重复点
                    logger.info("开部落战：点聊天里报名消息的绿色大拇指")
                    self.ctx.actions.tap(*thumb.center)
                    flags["war_start_thumb_at"] = now
                    last_tap = idle_since = now
                    continue
                # 聊天里还没有报名消息：等它刷出来，等太久就先关掉聊天
                if now - flags.get("war_start_applied_at", now) > 8.0:
                    close = m.match(frame, self.CHAT_CLOSE_BTN, threshold=0.85)
                    logger.info("开部落战：聊天里没找到报名消息，先关掉聊天")
                    self.ctx.actions.tap(*close.center)
                    last_tap = idle_since = now
                    flags["war_start_chat_closed"] = True
                time.sleep(1.0)
                continue

            # “部落对战”确认框：没发报名先发报名；报完名再点“发起战争！”
            dialog = m.match(frame, self.WAR_START_CONFIRM_BTN, threshold=0.85)
            if dialog:
                if not flags.get("war_start_applied"):
                    # 有戏时“发送对战报名”是亮橙色；已经发过会变灰（阈值降到 0.75 才认得出）
                    apply_btn = m.match(frame, self.WAR_APPLY_BTN, threshold=0.85)
                    if apply_btn:
                        logger.info("开部落战：点“发送对战报名”")
                        self.ctx.actions.tap(*apply_btn.center)
                        last_tap = idle_since = now
                        flags["war_start_applied"] = True
                        flags["war_start_applied_at"] = now
                        continue
                    if m.match(frame, self.WAR_APPLY_BTN, threshold=0.75):
                        logger.info("开部落战：报名已经发过了，直接去聊天里报名")
                        flags["war_start_applied"] = True
                        flags["war_start_applied_at"] = now
                        continue
                    time.sleep(1.0)
                    continue
                if not flags.get("war_start_voted"):
                    # 报名之后聊天没自动弹出来：等几秒，还没有就点“部落”按钮叫出来
                    entry = m.match(frame, self.CLAN_ENTRY_BTN, threshold=0.75)
                    waited = now - flags.get("war_start_applied_at", now)
                    if (entry and waited > 5.0
                            and now - flags.get("war_start_chat_try", 0.0) > 5.0):
                        logger.info("开部落战：点“部落”按钮打开聊天去报名")
                        flags["war_start_chat_try"] = now
                        self.ctx.actions.tap(*entry.center)
                        last_tap = idle_since = now
                    time.sleep(1.0)
                    continue
                logger.info("开部落战：点确认框右边“发起战争！”选择参战人员")
                self.ctx.actions.tap(*dialog.center)
                last_tap = idle_since = now
                continue

            # 进战争页时可能先弹“战争已结束”，点绿色“确定”关掉再继续
            if m.match(frame, self.WAR_ENDED_POPUP, threshold=0.85):
                ok = m.match(frame, self.CONFIRM_OK_BTN, threshold=0.90)
                if ok:
                    logger.info("开部落战：关掉“战争已结束”弹窗")
                    self.ctx.actions.tap(*ok.center)
                    last_tap = idle_since = now
                time.sleep(1.0)
                continue

            # 战争结算页：点右下角“发起战争！”
            btn = m.match(frame, self.WAR_START_BTN, threshold=0.80)
            if btn:
                logger.info("开部落战：战争结算页点“发起战争！”")
                self.ctx.actions.tap(*btn.center)
                last_tap = idle_since = now
                continue

            # 主村庄：点“已结束”战争按钮进战争页
            badge = m.match(frame, self.WAR_ENDED_BADGE, threshold=0.78)
            if badge:
                logger.info("开部落战：点击主村庄“已结束”战争按钮")
                self.ctx.actions.tap(*badge.center)
                last_tap = idle_since = now
                time.sleep(2.0)
                continue
            time.sleep(1.0)
        logger.warning("开部落战：账号 %s 在 %.0f 秒内没能发起战争", name,
                       self.WAR_START_WAIT)
        return False

    def _tpl_score(self, frame, name: str) -> float:
        """某个模板在当前画面的最高匹配分（诊断日志用）。"""
        m = self.ctx.matcher.match(frame, name, threshold=0.0)
        return m.score if m else 0.0

    def _wait_roster_closed(self, timeout: float = 15.0) -> bool:
        """等“选择参战人员”面板消失，确认战争真的开起来了。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame = self._grab_frame()
            if frame is None:
                time.sleep(1.0)
                continue
            if not self.ctx.matcher.match(frame, self.WAR_ROSTER_PANEL,
                                          threshold=0.85):
                return True
            time.sleep(1.0)
        return False

    def _back_to_village(self, tries: int = 4) -> bool:
        """按返回键退回主村庄，用“进攻”按钮判村庄。

        分类器要连续帧确认，单帧常给 UNKNOWN；在这里按它判断会多按一次返回键，
        主村庄就会弹出“确定退出游戏”。
        """
        for _ in range(tries):
            frame = self._grab_frame()
            if frame is None:
                time.sleep(1.0)
                continue
            if self._on_village(frame):
                return True
            self.ctx.adb.key_back()
            time.sleep(2.0)
        return False

    def _on_village(self, frame) -> bool:
        """是否在主村庄：左下角“进攻”按钮（村庄里最稳的锚点）。"""
        return bool(self.ctx.matcher.match(frame, self.ON_VILLAGE_BTN,
                                           threshold=0.85))

    def _process_account(self, name: str | None, attacks: tuple[int, int],
                         upgrade_only: bool = False) -> None:
        """切到账号（若指定）、跑指定场次、记录状态。

        upgrade_only=True 时不进攻，只把空出来的工人用掉（空闲期完工检查用）。
        """
        if name:
            th = self.switcher.switch_to(name)
            if th:
                self.config.attack.town_hall_level = th
                self.ctx.store.set_th(name, th)
                logger.info("账号 %s：大本营 %d 级，战利品门槛 金币=%d 圣水=%d",
                            name, th, self.config.attack.gold_threshold,
                            self.config.attack.elixir_threshold)
            else:
                # 切号失败时不能在原账号上继续，否则门槛/战绩都会算错
                logger.warning("切换账号 %s 失败，跳过本账号", name)
                return
            self.ctx.account_name = name
            self.ctx.flags.clear()
            # 每次切号后都主动读一次在建建筑：资源已满时主循环会提前返回，
            # 不在这里读就会一直沿用上一轮的陈旧数据
            workers = self.upgrader.refresh_building_state()
            # 切号后已回到主村庄，顺手把今天的监控图截了。
            # 相比收工前集中切号补截，这里账号本来就在前台，时机更稳、不会漏。
            self._capture_monitor(name)
            # 资源满了又闲着工人：先把资源砸进城墙，别让这个号干等
            self._dump_walls_if_needed(name, workers)

        self.session = SessionControl((0, 0) if upgrade_only else attacks)
        self.ctx.session = self.session
        if upgrade_only:
            logger.info("账号 %s 有建筑完工，本次只做升级",
                        name or "当前账号")
        else:
            logger.info("开始账号 %s 的进攻轮次（本账号 %d 场）",
                        name or "当前账号", self.session.max_attacks)
        self._run_session()

        if upgrade_only or self.ctx.flags.get("loot_full_stop"):
            # 资源满了不能进攻，但正该把资源花在升级上，否则这个账号永远不升级；
            # 空闲期进来是因为有工人空出来了，同样直接升级
            self._upgrade_sweep()
            if (self.ctx.flags.get("upgrade_exhausted")
                    or self.ctx.flags.get("upgrade_nobusy_at")):
                logger.info("账号 %s 资源已满且没有可升级的建筑，切换下一个账号",
                            name or "当前账号")
        elif self._has_idle_worker(name):
            # 切走前发现 Redis 里在建数少于工人数：只检查一次，限时，别为几个
            # 空闲工人把整轮卡住
            logger.info("账号 %s 有空闲工人，切换下一个账号前检查一次升级（最多 %.0f 秒）",
                        name or "当前账号", self.IDLE_WORKER_SWEEP)
            self._upgrade_sweep(self.IDLE_WORKER_SWEEP)

        if name and self.ctx.store is not None:
            self._record_account_state(name)

    def _dump_walls_if_needed(self, name: str,
                              workers: tuple[int, int] | None) -> None:
        """切号进来资源就满了、还有空闲工人：把资源砸进城墙，每个账号每天一次。

        资源满了主循环会直接跳过进攻，不先花掉就只能干等；城墙不占工人、
        随时可升，正好当“资源回收站”。只在资源满时做，避免正常运营乱升墙。
        """
        cfg = self.config.upgrade
        store = self.ctx.store
        if not (cfg.enabled and cfg.wall_dump_enabled):
            return
        day = time.strftime("%Y-%m-%d")
        if store is not None and store.wall_done(day, name):
            logger.debug("账号 %s 今天已经清过城墙资源了", name)
            return
        if not workers:
            logger.info("账号 %s 工人数没读到，跳过城墙清资源", name)
            return
        if workers[0] <= 0:
            logger.info("账号 %s 没有空闲工人（%d/%d），跳过城墙清资源",
                        name, workers[0], workers[1])
            return
        frame = self._grab_frame()
        if frame is None:
            return
        ratio = self.config.accounts.loot_full_ratio
        if not self.loot_meter.is_full(frame, ratio):
            return
        gold, elixir = self.loot_meter.ratios(frame)
        logger.info("账号 %s 资源已满（金币 %.0f%% / 圣水 %.0f%%）且有 %d 个空闲工人，"
                    "开始升级城墙清资源", name, gold * 100, elixir * 100, workers[0])
        self.ctx.flags["upgrade_wall_dump"] = True
        self.ctx.flags.pop("upgrade_wall_dump_done", None)
        self._upgrade_sweep(cfg.wall_dump_seconds, wall_dump=True)
        self.ctx.flags.pop("upgrade_wall_dump", None)
        if store is not None:
            store.mark_wall_done(day, name)

    def _monitor_slot(self) -> tuple[int, int] | None:
        """当前该截哪个时段：返回 (时段序号, 时段小时)，第一个时段还没到返回 None。

        只要求“过了某个时点”，不限制窗口宽度：启动点有偏移、一轮跑超时都可能
        错过，放宽后只要还在跑就能补上当前时段的图。每个账号每个时段只截一次
        （靠 monitor_done 按时段去重）。
        """
        now = time.localtime()
        minutes = now.tm_hour * 60 + now.tm_min
        hours = self.config.monitor.hours
        passed = [i for i, h in enumerate(hours) if minutes >= h * 60]
        if not passed:
            return None
        idx = max(passed)
        return idx, hours[idx]

    def _capture_monitor_pending(self, current: str | None = None) -> None:
        """本轮收工前，把当前时段还没截过的账号逐个补截。

        刚跑完的账号（current）还在前台，直接截；其它账号切过去再截。
        """
        cfg = self.config.monitor
        accounts = self.config.accounts
        if not cfg.enabled or not accounts.enabled or not accounts.names:
            return
        slot = self._monitor_slot()
        if slot is None:
            return
        store = self.ctx.store
        day = time.strftime("%Y-%m-%d")
        pending = [n for n in accounts.names
                   if store is None or not store.monitor_done(day, n, slot[0])]
        if not pending:
            logger.debug("这个时段的监控截图都截过了")
            return
        logger.info("本轮结束前补截监控图：%s", "、".join(pending))
        for name in pending:
            if name != current:
                if not self.switcher.switch_to(name):
                    logger.warning("切换到账号 %s 失败，跳过监控截图", name)
                    continue
                self.ctx.account_name = name
                self.ctx.flags.clear()
            self._capture_monitor(name)

    def _capture_monitor(self, name: str) -> None:
        """给账号截两张图并上传，每天按 monitor.hours 的时点各截一次（默认 3 次）。

        1. main-village-{时}.png：主村庄画面（不打开建筑列表）
        2. building-{时}.png    ：打开建筑列表后的画面

        不按“整点那一轮”判断：启动点本身有偏移（day_offset），上一轮跑超时还会
        整个跳过某个启动点。只要当前时段还没给这个账号截过就补截，文件名带上
        时段小时（如 main-village-12.png），三个时段的图互不覆盖。
        """
        if not self.config.monitor.enabled:
            return
        slot = self._monitor_slot()
        if slot is None:
            return
        idx, hour = slot
        day = time.strftime("%Y-%m-%d")
        store = self.ctx.store
        if store is not None and store.monitor_done(day, name, idx):
            logger.debug("账号 %s 今天 %d 点的监控截图已截过", name, hour)
            return
        # suffix = f"-{hour:02d}"
        suffix = ''
        self._save_monitor_shot(name, f"main-village{suffix}", self._grab_frame())
        frame = self.upgrader.open_building_list()
        if frame is None:
            logger.warning("账号 %s 建筑列表没打开，跳过 building 截图", name)
        else:
            try:
                self._save_monitor_shot(name, f"building{suffix}", frame)
            finally:
                self.upgrader.close_building_list()
        if store is not None:
            store.mark_monitor_done(day, name, idx)

    def _save_monitor_shot(self, name: str, filename: str, frame) -> None:
        """截一张原生分辨率图、打时间戳，存本地并上传到 {账号}/{文件名}.png。"""
        if frame is None:
            logger.warning("账号 %s 的 %s 截图失败：没有画面", name, filename)
            return
        # 用设备原生截图取图：视频流偶发会有一块没刷新的旧画面，分辨率也更低
        try:
            raw = np.array(self.ctx.adb.device.screenshot())
            shot = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
        except Exception:
            logger.warning("账号 %s 原生截图失败，退回视频帧", name)
            shot = frame
        self._stamp_time(shot)
        output_dir = Path(self.config.monitor.output_dir) / name
        output_dir.mkdir(parents=True, exist_ok=True)
        shot_path = output_dir / f"{filename}.png"
        cv2.imwrite(str(shot_path), shot)
        logger.info("账号 %s 监控截图已保存：%s", name, shot_path)
        self.uploader.upload(shot_path, f"{name}/{filename}.png")

    @staticmethod
    def _stamp_time(img: np.ndarray) -> None:
        """在截图底部打上截图时间（配黑底，压在草地/建筑上也看得清）。

        放画面偏左中位置：左下角是“战斗”按钮、右下角是建筑列表，都会挡住文字。
        """
        text = time.strftime("%Y-%m-%d %H:%M:%S")
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
        (w, h), base = cv2.getTextSize(text, font, scale, thick)
        x = int(img.shape[1] * 0.35) - w // 2
        y = img.shape[0] - 24
        cv2.rectangle(img, (x - 12, y - h - 10), (x + w + 12, y + base + 4),
                      (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thick,
                    cv2.LINE_AA)

    def _upgrade_sweep(self, seconds: float = 180.0,
                       wall_dump: bool = False) -> None:
        """跑升级流程，直到没得升/没空闲工人或超时。

        wall_dump=True 时是城墙清资源模式：只升城墙，结束条件换成
        “金币和圣水都不够升一段”（由 Upgrader 置 upgrade_wall_dump_done）。
        """
        if not self.config.upgrade.enabled:
            return
        logger.info("转入%s流程（最多 %.0f 秒）",
                    "城墙清资源" if wall_dump else "升级", seconds)
        deadline = time.time() + seconds
        last_state, stuck_since = None, 0.0
        while time.time() < deadline:
            flags = self.ctx.flags
            if wall_dump:
                if flags.get("upgrade_wall_dump_done"):
                    logger.info("城墙清资源已收尾：金币和圣水都升不动了")
                    return
            elif flags.get("upgrade_exhausted") or flags.get("upgrade_nobusy_at"):
                logger.info("升级已收尾：%s", "无可升级建筑"
                            if flags.get("upgrade_exhausted") else "没有空闲工人")
                return
            frame = self.ctx.frames.get_latest()
            if frame is not None:
                state = self.ctx.classifier.classify(frame).state
                if state != last_state:
                    logger.info("升级流程状态：%s → %s",
                                getattr(last_state, "name", "-"), state.name)
                    last_state = state
                if state in (GameState.MAIN_VILLAGE, GameState.BUILDER_MENU,
                             GameState.BUILDING_PANEL):
                    stuck_since = 0.0
                else:
                    # 新建建筑行点下去会进放置模式，这里兜底退出，别干等
                    stuck_since = stuck_since or time.time()
                    if time.time() - stuck_since > 3.0:
                        logger.info("升级流程停在 %s，按返回键退出", state.name)
                        self.ctx.adb.key_back()
                        stuck_since = 0.0
            try:
                self.upgrader.run()
            except Exception:
                logger.exception("升级流程异常")
            time.sleep(0.2)
        logger.info("升级流程达到 %.0f 秒上限，结束", seconds)

    def _maintain_finished_accounts(self) -> None:
        """本轮结束后检查 Redis：有建筑已完成的账号，切过去升级并战斗一次。"""
        accounts = self.config.accounts
        if not (accounts.enabled and accounts.names and self.ctx.store is not None):
            return
        now = time.time()
        for name in accounts.names:
            finished = self.ctx.store.finished_buildings(name, now)
            if not finished:
                continue
            logger.info("账号 %s 有 %d 个建筑已完成，切过去升级并战斗一次",
                        name, len(finished))
            self._process_account(name, (1, 1))

    def _session_attacks(self) -> tuple[int, int]:
        """账号模式使用固定场次（每个号打满即切），否则沿用随机区间。"""
        accounts = self.config.accounts
        if accounts.enabled and accounts.attacks_per_account > 0:
            n = accounts.attacks_per_account
            return n, n
        return self.config.safety.max_attacks_per_session

    def _has_idle_worker(self, name: str | None) -> bool:
        """Redis 里的在建建筑数量少于工人总数 → 说明有空闲工人。

        只在要切到下一个账号前判一次（不给每个 tick 增加 OCR 开销）：
        工人总数用 7 天缓存（AccountStore.workers_total），在建数量用
        refresh_building_state 刚写回的列表，两者都是切号时的最新值。
        """
        store = self.ctx.store
        name = name or self.ctx.account_name
        if store is None or not name:
            return False
        total = store.workers_total(name)
        if not total:
            return False
        rec = store.get(name)
        building = len(rec.get("buildings") or []) if rec else 0
        if building >= total:
            return False
        logger.info("账号 %s 在建 %d 个 < 工人 %d 个：有空闲工人，切走前检查一次升级",
                    name, building, total)
        return True

    def _record_account_state(self, name: str) -> None:
        """会话结束记录：资源是否已满、是否已无可升级建筑。"""
        frame = self._grab_frame()
        loot_full = False
        if frame is not None:
            gold, elixir = self.loot_meter.ratios(frame)
            ratio = self.config.accounts.loot_full_ratio
            loot_full = gold >= ratio and elixir >= ratio
            logger.info("账号 %s 资源条：金币 %.0f%% 圣水 %.0f%%（阈值 %.0f%%）",
                        name, gold * 100, elixir * 100, ratio * 100)
        no_upgrade = bool(self.ctx.flags.get("upgrade_exhausted"))
        self.ctx.store.set_idle(name, loot_full, no_upgrade)
        logger.info("账号 %s 状态已记录：资源满=%s 无可升级=%s",
                    name, loot_full, no_upgrade)

    def _run_session(self) -> None:
        # 已达本次攻击次数上限时，也要等这场战斗收尾、回到主村庄再退出
        while (not self.session.should_stop()
               or self.ctx.flags.get("deployed")
               or self.ctx.flags.get("await_confirm")
               or self.ctx.flags.get("needs_home")):
            try:
                self._tick()
            except Exception:
                logger.exception("Tick error")
            time.sleep(0.2)

    def _sync_coordinate_space(self, frame) -> None:
        """用真实视频帧修正坐标空间：COC 横屏时设备像素尺寸需翻转。"""
        h, w = frame.shape[:2]
        dev_w, dev_h = self.mapper.device_size
        if (w > h) != (dev_w > dev_h):
            dev_w, dev_h = dev_h, dev_w
        self.mapper.video_size = (w, h)
        self.mapper.device_size = (dev_w, dev_h)
        logger.info("坐标空间同步完成：video=%s device=%s",
                    self.mapper.video_size, self.mapper.device_size)

    def _upgrade_busy(self) -> bool:
        """升级流程进行中（等待列表/确认框）时，避免兜底逻辑干预。

        三个标志都是时间戳，且只在主村庄状态下由 upgrader 推进；如果列表
        实际没打开、画面又认不出状态（UNKNOWN），标志会一直挂着把兜底逻辑
        也挡住，整轮就卡死在 UNKNOWN。所以只在一个等待窗口内算“忙”，
        过期后放行兜底，让它把面板关掉、回到可识别的主村庄。
        """
        now = time.time()
        cfg = self.config.upgrade
        window = max(cfg.panel_timeout, cfg.confirm_timeout) + 2.0
        return any(now - (self.ctx.flags.get(k) or 0.0) <= window
                   for k in ("upgrade_menu_at", "upgrade_await_at",
                             "upgrade_done"))

    def _flags_brief(self) -> str:
        """关键流程标志的快照，日志里用来还原“为什么没下兵/没开打”。"""
        keys = ("attack_accepted", "deployed", "await_confirm", "needs_home",
                "next_attempts", "battle_zoomed", "upgrade_done",
                "upgrade_await_at", "upgrade_menu_at", "loot_full_stop",
                "clan_war_active", "clan_war_done", "clan_war_attacks",
                "clan_war_can_attack", "league_active", "league_done")
        # 值为 False 也要打出来（clan_war_can_attack=False 才是“这场打不了”的关键线索）
        shown = [(k, self.ctx.flags.get(k)) for k in keys]
        return "{" + ", ".join(f"{k}={v}" for k, v in shown
                               if v or v is False) + "}"

    def _tick(self) -> None:
        frame = self._grab_frame()
        # 加载卡死看护：战斗加载画面长时间不变就重启游戏，否则整轮卡在这里
        if self._guard_loading_stuck(frame):
            return
        # “连接中断”弹窗会盖在任意画面上，先处理，否则状态机会当成异常帧空转
        if self._handle_connection_lost(frame):
            return
        state = self.ctx.classifier.classify(frame).state
        self._save_debug_frame(frame, state)
        if state != self._last_state:
            logger.info("状态切换：%s → %s｜flags=%s",
                        getattr(self._last_state, "name", "-"), state.name,
                        self._flags_brief())
            self._last_state = state
            self._last_state_log_at = time.time()
        elif time.time() - self._last_state_log_at >= 2.0:
            # 每 2 秒留一条心跳，足够还原现场又不至于把日志刷爆
            logger.debug("状态维持 %s｜flags=%s", state.name,
                         self._flags_brief())
            self._last_state_log_at = time.time()
        # “暂时无法攻击此村庄”会在搜索页出现，回村后还要靠这个标志收尾，
        # 所以放在状态分发之前、所有状态下都检查
        if self._attack_unavailable(frame):
            return
        # 联赛/部落战点“进攻”时目标基地已被摧毁会弹确认框，这里统一点“确定”
        if self._confirm_destroyed_base(frame):
            return
        # 英雄引导对话气泡会压住主村庄的“进攻”按钮，点一下推进/关闭
        if self._dismiss_hero_hint(frame):
            return
        # 限时活动：战斗中弹出“选择一项奖励”，不点掉会一直挡着画面
        if self.config.event_reward.enabled and self._claim_event_reward(frame):
            return
        if state.name in ("UNKNOWN", "POPUP"):
            # 联赛/部落战“准备日/战争已结束”弹窗会被判成 UNKNOWN，先让战争模块接一手
            # （会把本轮跳过并关掉弹窗），再走通用弹窗兜底
            if self._league_not_started(frame):
                if not self.league.run():
                    self.clan_war.run()
                return
            # 升级面板/确认框切换期间会出现 UNKNOWN 帧，此时不要按弹窗兜底关闭
            if not self._upgrade_busy():
                self.fallback_handler.on_enter(frame)
            self._warn_unknown_stuck(frame)
            return
        self._unknown_since = None
        self.fallback_handler.reset()
        loot_full = False
        if state == GameState.MAIN_VILLAGE:
            if time.time() < self.ctx.flags.get("reward_grace_until", 0.0):
                # 战后奖励弹窗（胜利之星/宝箱）会晚几秒才盖上来，先等它出现
                return
            self.ctx.flags.pop("reward_grace_until", None)
            self.ctx.flags["needs_home"] = False
            if self.ctx.flags.get("deployed"):
                # 人已经在主村庄了，说明战斗早结束（结算页可能没认出来/游戏被重启过），
                # 这几个标志不清掉 _run_session 的循环条件一直成立，会永远卡在本号
                logger.warning("已回主村庄但战斗标志还在，按战斗已结束清理")
                self.ctx.flags["deployed"] = False
                self.ctx.flags["await_confirm"] = False
                self.ctx.flags["battle_history"] = []
                self.ctx.flags.pop("battle_started_at", None)
            # 资源满了就不再打常规战；联赛/部落战该打的场次照常打（不受资源限制）
            loot_full = self._loot_full(frame)
            # 本账号场次已打完：只等回村收尾，不再开新的一轮搜索
            if (self.session.should_stop()
                    and not self.ctx.flags.get("deployed")
                    and not self.ctx.flags.get("await_confirm")):
                return
        for feat in self.features:
            try:
                if loot_full and isinstance(feat, Attacker):
                    # 资源已满：跳过“搜对手打常规战”，把时间留给升级/换号
                    continue
                if feat.run():
                    if isinstance(feat, Deployer):
                        self.session.record_attack()
                        self.ctx.flags["needs_home"] = True
                    break
            except NotImplementedError:
                continue

    def _dismiss_hero_hint(self, frame) -> bool:
        """英雄引导对话气泡（“首领！您村庄里的英雄让我眼前一亮。”）：点一下关闭。

        气泡压在主村庄上会挡住“进攻”按钮，分类器认不出就落 UNKNOWN，
        旧逻辑既不让升级流程跑、也关不掉它，整轮卡死。
        """
        m = self.ctx.matcher.match(frame, self.HERO_HINT_BUBBLE, threshold=0.85)
        if not m:
            return False
        now = time.time()
        if now - self.ctx.flags.get("hero_hint_at", 0.0) < 1.5:
            return True
        self.ctx.flags["hero_hint_at"] = now
        logger.info("点击英雄引导气泡，继续游戏")
        self.ctx.actions.tap(*m.center)
        return True

    def _claim_event_reward(self, frame) -> bool:
        """限时活动“选择一项奖励”：金框 > 队友点赞 > 第一张。"""
        now = time.time()
        # 弹窗版式会随活动变，模板失配时靠 OCR 兜底；OCR 慢，隔一段时间才跑一次
        ocr = None
        if now - self.ctx.flags.get("event_ocr_at", 0.0) > self.EVENT_OCR_INTERVAL:
            ocr = self.ctx.ocr
            self.ctx.flags["event_ocr_at"] = now
        picked = pick_reward(frame, self.ctx.matcher, ocr)
        if picked is None:
            return False
        x, y, reason = picked
        if now - self.ctx.flags.get("event_reward_at", 0.0) < 3.0:
            return True
        self.ctx.flags["event_reward_at"] = now
        logger.info("活动奖励弹窗：按%s选择 (%d, %d)", reason, x, y)
        self.ctx.actions.tap(x, y)
        return True

    def _warn_unknown_stuck(self, frame: np.ndarray) -> None:
        """画面长时间认不出来时打一条 warning，带上帧尺寸和标志方便定位。

        正常只会在 debug 心跳里看到状态名，卡住时完全看不出是哪一步。
        """
        now = time.time()
        if self._unknown_since is None:
            self._unknown_since = now
            return
        if now - self._unknown_warn_at < self.UNKNOWN_WARN_INTERVAL:
            return
        self._unknown_warn_at = now
        h, w = frame.shape[:2]
        logger.warning("画面已 %.0f 秒未识别：帧 %dx%d，flags=%s",
                       now - self._unknown_since, w, h, self._flags_brief())

    def _league_not_started(self, frame) -> bool:
        """联赛还没开打：地图顶栏“准备日”或“战争已结束”弹窗。"""
        if self.ctx.matcher.match(frame, "league_prep_day", threshold=0.80):
            return True
        return bool(self.ctx.matcher.match(frame, "league_war_ended", threshold=0.85))

    def _handle_connection_lost(self, frame) -> bool:
        """“连接中断”弹窗：先点“重试”，连续重试仍失败就强杀重进游戏。

        这个弹窗可能盖在任何画面上（战斗、村庄、联赛地图），分类器认不出来，
        会在状态机里空转整轮，所以放在分发前统一接管。
        """
        now = time.time()
        flags = self.ctx.flags
        if not self.ctx.matcher.match(frame, self.CONN_LOST_DIALOG,
                                      threshold=0.80):
            # 弹窗消失后留一段静默期再清计数，避免重连加载的那几秒把次数清零
            if now - flags.get("conn_retry_at", 0.0) > 60.0:
                flags.pop("conn_lost_count", None)
            return False
        if now - flags.get("conn_retry_at", 0.0) < self.CONN_RETRY_COOLDOWN:
            return True
        count = flags.get("conn_lost_count", 0) + 1
        if count > self.CONN_RETRY_LIMIT:
            logger.warning("连接中断重试 %d 次仍未恢复，强杀重进游戏",
                           self.CONN_RETRY_LIMIT)
            flags.pop("conn_lost_count", None)
            flags.pop("conn_retry_at", None)
            self._restart_game()
            return True
        flags["conn_lost_count"] = count
        flags["conn_retry_at"] = now
        btn = self.ctx.matcher.match(frame, self.CONN_RETRY_BTN, threshold=0.80)
        if btn is None:
            logger.info("连接中断，等画面刷新后再找“重试”按钮")
            return True
        logger.info("连接中断，点击“重试”（第 %d 次）", count)
        self.ctx.actions.tap(*btn.center)
        return True

    def _guard_loading_stuck(self, frame) -> bool:
        """加载画面看护：进入战斗后会先白屏加载，正常几秒到几十秒就过去。

        卡住（网络/服务端问题）时画面会一直停在接近纯白的加载页，
        超过 LOADING_TIMEOUT 就强杀重进游戏，别让整轮任务卡死在白屏上。
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(gray.mean()) < self.LOADING_BRIGHTNESS:
            self.ctx.flags.pop("loading_since", None)
            return False
        since = self.ctx.flags.get("loading_since")
        if since is None:
            since = self.ctx.flags["loading_since"] = time.time()
            logger.info("进入加载画面，开始计时")
        waited = time.time() - since
        if waited < self.LOADING_TIMEOUT:
            return True
        logger.warning("加载画面已卡住 %.0f 秒，强杀重进游戏", waited)
        self.ctx.flags.pop("loading_since", None)
        self._restart_game()
        return True

    def _restart_game(self) -> None:
        """强杀并重新拉起游戏，清掉战斗相关标志（那一场已经废了）。"""
        pkg = self.config.device.game_package
        try:
            self.ctx.adb.force_stop_app(pkg)
            time.sleep(2.0)
            self.ctx.adb.launch_app(pkg)
            logger.info("已重新拉起游戏，等待回到村庄")
        except Exception:
            logger.exception("重启游戏失败")
        for key in ("attack_accepted", "deployed", "await_confirm", "needs_home",
                    "battle_zoomed", "battle_history", "battle_started_at",
                    "next_attempts", "last_sample", "base_center"):
            self.ctx.flags.pop(key, None)

    def _confirm_destroyed_base(self, frame) -> bool:
        """联赛/部落战进攻“已被摧毁”的基地：游戏先弹确认框，点“确定”继续进攻。

        这个弹窗不属于任何功能模块的状态流（分类器认不出会落到 UNKNOWN，
        被兜底逻辑当异常弹窗处理甚至重启游戏），所以在状态分发前统一接管。
        """
        if not self.ctx.matcher.match(frame, self.DESTROYED_BASE_TIP, threshold=0.85):
            return False
        now = time.time()
        flags = self.ctx.flags
        if now - flags.get("destroyed_confirm_at", 0.0) < 2.0:
            return True
        btn = self.ctx.matcher.match(frame, self.DESTROYED_CONFIRM_BTN, threshold=0.90)
        if btn is None:
            # 个别入口弹窗的绿色按钮是“进攻”样式（与配兵页确认框相同模板）
            btn = self.ctx.matcher.match(frame, "clan_war_confirm_btn", threshold=0.95)
        if btn is None:
            return True
        flags["destroyed_confirm_at"] = now
        logger.info("确认进攻：该战争基地已被摧毁，点击弹窗“确定”继续进攻")
        self.ctx.actions.tap(*btn.center)
        return True

    def _attack_unavailable(self, frame) -> bool:
        """搜索页提示“暂时无法攻击此村庄”：点回营退出搜索，本号到此为止，换下一个号。

        这个号被封了可攻击状态，再搜也搜不到，硬等只会白白耗时间。
        """
        flags = self.ctx.flags
        tip = self.ctx.matcher.match(frame, "attack_blocked_tip", threshold=0.85)
        started = flags.get("attack_blocked")
        if not tip and not started:
            return False
        if not tip:
            if not flags.get("attack_blocked_done"):
                flags["attack_blocked_done"] = True
                logger.info("已离开“无法攻击此村庄”提示页，本账号结束并切换下一个")
            self.session.stop()
            # _run_session 的退出条件还看着这几个标志，这里不一起清会一直转圈，
            # 永远轮不到下一个账号
            flags["deployed"] = False
            flags["await_confirm"] = False
            flags["needs_home"] = False
            return True
        now = time.time()
        if not started:
            logger.warning("提示“暂时无法攻击此村庄”，点回营并切换到下一个账号")
            flags["attack_blocked"] = now
        if now - flags.get("attack_blocked_at", 0.0) >= 2.0:
            flags["attack_blocked_at"] = now
            self.ctx.actions.tap(*self.HOME_BTN)
        if now - flags["attack_blocked"] > 15.0:
            logger.warning("“无法攻击”提示已持续 %.0f 秒，仍结束本账号",
                           now - flags["attack_blocked"])
            self.session.stop()
            flags["deployed"] = False
            flags["await_confirm"] = False
            flags["needs_home"] = False
        return True

    def _loot_full(self, frame) -> bool:
        """金币和圣水都满了就不再打常规战（联赛/部落战不受资源上限限制）。"""
        ratio = self.config.accounts.loot_full_ratio
        if not self.loot_meter.is_full(frame, ratio):
            return False
        flags = self.ctx.flags
        if not flags.get("loot_full_stop"):
            gold, elixir = self.loot_meter.ratios(frame)
            flags["loot_full_stop"] = True
            flags["loot_full_since"] = time.time()
            logger.info("资源已满（金币 %.0f%% / 圣水 %.0f%%，阈值 %.0f%%），"
                        "本账号不再打常规战", gold * 100, elixir * 100, ratio * 100)
        # 还有联赛/部落战要打就先留着这一轮（这两种进攻不看资源）；
        # 但最多等一段时间，免得这两种打不了时一直卡在这个号上换不了号
        pending = self._war_pending()
        waited = time.time() - flags.get("loot_full_since", time.time())
        if pending and waited >= self.LOOT_FULL_WAR_WAIT:
            logger.warning("资源已满，但联赛/部落战等了 %.0f 秒仍打不了，先结束本账号",
                           waited)
            pending = False
        if not pending:
            self.session.stop()
        return True

    def _war_pending(self) -> bool:
        """本账号是否还有该打的联赛/部落战（这两种进攻不看资源，满了也要打）。"""
        flags = self.ctx.flags
        if self.config.clan_war.enabled and not flags.get("clan_war_done"):
            # 部落战已经判定这个号这场打不了（战争按钮没红点：没参战/次数用完），
            # 就别再为它占着 LOOT_FULL_WAR_WAIT 白等两分钟
            if flags.get("clan_war_can_attack") is not False:
                used = flags.get("clan_war_attacks", 0)
                if used < self.config.clan_war.attacks_per_session:
                    return True
        if self.config.league.enabled and not flags.get("league_done"):
            name = self.ctx.account_name
            if name and self.ctx.store is not None:
                return not self.ctx.store.league_done(
                    time.strftime("%Y-%m-%d"), name)
        return False

    def _save_debug_frame(self, frame, state: GameState) -> None:
        if self._debug_dir is None:
            return
        now = time.time()
        if now - self._debug_saved_at < 1.0:
            return
        self._debug_saved_at = now
        self._debug_seq += 1
        name = f"{self._debug_seq:05d}_{state.name}.jpg"
        cv2.imwrite(str(self._debug_dir / name), frame)
