import json
import logging
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

import numpy as np

from bot.notifier import alert_with_frame
from bot.states.base import GameState

logger = logging.getLogger(__name__)

CACHE_PATH = Path("data/account_cache.json")


class _LevelCache:
    """大本营等级缓存：{账号名: {"th": 3, "updated_at": 时间戳}}。"""

    def __init__(self, path: Path, ttl_hours: float) -> None:
        self._path = path
        self._ttl = ttl_hours * 3600
        self._data: dict[str, dict] = {}
        if path.exists():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("账号等级缓存读取失败：%s", path)

    def get(self, name: str) -> int | None:
        entry = self._data.get(name)
        if not entry:
            return None
        if time.time() - entry.get("updated_at", 0) > self._ttl:
            return None
        return entry.get("th")

    def put(self, name: str, th: int) -> None:
        self._data[name] = {"th": th, "updated_at": time.time()}

    def save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception:
            logger.exception("账号等级缓存写入失败：%s", self._path)


class AccountSwitcher:
    """切换 Supercell ID 账号，并识别/缓存大本营等级。

    路径：主村庄左上角大本营图标 → 设置页 → Supercell ID 切换按钮 →
    「切换ID」页（灰色徽标定位每行，OCR 账号名与大本营等级）→ 点目标账号 →
    等待重载回村并关闭“欢迎回来”弹窗。
    """

    TH_ICON = (69, 54)             # 主村庄左上角大本营图标
    SETTINGS_TAB = (940, 56)       # 信息页顶部“设置”标签（面板会停在上次看过的标签上）
    SETTINGS_SWITCH = (813, 110)   # 设置页 Supercell ID 右侧切换按钮
    SETTINGS_CLOSE = (1084, 78)    # 设置页红色关闭 X
    SWITCH_CLOSE = (98, 50)        # 切换ID页左上角白色 X
    ROW_TAP_X = 880                # 点击账号行的 x
    LIST_SWIPE_X = 1050            # 账号列表区域内滑动的 x
    MAX_SCROLLS = 12               # 找账号时最多下滑次数（账号多时够用，到底会提前停）
    BADGE = "switch_account_badge"
    LOGIN_ROW = "switch_login_row"   # 列表最底部那行“登录Supercell ID”
    CONN_DIALOG = "connection_lost_dialog"   # “连接中断”弹窗
    CONN_RETRY_BTN = "connection_retry_btn"  # 弹窗里的“重试”
    CONN_RETRY_GAP = 4.0                     # 两次点“重试”的最小间隔

    # 账号行内文字相对灰色徽标中心的偏移（视频坐标）
    NAME_X0, NAME_X1 = 720, 1064
    NAME_DY0, NAME_DY1 = -30, 12
    # 等级文字“N级大本营”的位置（相对灰色徽标中心，视频坐标）
    # 行高会因聊天/好友图标而略有差异，多准备几组偏移依次试
    TH_X0, TH_X1 = 736, 876
    TH_DY0, TH_DY1 = 40, 76
    TH_OFFSETS = ((44, 80), (34, 70), (52, 88))

    def __init__(self, ctx, frame_getter: Callable[[], np.ndarray | None],
                 reward) -> None:
        self.ctx = ctx
        self._grab = frame_getter
        self._reward = reward
        cfg = ctx.config.accounts
        self._names = cfg.names
        self._cache = _LevelCache(CACHE_PATH, cfg.th_cache_hours)
        self._conn_retry_at = 0.0

    MAX_RESTARTS = 5   # 回不到主村庄 / 找不到账号时，最多重启游戏几次

    def switch_to(self, name: str) -> int | None:
        """切到指定账号，返回该账号大本营等级；失败返回 None。

        回不到主村庄、或账号列表里翻不到目标时，都重启游戏重试，
        重启次数上限 5 次，超过就放弃本轮。
        """
        restarts = 0
        while True:
            if restarts:
                logger.info("重启游戏后重试切换账号 %s（重启 %d/%d）",
                            name, restarts, self.MAX_RESTARTS)
                self._restart_game()

            self._ensure_foreground()
            if not self._ensure_village(15):
                if restarts >= self.MAX_RESTARTS:
                    logger.error("当前不在主村庄，已重启游戏 %d 次仍回不去，放弃本轮切换",
                                 restarts)
                    alert_with_frame(self.ctx, "账号切换失败：回不到主村庄",
                                     f"已重启游戏 {restarts} 次仍回不到主村庄，"
                                     f"本轮跳过，未能切换到 {name}。",
                                     tag="switch_fail")
                    return None
                restarts += 1
                logger.warning("当前不在主村庄，无法切换账号，重启游戏后重试（%d/%d）",
                               restarts, self.MAX_RESTARTS)
                continue

            logger.info("切换账号：%s", name)
            if not self._open_settings():
                logger.warning("未打开设置页")
                return None

            self.ctx.actions.tap(*self.SETTINGS_SWITCH)
            if not self._wait_state(GameState.SWITCH_ACCOUNT, 8):
                logger.warning("未打开切换ID页")
                self.ctx.actions.tap(*self.SETTINGS_CLOSE)
                return None

            # 切换ID页有淡入动画；账号多时列表要向下滚动才能看到
            target = self._locate_account(name)
            if target is None:
                self.ctx.actions.tap(*self.SWITCH_CLOSE)
                if restarts >= self.MAX_RESTARTS:
                    logger.warning("切换账号 %s 失败：未找到账号（已重启游戏 %d 次）",
                                   name, restarts)
                    alert_with_frame(self.ctx, "账号切换失败：列表里找不到账号",
                                     f"已重启游戏 {restarts} 次，切换ID列表里仍找不到"
                                     f" {name}，本轮跳过该账号。",
                                     tag="switch_fail")
                    return None
                restarts += 1
                continue  # 触发下一次循环的重启

            if target["y"] > 500 or target["y"] < 110:
                # 目标行贴边（被裁切），再滑动一次让它完整露出
                self._scroll_list(up=target["y"] > 500)
                time.sleep(0.8)
                target = self._pick(self._read_accounts(), name) or target

            target["th"] = self._target_th(target)
            self.ctx.actions.tap(self.ROW_TAP_X, target["y"])
            if self._wait_village(120, target["y"]):
                logger.info("已切换到账号 %s（大本营 %s 级）", name, target["th"])
                return target["th"]
            logger.warning("切换账号 %s 后未回到主村庄", name)
            return None

    def _target_th(self, row: dict) -> int | None:
        """读目标账号的大本营等级：以画面为准，识别失败才用缓存兜底。

        账号会升级，缓存里的旧值（TTL 7 天）会让战利品门槛偏低，
        所以每次切号都重新认一次，缓存只在 OCR 失败时兜底。
        """
        frame = self._grab()
        th = self._identify_th(frame, row["y"]) if frame is not None else None
        if th:
            self._cache.put(row["name"], th)
            self._cache.save()
            logger.info("识别大本营等级：%s = %d 级", row["name"], th)
            return th
        th = self._cache.get(row["name"])
        if th:
            logger.warning("大本营等级识别失败，用缓存兜底：%s = %d 级",
                           row["name"], th)
        return th

    def _open_settings(self) -> bool:
        """点大本营图标打开设置页。

        系统弹窗（如 ColorOS 的“系统更新已准备就绪”）会抢走焦点，游戏画面照常
        可见但所有点击都被吞掉，表现就是“未打开设置页”。所以点之前先确认游戏
        在前台，点完没反应就再试一次。
        """
        for attempt in range(2):
            self._ensure_foreground()
            self.ctx.actions.tap(*self.TH_ICON)
            if self._wait_state(GameState.SETTINGS, 6):
                return True
            # 信息页会停留在上次看过的标签（我的简介/我的部落…），补点“设置”标签
            self.ctx.actions.tap(*self.SETTINGS_TAB)
            if self._wait_state(GameState.SETTINGS, 5):
                return True
            if attempt == 0:
                logger.warning("点击大本营图标未打开设置页，重试")
        return False

    def _ensure_foreground(self) -> None:
        """前台不是游戏就关掉压在上面的系统弹窗，必要时把游戏拉回前台。

        典型是 ColorOS 的“系统更新已准备就绪”弹窗：游戏画面还在（截图照常可读），
        但所有点击都被它吞掉。这个弹窗的“稍后提醒”按钮有模板，优先点它；
        其它系统弹窗先试返回键，还不行就重新拉起游戏。
        """
        pkg = self.ctx.config.device.game_package
        current = self.ctx.adb.current_package()
        if current is None or current == pkg:
            return
        logger.warning("前台不是游戏（%s），尝试关掉系统弹窗", current)
        if self._dismiss_dialog():
            time.sleep(1.5)
            if self.ctx.adb.current_package() == pkg:
                logger.info("系统弹窗已关闭，游戏回到前台")
                return
        self.ctx.adb.key_back()
        time.sleep(1.0)
        if self.ctx.adb.current_package() == pkg:
            return
        logger.warning("返回键无效，重新拉起游戏")
        self.ctx.adb.launch_app(pkg)
        time.sleep(3.0)
        self._ensure_village(20)

    def _dismiss_dialog(self) -> bool:
        """点掉已知系统弹窗的“稍后提醒”按钮。"""
        frame = self._grab()
        if frame is None:
            return False
        m = self.ctx.matcher.match(frame, "ota_later_btn", threshold=0.85)
        if not m:
            return False
        logger.info("点击系统更新弹窗的“稍后提醒”")
        self.ctx.actions.tap(*m.center)
        return True

    def _restart_game(self) -> None:
        """强杀并重新拉起游戏，等它回到主村庄。"""
        pkg = self.ctx.config.device.game_package
        self.ctx.adb.force_stop_app(pkg)
        time.sleep(2.0)
        self.ctx.adb.launch_app(pkg)
        logger.info("已重启游戏，等待回到主村庄")
        self._ensure_village(60)

    def _clear_connection_lost(self, frame) -> bool:
        """切号途中掉线会盖着“连接中断”弹窗，先点“重试”再谈页面判断。

        弹窗不处理的话，后面的识别全是错的：列表读不到账号、大本营等级读成 1 级、
        主村庄迟迟等不到，最后只能白等超时然后重启游戏。
        """
        if not self.ctx.matcher.match(frame, self.CONN_DIALOG, threshold=0.80):
            return False
        now = time.time()
        if now - self._conn_retry_at < self.CONN_RETRY_GAP:
            return True
        self._conn_retry_at = now
        btn = self.ctx.matcher.match(frame, self.CONN_RETRY_BTN, threshold=0.80)
        if btn is None:
            logger.warning("连接中断弹窗已识别，但没找到“重试”按钮，等下一帧")
            return True
        logger.warning("切号途中连接中断，点击“重试”")
        self.ctx.actions.tap(*btn.center)
        time.sleep(1.5)
        return True

    def _ensure_village(self, timeout: float) -> bool:
        """回到主村庄；若停在设置页/切换ID页/欢迎弹窗则先退出去。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame = self._grab()
            if frame is not None:
                if self._clear_connection_lost(frame):
                    continue
                if self._reward.collect(frame):
                    continue
                m = self.ctx.matcher.match(frame, "welcome_continue_btn",
                                           threshold=0.90)
                if m:
                    logger.info("关闭“欢迎回来”弹窗")
                    self.ctx.actions.tap(*m.center)
                    time.sleep(1.0)
                    continue
                state = self.ctx.classifier.classify(frame).state
                if state == GameState.MAIN_VILLAGE:
                    return True
                if state == GameState.SETTINGS:
                    self.ctx.actions.tap(*self.SETTINGS_CLOSE)
                elif (state == GameState.SWITCH_ACCOUNT
                      or self.ctx.matcher.match(frame, "supercell_id_logo",
                                                threshold=0.90)):
                    # 列表滚动后“切换ID”标题可能不可见，用左侧 Supercell ID 标识兜底
                    self.ctx.actions.tap(*self.SWITCH_CLOSE)
                elif state in (GameState.BUILDER_MENU, GameState.BUILDING_PANEL):
                    # 上一轮可能停在建造列表/升级确认框，先关掉才能点大本营图标
                    if not self._dismiss_panel(frame):
                        self.ctx.adb.key_back()
            time.sleep(0.6)
        return False

    def _dismiss_panel(self, frame) -> bool:
        """关掉建造列表或升级确认框，成功点击返回 True。"""
        for name in ("builder_menu_close", "upgrade_dialog_close",
                     "builder_busy_close", "popup_close"):
            m = self.ctx.matcher.match(frame, name, threshold=0.90)
            if m:
                self.ctx.actions.tap(*m.center)
                time.sleep(0.8)
                return True
        return False

    def _wait_state(self, state: GameState, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame = self._grab()
            if frame is not None:
                if self._clear_connection_lost(frame):
                    deadline = time.time() + timeout   # 掉线不算等待超时
                    continue
                if self.ctx.classifier.classify(frame).state == state:
                    return True
            time.sleep(0.4)
        return False

    def _read_accounts(self) -> list[dict]:
        frame = self._grab()
        if frame is None:
            return []
        if self._clear_connection_lost(frame):
            frame = self._grab()
            if frame is None:
                return []
        badges = self.ctx.matcher.match_all(frame, self.BADGE, threshold=0.90)
        height = frame.shape[0]
        rows: list[dict] = []
        for m in sorted(badges, key=lambda b: b.center[1]):
            bc = m.center[1]
            # 滚动后首/末行可能只露出一半，跳过避免读到残缺文字
            if bc + self.NAME_DY0 < 0 or bc + self.NAME_DY1 > height:
                continue
            name = self.ctx.ocr.read_text(
                frame, (self.NAME_X0, bc + self.NAME_DY0,
                        self.NAME_X1 - self.NAME_X0,
                        self.NAME_DY1 - self.NAME_DY0))
            name = " ".join(name.split())
            if not name:
                continue
            key = self._best(self._names, name) or name
            rows.append({"name": key, "y": bc})
        logger.info("切换ID页账号：%s", [r["name"] for r in rows])
        return rows

    def _identify_th(self, frame: np.ndarray, bc: int) -> int | None:
        """识别某一行“N级大本营”的等级，识别不出来才用缓存兜底。

        等级文字相对灰色徽标的偏移在不同行会差 10 像素左右（聊天/好友图标会把
        行高撑开），所以按几组偏移依次试，取第一个能读出数字的结果。
        """
        if "chi_sim" in getattr(self.ctx.ocr, "languages", set()):
            for dy0, dy1 in self.TH_OFFSETS:
                text = self.ctx.ocr.read_text(
                    frame, (self.TH_X0, bc + dy0,
                            self.TH_X1 - self.TH_X0, dy1 - dy0),
                    lang="chi_sim+eng", scale=3, psm=7)
                m = re.search(r"\d+", text)
                if m:
                    return int(m.group())
            return None
        return self.ctx.ocr.read_number(
            frame, (self.TH_X0, bc + self.TH_DY0, 40,
                    self.TH_DY1 - self.TH_DY0))

    def _locate_account(self, name: str) -> dict | None:
        """在切换ID页查找账号：没找到就向下滚动，直到列表不再变化（滚到底）。"""
        previous: list[str] = []
        for n in range(self.MAX_SCROLLS):
            rows: list[dict] = []
            for _ in range(3):          # 等淡入/滚动动画结束再读
                rows = self._read_accounts()
                target = self._pick(rows, name)
                if target is not None:
                    logger.info("账号 %s 位于列表 y=%d（第 %d 次读取）",
                                name, target["y"], n + 1)
                    return target
                if rows:
                    break
                time.sleep(0.8)
            names = [r["name"] for r in rows]
            if self._at_list_bottom():
                logger.info("列表底部已出现“登录Supercell ID”，未找到 %s", name)
                break
            if self._same_rows(names, previous):
                logger.info("账号列表已滑到最底（滑动 %d 次），未找到 %s",
                            n, name)
                break
            previous = names
            logger.info("列表未找到 %s，向下滚动继续查找（第 %d 次）", name, n + 1)
            self._scroll_list(up=True)
            time.sleep(0.8)
        logger.info("切换ID页（已滚动到底）仍未找到 %s", name)
        return None

    def _at_list_bottom(self) -> bool:
        """滑到最底时列表会出现“登录Supercell ID”行；看到它就能立刻判定到底。"""
        frame = self._grab()
        if frame is None:
            return False
        return self.ctx.matcher.match(frame, self.LOGIN_ROW,
                                      threshold=0.85) is not None

    @staticmethod
    def _same_rows(now: list[str], before: list[str]) -> bool:
        """两次数到的账号是否同一批（滚动到底后内容不再变化）。

        OCR 偶尔会把某个名字认错一两个字母，允许 1 行不同，避免误判成“还有新内容”。
        """
        if not now or not before or len(now) != len(before):
            return False
        diff = sum(1 for a, b in zip(now, before) if a != b)
        return diff <= 1

    def _scroll_list(self, up: bool) -> None:
        """在账号列表区域滑动；up=True 表示内容上移（看下面的账号）。"""
        y1, y2 = (470, 200) if up else (200, 470)
        self.ctx.actions.swipe(self.LIST_SWIPE_X, y1,
                               self.LIST_SWIPE_X, y2, 0.35)

    def _pick(self, rows: list[dict], name: str) -> dict | None:
        norm = self._norm(name)
        for row in rows:
            if self._norm(row["name"]) == norm:
                return row
        # OCR 偶尔漏/多字母（如 MudBottleAlley → MudBotleAlley），模糊再找一次
        for row in rows:
            if SequenceMatcher(None, self._norm(row["name"]), norm).ratio() >= 0.8:
                logger.info("账号名模糊匹配：%s ≈ %s", row["name"], name)
                return row
        return None

    def _wait_village(self, timeout: float, row_y: int) -> bool:
        """等待切换后重载回村，期间处理奖励宝箱、欢迎弹窗与“已关闭页面”的情况。"""
        deadline = time.time() + timeout
        tapped_at = time.time()
        retried = False
        while time.time() < deadline:
            frame = self._grab()
            if frame is not None:
                if self._clear_connection_lost(frame):
                    deadline = time.time() + timeout   # 掉线不算等待超时
                    continue
                if self._reward.collect(frame):
                    continue
                m = self.ctx.matcher.match(frame, "welcome_continue_btn",
                                           threshold=0.90)
                if m:
                    logger.info("关闭“欢迎回来”弹窗")
                    self.ctx.actions.tap(*m.center)
                    time.sleep(1.0)
                    continue
                state = self.ctx.classifier.classify(frame).state
                if state == GameState.MAIN_VILLAGE:
                    return True
                if state == GameState.SETTINGS:
                    # 点的是当前账号时页面只会关掉，不会重载
                    self.ctx.actions.tap(*self.SETTINGS_CLOSE)
                elif (state == GameState.SWITCH_ACCOUNT and not retried
                      and time.time() - tapped_at > 8):
                    retried = True
                    self.ctx.actions.tap(self.ROW_TAP_X, row_y)
            time.sleep(0.5)
        return False

    @staticmethod
    def _norm(text: str) -> str:
        return "".join(ch for ch in text.lower() if ch.isalnum())

    @classmethod
    def _best(cls, candidates: list[str], text: str) -> str | None:
        """OCR 文本与配置账号名的模糊匹配，容忍识别误差。"""
        normalized = cls._norm(text)
        best, score = None, 0.0
        for cand in candidates:
            cn = cls._norm(cand)
            if not cn:
                continue
            ratio = SequenceMatcher(None, cn, normalized).ratio()
            if cn in normalized or normalized in cn:
                ratio = max(ratio, 0.99)
            if ratio > score:
                best, score = cand, ratio
        return best if score >= 0.75 else None
