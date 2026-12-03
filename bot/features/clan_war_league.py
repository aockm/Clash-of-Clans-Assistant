import logging
import time
from collections import Counter

import cv2
import numpy as np
import pytesseract

from bot.features.base import Feature
from bot.states.base import GameState

logger = logging.getLogger(__name__)


class ClanWarLeague(Feature):
    """部落联赛（CWL）：每月一次，联赛期间每个账号每天打一场。

    实际流程：
      主村庄 → 左下角“部落”按钮 → 联赛弹窗绿色“去查看” → 联赛战争地图
      → 右下角“对战信息” → “我方战队”页签找绿色高亮的自己那一行读序号
      → “敌方战队”页签找同序号那一行 → “在地图上查看” → 判断“进攻”按钮
      （绿色可打 → 配兵 → 确认 → 下兵；灰色=次数用完 → 回营）。

    顶部红字是“准备日”还是“战斗日”决定了能不能打：
      准备日不能进攻，进去确认一下就回营，本账号接着打常规战；
      只有战斗日才走进攻流程。
    """

    name = "clan_war_league"

    ENTRY_BTN = "main_village_clan_btn"      # 主村庄左下角“部落”按钮
    GO_BTN = "league_go_btn"                # 联赛弹窗里的绿色“去查看”
    PREP_DAY = "league_prep_day"            # 顶部红字“准备日”：当天还不能进攻
    INFO_BTN = "league_info_btn"            # 联赛地图右下角“对战信息”
    PANEL_TAB = "league_panel_tab"          # 面板顶部页签（判“对战信息面板”是否打开）
    VIEW_ON_MAP_BTN = "league_view_on_map_btn"  # 点敌方行后弹窗里的“在地图上查看”
    TARGET_ATTACK_BTN = "clan_war_attack_btn"    # 敌方信息卡片里的“进攻!”（复用部落战）
    ARMY_ATTACK_BTN = "army_setup_attack_btn"    # 配兵页“进攻”
    CONFIRM_ATTACK_BTN = "clan_war_confirm_btn"  # 确认进攻弹窗里的“进攻”
    BACK_BTN = "clan_war_back_btn"               # 左下角“回营”
    RESULT_MAP_BTN = "clan_war_result_map_btn"   # 结算页“战争地图”

    # ---- 对战信息面板里的固定点击点 / 几何（视频坐标，设备固定 1600x720） ----
    OUR_TAB_POS = (704, 42)        # “我方战队”页签
    ENEMY_TAB_POS = (832, 42)      # “敌方战队”页签
    ROW_X0, ROW_X1 = 225, 300      # 行号数字列的 x 范围
    ROW_Y0, ROW_Y1 = 120, 565      # 成员列表行 y 范围
    ROW_TAP_X = 500                # 点某一行的 x（点在行主体上，避开行号列）
    LIST_SWIPE = (640, 480, 640, 280)  # 列表向下滚动（手指上滑，露出更靠下的成员）

    SWIPE_DURATION = 0.6
    PICK_COOLDOWN = 1.2        # 两次点基地/进攻的最小间隔（秒）
    LIST_SCROLL_MAX = 12       # 列表滚动次数上限（找不到就收工）
    ARMY_TAP_COOLDOWN = 15.0   # 配兵页点“进攻”后等服务器进战斗的时间，期间不重复点
    ARMY_SETTLE = 1.5          # 配兵页刚弹出时点“进攻”会被游戏吞掉，等页面稳定再点
    ARMY_MAX_TRIES = 4         # 配兵页最多点几次“进攻”，仍不进战斗就收工

    def run(self) -> bool:
        cfg = self.ctx.config.league
        if not cfg.enabled:
            return False

        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False

        flags = self.ctx.flags
        state = self.ctx.classifier.classify(frame).state

        if state == GameState.CLAN_WAR_RESULT:
            return self._back_to_map(frame)

        # 对战信息面板盖在联赛地图上：赛季信息按钮没被盖住，分类器仍会判成
        # CLAN_WAR_LEAGUE，所以要在进入状态分支前优先判面板是否打开。
        if self.ctx.matcher.match(frame, self.PANEL_TAB, threshold=0.90):
            flags["league_active"] = True
            return self._panel_step(frame)

        session = self.ctx.session
        if session is not None and session.should_stop():
            # 本账号常规场次打完（或本轮只做升级）：在联赛地图上就直接回营
            if state == GameState.CLAN_WAR_LEAGUE:
                return self._leave_map(frame)
            return False

        if state == GameState.MAIN_VILLAGE:
            flags.pop("league_active", None)
            return self._on_village(frame)

        if state == GameState.CLAN_WAR_LEAGUE:
            flags["league_active"] = True
            if flags.get("league_done"):
                return self._tap_back(frame)
            # 准备日：确认一下就走，本账号今天还能照常打常规战
            if self.ctx.matcher.match(frame, self.PREP_DAY, threshold=0.80):
                logger.info("联赛：今天是准备日，不能进攻，回营")
                return self._leave_map(frame, stop_session=False)
            if flags.get("needs_home"):
                return self._after_battle(frame)
            # “在地图上查看”后弹出的信息卡：进攻按钮灰=次数用完，绿=可打
            if self._on_target_card(frame):
                return True
            return self._enter_panel(frame)

        if state == GameState.CLAN_WAR_TARGET:
            return self._attack_target(frame)
        if state == GameState.ARMY_SETUP and flags.get("league_active"):
            return self._confirm_army(frame)
        if state == GameState.CLAN_WAR_CONFIRM:
            return self._confirm_attack(frame)
        return False

    # ---- 每日一次 ----

    def _account_key(self) -> str:
        return self.ctx.account_name or "default"

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d")

    def _today_done(self) -> bool:
        store = self.ctx.store
        if store is None:
            return False
        return store.league_done(self._today(), self._account_key())

    def _mark_today_done(self) -> None:
        store = self.ctx.store
        if store is not None:
            store.mark_league_done(self._today(), self._account_key())
        logger.info("联赛：账号 %s 今日已打过，标记完成", self._account_key())

    # ---- 主村庄：进联赛 ----

    def _on_village(self, frame: np.ndarray) -> bool:
        """主村庄：先看联赛弹窗在不在，在就点“去查看”，否则点“部落”按钮把它叫出来。"""
        flags = self.ctx.flags
        go = self.ctx.matcher.match(frame, self.GO_BTN, threshold=0.85)
        if go:
            flags["league_active"] = True
            logger.info("联赛：点击弹窗“去查看”")
            self.ctx.actions.tap(*go.center)
            return True
        if flags.get("league_done") or flags.get("league_probed"):
            # 本轮已经试过了，别反复点“部落”按钮把面板开关来回切
            return False
        if self._today_done():
            return False
        entry = self.ctx.matcher.match(frame, self.ENTRY_BTN, threshold=0.75)
        if entry:
            flags["league_probed"] = True
            logger.info("联赛：点击左下角“部落”按钮")
            self.ctx.actions.tap(*entry.center)
            return True
        return False

    # ---- 联赛地图：进入对战信息面板找目标 ----

    def _enter_panel(self, frame: np.ndarray) -> bool:
        """联赛地图 → 点右下角“对战信息”打开面板。"""
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("league_pick_at", 0.0) < self.PICK_COOLDOWN:
            return True
        info = self.ctx.matcher.match(frame, self.INFO_BTN, threshold=0.90)
        if info:
            flags["league_pick_at"] = now
            flags.pop("league_phase", None)
            flags.pop("league_scrolls", None)
            flags.pop("league_own_slot", None)
            logger.info("联赛：点击右下角“对战信息”")
            self.ctx.actions.tap(*info.center)
            return True
        return False

    def _on_target_card(self, frame: np.ndarray) -> bool:
        """“在地图上查看”后弹出的敌方信息卡：判断“进攻”按钮能不能点。

        绿色按钮分类器会判成 CLAN_WAR_TARGET 直接走 _attack_target；这里处理
        灰色按钮（今日次数用完，分类器仍判 CLAN_WAR_LEAGUE）。
        """
        m = self.ctx.matcher.match(frame, self.TARGET_ATTACK_BTN, threshold=0.70)
        if not m:
            return False
        x, y, w, h = m.rect
        patch = frame[y:y + h, x:x + w]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        if hsv[:, :, 1].mean() < 40:
            logger.info("联赛：进攻按钮为灰色，今日次数已用完，回营")
            self._leave_map(frame, stop_session=False)
        else:
            logger.info("联赛：点击信息卡片里的“进攻”")
            self.ctx.actions.tap(*m.center)
        return True

    # ---- 对战信息面板：我方/敌方战队页签 ----

    def _panel_step(self, frame: np.ndarray) -> bool:
        """面板主流程：我方战队找绿行序号 → 敌方战队找同序号行 → 在地图上查看。"""
        flags = self.ctx.flags

        # 点敌方行后弹出的“在地图上查看”：点它回到地图并弹出该敌人信息卡
        view = self.ctx.matcher.match(frame, self.VIEW_ON_MAP_BTN, threshold=0.90)
        if view:
            logger.info("联赛：点击弹窗里的“在地图上查看”")
            flags.pop("league_phase", None)
            flags.pop("league_own_slot", None)
            flags.pop("league_scrolls", None)
            self.ctx.actions.tap(*view.center)
            return True

        phase = flags.get("league_phase")
        if phase is None:
            # 刚打开面板：先点“我方战队”页签，开始找自己
            flags["league_phase"] = "own"
            flags["league_scrolls"] = 0
            logger.info("联赛：面板已打开，点击“我方战队”页签")
            self.ctx.actions.tap(*self.OUR_TAB_POS)
            return True
        if phase == "own":
            return self._find_own_slot(frame)
        if phase == "enemy":
            return self._find_enemy_row(frame)
        return False

    def _find_own_slot(self, frame: np.ndarray) -> bool:
        """我方战队页签：找到背景为绿色的自己那一行，读出序号。"""
        flags = self.ctx.flags
        green = self._detect_green_row(frame)
        if green is not None:
            slot = self._read_slot_at(frame, green[1] + green[3] // 2)
            if slot is not None:
                flags["league_own_slot"] = slot
                flags["league_phase"] = "enemy"
                flags["league_scrolls"] = 0
                logger.info("联赛：我是 %d 号，切到“敌方战队”找对应目标", slot)
                self.ctx.actions.tap(*self.ENEMY_TAB_POS)
                return True
            logger.info("联赛：找到绿行但读不出序号，继续滚动")
        return self._scroll_list(frame)

    def _find_enemy_row(self, frame: np.ndarray) -> bool:
        """敌方战队页签：找到与自己序号相同的那一行，点开。"""
        flags = self.ctx.flags
        target = flags.get("league_own_slot")
        if target is None:
            # 没有自己序号（异常），退回我方页签重找
            flags["league_phase"] = "own"
            flags["league_scrolls"] = 0
            self.ctx.actions.tap(*self.OUR_TAB_POS)
            return True
        if time.time() - flags.get("league_scroll_at", 0.0) < 1.0:
            return True
        for cy, box in self._detect_row_numbers(frame):
            if self._ocr_slot(frame, box) == target:
                logger.info("联赛：敌方战队里找到 %d 号，点击该行", target)
                self.ctx.actions.tap(self.ROW_TAP_X, cy)
                return True
        return self._scroll_list(frame)

    def _scroll_list(self, frame: np.ndarray) -> bool:
        """成员列表向下滚动，露出更靠下的成员。"""
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("league_scroll_at", 0.0) < 1.0:
            return True
        scrolls = flags.get("league_scrolls", 0)
        if scrolls >= self.LIST_SCROLL_MAX:
            logger.warning("联赛：列表滚到底仍未找到目标，退出联赛")
            return self._leave_map(frame, stop_session=False)
        flags["league_scrolls"] = scrolls + 1
        flags["league_scroll_at"] = now
        x1, y1, x2, y2 = self.LIST_SWIPE
        logger.info("联赛：向下滚动成员列表（%d/%d）", scrolls + 1,
                    self.LIST_SCROLL_MAX)
        self.ctx.actions.swipe(x1, y1, x2, y2, 0.4)
        return True

    # ---- 行号 / 绿行 视觉检测 ----

    def _detect_green_row(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        """找到成员列表里背景为绿色的那一行（自己），返回 (x, y, w, h)。"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([35, 50, 60]),
                           np.array([85, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        best = None
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if w < 400 or not (30 <= h <= 150) or w * h < 15000 or y < 150:
                continue
            if best is None or w * h > best[2] * best[3]:
                best = (x, y, w, h)
        return best

    def _detect_row_numbers(self, frame: np.ndarray) -> list[tuple[int, tuple[int, int, int, int]]]:
        """检测行号列里的白字数字，返回 [(centerY, (x, y, w, h))]，按 y 排序。

        行号是白字黑描边（如“6.”），紧跟其右的蓝星 TH 徽章数字要避开，
        所以只框 x 在 ROW_X0..ROW_X1 这一窄列。
        """
        area = frame[self.ROW_Y0:self.ROW_Y1, self.ROW_X0:self.ROW_X1]
        if area.size == 0:
            return []
        hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 2] > 230) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
        rows: list[tuple[int, tuple[int, int, int, int]]] = []
        for c in cv2.findContours(white, cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if not (11 <= h <= 28 and 6 <= w <= 45):
                continue
            cy = self.ROW_Y0 + y + h // 2
            rows.append((cy, (self.ROW_X0 + x, self.ROW_Y0 + y, w, h)))
        rows.sort(key=lambda r: r[0])
        return rows

    def _read_slot_at(self, frame: np.ndarray, cy: int) -> int | None:
        """读 centerY 最接近 cy 的那一行号。"""
        rows = self._detect_row_numbers(frame)
        if not rows:
            return None
        best = min(rows, key=lambda r: abs(r[0] - cy))
        if abs(best[0] - cy) > 30:
            return None
        return self._ocr_slot(frame, best[1])

    def _ocr_slot(self, frame: np.ndarray,
                  box: tuple[int, int, int, int]) -> int | None:
        """行号白字 OCR：多阈值 × 多放大 × 多 psm 投票。"""
        x, y, w, h = box
        crop = frame[max(0, y - 5):y + h + 5, max(0, x - 8):x + w + 8]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        votes: Counter[int] = Counter()
        for thr in (235, 245, 252):
            for scale in (6, 9):
                big = cv2.resize(gray, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC)
                mask = (big > thr).astype(np.uint8) * 255
                mask = cv2.copyMakeBorder(255 - mask, 25, 25, 25, 25,
                                          cv2.BORDER_CONSTANT, value=255)
                for psm in (7, 8, 10, 13):
                    text = pytesseract.image_to_string(
                        mask, config=f"--psm {psm} -c "
                                     f"tessedit_char_whitelist=0123456789")
                    digits = "".join(ch for ch in text if ch.isdigit())
                    if digits:
                        votes[int(digits)] += 1
        return votes.most_common(1)[0][0] if votes else None

    # ---- 进攻链路（与部落战一致） ----

    def _attack_target(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.TARGET_ATTACK_BTN, threshold=0.90)
        if m:
            logger.info("联赛：敌方目标信息里点击“进攻”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _confirm_army(self, frame: np.ndarray) -> bool:
        now = time.time()
        flags = self.ctx.flags
        if flags.get("league_army_tries", 0) >= self.ARMY_MAX_TRIES:
            logger.warning("联赛：连点 %d 次“进攻”仍未进战斗（多半已无剩余进攻次数），退出联赛",
                           self.ARMY_MAX_TRIES)
            return self._leave_map(frame)
        if now - flags.get("league_army_at", 0.0) < self.ARMY_TAP_COOLDOWN:
            return True
        seen = flags.get("league_army_seen_at")
        if seen is None:
            flags["league_army_seen_at"] = now
            return True
        if now - seen < self.ARMY_SETTLE:
            return True
        m = self.ctx.matcher.match(frame, self.ARMY_ATTACK_BTN, threshold=0.90)
        if m:
            logger.info("联赛：配兵页点击“进攻”")
            flags["league_army_at"] = now
            flags["league_army_tries"] = flags.get("league_army_tries", 0) + 1
            flags.pop("league_army_seen_at", None)
            flags["attack_accepted"] = True
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _confirm_attack(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.CONFIRM_ATTACK_BTN, threshold=0.95)
        if m:
            self.ctx.flags["attack_accepted"] = True
            logger.info("联赛：确认进攻，进入部署")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    # ---- 收尾 ----

    def _back_to_map(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.RESULT_MAP_BTN, threshold=0.85)
        if m:
            logger.info("联赛：结算页点击“战争地图”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _after_battle(self, frame: np.ndarray) -> bool:
        flags = self.ctx.flags
        flags["needs_home"] = False
        flags["league_army_tries"] = 0
        logger.info("联赛：本账号今日已打完一场")
        self._mark_today_done()
        return self._leave_map(frame)

    def _leave_map(self, frame: np.ndarray, stop_session: bool = True) -> bool:
        """从联赛地图退出回村。

        stop_session=False 用于准备日：只是确认了不能打，本账号还要照常进攻。
        """
        flags = self.ctx.flags
        if flags.get("league_done"):
            return self._tap_back(frame)
        flags["league_done"] = True
        flags["needs_home"] = True
        if stop_session and self.ctx.session is not None:
            self.ctx.session.stop()
        logger.info("联赛：回营退出")
        return self._tap_back(frame)

    def _tap_back(self, frame: np.ndarray) -> bool:
        now = time.time()
        if now - self.ctx.flags.get("league_back_at", 0.0) < \
                self.ctx.config.league.back_interval:
            return True
        self.ctx.flags["league_back_at"] = now
        m = self.ctx.matcher.match(frame, self.BACK_BTN, threshold=0.85)
        if m:
            self.ctx.actions.tap(*m.center)
        else:
            logger.info("联赛：未找到回营按钮，按返回键")
            self.ctx.adb.key_back()
        return True
