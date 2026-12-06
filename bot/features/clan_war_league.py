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
    WAR_ENDED = "league_war_ended"          # “战争已结束”弹窗：上一场结束、下一场准备中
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
    ENEMY_LIST_Y0 = 100            # 敌方页签成员列表起始 y（上方只有“成员 x/y”一行小字）
    ROW_TAP_X = 500                # 点某一行的 x（点在行主体上，避开行号列）
    LIST_SWIPE = (640, 480, 640, 280)  # 列表向下滚动（手指上滑，露出更靠下的成员）

    SWIPE_DURATION = 0.6
    PICK_COOLDOWN = 1.2        # 两次点基地/进攻的最小间隔（秒）
    LIST_SCROLL_MAX = 12       # 列表滚动次数上限（找不到就收工）
    ARMY_WAIT = 600.0          # 配兵页点“进攻”后每轮等 10 分钟，超时回地图重试（不回营）
    ARMY_RETAP = 45.0          # 等待期间补点间隔（游戏偶尔会把这一次点击吞掉）
    ARMY_STUCK_ROUNDS = 2      # 连续几轮（每轮 10 分钟）都进不了战斗才算真卡住，这时才回营
    ARMY_SETTLE = 1.5          # 配兵页刚弹出时点“进攻”会被游戏吞掉，等页面稳定再点

    def run(self) -> bool:
        cfg = self.ctx.config.league
        if not cfg.enabled:
            return False

        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False

        flags = self.ctx.flags
        state = self.ctx.classifier.classify(frame).state

        # 准备日/准备中：联赛这一轮还没开始，打不了。本轮直接跳过联赛，
        # 等下一轮（下次切到这个账号）再进来看看联赛开了没有。
        if flags.get("league_skip_round"):
            return False
        if self._is_prep_day(frame):
            return self._skip_round(frame, state)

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

    # ---- 准备日：本轮跳过 ----

    def _is_prep_day(self, frame: np.ndarray) -> bool:
        """联赛还没开打：地图顶栏“准备日”红字，或“战争已结束”弹窗。"""
        if self.ctx.matcher.match(frame, self.PREP_DAY, threshold=0.80):
            return True
        return bool(self.ctx.matcher.match(frame, self.WAR_ENDED, threshold=0.85))

    def _skip_round(self, frame: np.ndarray, state: GameState) -> bool:
        """准备日/上一场已结束：打不了，标记本轮跳过，能回村就回村，下一轮再看。"""
        flags = self.ctx.flags
        flags["league_skip_round"] = True
        if self.ctx.matcher.match(frame, self.WAR_ENDED, threshold=0.85):
            # 这个弹窗盖在村庄上，按一下返回键能把弹窗和部落面板一起关掉
            logger.info("联赛：上一场已结束、下一场还在准备，本轮跳过，返回村庄")
            self.ctx.actions.back()
            return True
        logger.info("联赛：还在准备日（准备期弹窗），本轮跳过联赛进攻，下一轮再检查")
        if state == GameState.CLAN_WAR_LEAGUE:
            return self._leave_map(frame, stop_session=False)
        if state == GameState.CLAN_WAR_RESULT:
            return self._back_to_map(frame)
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
            # 灰色说明游戏里今天的进攻次数已经用掉（可能是本次运行之前打的），
            # 顺手补记一笔，免得每轮都重新进来确认一遍
            self._mark_today_done()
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
            flags.pop("league_own_read_fails", None)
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
            slot = self._read_own_slot(frame, green)
            if slot is not None:
                flags["league_own_slot"] = slot
                flags["league_phase"] = "enemy"
                flags["league_scrolls"] = 0
                flags.pop("league_own_read_fails", None)
                logger.info("联赛：我是 %d 号，切到“敌方战队”找对应目标", slot)
                self.ctx.actions.tap(*self.ENEMY_TAB_POS)
                return True
            fails = flags.get("league_own_read_fails", 0) + 1
            flags["league_own_read_fails"] = fails
            if fails >= 6:
                logger.warning("联赛：绿行连续 %d 次读不出序号，本轮放弃联赛", fails)
                return self._leave_map(frame, stop_session=False)
            logger.info("联赛：找到绿行但读不出序号（第 %d 次），继续滚动", fails)
        return self._scroll_list(frame)

    def _read_own_slot(self, frame: np.ndarray,
                       green: tuple[int, int, int, int]) -> int | None:
        """绿框内读自己的序号：先框出绿色高亮行，只认这一行里的数字。

        游戏画字的两位数经常被整段读丢十位（12 → 2）。这行的数字是白字黑描边、
        底色是绿色高亮，所以先按亮色连通块数出“这行到底几位数”，位数对不上
        就把读丢的十位补回来，不再去猜整列行号。
        绿行贴着面板上下边缘时数字会被裁掉一截，所以换几种裁剪各认一次。
        """
        x, y, w, h = green
        cy = y + h // 2
        for dx0, dx1, dy, shift in ((2, 52, 14, 0), (2, 60, 16, -4),
                                    (2, 60, 16, 4), (-10, 66, 18, 0)):
            top = max(0, cy + shift - dy)
            crop = frame[top:cy + shift + dy, max(0, x + dx0):x + dx1]
            if crop.size == 0:
                continue
            value, _ = self._vote_digits(crop)
            if value is None:
                continue
            count = self._digit_count(crop)
            if count > len(str(value)):
                tens = self._leading_digit(crop)
                if tens:
                    value = int(f"{tens}{value:0{count - 1}d}")
            if 1 <= value <= 50:
                return value
        return self._read_column_slot(frame, cy)

    def _read_column_slot(self, frame: np.ndarray, cy: int) -> int | None:
        """兜底：整列行号 + 等差序列拟合，再取最接近绿行的那一行。"""
        rows = self._detect_row_numbers(frame)
        if rows:
            ocred = [(c, b, self._ocr_slot(frame, b)[0]) for c, b in rows]
            slots = self._fit_slots(ocred)
            nearest = min(ocred, key=lambda r: abs(r[0] - cy))
            if slots and abs(nearest[0] - cy) <= 40:
                return slots.get(nearest[0])
        return self._read_slot_at(frame, cy)

    @staticmethod
    def _digit_mask(crop: np.ndarray) -> np.ndarray:
        """绿底上的白字：按亮色取掩膜。"""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return ((gray > 235) * 255).astype(np.uint8)

    def _digit_count(self, crop: np.ndarray) -> int:
        """这行数字有几位：白字互不相连，亮色连通块个数就是位数。"""
        n, _, stats, _ = cv2.connectedComponentsWithStats(
            self._digit_mask(crop), 8)
        return sum(1 for i in range(1, n)
                   if stats[i][4] >= 12 and stats[i][3] >= 8)

    def _leading_digit(self, crop: np.ndarray) -> str:
        """最左边那一位（被读丢的十位）：认不出来但很细很窄时按 1 处理。"""
        mask = self._digit_mask(crop)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        comps = sorted((stats[i][0], i) for i in range(1, n)
                       if stats[i][4] >= 12 and stats[i][3] >= 8)
        if not comps:
            return ""
        _, idx = comps[0]
        x, _, w, _, _ = stats[idx]
        sub = (lab[:, x:x + w] == idx).astype(np.uint8) * 255
        img = cv2.resize(255 - sub, None, fx=8, fy=8,
                         interpolation=cv2.INTER_CUBIC)
        img = cv2.copyMakeBorder(img, 30, 30, 30, 30,
                                 cv2.BORDER_CONSTANT, value=255)
        text = pytesseract.image_to_string(
            img, config="--psm 10 -c tessedit_char_whitelist=0123456789")
        digit = "".join(ch for ch in text if ch.isdigit())
        if digit:
            return digit
        return "1" if w <= 7 else ""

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

        rows = self._detect_enemy_row_numbers(frame)
        if not rows:
            return self._scroll_list(frame)

        # 顶部兜底：刚切到敌方页签（还没滚动），列表在顶部，第一行就是 1 号。
        # 数字“1”常被 OCR 误认成 7，这里不用 OCR 直接点第一行。
        if target == 1 and flags.get("league_scrolls", 0) == 0:
            logger.info("联赛：敌方战队第一行就是 1 号，点击该行")
            self.ctx.actions.tap(self.ROW_TAP_X, rows[0][0])
            return True

        # 序列拟合：可见行号必然连续（步长 1），用等差序列纠偏 OCR 偶发错误。
        ocred = [(cy, box, self._ocr_row_slot(frame, box)) for cy, box in rows]
        slots = self._fit_slots(ocred)
        for cy, box, value in ocred:
            slot = slots.get(cy) if slots is not None else value
            if slot == target:
                logger.info("联赛：敌方战队里找到 %d 号，点击该行", target)
                self.ctx.actions.tap(self.ROW_TAP_X, cy)
                return True
        return self._scroll_list(frame)

    def _ocr_row_slot(self, frame: np.ndarray,
                      box: tuple[int, int, int, int]) -> int | None:
        """行号 OCR：白字黑描边和深字亮底两种画法都试，取投票更多的那个。"""
        bright, bright_votes = self._ocr_slot(frame, box)
        dark, dark_votes = self._ocr_dark_slot(frame, box)
        if bright is None:
            return dark
        if dark is None:
            return bright
        return bright if bright_votes >= dark_votes else dark

    def _fit_slots(self, ocred: list[tuple[int, tuple[int, int, int, int], int | None]]
                   ) -> dict[int, int] | None:
        """按“行距栅格 + 相邻行号连续”拟合行号，返回 {centerY: 序号}。

        检测常会漏掉某几行的数字，所以不能假设认出来的行就是连续的：
        先用行距把每个框换算成“第几行”，再整体找起始序号，这样漏检也不会
        把后面的序号整体带偏。两位数的十位常被漏读（11 → 1），“末位相同”
        也算部分吻合。
        """
        n = len(ocred)
        if n < 2:
            return None
        vals = [v for _, _, v in ocred]
        if any(v is None for v in vals):
            return None
        pitch = self._row_pitch([(cy, box) for cy, box, _ in ocred])
        if not pitch:
            return None
        top = ocred[0][0]
        index = [round((cy - top) / pitch) for cy, _, _ in ocred]
        best_offset, best_score = None, 0.0
        lo = max(1, min(vals) - max(index))
        hi = max(vals) + 1
        for offset in range(lo, hi + 1):
            score = sum(self._slot_score(v, offset + i)
                        for v, i in zip(vals, index))
            if score > best_score:
                best_offset, best_score = offset, score
        if best_offset is None or best_score < n * 0.6:
            return None
        return {cy: best_offset + i
                for (cy, _, _), i in zip(ocred, index)}

    @staticmethod
    def _row_pitch(rows: list[tuple[int, tuple[int, int, int, int]]]
                   ) -> float | None:
        """用相邻行号框估算行高：先找最小间距，再用总跨度除以行数，精度更高。"""
        cys = sorted(cy for cy, _ in rows)
        diffs = [b - a for a, b in zip(cys, cys[1:]) if b - a > 10]
        if not diffs:
            return None
        span = cys[-1] - cys[0]
        steps = max(1, round(span / min(diffs)))
        return span / steps

    @staticmethod
    def _slot_score(value: int, expect: int) -> float:
        """单个行号的吻合度：完全一致 > 差 1 > 只对了末位（漏读十位）。"""
        if value == expect:
            return 1.0
        if abs(value - expect) <= 1:
            return 0.7
        if value < 10 and expect >= 10 and value == expect % 10:
            return 0.6
        return 0.0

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
            if w < 400 or not (30 <= h <= 150) or w * h < 15000 or y < 80:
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
        if abs(best[0] - cy) > 40:
            return None
        return self._ocr_slot(frame, best[1])[0]

    def _ocr_slot(self, frame: np.ndarray,
                  box: tuple[int, int, int, int]
                  ) -> tuple[int | None, int]:
        """行号白字 OCR：多阈值 × 多放大 × 多 psm 投票，返回（票数最多的值, 票数）。"""
        x, y, w, h = box
        crop = frame[max(0, y - 5):y + h + 5, max(0, x - 8):x + w + 8]
        if crop.size == 0:
            return None, 0
        return self._vote_digits(crop)

    def _vote_digits(self, crop: np.ndarray) -> tuple[int | None, int]:
        """同一块数字用多组阈值/放大/psm 各认一次再投票。"""
        if crop.size == 0:
            return None, 0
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
        if not votes:
            return None, 0
        value, count = votes.most_common(1)[0]
        return value, count

    def _ocr_dark_slot(self, frame: np.ndarray,
                       box: tuple[int, int, int, int]
                       ) -> tuple[int | None, int]:
        """深字亮底画法的行号 OCR：取暗于阈值的笔画，返回（值, 票数）。"""
        x, y, w, h = box
        crop = frame[max(0, y - 5):y + h + 5, max(0, x - 8):x + w + 8]
        if crop.size == 0:
            return None, 0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        votes: Counter[int] = Counter()
        for thr in (110, 130, 150, 170):
            for scale in (6, 9):
                big = cv2.resize(gray, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC)
                mask = (big < thr).astype(np.uint8) * 255
                mask = cv2.copyMakeBorder(255 - mask, 25, 25, 25, 25,
                                          cv2.BORDER_CONSTANT, value=255)
                for psm in (7, 8, 10, 13):
                    text = pytesseract.image_to_string(
                        mask, config=f"--psm {psm} -c "
                                     f"tessedit_char_whitelist=0123456789")
                    digits = "".join(ch for ch in text if ch.isdigit())
                    if digits:
                        votes[int(digits)] += 1
        if not votes:
            return None, 0
        value, count = votes.most_common(1)[0]
        return value, count

    def _detect_enemy_row_numbers(self, frame: np.ndarray) -> list[tuple[int, tuple[int, int, int, int]]]:
        """检测敌方页签成员列表的深色字行号，返回 [(centerY, (x, y, w, h))]。

        敌我页签行号画法不同：我方是白字黑描边，敌方是深字配黑描边，
        所以这里只按“暗于阈值”的笔画定位，具体数字交给 OCR 两套方案投票。
        """
        area = frame[self.ENEMY_LIST_Y0:self.ROW_Y1, self.ROW_X0:self.ROW_X1]
        if area.size == 0:
            return []
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        dark = (gray < 130).astype(np.uint8) * 255
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
        rows: list[tuple[int, tuple[int, int, int, int]]] = []
        for c in cv2.findContours(dark, cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if not (11 <= h <= 28 and 6 <= w <= 45):
                continue
            cy = self.ENEMY_LIST_Y0 + y + h // 2
            rows.append((cy, (self.ROW_X0 + x, self.ENEMY_LIST_Y0 + y, w, h)))
        rows.sort(key=lambda r: r[0])
        return rows

    # ---- 进攻链路（与部落战一致） ----

    def _attack_target(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.TARGET_ATTACK_BTN, threshold=0.90)
        if m:
            # 新的一次点“进攻”，配兵页的等待计时从头算
            flags = self.ctx.flags
            flags.pop("league_army_since", None)
            flags.pop("league_army_at", None)
            flags.pop("league_attack_confirmed", None)
            logger.info("联赛：敌方目标信息里点击“进攻”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _confirm_army(self, frame: np.ndarray) -> bool:
        """配兵页点“进攻”后等进战斗：从点击起最长等 10 分钟（留给加载）。

        点完“进攻”并确认后就不再重复点了——剩下的时间是服务器把人放进战场
        的加载时间，这期间画面可能还停在配兵页。只有等满 ARMY_WAIT 还没进
        战斗才算卡住：这时退回地图重来，仍不回营（回营会浪费这次进攻机会），
        连续几轮都这样才判定真卡住、回营。
        """
        now = time.time()
        flags = self.ctx.flags
        since = flags.get("league_army_since")
        if since is None:
            flags["league_army_since"] = now
            return True

        if now - since >= self.ARMY_WAIT:
            rounds = flags.get("league_army_rounds", 0) + 1
            flags["league_army_rounds"] = rounds
            for key in ("league_army_since", "league_army_at",
                        "league_attack_confirmed"):
                flags.pop(key, None)
            if rounds >= self.ARMY_STUCK_ROUNDS:
                logger.warning("联赛：连续 %d 轮点“进攻”都进不了战斗，判定卡住，回营",
                               rounds)
                return self._leave_map(frame)
            logger.warning("联赛：等了 %.0f 秒还没进战斗，退回地图重新找目标"
                           "（不回营，避免浪费进攻次数，第 %d 轮）",
                           self.ARMY_WAIT, rounds)
            self.ctx.actions.back()
            flags.pop("league_phase", None)
            return True

        # 已经在确认框点过“进攻”：接下来是加载时间，安静等着，别再点
        if flags.get("league_attack_confirmed"):
            return True

        last = flags.get("league_army_at")
        if last is not None and now - last < self.ARMY_RETAP:
            return True
        if last is None and now - since < self.ARMY_SETTLE:
            return True
        m = self.ctx.matcher.match(frame, self.ARMY_ATTACK_BTN, threshold=0.90)
        if m:
            logger.info("联赛：配兵页点击“进攻”")
            flags["league_army_at"] = now
            flags["attack_accepted"] = True
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _confirm_attack(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.CONFIRM_ATTACK_BTN, threshold=0.95)
        if m:
            flags = self.ctx.flags
            flags["attack_accepted"] = True
            # 确认过了就别再点“进攻”，接下来纯等加载进战斗
            flags["league_attack_confirmed"] = True
            flags["league_army_since"] = time.time()
            logger.info("联赛：确认进攻，进入部署")
            self.ctx.actions.tap(*m.center)
            # 进攻次数在确认这一刻就扣掉了，立刻记账，避免战斗后流程被打断漏记
            self._mark_today_done()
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
        flags.pop("league_army_since", None)
        flags.pop("league_army_at", None)
        flags.pop("league_attack_confirmed", None)
        flags.pop("league_army_rounds", None)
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
