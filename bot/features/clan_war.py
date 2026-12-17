import logging
import time
from collections import Counter

import cv2
import numpy as np
import pytesseract

from bot.features.base import Feature
from bot.states.base import GameState

logger = logging.getLogger(__name__)


class ClanWar(Feature):
    """部落战：主村庄 → 去查看 → 战争地图 → 对战信息 → 我方/敌方同序号 → 进攻 → 配兵 → 确认 → 下兵。

    部落战地图和联赛是同一套版式：敌我双方基地同屏，右下角“对战信息”打开面板，
    面板顶部是“我方战队/敌方战队”两个页签。自己那一行是绿色高亮，读出序号后在
    敌方页签里找同序号那一行，点弹窗里的“在地图上查看”回到地图，再点信息卡“进攻”。

    部落战每个号有两场进攻（clan_war.attacks_per_session）：
      第 1 场打与自己同序号的敌人；
      第 2 场换一个没打过的序号（从自己序号往两边依次往外扩），
      打过哪几号记在 clan_war_attacked_slots 里，不会再打第二遍。

    状态流：MainVillage → CLAN_WAR_LEAGUE（战争地图 / 对战信息面板）→
            CLAN_WAR_TARGET（敌方基地信息卡）→ ArmySetup → CLAN_WAR_CONFIRM → Battle。

    顶栏“准备日”和“战争已结束”弹窗说明当天不能进攻，命中后本轮直接跳过。

    注：右下角“对战信息”的部落战截图还没裁，先拿联赛的 league_info_btn 顶；
    裁好后存成 assets/templates/clan_war_info_btn.png 就会自动优先用新的。
    """

    name = "clan_war"

    ENTRY_BTN = "main_village_clan_btn"      # 主村庄左下角“部落”按钮
    GO_BTN = "league_go_btn"                 # 联赛/部落战弹窗里的绿色“去查看”（点了直接进部落战）
    PREP_DAY = "league_prep_day"             # 顶栏红字“准备日”：当天不能进攻
    WAR_ENDED = "league_war_ended"           # “战争已结束”弹窗：上一场结束、下一场准备中
    INFO_BTN = "clan_war_info_btn"           # 右下角“对战信息”（部落战自己的截图）
    INFO_BTN_FALLBACK = "league_info_btn"    # 新截图还没裁时先用联赛那张
    PANEL_TAB = "league_panel_tab"           # 面板顶部页签（判“对战信息面板”是否打开）
    VIEW_ON_MAP_BTN = "league_view_on_map_btn"   # 点敌方行后弹窗里的“在地图上查看”
    REATTACK_DIALOG = "clan_war_reattack_dialog"  # 点已被打过的基地时的“确认进攻”弹窗
    CONFIRM_OK_BTN = "popup_confirm_btn"          # 该弹窗里的绿色“确定”
    TARGET_ATTACK_BTN = "clan_war_attack_btn"    # 敌方基地信息卡里的“进攻”
    ARMY_ATTACK_BTN = "army_setup_attack_btn"    # 配兵页“进攻”
    CONFIRM_ATTACK_BTN = "clan_war_confirm_btn"  # 确认进攻弹窗里的“进攻”
    BACK_BTN = "clan_war_back_btn"               # 战争地图上的返回按钮
    RESULT_MAP_BTN = "clan_war_result_map_btn"   # 结算页“战争地图”按钮

    # ---- 对战信息面板里的固定点击点 / 几何（视频坐标，实机 1600x720 截图实测） ----
    # 部落战面板比联赛多一块部落信息头，成员列表只占底部两行左右
    OUR_TAB_POS = (704, 42)        # “我方战队”页签
    ENEMY_TAB_POS = (801, 42)      # “敌方战队”页签
    ROW_X0, ROW_X1 = 255, 295      # 行号数字列的 x 范围
    ROW_Y0, ROW_Y1 = 200, 570      # 成员列表行 y 范围（面板整体会向上滚动，列表能顶到 y≈200）
    ENEMY_LIST_Y0 = 200            # 敌方页签成员列表起始 y（同为滚动后的上边界）
    ROW_TAP_X = 640                # 点某一行的 x（点在行主体上，避开行号列）
    LIST_SWIPE = (640, 530, 640, 455)  # 列表向下滚动（手指上滑，露出更靠下的成员）
    GREEN_ROW_MIN_H = 15           # 贴到面板底边时绿行只露出一半，放宽高度下限

    # 地图状态：三种都当“在战争地图上”，不同版本认出来的状态名不一样
    MAP_STATES = (GameState.CLAN_WAR, GameState.CLAN_WAR_ENEMY,
                  GameState.CLAN_WAR_LEAGUE)

    SWIPE_DURATION = 0.5
    PICK_COOLDOWN = 1.5        # 两次点“对战信息”/敌方基地的最小间隔（等面板/信息卡弹出）
    PANEL_TAP_COOLDOWN = 3.0   # 点“对战信息”后等面板加载的时间，期间别再点（会把它点关掉）
    LIST_SCROLL_MAX = 12       # 成员列表滚动次数上限（找不到就收工）
    ARMY_TAP_COOLDOWN = 15.0   # 配兵页点“进攻”后等服务器进战斗的时间，期间不重复点
    ARMY_SETTLE = 1.5          # 配兵页刚弹出时点“进攻”会被游戏吞掉，等页面稳定再点
    ARMY_MAX_TRIES = 4         # 配兵页最多点几次“进攻”，仍不进战斗就收工（服务器慢时要等近 1 分钟）
    GRAY_MAX_TRIES = 4         # 连续几个目标进攻按钮都是灰色（已被打过）就放弃本轮
    GRAY_COOLDOWN = 2.0        # 两次处理灰色目标的最小间隔（等画面回地图）
    MAP_BLANK_POS = (640, 120)  # 战争地图上方空地：点一下取消选中的基地、关掉信息卡

    def run(self) -> bool:
        cfg = self.ctx.config.clan_war
        if not cfg.enabled:
            return False

        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False

        flags = self.ctx.flags
        state = self.ctx.classifier.classify(frame).state

        # 准备日/上一场已结束：本轮打不了，下一轮（下次切到这个账号）再看
        if flags.get("clan_war_skip_round"):
            # 已经确认打不了：还停在战争地图上就继续往回点，回村后不再进图
            if state in self.MAP_STATES:
                return self._tap_back(frame)
            return False
        if self._is_prep_day(frame):
            return self._skip_round(frame, state)

        # 点的基地已经被部落打过（拿到过 1 星）：游戏会弹“确认进攻”，点“确定”继续打。
        # 配兵页那个确认进攻弹窗交给下面的 CLAN_WAR_CONFIRM 分支，这里别抢
        if state != GameState.CLAN_WAR_CONFIRM and self._confirm_reattack(frame):
            return True

        if state == GameState.CLAN_WAR_RESULT:
            # 结算页只有“战争地图”按钮，点回去继续后面的收尾流程
            return self._back_to_map(frame)

        # 对战信息面板盖在战争地图上：地图上的按钮没被盖住，分类器仍会判成
        # CLAN_WAR_LEAGUE，所以要在状态分支之前优先判面板是否打开。
        if self.ctx.matcher.match(frame, self.PANEL_TAB, threshold=0.90):
            flags["clan_war_active"] = True
            return self._panel_step(frame)

        session = self.ctx.session
        if session is not None and session.should_stop():
            # 本账号配额用完（或本轮只做升级）：别再挑新目标，直接退出战争地图回村
            if state in self.MAP_STATES:
                return self._finish_war(frame)
            return False

        if state == GameState.MAIN_VILLAGE:
            flags.pop("clan_war_active", None)
            flags.pop("clan_war_phase", None)
            if flags.get("clan_war_done"):
                # 本轮部落战已收工，别再点入口反复进图；下个账号切号时 flags 会清空
                return False
            # 只有被选进参战名单的成员才能攻击：村庄上（部落面板还没点开时）看一眼
            # 战争按钮上的红色数字。点了“部落”按钮之后这个按钮就被面板盖住了，
            # 所以每个账号只在第一次看到干净村庄时读一次，结果缓存起来后面不再读。
            can = flags.get("clan_war_can_attack")
            if can is None and not flags.get("clan_war_probed"):
                can = flags["clan_war_can_attack"] = self._can_attack(frame)
                if not can:
                    logger.info("部落战：战争按钮上没有红色数字，这个号这场不能攻击，跳过")
            if can is False:
                return False
            return self._enter_war(frame)
        if state in self.MAP_STATES:
            flags["clan_war_active"] = True
            if flags.get("clan_war_done"):
                return self._tap_back(frame)
            if flags.get("needs_home"):
                return self._after_battle(frame)
            # 敌方基地信息卡：绿色“进攻”可打，灰色说明这个号的进攻次数已用完
            if self._on_target_card(frame):
                return True
            return self._enter_panel(frame)
        if state == GameState.CLAN_WAR_TARGET:
            return self._attack_target(frame)
        if state == GameState.ARMY_SETUP and flags.get("clan_war_active"):
            return self._confirm_army(frame)
        if state == GameState.CLAN_WAR_CONFIRM:
            return self._confirm_attack(frame)
        return False

    # ---- 准备日：本轮跳过 ----

    def _is_prep_day(self, frame: np.ndarray) -> bool:
        """当天还打不了：地图顶栏“准备日”红字，或“战争已结束”弹窗。"""
        if self.ctx.matcher.match(frame, self.PREP_DAY, threshold=0.80):
            return True
        return bool(self.ctx.matcher.match(frame, self.WAR_ENDED, threshold=0.85))

    def _skip_round(self, frame: np.ndarray, state: GameState) -> bool:
        """准备日/上一场已结束：标记本轮跳过，能回村就回村，不占常规进攻场次。"""
        flags = self.ctx.flags
        flags["clan_war_skip_round"] = True
        if self.ctx.matcher.match(frame, self.WAR_ENDED, threshold=0.85):
            # 这个弹窗盖在村庄上，按一下返回键能把弹窗和部落面板一起关掉
            logger.info("部落战：上一场已结束、下一场还在准备，本轮跳过，返回村庄")
            self.ctx.actions.back()
            return True
        logger.info("部落战：还在准备日，本轮跳过，下一轮再检查")
        if state in self.MAP_STATES:
            flags["clan_war_done"] = True
            flags["needs_home"] = True
            return self._tap_back(frame)
        return False

    # ---- 已被打过的基地：确认进攻弹窗 ----

    def _confirm_reattack(self, frame: np.ndarray) -> bool:
        """“确认进攻：您的部落已经从该战争基地赢得 1 星”弹窗：点“确定”接着打。

        别人的战争基地可能已经被部落打掉 1~2 星，这时点“进攻”游戏会先弹确认框；
        不点掉会一直卡在地图上（分类器仍判 CLAN_WAR_LEAGUE，只会去点对战信息）。
        """
        if not self.ctx.matcher.match(frame, self.REATTACK_DIALOG, threshold=0.85):
            return False
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("clan_war_reattack_at", 0.0) < 2.0:
            return True
        btn = self.ctx.matcher.match(frame, self.CONFIRM_OK_BTN, threshold=0.90)
        if btn is None:
            return True
        flags["clan_war_reattack_at"] = now
        logger.info("部落战：该基地已被打过，弹窗点“确定”继续进攻")
        self.ctx.actions.tap(*btn.center)
        return True

    # ---- 主村庄：进战争地图 ----

    # 主村庄左下角战争按钮区域（视频坐标）与红点像素下限
    WAR_BUTTON_AREA = (55, 330, 105, 100)
    WAR_BADGE_RED_MIN = 200

    @staticmethod
    def _can_attack(frame: np.ndarray) -> bool:
        """战争按钮上有没有红色数字：有 = 这个号这场还能攻击。

        部落战只有参战名单里的成员能打，没被选上、或者次数用完，按钮上就没有
        红点。红点里的数字会变（1、2…），模板匹配不稳，直接量这块区域里红色
        像素的最大连通块：带红点时 300+ 像素，没有时只有按钮底色的零星几十像素。
        """
        x, y, w, h = ClanWar.WAR_BUTTON_AREA
        patch = frame[y:y + h, x:x + w]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 120, 120]), np.array([10, 255, 255])),
            cv2.inRange(hsv, np.array([170, 120, 120]), np.array([180, 255, 255])))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        biggest = max((int(s[4]) for s in stats[1:]), default=0)
        return biggest >= ClanWar.WAR_BADGE_RED_MIN

    def _enter_war(self, frame: np.ndarray) -> bool:
        """主村庄：弹窗里已有“去查看”就直接点，否则点左下角“部落”按钮把它叫出来。"""
        flags = self.ctx.flags
        go = self.ctx.matcher.match(frame, self.GO_BTN, threshold=0.85)
        if go:
            flags["clan_war_active"] = True
            flags.pop("clan_war_phase", None)
            flags["clan_war_scrolls"] = 0
            logger.info("部落战：点击弹窗“去查看”")
            self.ctx.actions.tap(*go.center)
            return True
        if flags.get("clan_war_probed"):
            # 本轮已经点过“部落”按钮，别反复点把面板开关来回切
            return False
        entry = self.ctx.matcher.match(frame, self.ENTRY_BTN, threshold=0.75)
        if entry:
            flags["clan_war_probed"] = True
            logger.info("部落战：点击左下角“部落”按钮")
            self.ctx.actions.tap(*entry.center)
            return True
        return False

    # ---- 战争地图：打开对战信息面板 ----

    def _info_btn(self) -> str:
        """右下角“对战信息”用哪张模板：裁了部落战的就用部落战的，否则退回联赛的。"""
        if self.ctx.matcher.has(self.INFO_BTN):
            return self.INFO_BTN
        return self.INFO_BTN_FALLBACK

    def _enter_panel(self, frame: np.ndarray) -> bool:
        """战争地图 → 点右下角“对战信息”打开面板。"""
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("clan_war_panel_at", 0.0) < self.PANEL_TAP_COOLDOWN:
            return True
        info = self.ctx.matcher.match(frame, self._info_btn(), threshold=0.85)
        if info:
            flags["clan_war_panel_at"] = now
            flags.pop("clan_war_phase", None)
            flags["clan_war_scrolls"] = 0
            flags.pop("clan_war_own_read_fails", None)
            logger.info("部落战：点击右下角“对战信息”")
            self.ctx.actions.tap(*info.center)
            return True
        return False

    def _on_target_card(self, frame: np.ndarray) -> bool:
        """“在地图上查看”后弹出的敌方信息卡：判断“进攻”按钮能不能点。

        绿色按钮分类器会判成 CLAN_WAR_TARGET 直接走 _attack_target；这里处理
        灰色按钮（进攻次数用完，分类器仍判 CLAN_WAR_LEAGUE）。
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
            return self._skip_gray_target(frame)
        logger.info("部落战：点击信息卡片里的“进攻”")
        self.ctx.actions.tap(*m.center)
        return True

    def _skip_gray_target(self, frame: np.ndarray) -> bool:
        """进攻按钮是灰色（这个基地已经被打过、或本号次数用完）：换下一个目标。

        灰色说明这一号打不了，不是整个部落战结束：把这一号记进“已打过”的
        黑名单，回面板重新挑一个——挑选顺序还是从自己序号往两边由近到远，
        所以换到的目标仍是最接近自己序号的。连换 GRAY_MAX_TRIES 个都灰色，
        才认为这个号的进攻次数确实用完了，退出部落战。
        """
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("clan_war_gray_at", 0.0) < self.GRAY_COOLDOWN:
            return True
        flags["clan_war_gray_at"] = now
        slot = flags.get("clan_war_target_slot")
        if slot is not None:
            tried = flags.setdefault("clan_war_attacked_slots", [])
            if slot not in tried:
                tried.append(slot)
            count = flags.get("clan_war_gray_tries", 0) + 1
            flags["clan_war_gray_tries"] = count
            flags.pop("clan_war_phase", None)
            flags.pop("clan_war_target_slot", None)
            flags["clan_war_scrolls"] = 0
            if count > self.GRAY_MAX_TRIES:
                logger.warning("部落战：连换 %d 个目标进攻按钮都是灰色，"
                               "这个号多半已无进攻次数，退出部落战", count - 1)
                return self._finish_war(frame)
            logger.info("部落战：%s 号的进攻按钮是灰色（已被打过），"
                        "换成下一个目标（第 %d 次）", slot, count)
        # 关掉基地信息卡回面板重选目标：能点到“对战信息”就直接点，
        # 信息卡把它盖住时先点地图空地取消选中（下一轮再点信息按钮）
        info = self.ctx.matcher.match(frame, self._info_btn(), threshold=0.85)
        self.ctx.actions.tap(*(info.center if info else self.MAP_BLANK_POS))
        return True

    # ---- 对战信息面板：我方找自己，敌方找对应序号 ----

    def _panel_step(self, frame: np.ndarray) -> bool:
        """面板主流程：定目标序号 → 我方战队读自己序号 → 敌方战队找同序号行。"""
        flags = self.ctx.flags

        # 点敌方行后弹出的“在地图上查看”：点它回到地图并弹出该敌人信息卡
        view = self.ctx.matcher.match(frame, self.VIEW_ON_MAP_BTN, threshold=0.90)
        if view:
            logger.info("部落战：点击弹窗里的“在地图上查看”")
            flags.pop("clan_war_phase", None)
            flags["clan_war_scrolls"] = 0
            self.ctx.actions.tap(*view.center)
            return True

        phase = flags.get("clan_war_phase")
        if phase is None:
            if flags.get("clan_war_own_slot") is None:
                # 还不知道自己是几号：先点“我方战队”，把序号读出来
                flags["clan_war_phase"] = "own"
                flags["clan_war_scrolls"] = 0
                flags.pop("clan_war_own_read_fails", None)
                logger.info("部落战：面板已打开，点击“我方战队”页签")
                self.ctx.actions.tap(*self.OUR_TAB_POS)
                return True
            if not self._begin_enemy_phase():
                logger.warning("部落战：已经没有可打的序号了，结束部落战")
                return self._finish_war(frame)
            logger.info("部落战：切到“敌方战队”找 %d 号",
                        flags.get("clan_war_target_slot"))
            self.ctx.actions.tap(*self.ENEMY_TAB_POS)
            return True
        if phase == "own":
            return self._find_own_slot(frame)
        if phase == "enemy":
            return self._find_enemy_row(frame)
        return False

    def _begin_enemy_phase(self) -> bool:
        """定这一场要打几号：打过的不再打，从自己序号往两边依次往外扩。"""
        slot = self._next_slot()
        if slot is None:
            return False
        flags = self.ctx.flags
        flags["clan_war_target_slot"] = slot
        flags["clan_war_phase"] = "enemy"
        flags["clan_war_scrolls"] = 0
        return True

    def _next_slot(self) -> int | None:
        own = self.ctx.flags.get("clan_war_own_slot")
        if own is None:
            return None
        tried = set(self.ctx.flags.get("clan_war_attacked_slots") or [])
        for delta in range(0, 51):
            candidates = [own] if delta == 0 else [own + delta, own - delta]
            for slot in candidates:
                if 1 <= slot <= 50 and slot not in tried:
                    return slot
        return None

    def _find_own_slot(self, frame: np.ndarray) -> bool:
        """我方战队页签：找到背景为绿色的自己那一行，读出序号。"""
        flags = self.ctx.flags
        green = self._detect_green_row(frame)
        if green is not None:
            slot = self._read_own_slot(frame, green)
            if slot is not None:
                flags["clan_war_own_slot"] = slot
                flags.pop("clan_war_own_read_fails", None)
                logger.info("部落战：我是 %d 号", slot)
                if not self._begin_enemy_phase():
                    return self._finish_war(frame)
                logger.info("部落战：切到“敌方战队”找 %d 号",
                            flags.get("clan_war_target_slot"))
                self.ctx.actions.tap(*self.ENEMY_TAB_POS)
                return True
            fails = flags.get("clan_war_own_read_fails", 0) + 1
            flags["clan_war_own_read_fails"] = fails
            if fails >= 6:
                logger.warning("部落战：绿行连续 %d 次读不出序号，本轮放弃部落战", fails)
                return self._finish_war(frame)
            logger.info("部落战：找到绿行但读不出序号（第 %d 次），继续滚动", fails)
        return self._scroll_list(frame)

    def _find_enemy_row(self, frame: np.ndarray) -> bool:
        """敌方战队页签：找到与本场目标序号相同的那一行，点开。"""
        flags = self.ctx.flags
        target = flags.get("clan_war_target_slot")
        if target is None:
            # 没有目标序号（异常），退回我方页签重找
            flags["clan_war_phase"] = "own"
            flags["clan_war_scrolls"] = 0
            self.ctx.actions.tap(*self.OUR_TAB_POS)
            return True
        if time.time() - flags.get("clan_war_scroll_at", 0.0) < 1.0:
            return True

        rows = self._detect_enemy_row_numbers(frame)
        if not rows:
            return self._scroll_list(frame)

        # 顶部兜底：刚切到敌方页签（还没滚动），列表在顶部，第一行就是 1 号。
        # 数字“1”常被 OCR 误认成 7，这里不用 OCR 直接点第一行。
        if target == 1 and flags.get("clan_war_scrolls", 0) == 0:
            logger.info("部落战：敌方战队第一行就是 1 号，点击该行")
            self.ctx.actions.tap(self.ROW_TAP_X, rows[0][0])
            return True

        # 序列拟合：可见行号必然连续（步长 1），用等差序列纠偏 OCR 偶发错误。
        ocred = [(cy, box, self._ocr_row_slot(frame, box)) for cy, box in rows]
        slots = self._fit_slots(ocred)
        for cy, box, value in ocred:
            slot = slots.get(cy) if slots is not None else value
            if slot == target:
                logger.info("部落战：敌方战队里找到 %d 号，点击该行", target)
                self.ctx.actions.tap(self.ROW_TAP_X, cy)
                return True
        return self._scroll_list(frame)

    def _scroll_list(self, frame: np.ndarray) -> bool:
        """成员列表向下滚动，露出更靠下的成员。"""
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("clan_war_scroll_at", 0.0) < 1.0:
            return True
        scrolls = flags.get("clan_war_scrolls", 0)
        if scrolls >= self.LIST_SCROLL_MAX:
            logger.warning("部落战：列表滚到底仍未找到目标，退出部落战")
            return self._finish_war(frame)
        flags["clan_war_scrolls"] = scrolls + 1
        flags["clan_war_scroll_at"] = now
        x1, y1, x2, y2 = self.LIST_SWIPE
        logger.info("部落战：向下滚动成员列表（%d/%d）", scrolls + 1,
                    self.LIST_SCROLL_MAX)
        self.ctx.actions.swipe(x1, y1, x2, y2, 0.4)
        return True

    # ---- 行号读取（与 clan_war_league.py 同一套，改动请两边同步） ----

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
            if w < 400 or not (self.GREEN_ROW_MIN_H <= h <= 150) or w * h < 15000 or y < 80:
                continue
            if best is None or w * h > best[2] * best[3]:
                best = (x, y, w, h)
        return best

    def _detect_row_numbers(self, frame: np.ndarray) -> list[tuple[int, tuple[int, int, int, int]]]:
        """检测行号列里的白字数字，返回 [(centerY, (x, y, w, h))]，按 y 排序。

        行号是白字黑描边（如“6.”），紧跟其右的蓝星 TH 徽章数字要避开，
        所以只框 x 在 ROW_X0..ROW_X1 这一窄列。
        部落战面板里我方/敌方行号都是深色字，白字一个都框不到，这时退回暗色检测。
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
        return rows or self._detect_enemy_row_numbers(frame)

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

    # ---- 进攻链路（与联赛一致） ----

    def _attack_target(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.TARGET_ATTACK_BTN, threshold=0.90)
        if m:
            logger.info("部落战：敌方目标信息里点击“进攻”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _confirm_army(self, frame: np.ndarray) -> bool:
        """配兵页点“进攻”。

        点下去到真正进战斗要等服务器几秒，这段时间画面还停在配兵页，
        所以点完先冷却一段时间，别在加载期间重复点；同时提前置位
        attack_accepted，战斗画面一出现 Deployer 就能直接下兵。
        """
        now = time.time()
        flags = self.ctx.flags
        if flags.get("clan_war_army_tries", 0) >= self.ARMY_MAX_TRIES:
            # 进攻次数用完时按钮还能点但不会进战斗，别一直死点
            logger.warning("部落战：连点 %d 次“进攻”仍未进战斗（多半已无剩余进攻次数），退出部落战",
                           self.ARMY_MAX_TRIES)
            return self._finish_war(frame)
        if now - flags.get("clan_war_army_at", 0.0) < self.ARMY_TAP_COOLDOWN:
            return True
        # 页面刚弹出来时的点击会被游戏吞掉，先看清稳定了再点
        seen = flags.get("clan_war_army_seen_at")
        if seen is None:
            flags["clan_war_army_seen_at"] = now
            return True
        if now - seen < self.ARMY_SETTLE:
            return True
        m = self.ctx.matcher.match(frame, self.ARMY_ATTACK_BTN, threshold=0.90)
        if m:
            logger.info("部落战：配兵页点击“进攻”")
            flags["clan_war_army_at"] = now
            flags["clan_war_army_tries"] = flags.get("clan_war_army_tries", 0) + 1
            flags.pop("clan_war_army_seen_at", None)
            flags["attack_accepted"] = True
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _confirm_attack(self, frame: np.ndarray) -> bool:
        # 阈值要高：配兵页的绿色“进攻”按钮和弹窗按钮很像，低了会在配兵页误命中
        m = self.ctx.matcher.match(frame, self.CONFIRM_ATTACK_BTN, threshold=0.95)
        if m:
            flags = self.ctx.flags
            # 确认进攻后进入战斗，交给 Deployer 下兵（其依赖 attack_accepted 置位）
            flags["attack_accepted"] = True
            # 这个序号已经打出去了，第二场别再挑它
            slot = flags.get("clan_war_target_slot")
            if slot is not None:
                done = flags.setdefault("clan_war_attacked_slots", [])
                if slot not in done:
                    done.append(slot)
            logger.info("部落战：确认进攻 %d 号，进入部署", slot if slot else 0)
            # 选目标成功了，灰目标的连换计数清零，下一场重新给足机会
            flags["clan_war_gray_tries"] = 0
            flags.pop("clan_war_gray_at", None)
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _after_battle(self, frame: np.ndarray) -> bool:
        """一场部落战打完回到战争地图：计数，还有场次就回面板挑下一个目标。"""
        flags = self.ctx.flags
        cfg = self.ctx.config.clan_war
        flags["needs_home"] = False
        flags["clan_war_army_tries"] = 0
        flags.pop("clan_war_phase", None)
        flags.pop("clan_war_target_slot", None)
        flags["clan_war_gray_tries"] = 0
        flags.pop("clan_war_gray_at", None)
        flags["clan_war_scrolls"] = 0
        done = flags.get("clan_war_attacks", 0) + 1
        flags["clan_war_attacks"] = done
        logger.info("部落战第 %d 场完成（上限 %d 场）", done, cfg.attacks_per_session)
        if done >= cfg.attacks_per_session:
            return self._finish_war(frame)
        return True

    def _back_to_map(self, frame: np.ndarray) -> bool:
        """部落战结算页：点“战争地图”回到战争地图（结算页第一下点击常被吞，会再点一次）。"""
        m = self.ctx.matcher.match(frame, self.RESULT_MAP_BTN, threshold=0.85)
        if m:
            logger.info("部落战：结算页点击“战争地图”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _finish_war(self, frame: np.ndarray) -> bool:
        """结束部落战：标记完成、停掉会话，并持续点返回直到回到主村庄。"""
        flags = self.ctx.flags
        if flags.get("clan_war_done"):
            return self._tap_back(frame)
        flags["clan_war_done"] = True
        flags["needs_home"] = True   # 保持会话循环，直到回到主村庄
        self.ctx.session.stop()
        logger.info("部落战结束，返回主村庄")
        return self._tap_back(frame)

    def _tap_back(self, frame: np.ndarray) -> bool:
        """从战争地图退出：优先点返回按钮，找不到就按系统返回键。"""
        now = time.time()
        if now - self.ctx.flags.get("clan_war_back_at", 0.0) < \
                self.ctx.config.clan_war.back_interval:
            return True
        self.ctx.flags["clan_war_back_at"] = now
        m = self.ctx.matcher.match(frame, self.BACK_BTN, threshold=0.85)
        if m:
            self.ctx.actions.tap(*m.center)
        else:
            logger.info("部落战：未找到返回按钮，按返回键")
            self.ctx.adb.key_back()
        return True
