import logging
import time

import numpy as np

from bot.features.base import Feature
from bot.states.base import GameState

logger = logging.getLogger(__name__)


class ClanWarLeague(Feature):
    """部落联赛（CWL）：每月一次，联赛期间每个账号每天打一场。

    实际流程（和部落战不一样，没有“我军/敌军”切换）：
      主村庄 → 左下角“部落”按钮 → 弹出“部落对战联赛” → 绿色“去查看”
      → 联赛战争地图（敌我双方基地都在同一张地图上，可以左右拖动）
      → 点敌方基地 → “进攻” → 配兵 → 确认 → 下兵。

    顶部红字是“准备日”还是“战斗日”决定了能不能打：
      准备日不能进攻，进去确认一下就回营，本账号接着打常规战；
      只有战斗日才走进攻流程。
    """

    name = "clan_war_league"

    ENTRY_BTN = "main_village_clan_btn"      # 主村庄左下角“部落”按钮
    GO_BTN = "league_go_btn"                # 联赛弹窗里的绿色“去查看”
    SEASON_BTN = "league_season_btn"        # 联赛地图右下角“赛季信息”（地图标识）
    PREP_DAY = "league_prep_day"            # 顶部红字“准备日”：当天还不能进攻
    ENEMY_BASES = ("league_enemy_base", "league_enemy_base2")  # 敌方基地两种外观
    TARGET_ATTACK_BTN = "clan_war_attack_btn"    # 敌方信息卡片里的“进攻!”（复用部落战）
    SCOUT_BTN = "league_scout_btn"               # 卡片上的“侦察”：用来判断卡片已弹出
    ARMY_ATTACK_BTN = "army_setup_attack_btn"    # 配兵页“进攻”
    CONFIRM_ATTACK_BTN = "clan_war_confirm_btn"  # 确认进攻弹窗里的“进攻”
    BACK_BTN = "clan_war_back_btn"               # 左下角“回营”
    RESULT_MAP_BTN = "clan_war_result_map_btn"   # 结算页“战争地图”
    # 扫不到敌方基地时的兜底点位：右列（敌方侧）常见基地位置（视频坐标）
    FALLBACK_POINTS = ((760, 250), (900, 300), (780, 430))

    SWIPE_DURATION = 0.6
    PICK_COOLDOWN = 1.2        # 两次点基地/进攻的最小间隔（秒）
    PICK_MAX_TRIES = 6         # 连点几次基地都弹不出可用的“进攻”就收工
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
            return self._pick_target(frame)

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

    # ---- 联赛地图：找目标 ----

    def _pick_target(self, frame: np.ndarray) -> bool:
        """敌方基地和我方在同一张地图上，左右两列按序号对齐，上下滑动找。

        先找任意敌方基地点开信息卡再点“进攻”；整张图都扫不到时，退回点右列
        固定位置——那一行就是自己序号对应的敌方目标（我方在左、敌方在右）。
        """
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("league_pick_at", 0.0) < self.PICK_COOLDOWN:
            return True

        # 已经点开某个基地的信息卡片：卡片里的“进攻!”直接复用部落战模板
        atk = self.ctx.matcher.match(frame, self.TARGET_ATTACK_BTN,
                                     threshold=0.90)
        if atk:
            flags["league_pick_at"] = now
            flags["league_pick_tries"] = 0
            logger.info("联赛：点击信息卡片里的“进攻”")
            self.ctx.actions.tap(*atk.center)
            return True

        # 卡片已经弹出，但“进攻!”不可点（这个账号今天的次数用完了）：
        # 别再挨个点基地，直接回营去正常打常规战
        if self.ctx.matcher.match(frame, self.SCOUT_BTN, threshold=0.85):
            logger.info("联赛：卡片里没有可用的“进攻”按钮（今日次数已用完），回营")
            return self._leave_map(frame, stop_session=False)

        # 敌方基地外观随大本等级有两种（浅灰圆顶 / 灰石城堡），两个模板轮流找
        for name in self.ENEMY_BASES:
            hits = self.ctx.matcher.match_all(frame, name, threshold=0.80)
            if hits:
                tries = flags.get("league_pick_tries", 0)
                if tries >= self.PICK_MAX_TRIES:
                    logger.warning("联赛：连点 %d 次基地都没弹出可进攻的卡片，回营",
                                   tries)
                    return self._leave_map(frame, stop_session=False)
                flags["league_pick_tries"] = tries + 1
                flags["league_pick_at"] = now
                flags.pop("league_scrolls", None)
                logger.info("联赛：点击敌方基地 %s（第 %d 次）", hits[0].center,
                            tries + 1)
                self.ctx.actions.tap(*hits[0].center)
                return True
        return self._scroll_map(frame)

    def _scroll_map(self, frame: np.ndarray) -> bool:
        """当前视野没有敌方基地：上下拖动地图继续找。"""
        flags = self.ctx.flags
        cfg = self.ctx.config.league
        now = time.time()
        if now - flags.get("league_scroll_at", 0.0) < cfg.scroll_interval:
            return True

        scrolls = flags.get("league_scrolls", 0)
        if scrolls >= cfg.scroll_max:
            return self._pick_own_slot(frame)

        flags["league_scrolls"] = scrolls + 1
        flags["league_scroll_at"] = now
        logger.info("联赛：上下滑动地图找敌方基地（%d/%d）", scrolls + 1,
                    cfg.scroll_max)
        # 手指往下滑 = 视野往上看，从地图底部一路往上扫
        self.ctx.actions.swipe(cfg.map_x, cfg.map_swipe_top,
                               cfg.map_x, cfg.map_swipe_bottom,
                               self.SWIPE_DURATION)
        return True

    def _pick_own_slot(self, frame: np.ndarray) -> bool:
        """整张图扫下来都没匹配到敌方基地：点右列固定位置。

        地图上我方基地在左列、敌方在右列，同一行的序号是一样的；
        点右列任意一行就是打自己这一序号对应的对手。
        """
        flags = self.ctx.flags
        idx = flags.get("league_slot_idx", 0)
        if idx >= len(self.FALLBACK_POINTS):
            logger.warning("联赛：扫完全图仍找不到敌方基地，结束联赛")
            return self._leave_map(frame)
        flags["league_slot_idx"] = idx + 1
        x, y = self.FALLBACK_POINTS[idx]
        logger.info("联赛：改用右列固定位置 %s 打对应序号目标", (x, y))
        self.ctx.actions.tap(x, y)
        return True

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
