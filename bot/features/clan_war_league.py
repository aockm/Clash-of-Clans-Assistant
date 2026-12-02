import logging
import time

import numpy as np

from bot.features.base import Feature
from bot.states.base import GameState

logger = logging.getLogger(__name__)


class ClanWarLeague(Feature):
    """部落联赛（CWL）：每月一次，联赛期间每个账号每天打一场。

    流程：主村庄 → 联赛入口 → 联赛总览页 → 战争地图 → 去敌军 → 推荐目标 →
         敌方信息“进攻” → 配兵页“进攻” → 确认进攻 → 下兵。

    状态流：MainVillage → ClanWarLeague(总览) → ClanWar(我军侧) → ClanWarEnemy →
            ClanWarTarget → ArmySetup → ClanWarConfirm → Battle。

    战争地图之后的部分和部落战完全一致，复用同一套模板；差别只在入口多一页
    联赛总览，且每个账号每天限打一场（用 Redis 按日期记录已打账号）。
    """

    name = "clan_war_league"

    ENTRY_BTN = "main_village_league_btn"          # 主村庄进入联赛的按钮（十字剑图标）
    ENTRY_BTN_TOP = "main_village_league_btn_top"  # 同上，只截按钮上半部（红点角标有无都能认）
    LEAGUE_MAP_BTN = "league_war_map_btn"          # 联赛总览页的“战争地图”入口
    GO_ENEMY_BTN = "clan_war_go_enemy_btn"         # 右侧“去敌军”切换按钮（复用部落战模板）
    GO_SELF_BTN = "clan_war_go_self_btn"           # 右侧“去我军”切换按钮
    RECOMMEND_BTN = "clan_war_recommend_target"    # 敌军地图上的“推荐目标”标记
    TARGET_ATTACK_BTN = "clan_war_attack_btn"      # 敌方目标信息里的“进攻”
    ARMY_ATTACK_BTN = "army_setup_attack_btn"      # 复用配兵页“进攻”
    CONFIRM_ATTACK_BTN = "clan_war_confirm_btn"    # 确认进攻弹窗里的“进攻”
    BACK_BTN = "clan_war_back_btn"                 # 战争地图左上/左下的返回按钮
    RESULT_MAP_BTN = "clan_war_result_map_btn"     # 结算页“战争地图”按钮

    SWIPE_DURATION = 0.5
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
            # 本账号配额用完（或本轮只做升级）：别再挑新目标，直接退出战争地图回村
            if state in (GameState.CLAN_WAR, GameState.CLAN_WAR_ENEMY):
                return self._finish_league(frame)
            return False

        if state == GameState.MAIN_VILLAGE:
            flags.pop("league_active", None)
            if flags.get("league_done"):
                return False
            if self._today_done():
                # 今天已经打过，别再点入口反复进图
                return False
            return self._enter_league(frame)
        if state == GameState.CLAN_WAR_LEAGUE:
            flags["league_active"] = True
            return self._enter_map(frame)
        if state == GameState.CLAN_WAR:
            flags["league_active"] = True
            if flags.get("league_done"):
                return self._tap_back(frame)
            return self._go_enemy(frame)
        if state == GameState.CLAN_WAR_ENEMY:
            flags["league_active"] = True
            return self._on_enemy_map(frame)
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

    # ---- 各状态动作 ----

    def _back_to_map(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.RESULT_MAP_BTN, threshold=0.85)
        if m:
            logger.info("联赛：结算页点击“战争地图”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _enter_league(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.ENTRY_BTN, threshold=0.75)
        if m is None:
            m = self.ctx.matcher.match(frame, self.ENTRY_BTN_TOP, threshold=0.75)
            if m is not None:
                m.center = (m.center[0], m.center[1] + 14)
        if m:
            self.ctx.flags["league_active"] = True
            logger.info("进入部落联赛")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _enter_map(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.LEAGUE_MAP_BTN, threshold=0.85)
        if m:
            logger.info("联赛：总览页点击“战争地图”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _go_enemy(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.GO_ENEMY_BTN, threshold=0.85)
        if m:
            logger.info("联赛：点击“去敌军”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _on_enemy_map(self, frame: np.ndarray) -> bool:
        flags = self.ctx.flags
        if flags.get("league_done"):
            return self._tap_back(frame)
        if flags.get("needs_home"):
            return self._after_battle(frame)
        return self._pick_target(frame)

    def _pick_target(self, frame: np.ndarray) -> bool:
        targets = self.ctx.matcher.match_all(frame, self.RECOMMEND_BTN,
                                             threshold=0.80)
        if targets:
            self.ctx.flags.pop("league_scrolls", None)
            self.ctx.flags.pop("league_scroll_at", None)
            logger.info("联赛：点击推荐目标")
            self.ctx.actions.tap(*targets[0].center)
            return True
        return self._scroll_map(frame)

    def _scroll_map(self, frame: np.ndarray) -> bool:
        flags = self.ctx.flags
        cfg = self.ctx.config.league
        now = time.time()
        if now - flags.get("league_scroll_at", 0.0) < cfg.scroll_interval:
            return True

        scrolls = flags.get("league_scrolls", 0)
        if scrolls >= cfg.scroll_max:
            logger.warning("联赛：扫描 %d 步仍未找到推荐目标，结束联赛", scrolls)
            return self._finish_league(frame)

        flags["league_scrolls"] = scrolls + 1
        flags["league_scroll_at"] = now
        if scrolls < cfg.map_prep_scrolls:
            logger.info("联赛：地图回到顶部（%d/%d）", scrolls + 1,
                        cfg.map_prep_scrolls)
            self.ctx.actions.swipe(cfg.map_x, cfg.map_swipe_top,
                                   cfg.map_x, cfg.map_swipe_bottom,
                                   self.SWIPE_DURATION)
        else:
            logger.info("联赛：向下扫描地图（%d/%d）",
                        scrolls + 1 - cfg.map_prep_scrolls,
                        cfg.scroll_max - cfg.map_prep_scrolls)
            self.ctx.actions.swipe(cfg.map_x, cfg.map_swipe_bottom,
                                   cfg.map_x, cfg.map_swipe_top,
                                   self.SWIPE_DURATION)
        return True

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
            return self._finish_league(frame)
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

    def _after_battle(self, frame: np.ndarray) -> bool:
        flags = self.ctx.flags
        flags["needs_home"] = False
        flags["league_army_tries"] = 0
        logger.info("联赛：本账号今日已打完一场")
        self._mark_today_done()
        return self._finish_league(frame)

    def _finish_league(self, frame: np.ndarray) -> bool:
        flags = self.ctx.flags
        if flags.get("league_done"):
            return self._tap_back(frame)
        flags["league_done"] = True
        flags["needs_home"] = True
        self.ctx.session.stop()
        logger.info("联赛结束，返回主村庄")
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
            logger.info("联赛：未找到返回按钮，按返回键")
            self.ctx.adb.key_back()
        return True
