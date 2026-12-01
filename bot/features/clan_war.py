import logging
import time

import numpy as np

from bot.features.base import Feature
from bot.states.base import GameState

logger = logging.getLogger(__name__)


class ClanWar(Feature):
    """部落战：主村庄 → 部落战地图 → 去敌军 → 推荐目标 → 进攻 → 配兵 → 确认 → 下兵。

    状态流：MainVillage → ClanWar(我军侧) → ClanWarEnemy(敌军侧) →
            ClanWarTarget(敌方目标信息) → ArmySetup → ClanWarConfirm → Battle。

    部落战入口在主村庄左下角“战斗”按钮上方（盾牌/部落按钮），点进去后右侧会有
    “去我军/去敌军”切换；敌军侧地图可能比屏幕大，推荐目标找不到时上下滑动查找。
    """

    name = "clan_war"

    ENTRY_BTN = "main_village_clan_war_btn"   # 主村庄进入部落战的按钮
    ENTRY_BTN_TOP = "main_village_clan_war_btn_top"  # 同上，只截按钮上半部（红点角标有无都能认）
    GO_ENEMY_BTN = "clan_war_go_enemy_btn"    # 右侧“去敌军”切换按钮
    GO_SELF_BTN = "clan_war_go_self_btn"      # 右侧“去我军”切换按钮（敌军侧）
    RECOMMEND_BTN = "clan_war_recommend_target"  # 敌军地图上的“推荐目标”标记
    TARGET_ATTACK_BTN = "clan_war_attack_btn"    # 敌方目标信息里的“进攻”
    ARMY_ATTACK_BTN = "army_setup_attack_btn"    # 复用配兵页“进攻”
    CONFIRM_ATTACK_BTN = "clan_war_confirm_btn"  # 确认进攻弹窗里的“进攻”
    BACK_BTN = "clan_war_back_btn"               # 部落战地图左上/左下的返回按钮
    RESULT_MAP_BTN = "clan_war_result_map_btn"   # 结算页“战争地图”按钮

    SWIPE_DURATION = 0.5
    ARMY_TAP_COOLDOWN = 15.0   # 配兵页点“进攻”后等服务器进战斗的时间，期间不重复点
    ARMY_SETTLE = 1.5          # 配兵页刚弹出时点“进攻”会被游戏吞掉，等页面稳定再点
    ARMY_MAX_TRIES = 4         # 配兵页最多点几次“进攻”，仍不进战斗就收工（服务器慢时要等近 1 分钟）

    def run(self) -> bool:
        cfg = self.ctx.config.clan_war
        if not cfg.enabled:
            return False

        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False

        flags = self.ctx.flags
        state = self.ctx.classifier.classify(frame).state

        if state == GameState.CLAN_WAR_RESULT:
            # 结算页只有“战争地图”按钮，点回去继续后面的收尾流程
            return self._back_to_map(frame)

        session = self.ctx.session
        if session is not None and session.should_stop():
            # 本账号配额用完（或本轮只做升级）：别再挑新目标，直接退出战争地图回村
            if state in (GameState.CLAN_WAR, GameState.CLAN_WAR_ENEMY):
                return self._finish_war(frame)
            return False

        if state == GameState.MAIN_VILLAGE:
            flags.pop("clan_war_active", None)
            if flags.get("clan_war_done"):
                # 本轮部落战已收工，别再点入口反复进图；下个账号切号时 flags 会清空
                return False
            return self._enter_war(frame)
        if state == GameState.CLAN_WAR:
            flags["clan_war_active"] = True
            if flags.get("clan_war_done"):
                return self._tap_back(frame)
            return self._go_enemy(frame)
        if state == GameState.CLAN_WAR_ENEMY:
            flags["clan_war_active"] = True
            return self._on_enemy_map(frame)
        if state == GameState.CLAN_WAR_TARGET:
            return self._attack_target(frame)
        if state == GameState.ARMY_SETUP and flags.get("clan_war_active"):
            return self._confirm_army(frame)
        if state == GameState.CLAN_WAR_CONFIRM:
            return self._confirm_attack(frame)
        return False

    def _back_to_map(self, frame: np.ndarray) -> bool:
        """部落战结算页：点“战争地图”回到战争地图（结算页第一下点击常被吞，会再点一次）。"""
        m = self.ctx.matcher.match(frame, self.RESULT_MAP_BTN, threshold=0.85)
        if m:
            logger.info("部落战：结算页点击“战争地图”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _enter_war(self, frame: np.ndarray) -> bool:
        # 入口按钮带红点角标，有/无角标两种样子相似度差得比较多（实测 0.67~0.93），
        # 整按钮认不出来就退回只认上半部的那张模板
        m = self.ctx.matcher.match(frame, self.ENTRY_BTN, threshold=0.75)
        if m is None:
            m = self.ctx.matcher.match(frame, self.ENTRY_BTN_TOP, threshold=0.75)
            if m is not None:
                # 裁的是按钮上半部，把点往下补回按钮中心
                m.center = (m.center[0], m.center[1] + 14)
        if m:
            self.ctx.flags["clan_war_active"] = True
            logger.info("进入部落战")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _go_enemy(self, frame: np.ndarray) -> bool:
        m = self.ctx.matcher.match(frame, self.GO_ENEMY_BTN, threshold=0.85)
        if m:
            logger.info("部落战：点击“去敌军”")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _on_enemy_map(self, frame: np.ndarray) -> bool:
        """敌军侧地图：先结算上一场战斗，再找推荐目标点进去。"""
        flags = self.ctx.flags
        if flags.get("clan_war_done"):
            return self._tap_back(frame)
        if flags.get("needs_home"):
            return self._after_battle(frame)
        return self._pick_target(frame)

    def _pick_target(self, frame: np.ndarray) -> bool:
        targets = self.ctx.matcher.match_all(frame, self.RECOMMEND_BTN,
                                             threshold=0.80)
        if targets:
            self.ctx.flags.pop("clan_war_scrolls", None)
            self.ctx.flags.pop("clan_war_scroll_at", None)
            logger.info("部落战：点击推荐目标")
            self.ctx.actions.tap(*targets[0].center)
            return True
        return self._scroll_map(frame)

    def _scroll_map(self, frame: np.ndarray) -> bool:
        """推荐目标不在当前视野：先把地图拖回顶部，再自上而下逐段扫描。

        来回交替滑动会互相抵消（上滑一次再下滑一次等于原地不动），
        所以固定“先回顶部、再单方向向下扫”，保证地图每一段都看过。
        """
        flags = self.ctx.flags
        cfg = self.ctx.config.clan_war
        now = time.time()
        if now - flags.get("clan_war_scroll_at", 0.0) < cfg.scroll_interval:
            return True

        scrolls = flags.get("clan_war_scrolls", 0)
        if scrolls >= cfg.scroll_max:
            logger.warning("部落战：扫描 %d 步仍未找到推荐目标，结束部落战", scrolls)
            return self._finish_war(frame)

        flags["clan_war_scrolls"] = scrolls + 1
        flags["clan_war_scroll_at"] = now
        if scrolls < cfg.map_prep_scrolls:
            # 内容向下拖：视野回到地图顶部
            logger.info("部落战：地图回到顶部（%d/%d）", scrolls + 1,
                        cfg.map_prep_scrolls)
            self.ctx.actions.swipe(cfg.map_x, cfg.map_swipe_top,
                                   cfg.map_x, cfg.map_swipe_bottom,
                                   self.SWIPE_DURATION)
        else:
            logger.info("部落战：向下扫描地图（%d/%d）",
                        scrolls + 1 - cfg.map_prep_scrolls,
                        cfg.scroll_max - cfg.map_prep_scrolls)
            self.ctx.actions.swipe(cfg.map_x, cfg.map_swipe_bottom,
                                   cfg.map_x, cfg.map_swipe_top,
                                   self.SWIPE_DURATION)
        return True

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
            # 确认进攻后进入战斗，交给 Deployer 下兵（其依赖 attack_accepted 置位）
            self.ctx.flags["attack_accepted"] = True
            logger.info("部落战：确认进攻，进入部署")
            self.ctx.actions.tap(*m.center)
            return True
        return False

    def _after_battle(self, frame: np.ndarray) -> bool:
        """一场部落战打完回到敌军地图：计数，达到上限就收工回村。"""
        flags = self.ctx.flags
        cfg = self.ctx.config.clan_war
        flags["needs_home"] = False
        flags["clan_war_army_tries"] = 0
        done = flags.get("clan_war_attacks", 0) + 1
        flags["clan_war_attacks"] = done
        logger.info("部落战第 %d 场完成", done)
        if done >= cfg.attacks_per_session:
            return self._finish_war(frame)
        return True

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
        """从部落战地图退出：优先点返回按钮，找不到就按系统返回键。"""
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
