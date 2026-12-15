import logging
import time

import cv2
import numpy as np

from bot.features.base import Feature
from bot.states.base import GameState

logger = logging.getLogger(__name__)


class ClanWar(Feature):
    """部落战：主村庄 → 部落 → 战争地图 → 敌方基地 → 进攻 → 配兵 → 确认 → 下兵。

    部落战地图已经和联赛共用同一套布局：敌我双方基地同屏排列，没有
    “去我军/去敌军”切换，也没有“推荐目标”标记。所以选目标改成在这张地图上
    直接找敌方基地模板，点开信息卡后点“进攻”。

    状态流：MainVillage →（“部落”按钮 / 弹窗“去查看”）→ CLAN_WAR_LEAGUE
            （战争地图，同屏敌我）→ CLAN_WAR_TARGET（敌方基地信息卡）→
            ArmySetup → CLAN_WAR_CONFIRM → Battle。

    顶栏“准备日”和“战争已结束”弹窗说明当天不能进攻，命中后本轮直接跳过。
    敌军侧地图比屏幕大，找不到敌方基地时先拖回顶部再单方向向下扫描。

    注：入口和地图模板先按联赛的现有模板映射，实机版式不同的话需要重新裁剪
    （ENTRY_BTN / GO_BTN / ENEMY_BASES）。
    """

    name = "clan_war"

    ENTRY_BTN = "main_village_clan_btn"      # 主村庄左下角“部落”按钮
    GO_BTN = "league_go_btn"                 # 部落面板弹窗里的绿色“去查看”
    PREP_DAY = "league_prep_day"             # 顶栏红字“准备日”：当天不能进攻
    WAR_ENDED = "league_war_ended"           # “战争已结束”弹窗：上一场结束、下一场准备中
    ENEMY_BASES = ("league_enemy_base", "league_enemy_base2")  # 地图上的敌方基地
    TARGET_ATTACK_BTN = "clan_war_attack_btn"    # 敌方基地信息卡里的“进攻”
    ARMY_ATTACK_BTN = "army_setup_attack_btn"    # 复用配兵页“进攻”
    CONFIRM_ATTACK_BTN = "clan_war_confirm_btn"  # 确认进攻弹窗里的“进攻”
    BACK_BTN = "clan_war_back_btn"               # 战争地图上的返回按钮
    RESULT_MAP_BTN = "clan_war_result_map_btn"   # 结算页“战争地图”按钮

    # 地图状态：三种都当“在战争地图上”，不同版本认出来的状态名不一样
    MAP_STATES = (GameState.CLAN_WAR, GameState.CLAN_WAR_ENEMY,
                  GameState.CLAN_WAR_LEAGUE)

    SWIPE_DURATION = 0.5
    PICK_COOLDOWN = 1.5        # 两次点敌方基地的最小间隔（等信息卡弹出）
    ENEMY_MATCH_THRESHOLD = 0.80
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

        # 准备日/上一场已结束：本轮打不了，下一轮（下次切到这个账号）再看
        if flags.get("clan_war_skip_round"):
            # 已经确认打不了：还停在战争地图上就继续往回点，回村后不再进图
            if state in self.MAP_STATES:
                return self._tap_back(frame)
            return False
        if self._is_prep_day(frame):
            return self._skip_round(frame, state)

        if state == GameState.CLAN_WAR_RESULT:
            # 结算页只有“战争地图”按钮，点回去继续后面的收尾流程
            return self._back_to_map(frame)

        session = self.ctx.session
        if session is not None and session.should_stop():
            # 本账号配额用完（或本轮只做升级）：别再挑新目标，直接退出战争地图回村
            if state in self.MAP_STATES:
                return self._finish_war(frame)
            return False

        if state == GameState.MAIN_VILLAGE:
            flags.pop("clan_war_active", None)
            flags.pop("clan_war_tried", None)
            if flags.get("clan_war_done"):
                # 本轮部落战已收工，别再点入口反复进图；下个账号切号时 flags 会清空
                return False
            return self._enter_war(frame)
        if state in self.MAP_STATES:
            flags["clan_war_active"] = True
            if flags.get("clan_war_done"):
                return self._tap_back(frame)
            if flags.get("needs_home"):
                return self._after_battle(frame)
            # 敌方基地信息卡：绿色“进攻”可打，灰色说明今天次数已用完
            if self._on_target_card(frame):
                return True
            return self._pick_target(frame)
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

    # ---- 主村庄：进战争地图 ----

    def _enter_war(self, frame: np.ndarray) -> bool:
        """主村庄：弹窗里已有“去查看”就直接点，否则点左下角“部落”按钮把它叫出来。"""
        flags = self.ctx.flags
        go = self.ctx.matcher.match(frame, self.GO_BTN, threshold=0.85)
        if go:
            flags["clan_war_active"] = True
            flags["clan_war_scrolls"] = 0
            flags.pop("clan_war_tried", None)
            logger.info("部落战：点击弹窗“去查看”")
            self.ctx.actions.tap(*go.center)
            return True
        if flags.get("clan_war_probed"):
            # 本轮已经点过“部落”按钮，别反复点把面板开关来回切
            return False
        entry = self.ctx.matcher.match(frame, self.ENTRY_BTN, threshold=0.75)
        if entry:
            flags["clan_war_probed"] = True
            flags["clan_war_scrolls"] = 0
            flags.pop("clan_war_tried", None)
            logger.info("部落战：点击左下角“部落”按钮")
            self.ctx.actions.tap(*entry.center)
            return True
        return False

    # ---- 战争地图：找敌方基地 ----

    def _pick_target(self, frame: np.ndarray) -> bool:
        """在地图上点一个敌方基地；当前视野没有就滚动地图找。"""
        flags = self.ctx.flags
        now = time.time()
        if now - flags.get("clan_war_pick_at", 0.0) < self.PICK_COOLDOWN:
            return True
        m = self._find_enemy_base(frame)
        if m is None:
            return self._scroll_map(frame)
        flags["clan_war_pick_at"] = now
        flags.setdefault("clan_war_tried", []).append(m.center)
        logger.info("部落战：点击敌方基地 %s（相似度 %.2f）", m.center, m.score)
        self.ctx.actions.tap(*m.center)
        return True

    def _find_enemy_base(self, frame: np.ndarray):
        """找还没点过的敌方基地；同一位置已经被点过就跳过，避免死循环。"""
        tried = self.ctx.flags.get("clan_war_tried") or []
        best = None
        for name in self.ENEMY_BASES:
            for m in self.ctx.matcher.match_all(
                    frame, name, threshold=self.ENEMY_MATCH_THRESHOLD):
                if any(abs(m.center[0] - x) < 60 and abs(m.center[1] - y) < 60
                       for x, y in tried):
                    continue
                if best is None or m.score > best.score:
                    best = m
        return best

    def _scroll_map(self, frame: np.ndarray) -> bool:
        """敌方基地不在当前视野：先把地图拖回顶部，再自上而下逐段扫描。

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
            logger.warning("部落战：扫描 %d 步仍未找到敌方基地，结束部落战", scrolls)
            return self._finish_war(frame)

        flags["clan_war_scrolls"] = scrolls + 1
        flags["clan_war_scroll_at"] = now
        # 地图动过之后，屏幕坐标上的“点过的位置”全部失效
        flags.pop("clan_war_tried", None)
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

    def _on_target_card(self, frame: np.ndarray) -> bool:
        """敌方基地信息卡：绿色“进攻”可打，灰色说明这个号的进攻次数已用完。"""
        m = self.ctx.matcher.match(frame, self.TARGET_ATTACK_BTN, threshold=0.85)
        if not m:
            return False
        x, y, w, h = m.rect
        patch = frame[y:y + h, x:x + w]
        if patch.size and cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1].mean() < 40:
            logger.info("部落战：进攻按钮为灰色，次数已用完，退出部落战")
            return self._finish_war(frame)
        logger.info("部落战：点击信息卡片里的“进攻”")
        self.ctx.actions.tap(*m.center)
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
        """一场部落战打完回到战争地图：计数，达到上限就收工回村。"""
        flags = self.ctx.flags
        cfg = self.ctx.config.clan_war
        flags["needs_home"] = False
        flags["clan_war_army_tries"] = 0
        flags.pop("clan_war_tried", None)
        flags["clan_war_scrolls"] = 0
        done = flags.get("clan_war_attacks", 0) + 1
        flags["clan_war_attacks"] = done
        logger.info("部落战第 %d 场完成", done)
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
