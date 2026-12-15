import numpy as np

from bot.states.base import GameState, StateResult
from bot.vision.template_matcher import TemplateMatcher


class StateClassifier:
    """按"打断性"优先级分类当前画面：弹窗 > 战斗 > 其他主流程。"""

    PRIORITY = [
        # 对手预览页会同时出现"结束战斗"和"下一个"，必须先判"下一个"才能把预览页和实战区分开
        (GameState.FIND_MATCH, "find_match_next_btn"),
        (GameState.BATTLE, "battle_end_battle_btn"),
        # 兵放完后左下角按钮会变成“放弃”，认不出来会把整场战斗当成未识别画面
        (GameState.BATTLE, "battle_giveup_btn"),
        # 战后奖励：胜利之星弹窗/宝箱盖在主村庄上，背景里的进攻按钮仍能匹配，
        # 不先判奖励就会误点主村庄按钮
        (GameState.REWARD, "loading_reward_chest"),
        (GameState.REWARD, "star_bonus_collect_btn"),
        (GameState.REWARD, "reward_card_continue_btn"),
        (GameState.REWARD, "reward_continue_btn"),
        # 部落战流程：确认进攻弹窗 / 敌方目标信息里的“进攻”都是绿色按钮，
        # 必须排在升级确认框之前，否则会被误判成 BUILDING_PANEL
        (GameState.CLAN_WAR_CONFIRM, "clan_war_confirm_btn"),
        # 部落战结算页按钮是“战争地图”，不认出来会一直卡在结算页
        (GameState.CLAN_WAR_RESULT, "clan_war_result_map_btn"),
        # 部落联赛地图（敌我基地同图，无“去敌军”切换）：右下角“赛季信息”按钮做标识
        (GameState.CLAN_WAR_LEAGUE, "league_season_btn"),
        # 部落战地图：同样是敌我同图的战争地图，标识换成右下角“对战信息”按钮
        (GameState.CLAN_WAR_LEAGUE, "clan_war_info_btn"),
        (GameState.CLAN_WAR_TARGET, "clan_war_attack_btn"),
        (GameState.CLAN_WAR_ENEMY, "clan_war_go_self_btn"),
        (GameState.CLAN_WAR, "clan_war_go_enemy_btn"),
        # 升级确认框 / 建筑升级列表：绿色按钮与结算按钮相似，必须排在 RESULTS 前面
        (GameState.BUILDING_PANEL, "upgrade_confirm_btn"),
        (GameState.BUILDING_PANEL, "builder_busy_dialog"),
        # 已经开建/开升的信息页（如“正在将雷电法术升至3级”）没有确认按钮，
        # 只剩面板右上角一个 X，不认出来就会一直卡着
        (GameState.BUILDING_PANEL, "upgrade_dialog_close"),
        (GameState.BUILDER_MENU, "builder_menu_title"),
        # 军队升级页标题不同，不认识就会一直卡在这个面板上
        (GameState.BUILDER_MENU, "builder_menu_army_title"),
        (GameState.RESULTS, "results_return_home"),
        (GameState.ARMY_SETUP, "army_setup_attack_btn"),
        (GameState.ATTACK_MENU, "attack_menu_find_match_btn"),
        (GameState.SETTINGS, "settings_supercell_bar"),
        (GameState.SWITCH_ACCOUNT, "switch_account_title"),
        # 联赛弹窗盖在主村庄上（挡住中间的进攻按钮），靠绿色“去查看”仍判成主村庄，
        # 否则会落到 UNKNOWN 被兜底逻辑乱点
        (GameState.MAIN_VILLAGE, "league_go_btn"),
        (GameState.MAIN_VILLAGE, "main_village_attack_btn"),
        # popup_close 是各面板通用的关闭 X，不具排他性，必须放最后
        # 真正的未知弹窗会落到 UNKNOWN，由 FallbackHandler 尝试关闭
    ]

    # 个别模板是大面积纯色按钮，默认阈值会误命中背景，单独收紧
    # results_return_home 是纯绿按钮，在配兵页纯色背景上会拿到 0.84，真实结算页为 1.00
    # 升级确认框/列表标题同理，统一用 0.90 防止误判
    THRESHOLDS = {
        "results_return_home": 0.90,
        "loading_reward_chest": 0.78,   # 宝箱图案随奖励档位变化，相似度只有 ~0.83
        "reward_card_continue_btn": 0.85,
        "reward_continue_btn": 0.85,
        "upgrade_confirm_btn": 0.90,
        "clan_war_confirm_btn": 0.95,
        "clan_war_result_map_btn": 0.85,
        "league_season_btn": 0.85,
        "clan_war_info_btn": 0.85,
        "clan_war_attack_btn": 0.90,
        "upgrade_dialog_close": 0.95,
        "battle_giveup_btn": 0.85,
        "builder_menu_title": 0.90,
        "builder_menu_army_title": 0.90,
        "builder_busy_dialog": 0.90,
        "settings_supercell_bar": 0.90,
        "switch_account_title": 0.90,
    }

    # 某些模板会和别的状态的模板同时命中，需要靠"同屏还有没有更排他的模板"来区分
    EXCLUSIVES = {
        # 部落战结算页和普通战斗结算页几乎一样，只有底部绿色按钮文字不同
        # （战争地图 / 回营）：能认到“回营”就说明是普通结算页，不能判成部落战
        "clan_war_result_map_btn": ("results_return_home",),
    }

    def __init__(self, matcher: TemplateMatcher, confirm_frames: int = 2) -> None:
        self._matcher = matcher
        self._confirm = confirm_frames
        self._history: list[GameState] = []

    def classify(self, frame: np.ndarray) -> StateResult:
        for state, tpl in self.PRIORITY:
            if not self._matcher.match(frame, tpl,
                                        threshold=self.THRESHOLDS.get(tpl, 0.8)):
                continue
            if self._excluded(tpl, frame):
                continue
            self._history.append(state)
            if self._confirmed(state):
                return StateResult(state=state, confidence=1.0)
            return StateResult(state=GameState.UNKNOWN, confidence=0.5)
        self._history.append(GameState.UNKNOWN)
        return StateResult(state=GameState.UNKNOWN, confidence=0.0)

    def _excluded(self, tpl: str, frame: np.ndarray) -> bool:
        """命中了该模板，但同屏还有更排他的模板，说明不是当前状态。"""
        for other in self.EXCLUSIVES.get(tpl, ()):
            if self._matcher.match(frame, other,
                                   threshold=self.THRESHOLDS.get(other, 0.8)):
                return True
        return False

    def _confirmed(self, state: GameState) -> bool:
        recent = self._history[-self._confirm:]
        return len(recent) == self._confirm and all(s == state for s in recent)
