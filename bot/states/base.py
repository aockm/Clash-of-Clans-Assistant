from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bot.orchestrator import GameContext


class GameState(enum.Enum):
    UNKNOWN = "unknown"
    MAIN_VILLAGE = "main_village"
    ATTACK_MENU = "attack_menu"
    ARMY_SETUP = "army_setup"        # 进攻前的配兵确认页
    FIND_MATCH = "find_match"        # 搜索到对手、待决策
    BATTLE = "battle"
    RESULTS = "results"
    REWARD = "reward"                # 战后奖励：胜利之星奖励弹窗 / 宝箱 / 奖励卡
    CLAN_CHAT = "clan_chat"
    BUILDER_MENU = "builder_menu"
    BUILDING_PANEL = "building_panel"  # 建筑信息面板 / 升级确认框
    SETTINGS = "settings"              # 设置弹窗
    SWITCH_ACCOUNT = "switch_account"  # Supercell ID 切换ID页
    CLAN_WAR = "clan_war"                 # 部落战地图（我军侧，有“去敌军”）
    CLAN_WAR_ENEMY = "clan_war_enemy"     # 部落战地图（敌军侧，有“去我军”/推荐目标）
    CLAN_WAR_TARGET = "clan_war_target"   # 敌方目标信息面板（有“进攻”）
    CLAN_WAR_CONFIRM = "clan_war_confirm" # 确认进攻弹窗（有确认“进攻”）
    CLAN_WAR_RESULT = "clan_war_result"   # 部落战战斗结算页（按钮是“战争地图”）
    CLAN_WAR_LEAGUE = "clan_war_league"   # 部落联赛总览页（有“战争地图”入口，进入后即部落战地图）
    POPUP = "popup"                  # 各类弹窗（最高打断优先级）


@dataclass
class StateResult:
    state: GameState
    confidence: float = 0.0


class StateHandler:
    """每个游戏状态对应一个处理器：进入时执行该状态下的默认动作。"""

    state: GameState = GameState.UNKNOWN

    def __init__(self, ctx: GameContext) -> None:
        self.ctx = ctx

    def on_enter(self, frame: np.ndarray) -> GameState | None:
        return None
