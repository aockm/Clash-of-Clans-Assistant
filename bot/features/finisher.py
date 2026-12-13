import logging
import time

import numpy as np

from bot.features.base import Feature
from bot.states.base import GameState
from bot.vision.card_reader import card_saturation, occupied_cards, slot_center

logger = logging.getLogger(__name__)


class Finisher(Feature):
    """战斗收尾：普通战保留“兵力耗尽/资源无变化”的提前结束，部落战/联赛等自然结束。

    普通战（打资源）希望兵力打光就早点结算，别干等倒计时；
    部落战 / 联赛要的是把对手尽可能打满，下完兵就等战斗自然结束（倒计时归零），
    只在上限时间超时（防卡死）时兜底点一次“结束战斗”。
    """

    name = "finisher"

    ROI_DESTROY = (1170, 414, 46, 32)

    BATTLE_TIMEOUT = 300.0   # 部落战/联赛战斗时长上限（3 分钟倒计时 + 余量）
    CONFIRM_TIMEOUT = 10.0

    def run(self) -> bool:
        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False

        if self.ctx.flags.get("await_confirm"):
            return self._confirm(frame)

        if not self.ctx.flags.get("deployed"):
            return False
        if self.ctx.classifier.classify(frame).state != GameState.BATTLE:
            return False

        if self._use_hero_abilities(frame):
            return True

        if self._is_war_battle():
            return self._wait_natural_end(frame)
        return self._early_end(frame)

    def _use_hero_abilities(self, frame: np.ndarray) -> bool:
        """兵种/法术下完后每隔几秒看一眼英雄技能：卡牌还是彩色说明没放，点掉。

        技能放过后英雄卡会整张变灰，所以只点平均饱和度仍然偏高的那几张；
        全部变灰（或没有英雄）时什么都不做。每张卡最多点 hero_ability_uses
        次：蛮王技能一场可以用 3 次，点完 3 次卡牌才真正变灰。
        """
        slots = self.ctx.flags.get("hero_slots") or []
        if not slots:
            return False
        cfg = self.ctx.config.battle_end
        now = time.time()
        if now - self.ctx.flags.get("hero_ability_at", 0.0) < cfg.hero_ability_interval:
            return False
        self.ctx.flags["hero_ability_at"] = now

        tries = self.ctx.flags.setdefault("hero_ability_tries", {})
        deploy = self.ctx.config.deploy
        ready = [i for i in slots
                 if tries.get(i, 0) < cfg.hero_ability_uses
                 and card_saturation(frame, slot_center(deploy, i))
                 >= cfg.hero_ability_saturation]
        if not ready:
            return False
        for i in ready:
            tries[i] = tries.get(i, 0) + 1
            logger.info("英雄技能还没放（卡牌仍彩色），点击卡牌释放（槽位 %d，第 %d/%d 次）",
                        i, tries[i], cfg.hero_ability_uses)
            self.ctx.actions.tap(*slot_center(deploy, i))
        return True

    def _hero_status(self, frame: np.ndarray) -> str:
        """战斗监控用的英雄技能状态：彩色=还能放，灰色=已经放完。"""
        slots = self.ctx.flags.get("hero_slots") or []
        if not slots:
            return "无英雄"
        cfg = self.ctx.config.battle_end
        deploy = self.ctx.config.deploy
        tries = self.ctx.flags.get("hero_ability_tries") or {}
        items = []
        for i in slots:
            sat = card_saturation(frame, slot_center(deploy, i))
            state = "彩色" if sat >= cfg.hero_ability_saturation else "灰色"
            items.append(f"{i}:{state}({sat:.0f}){tries.get(i, 0)}次")
        return " ".join(items)

    def _is_war_battle(self) -> bool:
        flags = self.ctx.flags
        return bool(flags.get("league_active") or flags.get("clan_war_active"))

    # ---- 部落战 / 联赛：等自然结束 ----

    def _wait_natural_end(self, frame: np.ndarray) -> bool:
        started = self.ctx.flags.get("battle_started_at")
        if started is None:
            started = self.ctx.flags["battle_started_at"] = time.time()
        if time.time() - started < self.BATTLE_TIMEOUT:
            # 战斗自然结束前不做任何事，等倒计时归零进入结算页
            return False

        # 超时兜底：战斗仍未自然结束（网络卡顿/倒计时异常等）
        m = (self.ctx.matcher.match(frame, "battle_end_battle_btn")
             or self.ctx.matcher.match(frame, "battle_giveup_btn", threshold=0.85))
        if not m:
            return False
        logger.warning("战斗超过 %.0f 秒仍未自然结束，兜底结束战斗",
                       self.BATTLE_TIMEOUT)
        self.ctx.actions.tap(*m.center)
        self.ctx.flags["await_confirm"] = True
        self.ctx.flags["await_confirm_at"] = time.time()
        return True

    # ---- 普通战：兵力耗尽/资源无变化时提前结束 ----

    def _early_end(self, frame: np.ndarray) -> bool:
        now = time.time()
        cfg = self.ctx.config.battle_end
        if now - self.ctx.flags.get("last_sample", 0.0) < cfg.sample_interval:
            return False
        self.ctx.flags["last_sample"] = now

        destroy = self._read_destroy(frame)
        gp, ep = self.ctx.ocr.read_loot(frame)
        loot = (gp or 0) + (ep or 0)

        history = self.ctx.flags.setdefault("battle_history", [])
        history.append((destroy, loot))
        del history[:-cfg.history_size]
        logger.info("战斗监控：摧毁 %d%%，剩余战利品 %d，英雄技能 %s",
                    destroy, loot, self._hero_status(frame))

        reason = self._end_reason(frame, history)
        if not reason:
            return False

        # 战斗中左下角是“结束战斗”，兵力打光后会变成“放弃”按钮，两种都要认
        m = (self.ctx.matcher.match(frame, "battle_end_battle_btn")
             or self.ctx.matcher.match(frame, "battle_giveup_btn", threshold=0.85))
        if not m:
            return False
        logger.info("结束战斗：%s", reason)
        self.ctx.actions.tap(*m.center)
        self.ctx.flags["await_confirm"] = True
        self.ctx.flags["await_confirm_at"] = time.time()
        return True

    def _read_destroy(self, frame: np.ndarray) -> int:
        """百分号偶尔被识别成数字（50% → 505），超过 100 时去掉末位。"""
        value = self.ctx.ocr.read_number(frame, self.ROI_DESTROY) or 0
        return value // 10 if value > 100 else value

    def _end_reason(self, frame: np.ndarray,
                    history: list[tuple[int, int]]) -> str | None:
        cfg = self.ctx.config.battle_end
        if len(history) < cfg.stable_samples:
            return None

        recent = history[-cfg.stable_samples:]
        destroy_stable = len({d for d, _ in recent}) == 1
        no_troops = not occupied_cards(frame, self.ctx.config.deploy)
        if destroy_stable and no_troops:
            return "兵力耗尽且摧毁率稳定"

        if len({l for _, l in history}) == 1 and \
                len(history) * cfg.sample_interval >= cfg.stall_seconds:
            return f"敌方资源 {cfg.stall_seconds}s 无变化"
        return None

    def _confirm(self, frame: np.ndarray) -> bool:
        """结束战斗会弹“放弃?”确认框，点确定。"""
        m = self.ctx.matcher.match(frame, "popup_confirm_btn", threshold=0.85)
        if m:
            self.ctx.actions.tap(*m.center)
            logger.info("已确认放弃，等待结算")
            self.ctx.flags["await_confirm"] = False
            self.ctx.flags["deployed"] = False
            self.ctx.flags["battle_history"] = []
            self.ctx.flags.pop("battle_started_at", None)
            return True

        if time.time() - self.ctx.flags.get("await_confirm_at", 0) > self.CONFIRM_TIMEOUT:
            # 确认框没等到（战斗可能已经自己结算完），战斗状态一并清掉，
            # 否则 deployed 会一直挂着，攻击流程会当成“还在打”而不开新一场
            logger.warning("未等到放弃确认框，取消等待并清理战斗状态")
            self.ctx.flags["await_confirm"] = False
            self.ctx.flags["deployed"] = False
            self.ctx.flags["battle_history"] = []
            self.ctx.flags.pop("battle_started_at", None)
        return True
