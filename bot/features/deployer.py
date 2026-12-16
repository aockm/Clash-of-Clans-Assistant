import logging
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np

from bot.features.base import Feature
from bot.states.base import GameState
from bot.vision.card_reader import (card_kind, card_present, occupied_cards,
                                     slot_center)
from bot.vision.event_reward import pick_reward

logger = logging.getLogger(__name__)


class Deployer(Feature):
    """部署兵种：进入战斗后检测红区外沿，按兵种卡牌顺序逐点投放。

    流程：必要时拖动地图让底部边界露出 → 检测红区外沿 → 逐张选卡 →
    每轮对全部边界点各点一次（一次放一个兵），卡牌耗尽即切下一张。
    """

    name = "deployer"

    # 手指上移会带着地图内容一起上移，把基地从底部抬到画面中部
    RECENTER_START_Y = 320
    RECENTER_DURATION = 0.6
    RAPID_SETTLE = 0.25   # 连点一轮后等帧缓冲追上再判断卡牌是否耗尽
    ZOOM_TIMES = 2        # 双指捏合次数：一次未必到最小缩放，点到整村可见为止
    ZONE_WAIT = 25.0      # 红区一直不出现时的最长等待（秒），超过就按原流程硬下
    MAX_DEPLOY_ATTEMPTS = 3   # 红区始终找不到时最多试几次，超过就结束战斗
    HERO_OUTSET = 26          # 英雄落点在边界点基础上再往外推的像素（避开红区/墙角）
    HERO_SELECT_WAIT = 0.6    # 点英雄卡槽后等选中生效的间隔（秒）
    HERO_DROP_GAP = 0.4       # 点落点后到下个动作的间隔（秒）

    def run(self) -> bool:
        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False
        # 对手预览页（开战倒计时）阶段即可下兵，不必等倒计时结束
        state = self.ctx.classifier.classify(frame).state
        if state not in (GameState.BATTLE, GameState.FIND_MATCH):
            return False
        if not self.ctx.flags.get("attack_accepted"):
            # 落兵结束后 attack_accepted 会被清掉，那种情况不算异常
            if (not self.ctx.flags.get("deployed")
                    and not self.ctx.flags.get("deploy_skip_logged")):
                self.ctx.flags["deploy_skip_logged"] = True
                logger.warning("战斗中但 attack_accepted 未置位，不会下兵（%s）",
                               state.name)
            return False
        if not self._zone_visible(frame):
            return False
        return self._deploy_all(frame)

    def _give_up(self, frame: np.ndarray, reason: str) -> bool:
        """找不到红区时最多试 MAX_DEPLOY_ATTEMPTS 次，仍不成则结束战斗回村庄。

        以前这里只 return False，画面一直没红区就会每轮“点建筑→重新检测→
        跳过部署”无限循环，把整场战斗耗光也下不了一个兵。
        """
        attempts = self.ctx.flags.get("deploy_attempts", 0) + 1
        self.ctx.flags["deploy_attempts"] = attempts
        if attempts < self.MAX_DEPLOY_ATTEMPTS:
            logger.warning("%s，跳过部署（第 %d/%d 次）", reason, attempts,
                           self.MAX_DEPLOY_ATTEMPTS)
            return False

        logger.warning("%s，已连续 %d 次没能下兵，结束战斗回村庄", reason, attempts)
        m = (self.ctx.matcher.match(frame, "battle_end_battle_btn")
             or self.ctx.matcher.match(frame, "battle_giveup_btn", threshold=0.85))
        if not m:
            logger.warning("没找到结束战斗按钮，下一轮再试")
            return True
        self.ctx.actions.tap(*m.center)
        self.ctx.flags["deploy_attempts"] = 0
        self.ctx.flags["await_confirm"] = True
        self.ctx.flags["await_confirm_at"] = time.time()
        return True

    def _zone_visible(self, frame: np.ndarray) -> bool:
        """红区是否真的显示在画面上：没有红区说明还不能下兵。

        对手预览/加载阶段画面里没有红区，这时金币条、红色按钮会被当成
        “红区”，算出来的点位全在 UI 上，点下去一个兵都放不出来。
        """
        cfg = self.ctx.config.deploy
        detector = self.ctx.edge_detector
        flags = self.ctx.flags
        if detector.zone_area(frame, cfg.map_bottom) >= detector.MIN_ZONE_AREA:
            flags.pop("deploy_wait_logged", None)
            flags.pop("deploy_zone_wait_at", None)
            flags.pop("deploy_zone_hard_logged", None)
            return True
        # 等太久说明不是“预览页还没开始下兵”，照旧往下走：
        # 选一张卡就会把红区重新画出来，别把整场战斗干等掉
        since = flags.setdefault("deploy_zone_wait_at", time.time())
        if time.time() - since >= self.ZONE_WAIT:
            if not flags.get("deploy_zone_hard_logged"):
                flags["deploy_zone_hard_logged"] = True
                logger.warning("红区 %.0f 秒都没出现，按原流程继续尝试下兵", self.ZONE_WAIT)
            return True
        if not flags.get("deploy_wait_logged"):
            flags["deploy_wait_logged"] = True
            logger.info("红区还没出现（预览/加载中），等战斗真正开始再下兵")
        return False

    def _deploy_all(self, frame: np.ndarray) -> bool:
        cfg = self.ctx.config.deploy

        frame = self._zoom_out(frame)
        frame, points = self._recenter_until_fit(frame)
        if len(points) < 4:
            points = self._reveal_boundary()
        if len(points) < 4:
            return self._give_up(frame, "未检测到红区边界")

        kinds = self._classify_cards(frame, cfg)
        if not kinds:
            logger.warning("没有可用兵种卡牌，卡槽蓝底占用：%s",
                           self._slot_report(frame, cfg))
            return False

        troops, heroes, spells = self._split_kinds(kinds, cfg)

        # 记下英雄卡槽：战斗中要按这几张卡的彩色/灰色判断技能放没放
        if heroes:
            self.ctx.flags["hero_slots"] = list(heroes)

        # 红区是菱形：先挑两条相邻的边，再滑动把这两条边补进画面，
        # 只在这两条边的边界点上铺兵，避免四个方向平均撒得太散
        edges = self._choose_edges(cfg)
        frame, points = self._fit_edges(frame, points, edges, cfg)
        edge_points = self._edge_points(points, edges, cfg.edge_tolerance)
        if len(edge_points) < 2:
            logger.warning("沿边下兵：%s 两条边只找到 %d 个点，退回全部边界点",
                           "+".join(edges), len(edge_points))
            edge_points = points
        if not edge_points:
            # 补边过程中红区消失/拖出画面，边界点归零：这里不能继续往下走，
            # 否则英雄那一步会取 edge_points[0] 直接 IndexError
            return self._give_up(frame, "补边后没有可用的下兵点位")

        # 补边会拖动地图，基地质心要在拖动之后再算
        base_center = self.ctx.edge_detector.red_centroid(frame, cfg.map_bottom)
        if base_center:
            self.ctx.flags["base_center"] = base_center

        logger.info("开始部署：兵种 %d 槽、英雄 %d 槽、法术 %d 槽，"
                    "沿 %s 两条边共 %d 点", len(troops), len(heroes), len(spells),
                    "+".join(edges), len(edge_points))
        # 把即将点击的点位标注在画面上存一份，点位不对时可以直接看图定位
        self._dump_points(frame, edge_points, f"troops({'+'.join(edges)})",
                          f"boundary={len(points)} center={base_center}",
                          tag="troops", center=base_center)

        # 兵种：选卡后沿选中的两条边连点，卡牌耗尽自动切下一张
        for i in troops:
            center = slot_center(cfg, i)
            self.ctx.actions.tap(*center)
            self._tap_until_empty(center, edge_points, cfg.max_rounds)

        # 英雄：每张只部署一次（英雄不会“耗尽”，卡槽会一直保留）
        hero_points = self._hero_drop_points(edge_points, base_center)
        hero_cards = [(i, slot_center(cfg, i)) for i in heroes]
        for _, center in hero_cards:
            self._deploy_hero(center, hero_points)
        if hero_cards:
            # 用最新的帧存图：下兵过程中地图可能被拖动过，旧帧的点位会对不上
            latest = self.ctx.frames.get_latest()
            self._dump_hero_points(latest if latest is not None else frame,
                                   hero_cards, hero_points, base_center)

        # 下兵途中可能弹出活动奖励弹窗，点击会落在弹窗的奖励卡上，
        # 导致某张兵种卡停在下到一半的状态，这里核对后补下
        frame = self._finish_troops(frame, cfg, troops, edge_points)

        # 法术：丢在基地内部散点，而不是和兵种一样铺边界
        self._deploy_spells(spells, cfg, base_center, points)

        self.ctx.flags["attack_accepted"] = False
        self.ctx.flags.pop("deploy_skip_logged", None)
        self.ctx.flags.pop("deploy_attempts", None)
        self.ctx.flags.pop("hero_ability_at", None)   # 新一场战斗，英雄技能重新计时
        self.ctx.flags.pop("hero_ability_tries", None)
        self.ctx.flags["next_attempts"] = 0
        self.ctx.flags["deployed"] = True
        self.ctx.flags["battle_zoomed"] = False
        self.ctx.flags["battle_history"] = []
        self.ctx.flags["last_sample"] = 0.0
        self.ctx.flags["battle_started_at"] = time.time()
        return True

    # 相邻两条边的组合（红区是菱形，相邻边在同一个角上相交）
    CORNERS = (("left", "top"), ("top", "right"),
               ("right", "bottom"), ("bottom", "left"))

    def _choose_edges(self, cfg) -> tuple[str, str]:
        """选下兵的两条边：随机挑一个角（两条相邻边），或按配置固定。"""
        if cfg.edge_mode == "fixed":
            pair = tuple(cfg.edge_pair)
            if len(pair) == 2 and pair in self.CORNERS + tuple(
                    (b, a) for a, b in self.CORNERS):
                return pair  # type: ignore[return-value]
            logger.warning("edge_pair=%s 不是相邻的两条边，改用随机", cfg.edge_pair)
        edges = random.choice(self.CORNERS)
        logger.info("随机选择相邻两角边：%s", "+".join(edges))
        return edges

    def _fit_edges(self, frame: np.ndarray, points: list[tuple[int, int]],
                   edges: tuple[str, str], cfg):
        """滑动地图把选中的两条边补进画面（贴边时朝反方向拖）。"""
        w = frame.shape[1]
        for i in range(cfg.edge_max_swipes):
            if len(points) < 4:
                break
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            dx = dy = 0
            if "left" in edges and min(xs) <= cfg.edge_inset:
                dx = cfg.edge_swipe_step          # 左边被裁：内容右移
            elif "right" in edges and max(xs) >= w - cfg.edge_inset:
                dx = -cfg.edge_swipe_step         # 右边被裁：内容左移
            if "top" in edges and min(ys) <= cfg.edge_inset:
                dy = cfg.edge_swipe_step          # 顶边被裁：内容下移
            elif "bottom" in edges and max(ys) >= cfg.map_bottom - 20:
                dy = -cfg.edge_swipe_step         # 底边被兵卡栏挡住：内容上移
            if not dx and not dy:
                break
            logger.info("补边：%s 边贴边，滑动地图 (%d, %d)（%d/%d）",
                        "+".join(edges), dx, dy, i + 1, cfg.edge_max_swipes)
            self.ctx.actions.swipe(640, 300, 640 + dx, 300 + dy, 0.45)
            time.sleep(1.0)
            latest = self.ctx.frames.get_latest()
            if latest is not None:
                frame = latest
            points = self.ctx.edge_detector.boundary_points(
                frame, cfg.boundary_margin, cfg.map_bottom)
        return frame, points

    @staticmethod
    def _edge_points(points: list[tuple[int, int]], edges: tuple[str, str],
                     tol: int) -> list[tuple[int, int]]:
        """从边界点里挑出落在选中两条边上的点。"""
        if not points:
            return []
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        return [p for p in points
                if ("left" in edges and p[0] <= x0 + tol)
                or ("right" in edges and p[0] >= x1 - tol)
                or ("top" in edges and p[1] <= y0 + tol)
                or ("bottom" in edges and p[1] >= y1 - tol)]

    def _slot_report(self, frame: np.ndarray, cfg) -> str:
        """逐个卡槽打印“蓝色底占比”，用于判断卡牌位置是否配对。"""
        from bot.vision.card_reader import CARD_BLUE_LOWER, CARD_BLUE_UPPER, CARD_SIZE
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        w, h = CARD_SIZE
        items: list[str] = []
        for i in range(cfg.card_slot_count):
            cx = cfg.card_slot_start[0] + i * cfg.card_slot_pitch
            cy = cfg.card_slot_start[1]
            roi = hsv[max(0, cy - h // 2):cy + h // 2, max(0, cx - w // 2):cx + w // 2]
            if roi.size == 0:
                items.append(f"{i}:{cx},{cy}=越界")
                continue
            blue = cv2.inRange(roi, CARD_BLUE_LOWER, CARD_BLUE_UPPER)
            items.append(f"{i}:{cx},{cy}={cv2.countNonZero(blue) / blue.size:.2f}")
        return " ".join(items)

    def _classify_cards(self, frame: np.ndarray, cfg) -> dict[int, str]:
        """逐个卡槽识别类型，返回 {下标: 'count'|'hero'}（空槽不收录）。

        不再依赖固定的英雄槽位：兵种/法术顶部有“×N”白字，英雄卡没有，
        据此动态区分，兼容不同账号英雄数量不同的卡牌栏。
        """
        kinds: dict[int, str] = {}
        for i in range(cfg.card_slot_count):
            kind = card_kind(frame, slot_center(cfg, i))
            if kind != "empty":
                kinds[i] = kind
        return kinds

    @staticmethod
    def _split_kinds(kinds: dict[int, str], cfg
                     ) -> tuple[list[int], list[int], list[int]]:
        """把识别结果拆成兵种 / 英雄 / 法术三类下标。

        卡牌栏固定为：兵种 → 英雄 → 法术，法术卡靠深蓝紫卡面单独识别成
        'spell'，不再按“英雄右边就算法术”去猜——英雄识别不到时那样会把
        法术当兵种，丢到边界外白放。万一同类法术颜色没认出来，落在已认出
        法术右边的“兵种”也归到法术里（法术永远是最右一组）。
        """
        troops = [i for i, k in kinds.items() if k == "count"]
        heroes = [i for i, k in kinds.items() if k == "hero"]
        spells = [i for i, k in kinds.items() if k == "spell"]
        if spells:
            first_spell = min(spells)
            spells = sorted(spells + [i for i in troops if i > first_spell])
            troops = [i for i in troops if i < first_spell]
        return troops, heroes, spells

    def _hero_drop_points(self, edge_points: list[tuple[int, int]],
                          base_center) -> list[tuple[int, int]]:
        """英雄落点：取边中点（离基地质心最近的边界点），再沿远离中心方向外推。

        英雄占位比兵种大，直接落在凸包顶点（菱形尖角）或贴边处很容易被游戏
        判成“在红区内”而放不下去。边中点是菱形最平坦的一段，外推 HERO_OUTSET
        像素后稳定落在红区外的可部署绿地上。返回主落点 + 备用落点（沿边平移），
        主落点无效时换备用点再试。
        """
        if not edge_points:
            return [(640, 180), (700, 180)]
        if base_center:
            cx, cy = base_center
            px, py = min(edge_points,
                         key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
            dx, dy = px - cx, py - cy
            d = math.hypot(dx, dy) or 1.0
            main = (int(px + dx / d * self.HERO_OUTSET),
                    int(py + dy / d * self.HERO_OUTSET))
        else:
            main = edge_points[len(edge_points) // 2]
        alt = (min(main[0] + 30, 1260), main[1])
        return [main, alt]

    def _deploy_hero(self, card: tuple[int, int],
                     points: list[tuple[int, int]]) -> None:
        """部署单个英雄：每点一个落点前都重新点一下卡槽，确保选中生效。

        英雄下兵失败通常是两个原因：落点落在红区内、或点卡槽后太快点落点
        导致选中还没生效。点已选中的卡槽不会取消选中，所以反复点卡槽是安全
        的；落点之间留出 HERO_SELECT_WAIT / HERO_DROP_GAP 等游戏响应。
        """
        for pt in points:
            self.ctx.actions.tap(*card)
            time.sleep(self.HERO_SELECT_WAIT)
            self.ctx.actions.tap(*pt)
            time.sleep(self.HERO_DROP_GAP)

    def _finish_troops(self, frame: np.ndarray, cfg, troops: list[int],
                       points: list[tuple[int, int]]) -> np.ndarray:
        """兵种下完后核对一次：仍占着卡槽的兵种卡还没下完，关掉弹窗再补下。

        战斗中会弹“选择一项奖励”，弹窗盖住画面时点击落在奖励卡上，
        那张兵种卡就停在下到一半的状态，整轮兵种白下。
        补下最多走两遍：被打断时卡牌可能仍处于选中态，第一遍点卡槽反而
        会取消选中（这一遍白跑），第二遍重新选中才能真正把兵下出去。
        """
        frame = self._close_reward_popup(frame)
        for attempt in range(2):
            rest = [i for i in troops if card_present(frame, slot_center(cfg, i))]
            if not rest:
                break
            logger.info("兵种没下完（第 %d 次补下）：槽位 %s", attempt + 1, rest)
            for i in rest:
                center = slot_center(cfg, i)
                self.ctx.actions.tap(*center)
                self._tap_until_empty(center, points, cfg.max_rounds)
            latest = self.ctx.frames.get_latest()
            frame = latest if latest is not None else frame
        return frame

    def _close_reward_popup(self, frame: np.ndarray) -> np.ndarray:
        """活动奖励弹窗挡在战斗画面上时先点掉，返回处理后的画面。"""
        if not self.ctx.config.event_reward.enabled:
            return frame
        for _ in range(2):
            picked = pick_reward(frame, self.ctx.matcher)
            if picked is None:
                break
            x, y, reason = picked
            logger.info("兵种部署：活动奖励弹窗挡画面，按%s关掉 (%d, %d)",
                        reason, x, y)
            self.ctx.actions.tap(x, y)
            time.sleep(1.0)
            latest = self.ctx.frames.get_latest()
            if latest is not None:
                frame = latest
        return frame

    def _deploy_spells(self, slots: list[int], cfg, base_center,
                       points: list[tuple[int, int]]) -> None:
        """法术砸在敌方建筑上，而不是沿边界散点空放。

        落点前先把地图缩到最小、把基地拖回画面中间；落点优先取红区
        （红区盖住的就是敌方基地）内部，认不出红区就在基地范围内铺一圈。
        两者都以基地本身为基准，和随机选中的两条边无关，不会出现
        top+right 时法术全丢到右上角的情况。
        """
        if not slots:
            return
        targets = self._spell_view(cfg, base_center, points)
        logger.info("部署法术 %d 张，落点 %d 个", len(slots), len(targets))
        for i in slots:
            card = slot_center(cfg, i)
            self.ctx.actions.tap(*card)
            self._tap_until_empty(card, targets, cfg.max_rounds)

    def _spell_view(self, cfg, base_center,
                    points: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """法术前调整视角并算好落点：基地居中 → 基地内部取点。

        开局已经缩到最小，这里不再缩放：补边时平移过地图，base_center 就是
        基地在当前画面的位置；再捏合一次会以画面中心为锚点改变基地的相对
        位置，让 base_center 失效，落点反而整体偏掉。所以只做平移居中。
        """
        frame = self.ctx.frames.get_latest()
        if frame is None:
            return []
        bbox_center, span = self._base_bounds(points)
        # 基地当前位置用补边后算好的 base_center：下兵只点不拖，它仍是当前画面
        # 里的准确位置。红区在下兵后已经消失（或残留成碎片），拿当前帧去
        # red_centroid 会被误导，所以这里不重新识别，直接用补边时的定位。
        center = self._center_base(frame, base_center or bbox_center, cfg)
        if center is None:
            center = bbox_center
        latest = self.ctx.frames.get_latest()
        if latest is not None:
            frame = latest
        targets = self.ctx.edge_detector.interior_points(
            frame, cfg.map_bottom, cfg.spell_target_count, cfg.spell_inset)
        if targets:
            self._dump_points(frame, targets, "spells(red-zone)",
                              f"center={center}", tag="spells", center=center)
            return targets
        logger.info("法术：没认出红区，按基地范围铺点（中心 %s，半宽高 %s）",
                    center, span)
        targets = self._base_points(cfg, center, span)
        self._dump_points(frame, targets, "spells(base-fallback)",
                          f"center={center} span={span}", tag="spells",
                          center=center)
        return targets

    def _center_base(self, frame: np.ndarray, center,
                     cfg) -> tuple[int, int] | None:
        """把基地拖到可见地图区域的中间，返回基地在画面上的新中心。

        基地可能因为补边（沿 top+right 之类下兵）被推到画面角落，不拖动的话
        法术落点会整体偏出去；拖动后同步 base_center，供后续点建筑使用。
        """
        if not center:
            return None
        cx, cy = center
        tx, ty = frame.shape[1] // 2, cfg.map_bottom // 2
        dx, dy = tx - cx, ty - cy
        if abs(dx) > 40 or abs(dy) > 30:
            logger.info("法术：基地拖到画面中间 (%d, %d) → (%d, %d)",
                        cx, cy, tx, ty)
            self.ctx.actions.swipe(cx, cy, cx + dx, cy + dy, self.RECENTER_DURATION)
            time.sleep(1.0)
            cx, cy = tx, ty
        self.ctx.flags["base_center"] = (cx, cy)
        return cx, cy

    @staticmethod
    def _base_bounds(points: list[tuple[int, int]]
                     ) -> tuple[tuple[int, int] | None, tuple[int, int]]:
        """红区边界点的包围盒：返回（中心, （半宽, 半高）），视频坐标。"""
        if not points:
            return None, (0, 0)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        return ((x0 + x1) // 2, (y0 + y1) // 2), ((x1 - x0) // 2, (y1 - y0) // 2)

    @staticmethod
    def _base_points(cfg, center, span) -> list[tuple[int, int]]:
        """认不出红区时的兜底落点：基地中心 + 一圈基地内部的等角散点。

        半径按基地包围盒的半宽半高取比例，落点始终压在基地范围内。
        """
        cx, cy = center or (0, 0)
        hw, hh = max(span[0], 30), max(span[1], 30)
        n = max(cfg.spell_target_count, 1)
        r = cfg.spell_inner_ratio
        pts = [(cx, cy)]
        for i in range(1, n):
            ang = 2 * math.pi * (i - 1) / max(n - 1, 1)
            pts.append((int(cx + hw * r * math.cos(ang)),
                        int(cy + hh * r * math.sin(ang))))
        return pts

    def _dump_hero_points(self, frame: np.ndarray,
                          cards: list[tuple[int, tuple[int, int]]],
                          points: list[tuple[int, int]], center=None) -> None:
        """英雄落点图：把英雄卡的卡槽和所有候选落点画在一起存下来。

        落点看着不对时直接看 screenshots/deploy/<日期>/ 里这张图：
        洋红点（编号 0 主落点 / 1 备用落点）是英雄要下兵的位置，
        青色方块是识别出来的英雄卡槽，红色十字是基地质心。
        """
        img = frame.copy()
        if center:
            cx, cy = int(center[0]), int(center[1])
            cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
            cv2.putText(img, "base", (cx + 12, cy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        for n, (slot, (x, y)) in enumerate(cards):
            cv2.rectangle(img, (int(x) - 34, int(y) - 44),
                          (int(x) + 34, int(y) + 44), (255, 255, 0), 2)
            cv2.putText(img, f"hero{slot}", (int(x) - 34, int(y) - 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        for i, point in enumerate(points):
            px, py = int(point[0]), int(point[1])
            cv2.circle(img, (px, py), 14, (255, 0, 255), 2)
            cv2.drawMarker(img, (px, py), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
            cv2.putText(img, f"{i}({px},{py})", (px + 18, py + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2, cv2.LINE_AA)
        account = getattr(self.ctx, "account_name", None) or "?"
        cv2.putText(img, f"hero x{len(cards)} drops={points} {account}", (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        path = (Path("screenshots/deploy") / time.strftime("%Y%m%d")
                / time.strftime(f"%Y%m%d_%H%M%S_{account}_heroes.jpg"))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img)
            logger.info("英雄落点图已保存：%s（%d 张英雄卡，落点 %s）",
                        path, len(cards), points)
        except Exception:
            logger.exception("保存英雄落点图失败")

    def _dump_points(self, frame: np.ndarray, points: list[tuple[int, int]],
                     label: str, note: str = "", tag: str = "deploy",
                     center=None) -> None:
        """把要点击的点位画在画面上并存到 screenshots/deploy/<日期>/，用于核对落点。

        点位是视频坐标，和屏幕上看到的位置一一对应；带序号方便对数。
        基地中心用红色十字标出，方便判断点位是整体偏移还是局部错位。
        """
        img = frame.copy()
        if center:
            cx, cy = int(center[0]), int(center[1])
            cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
            cv2.putText(img, "C", (cx + 12, cy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(points):
            cv2.circle(img, (int(x), int(y)), 9, (0, 255, 0), 2)
            cv2.putText(img, str(i), (int(x) + 10, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        account = getattr(self.ctx, "account_name", None) or "?"
        cv2.putText(img, f"{label} n={len(points)} {note} {account}", (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        path = (Path("screenshots/deploy") / time.strftime("%Y%m%d")
                / time.strftime(f"%Y%m%d_%H%M%S_{account}_{tag}.jpg"))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img)
            logger.info("点位图已标注保存：%s（%s %d 点）", path, tag, len(points))
        except Exception:
            logger.exception("保存点位图失败")

    def _zoom_out(self, frame: np.ndarray) -> np.ndarray:
        """进入敌方村庄先双指捏合缩小地图，确保整个村庄可见再做部署。

        部落战从战争地图进战斗时视角更近，捏合一次不一定到最小缩放，
        所以连续捏合几次（已到最小缩放时多点一次不会再变小）。
        """
        if self.ctx.flags.get("battle_zoomed"):
            return frame
        touch = self.ctx.touch
        if touch is None:
            logger.warning("没有 scrcpy 触控通道，跳过地图缩小")
            return frame

        h, w = frame.shape[:2]
        logger.info("缩小敌方地图（双指捏合 %d 次）", self.ZOOM_TIMES)
        for _ in range(self.ZOOM_TIMES):
            if not touch.pinch_in(w // 2, int(h * 0.55)):
                break
            time.sleep(0.6)
        self.ctx.flags["battle_zoomed"] = True
        latest = self.ctx.frames.get_latest()
        return latest if latest is not None else frame

    def _recenter_until_fit(self, frame: np.ndarray
                            ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """底部边界被卡牌栏遮挡时，向上拖动地图直到边界完整露出。"""
        cfg = self.ctx.config.deploy
        points = self.ctx.edge_detector.boundary_points(frame, cfg.boundary_margin,
                                                        cfg.map_bottom)
        for i in range(cfg.max_recenter):
            if not points:
                return frame, points
            overflow = max(p[1] for p in points) - (cfg.map_bottom - 20)
            if overflow <= 25:
                # 少量贴底不影响可用性，强行拖动反而会把顶部边界推出画面
                return frame, points
            dy = int(min(overflow + 30, 260))
            logger.info("底部边界超出 %dpx，向上拖动地图 %dpx（%d/%d）",
                        overflow, dy, i + 1, cfg.max_recenter)
            self.ctx.actions.swipe(640, self.RECENTER_START_Y,
                                   640, self.RECENTER_START_Y - dy,
                                   self.RECENTER_DURATION)
            time.sleep(1.2)
            frame = self.ctx.frames.get_latest()
            points = self.ctx.edge_detector.boundary_points(frame, cfg.boundary_margin,
                                                            cfg.map_bottom)
        return frame, points

    def _reveal_boundary(self) -> list[tuple[int, int]]:
        """部署过程中红区会消失：选一张还有兵的卡，再点建筑让它重新显示。"""
        cfg = self.ctx.config.deploy
        frame = self.ctx.frames.get_latest()
        cards = occupied_cards(frame, cfg)
        if not cards:
            logger.warning("没有可部署兵种，无法重新显示红区")
            return []

        self.ctx.actions.tap(*cards[0])
        target = self.ctx.flags.get("base_center")
        if target:
            logger.info("点击建筑重新显示红区：%s", target)
            self.ctx.actions.tap(*target)
            time.sleep(1.2)

        frame = self.ctx.frames.get_latest()
        return self.ctx.edge_detector.boundary_points(frame, cfg.boundary_margin,
                                                      cfg.map_bottom)

    def _tap_until_empty(self, card: tuple[int, int],
                         points: list[tuple[int, int]], max_rounds: int) -> None:
        """卡牌选定后会一直保持选中，连点部署点即可连续下兵；卡牌空了就停。"""
        for r in range(max_rounds):
            for pt in points:
                self.ctx.actions.tap(*pt, pause=False)
            time.sleep(self.RAPID_SETTLE)
            frame = self.ctx.frames.get_latest()
            if frame is None or not card_present(frame, card):
                logger.info("卡牌已耗尽，共 %d 轮", r + 1)
                return
        logger.warning("达到最大轮次 %d，卡牌仍有剩余", max_rounds)
