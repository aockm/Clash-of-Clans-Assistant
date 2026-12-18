import logging
import time

import cv2
import numpy as np

from bot.features.base import Feature
from bot.states.base import GameState

logger = logging.getLogger(__name__)


class Upgrader(Feature):
    """建筑/军队升级：主村庄点右下角“建造” → 列表 → 点行 → 确认。

    列表行从右侧货币图标动态识别（列表会随升级进度重排，不能写死坐标）。
    底部“建筑工人 x/y”胶囊表示剩余/总工人数，x 为 0 才说明没有空闲工人；
    第二个“军队升级”标签页用于法术/兵种升级，全部升满时会显示“已完成全部升级”。
    """

    name = "upgrader"

    BUILD_BTN = "main_village_build_btn"
    MENU_CLOSE = "builder_menu_close"
    CONFIRM_BTN = "upgrade_confirm_btn"
    DIALOG_CLOSE = "upgrade_dialog_close"
    BUSY_TITLE = "builder_busy_dialog"
    BUSY_CLOSE = "builder_busy_close"
    CURRENCIES = (("currency_gold", "gold"),
                  ("currency_elixir", "elixir"),
                  ("currency_dark", "dark"),     # 暗黑重油（英雄、暗黑建筑都用它）
                  ("currency_gem", "gem"))
    ICON_ROI = (1180, 60, 64, 490)     # 列表货币图标列（视频坐标 x, y, w, h）
    # 货币图标模板是旧版列表裁的，新版卡片式列表里同一图标只有 0.70~0.82，
    # 按 0.85 匹配会整列都认不出来（日志里“0 行已识别”就是这个原因）
    ROW_MATCH_THRESHOLD = 0.70
    ROW_MERGE_GAP = 14                 # 同一个图标的多次命中合并间距（视频像素）
    # 列表行里的建筑名：位置相对该行货币图标中心（x, dy, w, h，视频坐标）。
    # 名称是小字号中文，用多组参数 OCR 投票识别“储/圣水”，
    # 据此把储金罐、圣水瓶排到最前优先升
    NAME_BAND = (955, -27, 112, 19)
    STORAGE_GOLD_KW = "储"             # 储金罐
    STORAGE_ELIXIR_KW = "圣水"         # 圣水瓶
    STORAGE_ELIXIR_EXCLUDE = "集"      # “圣水收集器”不是仓库，排除
    STORAGE_VOTES = 2                  # 关键词至少命中几个识别变体才算数
    STORAGE_TOLERANCE = 20             # 名称行与货币图标行的 y 容差（视频像素）
    # 当前屏没认到仓库（多半排在列表靠下）就下滑一屏再看一次（视频坐标 x, 起点 y, 终点 y）
    STORAGE_SCROLL = (1094, 480, 170)
    STORAGE_SETTLE = 1.2               # 滚动后等惯性停下再识别（秒），否则图标糊成一片
    ROW_MISS_RETRY = 6                 # 列表连续几帧认不出行才认定没得升（防滚动中误判）
    ARMY_ICON_ROI = (1060, 40, 220, 500)  # 军队升级页的货币图标列更靠左
    CLOCK_ICON = "upgrade_clock_icon"  # 仅在“升级中”的行上出现（可升级行是普通时钟）
    CLOCK_ROI = (1180, 24, 100, 530)   # 秒表图标列
    # 城墙行点进来不是普通升级面板：底部卡片是“选择整行/升级更多/升级(金币|圣水)”，
    # 城墙升级不占工人、没有倒计时，点一次“升级”就升掉选中的一段墙
    WALL_PANEL = "wall_upgrade_more"
    WALL_GOLD_BTN = (562, 451)     # 卡片底部“升级（金币）”按钮（视频坐标）
    WALL_ELIXIR_BTN = (674, 451)   # 卡片底部“升级（圣水）”按钮
    # 价格文字（20 000）印在按钮上方，资源不够时数字变红，是唯一可靠的可用性信号
    WALL_PRICE_DX = (-48, 44)
    WALL_PRICE_DY = (-41, -13)
    # 底部“建筑工人 x/y”与“军队升级 x/y”两个胶囊，x 为剩余可用数
    WORKER_CHIP_ROI = (890, 534, 88, 26)
    # 主村庄“建造”按钮上方左侧的工人计数（剩余/总数）：不用开建造列表就能
    # 判断有没有空闲工人，0 个空闲时连列表都不必打开
    HOME_WORKER_ROI = (1126, 430, 56, 24)
    ARMY_TAB = (1007, 551)
    ARMY_DONE_ROI = (864, 240, 368, 160)   # 军队升级页“已完成全部升级”提示
    # 时长文字在秒表图标左侧，给足宽度让 OCR 自己找紧包围盒
    DURATION_BAND = (140, 15, 128, 30)
    CLOSE_INTERVAL = 1.2               # 连续点关闭的最小间隔（秒）
    # 新建建筑行点了会进“放置模式”：建造列表消失、只剩主村庄 HUD，
    # 幽灵建筑正上方固定跟着一个红底白叉（取消）和一个绿底白勾（确认）。
    # 位置不合法时建筑变红、对勾变灰，据此判断能不能放。
    PLACE_WAIT = 1.2                   # 点行后等确认框的最短时间（秒）
    PLACE_GIVE_UP = 4.0                # 找不到取消按钮就放弃这一行的时限（秒）
    # 双指缩放后地图边缘空出来的草地，按顺序试（视频坐标）
    PLACE_CANDIDATES = ((900, 180), (360, 190), (700, 445), (960, 390),
                        (470, 430), (640, 120))
    PLACE_CONFIRM_DX = 37              # 对勾相对取消按钮的水平偏移（视频像素）
    PLACE_GHOST_DX = -25               # 幽灵建筑身上一点，用来起手拖动
    PLACE_GHOST_DY = 40

    def run(self) -> bool:
        cfg = self.ctx.config.upgrade
        if not cfg.enabled:
            return False

        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False

        state = self.ctx.classifier.classify(frame).state
        disabled = (self.ctx.flags.get("upgrade_failures", 0)
                    >= cfg.max_failures)
        if state != GameState.BUILDING_PANEL:
            self.ctx.flags.pop("upgrade_panel_giveup", None)

        # 城墙：点“升级”后还会弹“将城墙升至N级?”确认框，确认后才真正生效。
        # 城墙没有倒计时、升级完卡片自动收起而建造列表仍然开着，可以接着升下一段
        wall_at = self.ctx.flags.get("upgrade_wall_at")
        if wall_at:
            return self._handle_wall_aftermath(frame, wall_at)
        if state == GameState.MAIN_VILLAGE:
            # 放置模式下状态同样被判成主村庄，必须先识别出来，否则会误点“建造”
            flags = self.ctx.flags
            await_at = flags.get("upgrade_await_at", 0.0)
            if await_at and time.time() - await_at < self.PLACE_WAIT:
                return True      # 刚点完行，等确认框/放置画面稳定
            if time.time() - flags.get("upgrade_place_cancel_at", 0.0) < 1.5:
                return True
            place = self._placement_confirm_ok(frame) if await_at else None
            if place:
                if not flags.get("upgrade_place_zoomed"):
                    return self._cancel_and_reenter(frame, place)
                return self._handle_placement(frame, place)
            if self._skip_placement(frame):
                return True
            if not flags.get("upgrade_zoom_done"):
                # 进村先把地图放到最大，新建筑放置时可用区域更大
                return self._zoom_village()
            return False if disabled else self._open_menu(frame)
        if state == GameState.BUILDER_MENU:
            return self._handle_menu(frame, disabled)
        if state == GameState.BUILDING_PANEL:
            if disabled:
                return self._dismiss_dialog(frame)
            return self._handle_confirm(frame)
        return False

    def refresh_building_state(self, timeout: float = 15.0
                               ) -> tuple[int, int] | None:
        """切号后立刻打开建造列表，把在建建筑与工人数写进账号状态。

        主循环在资源已满时会直接返回，升级流程根本不会跑，
        所以必须在这里主动读一次，保证每轮每个账号的 Redis 数据都被刷新。

        返回底部队列“建筑工人 x/y”的（剩余, 总数），读不到返回 None。
        """
        name = getattr(self.ctx, "account_name", None)
        if not name or self.ctx.store is None:
            return None

        # 状态分类需要连续多帧确认，这里多试几次再判定是否在主村庄
        frame, button, state = None, None, None
        for _ in range(10):
            frame = self.ctx.frames.get_latest()
            if frame is not None:
                state = self.ctx.classifier.classify(frame).state
                if state == GameState.MAIN_VILLAGE:
                    button = self.ctx.matcher.match(frame, self.BUILD_BTN,
                                                    threshold=0.90)
                    if button:
                        break
            time.sleep(0.3)
        if frame is None:
            return None
        if state != GameState.MAIN_VILLAGE:
            logger.info("账号 %s 不在主村庄（%s），跳过建造列表刷新",
                        name, getattr(state, "name", "-"))
            return None
        if not button:
            logger.info("账号 %s 未找到建造按钮，跳过建造列表刷新", name)
            return None

        # 上一轮可能停在新建建筑的放置模式，先取消，否则后面点“建造”会点不动
        box = self._placement_cancel_btn(frame)
        if box:
            logger.info("账号 %s 停留在新建建筑放置模式，先取消", name)
            self.ctx.actions.tap(int(box[0] + box[2] / 2), int(box[1] + box[3] / 2))
            time.sleep(1.0)
            latest = self.ctx.frames.get_latest()   # 取消后画面会重画，取新帧
            if latest is not None:
                frame = latest

        # 工人数在主村庄画面上就能读，不必等打开列表后再从胶囊里认
        workers = self._read_home_workers(frame)

        self.ctx.actions.tap(*button.center)
        if not self._wait_state(GameState.BUILDER_MENU, timeout):
            logger.warning("账号 %s 点击建造后未出现列表", name)
            return None
        time.sleep(0.6)          # 等列表滚动/淡入稳定再读秒表
        frame = self.ctx.frames.get_latest()

        self._read_buildings(frame, name)
        workers = workers or self._read_workers(frame)
        if workers:
            logger.info("账号 %s 空闲工人 %d/%d", name, workers[0], workers[1])
            # 工人总数（y）按 7 天缓存：只在没有缓存或已过期时写入，别每次都刷
            total = workers[1]
            if total > 0 and self.ctx.store.workers_total(name) is None:
                self.ctx.store.set_workers(name, total)
                logger.info("账号 %s 工人总数 %d 已缓存（7 天重新识别一次）",
                            name, total)
        else:
            logger.warning("账号 %s 工人数识别失败（主村庄 %s / 列表胶囊 %s）",
                           name, self.HOME_WORKER_ROI, self.WORKER_CHIP_ROI)

        if self._close_menu_now():
            logger.info("账号 %s 建造列表已关闭", name)
        return workers

    def open_building_list(self, timeout: float = 8.0) -> np.ndarray | None:
        """在主村庄打开建造列表，返回列表打开后的画面（打不开返回 None）。

        监控截图用：截的就是这个建筑列表，截完调用 close_building_list()。
        """
        frame = self.ctx.frames.get_latest()
        if frame is None:
            return None
        if self.ctx.matcher.match(frame, self.MENU_CLOSE, threshold=0.90):
            return frame         # 列表本来就开着（上一轮没关），直接截
        button = self.ctx.matcher.match(frame, self.BUILD_BTN, threshold=0.90)
        if not button:
            logger.info("未找到建造按钮，跳过建筑列表截图")
            return None
        self.ctx.actions.tap(*button.center)
        if not self._wait_state(GameState.BUILDER_MENU, timeout):
            logger.warning("点击建造后未出现建筑列表")
            return None
        time.sleep(0.8)          # 等列表滚动/淡入稳定再截
        return self.ctx.frames.get_latest()

    def close_building_list(self) -> None:
        self._close_menu_now()

    def _close_menu_now(self) -> bool:
        """关掉建造列表并用状态确认真的退出了，必要时用返回键兜底。"""
        for attempt in range(2):
            frame = self.ctx.frames.get_latest()
            if frame is None:
                continue
            close = self.ctx.matcher.match(frame, self.MENU_CLOSE, threshold=0.90)
            if close:
                self.ctx.actions.tap(*close.center)
            for _ in range(8):
                time.sleep(0.3)
                frame = self.ctx.frames.get_latest()
                if frame is None:
                    continue
                if self.ctx.classifier.classify(frame).state != GameState.BUILDER_MENU:
                    return True
            logger.info("建造列表未关闭，重试（%d/2）", attempt + 1)
        self.ctx.adb.key_back()
        time.sleep(0.8)
        return False

    def _open_menu(self, frame: np.ndarray) -> bool:
        """主村庄：点右下角“建造”，随后等列表出现。"""
        now = time.time()
        flags = self.ctx.flags
        cfg = self.ctx.config.upgrade

        menu_at = flags.get("upgrade_menu_at", 0.0)
        if menu_at and now - menu_at <= cfg.panel_timeout:
            return True
        if menu_at:
            # 点了“建造”列表没出来：多半是那一下没点到（还在动画里），再点一次
            if flags.get("upgrade_menu_retry", 0) < 1:
                flags["upgrade_menu_retry"] = flags.get("upgrade_menu_retry", 0) + 1
            else:
                flags["upgrade_menu_retry"] = 0
                self._fail("点击建造后未出现建筑升级列表")

        # 已回到主村庄：清理上一轮列表状态，恢复其它功能。
        # upgrade_tried 故意保留：新建建筑行点了不会弹确认框，
        # 保留已试过的行号才能在重开列表后继续试下一行，而不是原地打转。
        for key in ("upgrade_done", "upgrade_await_at",
                    "upgrade_close_at", "upgrade_wall_at",
                    "upgrade_wall_confirm", "upgrade_wall_count",
                    "upgrade_wall_seen_at", "upgrade_wall_row_y",
                    "upgrade_buildings_read", "upgrade_menu_seen_at",
                    "upgrade_storage_ys", "upgrade_army_checked"):
            flags.pop(key, None)

        # 工人全忙时建筑升不了，但城墙不占工人，还得回去扫列表找城墙，所以冷却短一些
        nobusy_cooldown = (30 if flags.get("upgrade_wall_only")
                           or flags.get("upgrade_wall_dump")
                           else cfg.nobuilder_cooldown)
        if now - flags.get("upgrade_nobusy_at", 0.0) < nobusy_cooldown:
            return False
        if now - flags.get("upgrade_last_try", 0.0) < cfg.cooldown:
            return False

        m = self.ctx.matcher.match(frame, self.BUILD_BTN, threshold=0.90)
        if not m:
            return False
        # 主村庄画面上就有工人计数：0 个空闲就别开列表（省一次开关，
        # 也避免进了列表再逐行试点白跑）。城墙清资源流程不受此限
        workers = self._read_home_workers(frame)
        if workers:
            flags["upgrade_home_workers"] = workers
            if workers[0] == 0 and not flags.get("upgrade_wall_dump"):
                return self._no_idle_worker(workers)
            flags.pop("upgrade_wall_only", None)
        flags["upgrade_last_try"] = now
        flags["upgrade_menu_at"] = now
        logger.info("打开建筑升级列表")
        self.ctx.actions.tap(*m.center)
        return True

    def _handle_menu(self, frame: np.ndarray, disabled: bool) -> bool:
        """建筑和英雄列表：按顺序点一行打开升级确认框。"""
        now = time.time()
        flags = self.ctx.flags
        cfg = self.ctx.config.upgrade
        flags["upgrade_menu_at"] = 0.0
        flags.pop("upgrade_menu_retry", None)

        if not flags.get("upgrade_buildings_read"):
            # 先等列表动画稳定、把仓库行认出来再点，否则第一行会抢在排序之前被点掉
            seen = flags.get("upgrade_menu_seen_at")
            if not seen:
                flags["upgrade_menu_seen_at"] = now
                return True
            if now - seen < 0.5:
                return True
            flags["upgrade_buildings_read"] = True
            self._read_buildings(frame, getattr(self.ctx, "account_name", None))
            # 仓库优先：整轮只识别一次（OCR 较慢），记下行位置供后面排序
            if cfg.storage_first:
                storage = self._locate_storages(frame)
                if not storage:
                    # 仓库常排在列表靠下，下滑一屏再认一次；还认不到就按原顺序升
                    frame, storage = self._scroll_to_storages(frame)
                flags["upgrade_storage_ys"] = storage

        if disabled or flags.get("upgrade_done"):
            # 升级真的开始了，列表会重排，之前记的行号作废
            flags.pop("upgrade_tried", None)
            return self._close_menu(frame, now)

        # 工人数优先用主村庄读到的值（进列表前已读过），读不到再退回底部胶囊
        workers = (flags.get("upgrade_home_workers")
                   or self._read_workers(frame))
        if workers and workers[0] == 0:
            flags["upgrade_nobusy_at"] = now
            if not flags.get("upgrade_wall_only"):
                flags["upgrade_wall_only"] = True
                logger.info("工人胶囊 %d/%d：没有空闲工人，改为只找城墙升级",
                            workers[0], workers[1])
        else:
            flags.pop("upgrade_wall_only", None)

        await_at = flags.get("upgrade_await_at", 0.0)
        if await_at:
            if self._is_wall_panel(frame):
                return self._handle_wall(frame)
            if now - await_at <= cfg.confirm_timeout:
                return True
            # 点完这一行既没弹升级确认框、列表也还在：多半是没点中。
            # 不要按返回键（可能弹“确定退出游戏”），直接换下一行
            flags.pop("upgrade_await_at", None)
            logger.info("该行没有弹出升级确认框（列表仍在），跳过 y=%d",
                        flags.get("upgrade_await_last_y", 0))
            # 新建建筑会占掉一次冷却，这里缩短，避免每行白等 20 秒
            flags["upgrade_last_try"] = now - cfg.cooldown + 2.0
            return True

        candidates = [(y, k) for y, k in self._find_rows(frame) if k != "gem"]
        if flags.get("upgrade_wall_dump"):
            # 城墙清资源：只认已经确认过的那一行城墙，别的建筑一律不碰
            wall_y = flags.get("upgrade_wall_row_y")
            if wall_y is not None:
                candidates = [(y, k) for y, k in candidates
                              if abs(y - wall_y) <= 10]
            if not candidates:
                flags["upgrade_wall_dump_done"] = True
                logger.info("城墙清资源：列表里找不到城墙行了，收工")
                return self._close_menu(frame, now)
        else:
            candidates = self._storage_first(candidates, flags)
            if not candidates:
                # 仓库优先会上下滑两屏，刚滑完画面还在动，货币图标会匹配不到；
                # 这时直接去军队升级就会白白错过空着的工人。连续几帧都认不出
                # 行，才认定建筑这边确实没得升
                misses = flags.get("upgrade_row_misses", 0) + 1
                flags["upgrade_row_misses"] = misses
                if misses == 1:
                    self._log_row_scores(frame)
                if misses < self.ROW_MISS_RETRY:
                    logger.info("建筑列表这一帧没识别到可升级行，等画面稳定再看（%d/%d）",
                                misses, self.ROW_MISS_RETRY)
                    return True
                logger.info("建筑列表连续 %d 帧没识别到可升级行，转去军队升级", misses)
            else:
                flags["upgrade_row_misses"] = 0

        for y, kind in candidates:
            tried = flags.setdefault("upgrade_tried", [])
            if any(abs(y - t) <= 8 for t in tried):
                continue
            tried.append(y)
            flags["upgrade_await_at"] = now
            flags["upgrade_await_last_y"] = y
            logger.info("点击建筑列表行 y=%d（%s，已试 %d 行）", y, kind,
                        len(tried))
            self.ctx.actions.tap(cfg.row_x, y)
            return True

        if flags.get("upgrade_wall_dump"):
            flags["upgrade_wall_dump_done"] = True
            logger.info("城墙清资源：本轮没有可升的城墙了，收工")
            return self._close_menu(frame, now)

        # 建筑这边没得做，接着看“军队升级”页（法术/兵种，不吃建筑工人）
        if self._try_army_upgrade():
            return True

        flags["upgrade_exhausted"] = True
        return self._close_menu(frame, now)

    def _log_row_scores(self, frame: np.ndarray,
                        roi: tuple[int, int, int, int] | None = None) -> None:
        """列表一行都没认出来时，打出各货币图标的最高分，方便判断是阈值还是画面问题。"""
        roi = roi or self.ICON_ROI
        parts = []
        for name, _ in self.CURRENCIES:
            m = self.ctx.matcher.match(frame, name, roi=roi, threshold=0.0)
            parts.append(f"{name}={m.score:.2f}" if m else f"{name}=缺失")
        logger.info("建筑列表识别诊断：%s（阈值 %.2f，ROI %s）",
                    "、".join(parts), self.ROW_MATCH_THRESHOLD, roi)

    def _locate_storages(self, frame: np.ndarray) -> list[int]:
        """找出列表里储金罐/圣水瓶所在行的货币图标 y（视频坐标）。

        名称是小字号中文，单次识别常错字，这里用多组参数各认一次再投票：
        出现“储”算储金罐；“圣水”且不含“集”才算圣水瓶（排除圣水收集器）。
        """
        rows = [y for y, kind in self._find_rows(frame) if kind != "gem"]
        if not rows:
            return []
        shot, sx, sy = self._native_shot(frame)
        bx, bdy, bw, bh = self.NAME_BAND
        found: list[int] = []
        for y in rows:
            band = (int(bx * sx), int((y + bdy) * sy),
                    int(bw * sx), int(bh * sy))
            texts = self.ctx.ocr.read_text_votes(shot, band)
            gold = sum(1 for t in texts if self.STORAGE_GOLD_KW in t)
            elixir = sum(1 for t in texts
                         if self.STORAGE_ELIXIR_KW in t
                         and self.STORAGE_ELIXIR_EXCLUDE not in t)
            if gold >= self.STORAGE_VOTES and gold >= elixir:
                found.append(y)
                logger.info("列表行 y=%d 是储金罐，优先升级", y)
            elif elixir >= self.STORAGE_VOTES:
                found.append(y)
                logger.info("列表行 y=%d 是圣水瓶，优先升级", y)
        if not found:
            logger.info("仓库优先：列表里没识别到储金罐/圣水瓶行（%d 行已识别）",
                        len(rows))
        return found

    def _scroll_to_storages(self, frame: np.ndarray
                            ) -> tuple[np.ndarray, list[int]]:
        """当前屏没认出仓库：下滑若干屏逐次找；都没找到就滑回原位按原顺序升。"""
        cfg = self.ctx.config.upgrade
        x, y_from, y_to = self.STORAGE_SCROLL
        times = max(1, cfg.storage_scroll_times)
        logger.info("仓库优先：当前屏没有储金罐/圣水瓶，下滑最多 %d 屏再找", times)
        latest = frame
        for i in range(times):
            self.ctx.actions.swipe(x, y_from, x, y_to, 0.6)
            time.sleep(self.STORAGE_SETTLE)   # 等滚动惯性停下，行位置稳定后再识别
            got = self.ctx.frames.get_latest()
            if got is None:
                return latest, []
            latest = got
            storage = self._locate_storages(latest)
            if storage:
                logger.info("仓库优先：下滑 %d 屏后认出储金罐/圣水瓶", i + 1)
                return latest, storage
        # 滑到底也没有仓库：反向上划同样次数滑回原来的位置，
        # 否则后面按 y 点行会对不上（列表还停在下面几屏）。
        # 多划一屏是为了确保真的回到列表顶部——惯性/回弹会让“上划 N 屏”
        # 停在半路，那时货币图标常认不出来，建筑行就整屏被跳过
        logger.info("仓库优先：下滑 %d 屏仍没找到，上划 %d 屏回原位按原顺序升级",
                    times, times + 1)
        for _ in range(times + 1):
            self.ctx.actions.swipe(x, y_to, x, y_from, 0.6)
            time.sleep(self.STORAGE_SETTLE)
            got = self.ctx.frames.get_latest()
            if got is not None:
                latest = got
        return latest, []

    def _storage_first(self, rows: list[tuple[int, str]],
                       flags: dict) -> list[tuple[int, str]]:
        """把储金罐/圣水瓶的行排到最前，其余保持列表原有顺序。"""
        if not self.ctx.config.upgrade.storage_first:
            return rows
        storage = flags.get("upgrade_storage_ys") or []
        if not storage:
            return rows

        def is_storage(y: int) -> bool:
            return any(abs(y - s) <= self.STORAGE_TOLERANCE for s in storage)

        return sorted(rows, key=lambda r: (not is_storage(r[0]), r[0]))

    def _is_wall_panel(self, frame: np.ndarray) -> bool:
        """城墙卡片底部有“升级更多”按钮，这个按钮只在城墙面板里出现。"""
        return self.ctx.matcher.match(frame, self.WALL_PANEL,
                                      threshold=0.85) is not None

    def _wall_button_ready(self, frame: np.ndarray, center) -> bool | None:
        """“升级”按钮能不能点：看按钮上方的价格文字是不是红的。

        按钮底色在够/不够时几乎一样，只有价钱数字会从白色变成红色；
        卡片刚弹出来时价格还没画，返回 None 让调用方等下一帧再判。
        """
        cx, cy = center
        x0, x1 = cx + self.WALL_PRICE_DX[0], cx + self.WALL_PRICE_DX[1]
        y0, y1 = cy + self.WALL_PRICE_DY[0], cy + self.WALL_PRICE_DY[1]
        band = frame[y0:y1, x0:x1].astype(int)
        if band.size == 0:
            return None
        blue, green, red = band[:, :, 0], band[:, :, 1], band[:, :, 2]
        red_ratio = float(((red > 120) & (red - green > 60)
                           & (red - blue > 60)).mean())
        if red_ratio >= 0.03:
            return False
        if float(((red > 190) & (green > 190) & (blue > 190)).mean()) > 0.12:
            return True
        return None

    def _handle_wall(self, frame: np.ndarray) -> bool:
        """城墙行：点卡片底部的“升级”（先金币后圣水），随后还要点一次确认。

        城墙升级不占工人、没有倒计时，升完卡片自动收起、列表还在，
        所以只清掉记录的行号就能接着升下一段。
        """
        now = time.time()
        flags = self.ctx.flags

        if flags.get("upgrade_wall_at"):
            return True

        states = [(name, center, self._wall_button_ready(frame, center))
                  for name, center in (("金币", self.WALL_GOLD_BTN),
                                       ("圣水", self.WALL_ELIXIR_BTN))]
        if any(ok is None for _, _, ok in states):
            # 卡片还在淡入、价格没画出来，先别急着判“升不了”
            seen = flags.setdefault("upgrade_wall_seen_at", now)
            if now - seen < 2.5:
                return True
            logger.info("城墙卡片的价格一直没识别出来，按升不了处理")
        else:
            flags.pop("upgrade_wall_seen_at", None)

        for name, center, ok in states:
            if not ok:
                continue
            flags["upgrade_wall_row_y"] = flags.get("upgrade_await_last_y")
            flags["upgrade_wall_at"] = now
            flags["upgrade_wall_confirm"] = True
            flags.pop("upgrade_await_at", None)
            # 城墙不吃工人，工人全忙也不该挡住下一轮
            flags.pop("upgrade_nobusy_at", None)
            flags["upgrade_failures"] = 0
            flags["upgrade_exhausted"] = False
            logger.info("城墙升级：点击“升级”按钮（%s）", name)
            self.ctx.actions.tap(*center)
            return True

        self._give_up_row(flags, "城墙金币/圣水都不够")
        if flags.get("upgrade_wall_dump"):
            # 金币、圣水都升不动了，说明资源已经花光，清资源流程到此为止
            flags["upgrade_wall_dump_done"] = True
            logger.info("城墙：金币和圣水都升不动了，资源已花完")
        return self._close_wall(frame)

    def _handle_wall_aftermath(self, frame: np.ndarray, wall_at: float) -> bool:
        """点完城墙“升级”之后：先点确认框，再判断这次到底升没升上去。"""
        flags = self.ctx.flags

        if flags.get("upgrade_wall_confirm"):
            confirm = self.ctx.matcher.match(frame, self.CONFIRM_BTN,
                                            threshold=0.90)
            if confirm:
                self.ctx.actions.tap(*confirm.center)
                flags["upgrade_wall_confirm"] = False
                flags["upgrade_wall_at"] = time.time()   # 从确认这一刻重新计时
                logger.info("城墙升级：确认“升至下一级”")
                return True
            if time.time() - wall_at > 3.0:
                logger.info("城墙：点击“升级”后没有出现确认框，这次当没升")
                flags.pop("upgrade_wall_at", None)
                flags.pop("upgrade_wall_confirm", None)
            return True

        if time.time() - wall_at < 1.5:
            return True

        # 确认后卡片会自动收起；卡片或确认框还在说明没升成，收起列表下一轮再来
        leftover = (self._is_wall_panel(frame)
                    or self.ctx.matcher.match(frame, self.CONFIRM_BTN,
                                              threshold=0.90))
        if leftover:
            if time.time() - wall_at < 4.0:
                return True
            flags.pop("upgrade_wall_at", None)
            return self._close_wall(frame)

        flags.pop("upgrade_wall_at", None)
        flags.pop("upgrade_wall_seen_at", None)
        # 列表还开着，清掉记录的行号，下一轮直接从顶部接着升城墙
        flags.pop("upgrade_tried", None)
        count = flags.get("upgrade_wall_count", 0) + 1
        flags["upgrade_wall_count"] = count
        logger.info("城墙升级完成（本次第 %d 段），继续扫描建造列表", count)
        return True

    def _close_wall(self, frame: np.ndarray) -> bool:
        """城墙卡片没有自己的关闭按钮，直接关右侧建造列表回到村庄。"""
        now = time.time()
        flags = self.ctx.flags
        if now - flags.get("upgrade_close_at", 0.0) < self.CLOSE_INTERVAL:
            return True
        flags["upgrade_close_at"] = now
        m = self.ctx.matcher.match(frame, self.MENU_CLOSE, threshold=0.90)
        if m:
            logger.info("关闭建造列表（城墙卡片跟着一起收起）")
            self.ctx.actions.tap(*m.center)
            return True
        logger.info("没找到列表关闭按钮，按返回键收起城墙卡片")
        self.ctx.adb.key_back()
        return True

    def _handle_confirm(self, frame: np.ndarray) -> bool:
        """升级确认框；若提示工人都在忙则关掉弹窗并暂停升级。"""
        now = time.time()
        flags = self.ctx.flags
        cfg = self.ctx.config.upgrade

        if self.ctx.matcher.match(frame, self.BUSY_TITLE, threshold=0.90):
            flags["upgrade_nobusy_at"] = now
            flags["upgrade_done"] = now
            flags["upgrade_exhausted"] = True
            flags.pop("upgrade_await_at", None)
            logger.info("所有工人都忙，暂停升级")
            if now - flags.get("upgrade_close_at", 0.0) >= self.CLOSE_INTERVAL:
                x = self.ctx.matcher.match(frame, self.BUSY_CLOSE, threshold=0.90)
                if x:
                    flags["upgrade_close_at"] = now
                    self.ctx.actions.tap(*x.center)
            return True

        if flags.get("upgrade_wall_dump") and flags.get("upgrade_await_at"):
            # 城墙清资源模式：只升城墙（不占工人），别的建筑一律收起换下一行
            self._give_up_row(flags, "城墙清资源模式，跳过该建筑")
            return self._close_panel(frame, now, "城墙清资源模式")

        if flags.get("upgrade_panel_giveup"):
            return self._close_panel(frame, now, "该行升不了")

        if flags.get("upgrade_done"):
            # 刚点完确认：绿色升级按钮还在 = 这一行其实没升起来（资源不够/条件不满足），
            # 记下这一行换下一个；按钮消失才是真的开始升级（面板变成“升级中”信息页）
            if (now - flags["upgrade_done"] > 0.8
                    and self.ctx.matcher.match(frame, self.CONFIRM_BTN,
                                               threshold=0.90)):
                self._give_up_row(flags, "确认后升级没有启动（多半资源不足）")
                return self._close_panel(frame, now, "放弃这一行")
            # 确认过了面板还挂在屏幕上（例如“需要 N 级实验室”这类升不了的提示），
            # 一直停在这里会把整个升级流程卡死，超时后主动收起来
            if now - flags["upgrade_done"] > cfg.confirm_timeout:
                logger.info("确认后面板仍未关闭，主动关闭")
                return self._close_panel(frame, now, "确认面板残留")
            return True

        m = self.ctx.matcher.match(frame, self.CONFIRM_BTN, threshold=0.90)
        if m:
            self.ctx.actions.tap(*m.center)
            flags["upgrade_done"] = now
            flags["upgrade_failures"] = 0
            flags["upgrade_exhausted"] = False
            flags["upgrade_last_try"] = now
            logger.info("已点击确认升级")
            return True

        await_at = flags.get("upgrade_await_at")
        if await_at is None:
            # 不是本轮点出来的面板（比如上个会话遗留的“正在将XX升至N级”信息页），
            # 上面没有升级按钮，直接收起就行，不计入失败次数
            logger.info("面板没有升级按钮（多半是升级中信息页），收起")
            return self._close_panel(frame, now, "信息页")

        if now - await_at > cfg.confirm_timeout:
            # 面板打开了但升级按钮点不了：最常见是资源不够（按钮变灰，绿色模板匹配不上）。
            # 这只是这一行升不了，回列表试下一行就行，不能算失败——
            # 否则三行凑不出资源就把整个升级流程判死，后面能升的也不升了
            self._give_up_row(flags, "该建筑没有可用的升级按钮（多半资源不足）")
            return self._close_panel(frame, now, "放弃这一行")
        return True

    def _give_up_row(self, flags: dict, reason: str) -> None:
        """这一行升不了：记成已试过、锁住面板不再点确认，随后去试下一行。"""
        row_y = flags.get("upgrade_await_last_y", 0)
        flags["upgrade_panel_giveup"] = time.time()
        flags.pop("upgrade_done", None)
        flags.pop("upgrade_await_at", None)
        flags["upgrade_tried"] = flags.get("upgrade_tried", []) + [row_y]
        logger.info("%s，跳过这一行（y=%d）", reason, row_y)

    def _close_panel(self, frame: np.ndarray, now: float, reason: str) -> bool:
        """收起升级面板：优先点右上角 X，找不到就按返回键（面板状态按返回不会退游戏）。"""
        flags = self.ctx.flags
        if now - flags.get("upgrade_close_at", 0.0) < self.CLOSE_INTERVAL:
            return True
        flags["upgrade_close_at"] = now
        x = self.ctx.matcher.match(frame, self.DIALOG_CLOSE, threshold=0.90)
        if x:
            self.ctx.actions.tap(*x.center)
        else:
            logger.info("%s：没找到关闭按钮，按返回键收起面板", reason)
            self.ctx.adb.key_back()
        return True

    def _placement_confirm_ok(self, frame: np.ndarray) -> tuple[int, int, bool] | None:
        """放置模式：返回 (取消按钮中心x, 中心y, 当前位置能否放置)。

        对勾按钮颜色是关键：能放是亮绿色，放不下会变灰（190,190,190 左右）。
        """
        box = self._placement_cancel_btn(frame)
        if not box:
            return None
        x, y, w, h = box
        # 放置模式的两个按钮约 22×22 视频像素；镜头飞过去、或红色幽灵紧挨着按钮时
        # 红色块会连成一片，所以只做粗筛，真假由下面的颜色判断决定
        if not (17 <= w <= 60 and 17 <= h <= 60):
            return None
        cx, cy = x + w // 2, y + h // 2
        bx = cx + self.PLACE_CONFIRM_DX
        roi = frame[max(0, cy - h // 2):cy + h // 2 + 1,
                    max(0, bx - w // 2):bx + w // 2 + 1].astype(int)
        if roi.size == 0:
            return None
        blue, green, red = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        # 能放时按钮是绿底（绿像素过半）；放不下时整块变灰（白勾很明显）；
        # 既不够绿也不够白说明这块根本不是按钮，是村庄里的红色元素，直接排除
        if float(((green - red > 25) & (green > 140)).mean()) > 0.35:
            return cx, cy, True
        white = float(((blue > 200) & (green > 200) & (red > 200)).mean())
        if white > 0.20:
            return cx, cy, False
        return None

    def _cancel_and_reenter(self, frame: np.ndarray,
                            place: tuple[int, int, bool]) -> bool:
        """新建建筑第一次点进来：先取消，回村庄，再重新点这一行正式放置。

        地图在进村庄时已经放大过了（`_zoom_village`），这里只负责取消与重进。
        """
        flags = self.ctx.flags
        cx, cy, _ = place
        row_y = flags.get("upgrade_await_last_y", 0)

        self.ctx.actions.tap(cx, cy)          # 取消当前这次放置
        flags["upgrade_place_cancel_at"] = time.time()
        time.sleep(0.8)
        latest = self.ctx.frames.get_latest()
        again = self._placement_confirm_ok(latest) if latest is not None else None
        if again:
            self.ctx.actions.tap(again[0], again[1])   # 没退出放置模式，再取消一次
            time.sleep(0.6)
        elif (latest is not None
              and self.ctx.classifier.classify(latest).state == GameState.BUILDER_MENU):
            self._close_menu_now()            # 取消后回到列表的话，把列表也关掉
        flags["upgrade_place_zoomed"] = True
        logger.info("新建建筑：重新打开列表再放一次（y=%d）", row_y)

        # 这一行要能再点一次，否则会被 upgrade_tried 挡掉
        tried = flags.get("upgrade_tried", [])
        flags["upgrade_tried"] = [t for t in tried if abs(t - row_y) > 8]
        flags.pop("upgrade_await_at", None)
        flags["upgrade_last_try"] = (time.time()
                                     - self.ctx.config.upgrade.cooldown + 2.0)
        return True

    def _zoom_village(self) -> bool:
        """进主村庄先把地图缩到最小（视野最大），新建建筑放置时有更大的空地可用。"""
        flags = self.ctx.flags
        flags["upgrade_zoom_done"] = True
        touch = self.ctx.touch
        frame = self.ctx.frames.get_latest()
        if touch is None or frame is None:
            return False
        h, w = frame.shape[:2]
        logger.info("主村庄：双指缩小地图（视野放到最大），方便新建筑放置")
        touch.pinch_in(w // 2, int(h * 0.5))
        time.sleep(0.6)
        return True

    def _handle_placement(self, frame: np.ndarray,
                          place: tuple[int, int, bool]) -> bool:
        """地图已经缩小：当前位置能放就直接确认，否则逐个候选点试着拖过去。"""
        cx, cy, valid = place
        row_y = self.ctx.flags.get("upgrade_await_last_y", 0)
        if valid:
            self._place_confirm(cx, cy, row_y, "默认位置")
            return True

        for gx, gy in self.PLACE_CANDIDATES:
            self.ctx.actions.swipe(cx + self.PLACE_GHOST_DX,
                                   cy + self.PLACE_GHOST_DY, gx, gy, 0.8)
            time.sleep(0.7)
            latest = self.ctx.frames.get_latest()
            if latest is None:
                continue
            now_place = self._placement_confirm_ok(latest)
            if not now_place:
                break
            cx, cy, valid = now_place
            if valid:
                self._place_confirm(cx, cy, row_y, f"候选点({gx},{gy})")
                return True

        # 所有候选点都放不下：点取消，放弃这一行，换下一个升级
        self.ctx.actions.tap(cx, cy)
        flags = self.ctx.flags
        flags["upgrade_place_cancel_at"] = time.time()
        flags["upgrade_tried"] = flags.get("upgrade_tried", []) + [row_y]
        flags.pop("upgrade_await_at", None)
        flags["upgrade_last_try"] = (time.time()
                                     - self.ctx.config.upgrade.cooldown + 2.0)
        logger.info("新建建筑没有可用空位，放弃该行 y=%d", row_y)
        return True

    def _place_confirm(self, cx: int, cy: int, row_y: int, how: str) -> None:
        """点对勾确认放置，放置成功等同于一次升级。"""
        self.ctx.actions.tap(cx + self.PLACE_CONFIRM_DX, cy)
        flags = self.ctx.flags
        now = time.time()
        flags["upgrade_done"] = now
        flags["upgrade_exhausted"] = False
        flags["upgrade_failures"] = 0
        flags["upgrade_last_try"] = now
        flags.pop("upgrade_await_at", None)
        flags.pop("upgrade_tried", None)      # 村庄多了新建筑，列表会重排
        logger.info("新建建筑已确认放置（%s，行 y=%d）", how, row_y)

    def _skip_placement(self, frame: np.ndarray) -> bool:
        """认不出放置按钮时的兜底：按超时放弃这一行，绝不按返回键。

        放置模式下按返回键会弹“确定退出游戏”，可能把游戏关掉，所以只认那个
        红底白叉的取消按钮；找不到就过一会儿放弃。
        """
        flags = self.ctx.flags
        now = time.time()
        await_at = flags.get("upgrade_await_at", 0.0)
        if not await_at or now - await_at < self.PLACE_WAIT:
            return False

        box = self._placement_cancel_btn(frame)
        if not box:
            if now - await_at < self.PLACE_GIVE_UP:
                return False
            flags.pop("upgrade_await_at", None)
            logger.info("点行后 %.1f 秒既无确认框也无放置按钮，跳过该行",
                        now - await_at)
            return True

        x, y, w, h = box
        self.ctx.actions.tap(int(x + w / 2), int(y + h / 2))
        flags.pop("upgrade_await_at", None)
        flags["upgrade_place_cancel_at"] = now
        # 这一行白跑一趟，缩短冷却，马上重开列表试下一行
        flags["upgrade_last_try"] = now - self.ctx.config.upgrade.cooldown + 2.0
        logger.info("新建建筑放置模式：已点取消跳过 y=%d",
                    flags.get("upgrade_await_last_y", 0))
        return True

    def _placement_cancel_btn(self, frame: np.ndarray) -> tuple | None:
        """放置模式里的红底白叉取消按钮；位置随镜头缩放浮动，只能按颜色找。"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 140, 140), (10, 255, 255))
        mask |= cv2.inRange(hsv, (170, 140, 140), (180, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        white = cv2.inRange(frame, (210, 210, 210), (255, 255, 255))
        best = None
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < 300:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not (0.75 <= w / h <= 1.3) or not 18 <= w <= 140:
                continue
            # 按钮里是白色叉；红色网格、红点之类几乎没有白
            ratio = white[y:y + h, x:x + w].mean() / 255.0
            if not 0.08 <= ratio <= 0.32:
                continue
            if best is None or w > best[2]:
                best = (x, y, w, h)
        return best

    def _read_buildings(self, frame: np.ndarray, name: str | None) -> None:
        """读列表里在建建筑的剩余时间，换算完成时间戳写入账号状态。"""
        store = getattr(self.ctx, "store", None)
        if not name or store is None:
            return

        icons = self.ctx.matcher.match_all(frame, self.CLOCK_ICON,
                                           roi=self.CLOCK_ROI, threshold=0.85)
        if not icons:
            # 列表里没有任何“升级中”的行：清空记录，避免陈旧数据反复触发维护
            store.set_buildings(name, [])
            logger.info("账号 %s 当前没有在建建筑", name)
            return

        shot, sx, sy = self._native_shot(frame)
        now = time.time()
        buildings: list[dict] = []
        for m in icons:
            cx, cy = int(m.center[0] * sx), int(m.center[1] * sy)
            bw, bh, bwl, bhh = self.DURATION_BAND
            seconds = self.ctx.ocr.read_duration(
                shot, (cx - bw, cy - bh, bwl, bhh))
            if not seconds:
                continue
            finish = now + seconds
            buildings.append({"finish_at": round(finish, 1)})
            logger.info("在建建筑剩余 %d 秒（预计 %s 完成）", seconds,
                        time.strftime("%m-%d %H:%M", time.localtime(finish)))

        if buildings:
            store.set_buildings(name, buildings)
            logger.info("账号 %s 在建建筑 %d 座", name, len(buildings))
        else:
            # 有秒表却一个都没读出来，多为识别失败；保留旧数据比写空更安全
            logger.warning("账号 %s 有 %d 个在建行但时长识别失败，保留旧数据",
                           name, len(icons))

    def _read_workers(self, frame: np.ndarray) -> tuple[int, int] | None:
        """读底部“建筑工人 x/y”胶囊，返回（剩余, 总数）。"""
        shot, sx, sy = self._native_shot(frame)
        x, y, w, h = self.WORKER_CHIP_ROI
        return self.ctx.ocr.read_ratio(
            shot, (int(x * sx), int(y * sy), int(w * sx), int(h * sy)))

    def _read_home_workers(self, frame: np.ndarray) -> tuple[int, int] | None:
        """读主村庄“建造”按钮上方的工人计数，返回（剩余, 总数）。

        这是不开建造列表就能拿到的工人数，0 个空闲时整轮升级直接跳过。
        """
        shot, sx, sy = self._native_shot(frame)
        x, y, w, h = self.HOME_WORKER_ROI
        return self.ctx.ocr.read_ratio(
            shot, (int(x * sx), int(y * sy), int(w * sx), int(h * sy)))

    def _no_idle_worker(self, workers: tuple[int, int]) -> bool:
        """主村庄读到 0 个空闲工人：不打开建造列表，记下冷却后收手。

        建筑必须有工人才能升，没有空闲工人时列表里唯一能做的只有城墙；
        而城墙只在“资源已满砸城墙”流程（upgrade_wall_dump）里才升，
        所以这里直接跳过，等工人空出来再进列表。
        """
        flags = self.ctx.flags
        flags["upgrade_nobusy_at"] = time.time()
        if not flags.get("upgrade_wall_only"):
            flags["upgrade_wall_only"] = True
            logger.info("主村庄空闲工人 %d/%d：没有工人，不开建造列表",
                        workers[0], workers[1])
        return False

    def _army_all_done(self, frame: np.ndarray) -> bool:
        """军队升级页是否已全部升满（这时不需要再做任何升级）。"""
        if "chi_sim" not in getattr(self.ctx.ocr, "languages", set()):
            return True
        shot, sx, sy = self._native_shot(frame)
        x, y, w, h = self.ARMY_DONE_ROI
        text = self.ctx.ocr.read_text(
            shot, (int(x * sx), int(y * sy), int(w * sx), int(h * sy)),
            lang="chi_sim", scale=3, psm=6)
        compact = "".join(text.split())
        return "完成" in compact and "升级" in compact

    def _try_army_upgrade(self) -> bool:
        """切到“军队升级”标签页：全部升满就退出，否则点第一行尝试升级。

        法术/兵种升级不占用建筑工人，所以建筑工人全忙时也要继续走这一步。
        每次进菜单只试一次，避免来回切标签页。
        """
        flags = self.ctx.flags
        if flags.get("upgrade_army_checked"):
            return False
        flags["upgrade_army_checked"] = True

        self.ctx.actions.tap(*self.ARMY_TAB)
        time.sleep(0.8)
        frame = self.ctx.frames.get_latest()
        if frame is None:
            return False
        if self._army_all_done(frame):
            logger.info("军队升级页显示“已完成全部升级”，跳过")
            return False

        for y, kind in self._find_rows(frame, self.ARMY_ICON_ROI):
            if kind == "gem":
                continue
            flags["upgrade_await_at"] = time.time()
            logger.info("点击军队升级列表行 y=%d（%s）", y, kind)
            self.ctx.actions.tap(self.ctx.config.upgrade.row_x, y)
            return True
        logger.info("军队升级页没有可点击的行")
        return False

    def _find_rows(self, frame: np.ndarray,
                   roi: tuple[int, int, int, int] | None = None
                   ) -> list[tuple[int, str]]:
        """按 y 从上到下返回列表中各行的货币图标位置与类型。"""
        roi = roi or self.ICON_ROI
        hits: list[tuple[int, str]] = []
        for name, kind in self.CURRENCIES:
            for m in self.ctx.matcher.match_all(frame, name, roi=roi,
                                                threshold=self.ROW_MATCH_THRESHOLD):
                hits.append((m.center[1], kind))
        hits.sort()
        rows: list[tuple[int, str]] = []
        for y, kind in hits:
            if rows and abs(y - rows[-1][0]) < self.ROW_MERGE_GAP:
                continue      # 同一个图标的邻近多次命中，只算一行
            rows.append((y, kind))
        return rows

    def _native_shot(self, frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        """取一张设备原生分辨率截图：小字号时间/比例在视频流里会被压糊。"""
        try:
            raw = np.array(self.ctx.adb.device.screenshot())
            shot = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
        except Exception:
            return frame, 1.0, 1.0
        sy = shot.shape[0] / frame.shape[0]
        sx = shot.shape[1] / frame.shape[1]
        return shot, sx, sy

    def _wait_state(self, state: GameState, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame = self.ctx.frames.get_latest()
            if frame is not None:
                if self.ctx.classifier.classify(frame).state == state:
                    return True
            time.sleep(0.3)
        return False

    def _close_menu(self, frame: np.ndarray, now: float) -> bool:
        flags = self.ctx.flags
        if now - flags.get("upgrade_close_at", 0.0) < self.CLOSE_INTERVAL:
            return True
        m = self.ctx.matcher.match(frame, self.MENU_CLOSE, threshold=0.90)
        if m:
            flags["upgrade_close_at"] = now
            logger.info("关闭建筑升级列表")
            self.ctx.actions.tap(*m.center)
        return True

    def _dismiss_dialog(self, frame: np.ndarray) -> bool:
        flags = self.ctx.flags
        if time.time() - flags.get("upgrade_close_at", 0.0) < self.CLOSE_INTERVAL:
            return True
        for name in (self.BUSY_CLOSE, self.DIALOG_CLOSE):
            m = self.ctx.matcher.match(frame, name, threshold=0.90)
            if m:
                flags["upgrade_close_at"] = time.time()
                self.ctx.actions.tap(*m.center)
                break
        return True

    def _fail(self, reason: str) -> None:
        flags = self.ctx.flags
        cfg = self.ctx.config.upgrade
        count = flags.get("upgrade_failures", 0) + 1
        flags["upgrade_failures"] = count
        flags["upgrade_last_try"] = time.time()
        for key in ("upgrade_menu_at", "upgrade_await_at",
                    "upgrade_close_at", "upgrade_done", "upgrade_tried"):
            flags.pop(key, None)
        logger.warning("升级失败(%d/%d)：%s", count, cfg.max_failures, reason)
