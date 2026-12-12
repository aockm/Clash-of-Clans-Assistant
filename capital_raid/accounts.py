from __future__ import annotations

import logging
from types import SimpleNamespace

import cv2

from bot.config import Config
from bot.device.adb_manager import AdbManager
from bot.device.coordinate import CoordinateMapper
from bot.device.fallback_capture import FallbackCapture
from bot.device.frame_buffer import FrameBuffer
from bot.device.scrcpy_session import ScrcpySession
from bot.features.account_switcher import AccountSwitcher
from bot.features.reward import RewardCollector
from bot.notifier import EmailNotifier
from bot.safety.randomizer import SafeActions
from bot.states.classifier import StateClassifier
from bot.vision.ocr_engine import OcrEngine
from bot.vision.template_matcher import TemplateMatcher
from .runner import EntryNotFound, RaidRunner

logger = logging.getLogger(__name__)


def build_account_switcher(config: Config,
                           serial: str | None) -> tuple[AccountSwitcher, ScrcpySession]:
    """复用原 bot 视频流装配切号器，视频失效时才回退 ADB 截图。"""
    adb = AdbManager(serial or config.device.serial)
    mapper = CoordinateMapper.from_device_size(
        adb.screen_size(), config.device.scrcpy_max_size)
    matcher = TemplateMatcher(config.templates_dir)
    frames = FrameBuffer(config.device.frame_buffer_size)
    scrcpy = ScrcpySession(serial or config.device.serial,
                           config.device.scrcpy_max_size,
                           config.device.scrcpy_bit_rate, frames)
    try:
        scrcpy.start()
        first = scrcpy.wait_first_frame(timeout=30)
        h, w = first.shape[:2]
        dev_w, dev_h = mapper.device_size
        if (w > h) != (dev_w > dev_h):
            dev_w, dev_h = dev_h, dev_w
        mapper.video_size = (w, h)
        mapper.device_size = (dev_w, dev_h)
        logger.info("切号坐标空间同步完成：video=%s device=%s",
                    mapper.video_size, mapper.device_size)
    except Exception:
        logger.exception("scrcpy 启动失败，切号将回退到 adb screencap")
        scrcpy.stop()

    actions = SafeActions(adb, mapper, config.safety.click_jitter_px,
                          config.safety.action_delay_range)
    ctx = SimpleNamespace(
        config=config, frames=frames, adb=adb, matcher=matcher, ocr=OcrEngine(),
        classifier=StateClassifier(matcher, config.safety.confirm_frames),
        actions=actions, flags={}, account_name=None, notifier=EmailNotifier(config.email),
    )
    capture = FallbackCapture(adb)

    def grab():
        if frames.get_latest() is None or frames.age > 3.0:
            frame = capture.capture()
            if frame.shape[1] != mapper.video_size[0] or frame.shape[0] != mapper.video_size[1]:
                frame = cv2.resize(frame, mapper.video_size, interpolation=cv2.INTER_AREA)
            return frame
        return frames.get_latest()

    return AccountSwitcher(ctx, grab, RewardCollector(ctx)), scrcpy


def run_accounts(runner: RaidRunner, switcher: AccountSwitcher | None,
                 names: list[str]) -> None:
    """每个账号持续进攻直到次数用完；没有都城入口的账号直接跳过。"""
    if switcher is None:
        completed = _raid_until_done(runner, "当前账号")
        logger.info("当前账号突袭完成，本次共打 %d 场", completed)
        return

    for name in names:
        logger.info("开始处理账号 %s", name)
        if switcher.switch_to(name) is None:
            logger.warning("切换账号 %s 失败，跳过该账号", name)
            continue
        switcher.ctx.account_name = name
        switcher.ctx.flags.clear()
        completed = _raid_until_done(runner, name)
        logger.info("账号 %s 突袭结束，本次共打 %d 场", name, completed)
    logger.info("所有配置账号处理完成")


def _raid_until_done(runner: RaidRunner, name: str) -> int:
    """打到次数用完；没有入口时按“该账号跳过”处理，不影响后面的账号。"""
    completed = 0
    while True:
        try:
            if not runner.run():
                return completed
        except EntryNotFound:
            logger.warning("账号 %s 没有可用都城入口（大本营不足 6 级或突袭已结束），"
                           "跳过该账号", name)
            return completed
        completed += 1
        logger.info("账号 %s 已完成 %d 场，继续检查剩余次数", name, completed)
