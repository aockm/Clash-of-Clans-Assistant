from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from bot.config import load_config
from capital_raid.accounts import build_account_switcher
from .adb import AdbDevice
from .runner import ClanJoinRunner, JoinFailed

RESULTS = {"joined": "已加入", "already": "已在部落中", "blocked": "不可加入"}

logger = logging.getLogger(__name__)


def join_once(runner: ClanJoinRunner, name: str) -> None:
    try:
        result = runner.run()
    except JoinFailed as exc:
        logger.warning("账号 %s 加入失败：%s", name, exc)
        return
    logger.info("账号 %s 结果：%s", name, RESULTS.get(result, result))


def main() -> None:
    parser = argparse.ArgumentParser(description="独立加入部落助手")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--bot-config", default="config/bot.yaml",
                        help="切号用的原 bot 配置（账号状态/视频流）")
    parser.add_argument("--tag", default=None, help="覆盖配置里的部落标签，例如 #2LVVJ2Y9J")
    parser.add_argument("--accounts", default=None,
                        help="逗号分隔的账号名，覆盖配置里的 accounts.names")
    args = parser.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    logging.basicConfig(level=getattr(logging, raw.get("logging", {}).get("level", "INFO")),
                        format="%(asctime)s %(levelname)s %(message)s")
    if str(raw.get("logging", {}).get("level", "INFO")).upper() != "DEBUG":
        scrcpy_logger = logging.getLogger("wetest.scrcpy")
        scrcpy_logger.setLevel(logging.WARNING)
        for handler in scrcpy_logger.handlers:
            handler.setLevel(logging.WARNING)
    if args.tag:
        raw.setdefault("clan", {})["tag"] = args.tag

    device = raw.get("device", {})
    adb = AdbDevice(device.get("serial"), tuple(device.get("reference_size", [1600, 720])),
                    float(device.get("touch_scale", 1.0)))
    runner = ClanJoinRunner(adb, raw)

    bot_config = load_config(args.bot_config)
    accounts_cfg = raw.get("accounts") or {}
    if args.accounts is not None:
        names = [item.strip() for item in args.accounts.split(",") if item.strip()]
    elif accounts_cfg.get("enabled", True):
        names = [str(item).strip() for item in accounts_cfg.get("names") or []
                 if str(item).strip()]
    else:
        names = []

    switcher = None
    scrcpy = None
    if names:
        switcher, scrcpy = build_account_switcher(bot_config, device.get("serial"))
    try:
        if switcher is None:
            join_once(runner, "当前账号")
            return
        for name in names:
            logger.info("切换到账号 %s", name)
            if switcher.switch_to(name) is None:
                logger.warning("切换账号 %s 失败，跳过", name)
                continue
            switcher.ctx.account_name = name
            switcher.ctx.flags.clear()
            join_once(runner, name)
    finally:
        if scrcpy is not None:
            scrcpy.stop()


if __name__ == "__main__":
    main()
