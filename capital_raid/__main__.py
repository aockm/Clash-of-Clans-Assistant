from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from bot.config import load_config
from .accounts import build_account_switcher, run_accounts
from .adb import AdbDevice
from .runner import RaidRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="独立部落都城突袭助手")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--bot-config", default="config/bot.yaml",
                        help="复用原 bot 的账号列表和切号配置")
    args = parser.parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    logging.basicConfig(level=getattr(logging, raw.get("logging", {}).get("level", "INFO")),
                        format="%(asctime)s %(levelname)s %(message)s")
    if raw.get("logging", {}).get("level", "INFO").upper() != "DEBUG":
        scrcpy_logger = logging.getLogger("wetest.scrcpy")
        scrcpy_logger.setLevel(logging.WARNING)
        for handler in scrcpy_logger.handlers:
            handler.setLevel(logging.WARNING)
    device = raw.get("device", {})
    adb = AdbDevice(device.get("serial"), tuple(device.get("reference_size", [1600, 720])))
    bot_config = load_config(args.bot_config)
    switcher = None
    scrcpy = None
    if bot_config.accounts.enabled and bot_config.accounts.names:
        switcher, scrcpy = build_account_switcher(bot_config, device.get("serial"))
    try:
        run_accounts(RaidRunner(adb, raw), switcher, bot_config.accounts.names)
    finally:
        if scrcpy is not None:
            scrcpy.stop()


if __name__ == "__main__":
    main()
