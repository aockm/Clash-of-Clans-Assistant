import csv
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

RUN_LOG_DIR = Path("logs")
ROUND_CSV = RUN_LOG_DIR / "rounds.csv"
ROUND_CSV_HEADER = ("日期", "开始时间", "结束时间", "用时(分钟)",
                    "账号数", "最后账号")
FILE_FORMAT = ("%(asctime)s.%(msecs)03d %(levelname)-7s [%(name)s] "
               "%(funcName)s:%(lineno)d | %(message)s")
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def start_run_log(console_level: int = logging.INFO) -> Path:
    """为本次运行新建一个日志文件，只记录本次运行（每次启动一个文件）。

    文件里固定记录 DEBUG 级全部细节（含各层内部判断），控制台仍按配置级别输出。
    """
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_LOG_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(FILE_FORMAT, DATE_FORMAT))
    root.addHandler(handler)

    # 已有的控制台 handler 压低到配置级别，避免控制台被 DEBUG 刷满
    for existing in root.handlers:
        if existing is not handler and not isinstance(existing,
                                                      logging.FileHandler):
            existing.setLevel(console_level)

    # 第三方库的 DEBUG 只会淹没现场，压到 INFO；本项目各模块保持 DEBUG
    for noisy in ("PIL", "pytesseract", "adbutils", "redis", "urllib3",
                  "wetest"):
        logging.getLogger(noisy).setLevel(logging.INFO)
    return path


def append_round_log(start: float, end: float, accounts: int,
                     last_account: str | None) -> None:
    """追加一行“本轮跑了多久”到 logs/rounds.csv。

    start/end 是本轮的开始与收工时刻（epoch 秒）。文件不存在时先写表头，
    表头用带 BOM 的 UTF-8，Excel 直接打开不会乱码。
    """
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    row = [time.strftime("%Y-%m-%d", time.localtime(start)),
           time.strftime("%H:%M:%S", time.localtime(start)),
           time.strftime("%H:%M:%S", time.localtime(end)),
           f"{(end - start) / 60:.1f}",
           accounts,
           last_account or ""]
    try:
        if ROUND_CSV.exists():
            with ROUND_CSV.open("a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(row)
        else:
            with ROUND_CSV.open("w", newline="", encoding="utf-8-sig") as fh:
                writer = csv.writer(fh)
                writer.writerow(ROUND_CSV_HEADER)
                writer.writerow(row)
        logger.info("本轮用时 %.1f 分钟，已记录到 %s",
                    (end - start) / 60, ROUND_CSV)
    except Exception:
        logger.exception("写入轮次记录失败：%s", ROUND_CSV)
