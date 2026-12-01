import logging
from pathlib import Path

import boto3
from botocore.config import Config as BotoConfig

from bot.config import R2Config

logger = logging.getLogger(__name__)


class R2Uploader:
    """把监控截图传到 Cloudflare R2，返回公开访问地址。

    凭证来自独立的 config/r2.yaml（不进 bot.yaml、不进版本库），
    没配置就当没开这个功能，调用方不需要额外判断。
    """

    def __init__(self, cfg: R2Config) -> None:
        self._cfg = cfg
        self._client = None

    @property
    def enabled(self) -> bool:
        c = self._cfg
        return bool(c.enabled and c.endpoint and c.bucket
                    and c.access_key and c.secret_key)

    def upload(self, local_path: Path, key: str) -> str | None:
        if not self.enabled:
            logger.info("R2 未配置，跳过上传 %s", local_path.name)
            return None
        try:
            if self._client is None:
                self._client = boto3.client(
                    "s3",
                    endpoint_url=self._cfg.endpoint,
                    aws_access_key_id=self._cfg.access_key,
                    aws_secret_access_key=self._cfg.secret_key,
                    region_name="auto",
                    config=BotoConfig(retries={"max_attempts": 3}),
                )
            self._client.upload_file(str(local_path), self._cfg.bucket, key)
        except Exception:
            logger.exception("上传 %s 到 R2 失败", key)
            return None
        url = f"{self._cfg.public_base.rstrip('/')}/{key}"
        logger.info("监控截图已上传：%s", url)
        return url
