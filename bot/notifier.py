import logging
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path

import cv2

from bot.config import EmailConfig

logger = logging.getLogger(__name__)


def alert_with_frame(ctx, subject: str, reason: str, tag: str = "alert") -> None:
    """放弃某项任务时留证据：把当前画面存到 logs/ 并邮件告警。

    未配置邮箱时只存图；截图拿不到也不影响发信。
    """
    frame = ctx.frames.get_latest()
    path = None
    if frame is not None:
        path = Path("logs") / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        try:
            cv2.imwrite(str(path), frame)
            logger.warning("异常画面已保存：%s", path)
        except Exception:
            logger.exception("保存异常画面失败")
            path = None
    notifier = getattr(ctx, "notifier", None)
    if notifier is None:
        return
    account = getattr(ctx, "account_name", None) or "?"
    notifier.send(subject, f"账号 {account}：{reason}\n截图：{path}",
                  attachments=[path] if path else None)


class EmailNotifier:
    """QQ 邮箱告警：未识别画面等异常时发邮件（可带截图附件）。

    走 QQ 邮箱 SMTP（smtp.qq.com，465 SSL），密码填“授权码”而不是登录密码。
    没配置 enabled/授权码/收件人时静默跳过，调用方无需额外判断。
    内置冷却：短时间内连续异常只发一封，避免刷爆邮箱。
    """

    def __init__(self, cfg: EmailConfig) -> None:
        self._cfg = cfg
        self._last_sent = 0.0

    @property
    def enabled(self) -> bool:
        c = self._cfg
        return bool(c.enabled and c.username and c.auth_code and c.recipients)

    def send(self, subject: str, body: str = "",
             attachments: list[Path | str] | None = None) -> bool:
        if not self.enabled:
            return False
        now = time.time()
        if now - self._last_sent < self._cfg.cooldown:
            logger.debug("告警邮件冷却中，跳过发送：%s", subject)
            return False
        msg = EmailMessage()
        msg["Subject"] = f"{self._cfg.subject_prefix}{subject}"
        msg["From"] = self._cfg.sender or self._cfg.username
        msg["To"] = ", ".join(self._cfg.recipients)
        msg.set_content(body or subject)
        for p in attachments or []:
            path = Path(p)
            if path.is_file():
                msg.add_attachment(path.read_bytes(), maintype="image",
                                   subtype="jpeg", filename=path.name)
        try:
            host, port = self._cfg.smtp_host, self._cfg.smtp_port
            if port == 465:
                smtp = smtplib.SMTP_SSL(host, port, timeout=15)
            else:
                smtp = smtplib.SMTP(host, port, timeout=15)
                smtp.starttls()
            smtp.login(self._cfg.username, self._cfg.auth_code)
            smtp.send_message(msg)
            smtp.quit()
        except Exception:
            logger.exception("发送告警邮件失败：%s", subject)
            return False
        self._last_sent = now
        logger.info("告警邮件已发送：%s -> %s", subject, self._cfg.recipients)
        return True
