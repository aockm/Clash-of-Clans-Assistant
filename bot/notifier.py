import logging
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path

from bot.config import EmailConfig

logger = logging.getLogger(__name__)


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
