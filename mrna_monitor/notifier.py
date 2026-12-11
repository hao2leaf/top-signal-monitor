import logging
import hashlib
import os
import smtplib
import ssl
from copy import copy
from email.message import EmailMessage
from urllib.parse import quote

import requests

LOGGER = logging.getLogger(__name__)


class NotificationError(RuntimeError):
    pass


class NotificationDispatcher:
    def __init__(self, config: dict):
        self.settings = config.get("notifications", {})
        self.sessions: list[tuple[str, dict]] = []
        self._load_configured()

    def _value(self, section: dict, key: str, fallback: str = "") -> str:
        env_name = section.get(key, "")
        return os.getenv(env_name or "", fallback) if env_name else fallback

    def _load_configured(self) -> None:
        telegram = self.settings.get("telegram", {})
        token = self._value(telegram, "bot_token_env")
        chat_id = self._value(telegram, "chat_id_env")
        if token and chat_id:
            self.sessions.append(("telegram", {"token": token, "chat_id": chat_id}))

        bark = self.settings.get("bark", {})
        bark_key = self._value(bark, "key_env")
        if bark_key:
            self.sessions.append(("bark", {"key": bark_key}))

        serverchan = self.settings.get("serverchan", {})
        sendkey = self._value(serverchan, "sendkey_env")
        if sendkey:
            self.sessions.append(("serverchan", {"sendkey": sendkey}))

        smtp = self.settings.get("smtp", {})
        fields = {
            key: self._value(smtp, env_key)
            for key, env_key in (
                ("host", "host_env"), ("port", "port_env"), ("user", "user_env"),
                ("password", "password_env"), ("to", "to_env"), ("from", "from_env"),
            )
        }
        if fields["host"] and fields["to"] and fields["from"]:
            fields["port"] = fields["port"] or "587"
            fields["use_tls"] = self._value(smtp, "use_tls_env", "true").lower() not in ("0", "false", "no")
            ssl_value = self._value(smtp, "use_ssl_env", "").lower()
            fields["use_ssl"] = (
                ssl_value not in ("0", "false", "no")
                if ssl_value
                else fields["port"] == "465"
            )
            self.sessions.append(("smtp", fields))

    def for_email(self, smtp):
        selected = copy(self)
        selected.sessions = [item for item in self.sessions if (item[0] == "smtp") == smtp]
        return selected if selected.sessions else None

    def send(self, title: str, body: str, *, require_all: bool = False, already_sent=(), on_sent=None, message_key=None) -> bool:
        if not self.sessions:
            LOGGER.error("No notification provider is configured; alert was not delivered: %s\n%s", title, body)
            return False
        successes = 0
        errors = []
        for name, values in self.sessions:
            if name in already_sent:
                successes += 1
                continue
            try:
                if name == "telegram":
                    response = requests.post(
                        "https://api.telegram.org/bot{}/sendMessage".format(values["token"]),
                        json={"chat_id": values["chat_id"], "text": f"{title}\n\n{body}"},
                        timeout=20,
                    )
                    response.raise_for_status()
                    if not response.json().get("ok"):
                        raise NotificationError("Telegram API returned ok=false")
                elif name == "bark":
                    url = "https://api.day.app/{}/{}/{}".format(
                        quote(values["key"], safe=""), quote(title, safe=""), quote(body, safe="")
                    )
                    requests.get(url, timeout=20).raise_for_status()
                elif name == "serverchan":
                    response = requests.post(
                        "https://sctapi.ftqq.com/{}.send".format(quote(values["sendkey"], safe="")),
                        data={"title": title, "desp": body}, timeout=20,
                    )
                    response.raise_for_status()
                    if response.json().get("code", 0) != 0:
                        raise NotificationError("Server酱 API returned an error")
                elif name == "smtp":
                    self._send_smtp(values, title, body, message_key)
            except Exception as exc:  # noqa: BLE001 - isolate each channel and redact provider errors.
                errors.append(f"{name}: {type(exc).__name__}")
                # Exception messages can include credential-bearing request URLs.
                LOGGER.warning("Notification provider %s failed (%s)", name, type(exc).__name__)
            else:
                successes += 1
                if on_sent is not None:
                    on_sent(name)
        if successes == 0:
            raise NotificationError("All configured notification providers failed: " + ", ".join(errors))
        if errors:
            if require_all:
                raise NotificationError("Notification delivery failed for " + ", ".join(errors))
            LOGGER.warning("Some notification providers failed: %s", ", ".join(errors))
        return True

    @staticmethod
    def _send_smtp(values: dict, title: str, body: str, message_key=None) -> None:
        message = EmailMessage()
        message["Subject"] = title
        message["From"] = values["from"]
        message["To"] = values["to"]
        if message_key:
            message["Message-ID"] = "<" + hashlib.sha256(message_key.encode()).hexdigest() + "@top-signal-monitor.local>"
        message.set_content(body)
        if values["use_ssl"]:
            server_context = smtplib.SMTP_SSL(
                values["host"], int(values["port"]), timeout=20,
                context=ssl.create_default_context(),
            )
        else:
            server_context = smtplib.SMTP(values["host"], int(values["port"]), timeout=20)
        with server_context as server:
            if values["use_tls"] and not values["use_ssl"]:
                server.starttls(context=ssl.create_default_context())
            if values["user"]:
                server.login(values["user"], values["password"])
            server.send_message(message)
