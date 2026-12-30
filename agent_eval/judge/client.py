"""A synchronous OpenAI-compatible chat client restricted to local loopback."""
from __future__ import annotations

import http.client
import json
import re
import socket

from ..core import as_dict, finite, identifier, obj


class ClientError(Exception):
    """Only fixed, non-sensitive error codes may reach the shadow report."""


class LocalChat:
    def __init__(self, endpoint, model, timeout=90):
        # No DNS lookup of user-provided hostnames, proxy environment, redirects,
        # URLs from traces, external credentials or alternate request paths.
        match = re.fullmatch(r"http://(127\.0\.0\.1|localhost|\[::1\]):([0-9]{1,5})/v1/chat/completions", endpoint)
        if not match or not 1 <= int(match[2]) <= 65535:
            raise ValueError("仅支持本机 http://127.0.0.1:端口/v1/chat/completions")
        if not identifier(model) or not finite(timeout) or timeout <= 0 or timeout > 3600:
            raise ValueError("请指定模型版本和有效超时时间 (0, 3600] 秒")
        self.host = "::1" if match[1] == "[::1]" else "127.0.0.1"
        self.port, self.timeout = int(match[2]), timeout
        self.settings = dict(endpoint=endpoint, model=model, temperature=0, max_tokens=2048)

    def complete(self, messages):
        body = dict(model=self.settings["model"], messages=messages, temperature=0,
                    max_tokens=self.settings["max_tokens"], stream=False)
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ClientError("HTTP_" + str(response.status))
            raw = response.read(1_048_577)
            if len(raw) > 1_048_576:
                raise ClientError("RESPONSE_TOO_LARGE")
        except (TimeoutError, socket.timeout):
            raise ClientError("TIMEOUT") from None
        except (OSError, http.client.HTTPException):
            raise ClientError("CONNECTION_ERROR") from None
        finally:
            conn.close()
        data = obj(raw.decode("utf-8")) or {}
        if "model" in data and data["model"] != self.settings["model"]:
            raise ClientError("MODEL_MISMATCH")
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("invalid response envelope")
        choice = as_dict(choices[0])
        message = as_dict(choice.get("message"))
        if (choice.get("finish_reason") != "stop" or message.get("tool_calls")
                or message.get("function_call") or message.get("refusal")):
            raise ClientError("INCOMPLETE_RESPONSE")
        tokens = as_dict(data.get("usage")).get("total_tokens")
        return message.get("content"), tokens if type(tokens) is int and tokens >= 0 else None
