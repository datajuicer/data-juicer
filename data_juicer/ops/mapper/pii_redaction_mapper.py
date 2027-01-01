# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# PII redaction for agent/dialog text: paths (Win/Unix), emails, secrets, IDs,
# agent channel identifiers (飞书/钉钉/企业微信/邮箱等). Configurable and
# extensible for multi-platform and custom patterns.

import json
import re
from typing import Any, List, Optional, Tuple

from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "pii_redaction_mapper"

# Roles of messages that hold a tool's output, which is often JSON text
TOOL_ROLES = ("tool", "function")

# A string in JSON text, and the colon after it when the string is an object key
_JSON_STRING = re.compile(r'("(?:[^"\\]|\\.)*")(\s*:)?')

PLACEHOLDER_PATH = "[PATH_REDACTED]"
PLACEHOLDER_EMAIL = "[EMAIL_REDACTED]"
PLACEHOLDER_SECRET = "[REDACTED]"
PLACEHOLDER_ID = "[ID_REDACTED]"
PLACEHOLDER_PHONE = "[PHONE_REDACTED]"
PLACEHOLDER_ID_CARD = "[ID_CARD_REDACTED]"
PLACEHOLDER_CHANNEL_ID = "[CHANNEL_ID_REDACTED]"
PLACEHOLDER_URL = "[URL_REDACTED]"
PLACEHOLDER_IP = "[IP_REDACTED]"
PLACEHOLDER_JWT = "[JWT_REDACTED]"
PLACEHOLDER_PEM = "[PEM_REDACTED]"
PLACEHOLDER_MAC = "[MAC_REDACTED]"
PLACEHOLDER_BANK_CARD = "[BANK_CARD_REDACTED]"

# Keys that often hold paths/emails/PII; redact when found in any nested dict
PII_VALUE_KEYS = ("file_path", "path", "file", "arguments", "file_paths")

# Card issuer prefixes: Visa, Mastercard (51-55, 2221-2720), Amex, JCB, Discover, UnionPay.
_BANK_CARD_PREFIX = re.compile(r"4|5[1-5]|222[1-9]|22[3-9]|2[3-6]|27[01]|2720|3[47]|352[89]|35[3-8]|6011|64[4-9]|65|62")


def _is_bank_card(number: str) -> bool:
    """Whether ``number`` starts with a card issuer prefix and passes the Luhn check."""
    if not _BANK_CARD_PREFIX.match(number):
        return False
    total = 0
    for i, c in enumerate(reversed([c for c in number if c in "0123456789"])):
        d = int(c)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


class _JsonObject(list):
    """A JSON object as ordered (key, value) pairs, keeping duplicate keys."""


def _compile_patterns() -> dict:
    """Build regex patterns for multi-platform and common PII."""
    ipv4 = r"(?<![0-9.])" r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}" r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)" r"(?![0-9])"
    # \b finds no boundary between CJK text and an ASCII token (用户ou_xxx发来消息), so
    # tokens below start at (?a:\b), an ASCII-only boundary, and end at one or right
    # before any non-ASCII character.
    end = r"(?:(?a:\b)|(?=[^\x00-\x7f]))"
    # Separators between the digit groups of a phone number, apart from the dot.
    phone_sep = r"[- \u00a0\u202f]"
    return {
        # Unix: /Users/..., /home/..., /tmp/..., /opt/...
        "path_unix": re.compile(r"(^|[\s\"'(\[=])(/(?:Users?|home|tmp|etc|var|opt|Applications)[^\s\"')\]]*)"),
        # Windows: C:\, D:\, \\server\share
        "path_win": re.compile(r"(^|[\s\"'(\[=])([A-Za-z]:\\[^\s\"')\]]*)"),
        "path_win_unc": re.compile(r"(^|[\s\"'(\[=])(\\\\[^\s\"')\]]+)"),
        # Email: local@domain.tld (gwm.cn, qq.com, etc.)
        "email": re.compile(r"[a-zA-Z0-9][\w.+-]*@[\w.-]+\.(?:[a-zA-Z]{2,}|\w{2,})"),
        # Secret keys: key:= value or "key": "value". A quoted value is redacted up to
        # its closing quote and a placeholder such as [JWT_REDACTED] whole. For auth and
        # Authorization keys, a scheme (Bearer, Basic, ...) followed by a credential on
        # the same line is kept. The separator may be a full-width colon, and the value
        # may start on the next line only if that line is indented (YAML, pretty JSON).
        # Unambiguous keys may follow "_" or non-ASCII text (db_password, HF_TOKEN,
        # 我的password), but not an ASCII letter or digit. secret, token, credential and
        # auth may not follow "_" either, since pad_token or is_secret holds no secret.
        "secret_kv": re.compile(
            r"((?<![0-9A-Za-z])(?:(?:api[_-]?key|apikey|password|passwd|license[_-]?key"
            r"|(?:access|refresh|auth|api|session|hf|github)[_-]token|(?:client|api)[_-]secret)"
            r"|(?<!_)(?:secret|token|credential|(auth(?:orization)?)))"
            r"[\"']?\s*[:=：][^\S\r\n]*(?:\r?\n[^\S\r\n]+)?"
            r"(?:([\"'])|(?(2)(?:bearer|basic|digest|token)[ \t]+(?=[^\s#])))?)"
            r"((?(3)(?:\\.|(?!\3)[^\\\n])+|(?:\[[^\s\]]*\]|[^\s\"',}\]]+)))",
            re.IGNORECASE,
        ),
        # Session/user/request IDs (session_id: 123, user_id: ou_xxx, "user_id": "...").
        # The key, separator and quotes are kept; a quoted value is redacted up to its
        # closing quote. Separator, line and key start rules are the same as for
        # secret_kv.
        "id_kv": re.compile(
            r"((?:([\"'])\w*)?(?<![0-9A-Za-z])(?:session[_-]?id|user[_-]?id|request[_-]?id|trace[_-]?id)(?(2)\2)"
            r"\s*[:=：][^\S\r\n]*(?:\r?\n[^\S\r\n]+)?([\"'])?)"
            r"(?(3)(?:\\.|(?!\3)[^\\\n])+|[\w.-]+)",
            re.IGNORECASE,
        ),
        # Agent channel: 当前的channel: feishu / dingtalk / email / 飞书 / 钉钉
        "channel_kv": re.compile(
            r"((?a:\b)channel\s*[:=]\s*[\"']?|当前的\s*channel\s*[:：]\s*)"
            r"(feishu|dingtalk|wecom|wechat_work|email|mail|飞书|钉钉|企业微信|邮箱)(?![0-9A-Za-z_])",
            re.IGNORECASE,
        ),
        # 飞书 open_id (ou_ + 32 hex)
        "feishu_open_id": re.compile(r"(?a:\b)ou_[0-9a-f]{32}" + end, re.IGNORECASE),
        # 钉钉/企业微信 等常见 open_id 格式 (字母+数字+下划线，较长)
        "platform_open_id": re.compile(r"(?a:\b)(ou_|u_|uid_)[0-9a-zA-Z_-]{16,64}" + end),
        # Chinese mobile (simple). ASCII lookarounds instead of \b, because \b
        # does not separate CJK characters from digits (我的手机号13812345678).
        "phone_cn": re.compile(r"1(?<![0-9A-Za-z]1)[3-9]\d{9}(?![0-9A-Za-z])"),
        # International phone: "+", a country code and the number. Either written in
        # groups as E.123 suggests, with at least 7 digits after the code
        # (+44 20 7946 0958, +1 (415) 555-0100, +44 (0)20 7946 0958, +7 495 123-45-67,
        # +1.415.555.0100), or compact (+447911123456, +44 7911123456). In groups, dots
        # are not mixed with other separators and the "+" may not follow a letter or
        # digit, so decimals (+12.5 13.25), coordinates (+40.6894-074.0447) and time
        # zones (UTC+8 2024-01-15) are left alone.
        "phone_intl": re.compile(
            r"(?:(?<![0-9A-Za-z])\+[1-9]\d{0,2}(?=(?:[-.   ()]{0,2}\d){7})"
            r"(?:(?:" + phone_sep + r"?\(\d{1,4}\)" + phone_sep + r"?\d{1,10}"
            r"|" + phone_sep + r"\d{1,10}" + phone_sep + r"\d{2,10})"
            r"(?:" + phone_sep + r"\d{2,10}){0,4}"
            r"|\.\d{1,10}(?:\.\d{2,10}){1,5}"
            r"|" + phone_sep + r"\d{1,10}(?:\.\d{2,10}){1,5})"
            r"|\+\d{1,4}[-.\s]?\d{6,14})" + end
        ),
        # Chinese ID card (18 digits)
        "id_card_cn": re.compile(
            r"[1-9](?<![0-9A-Za-z][1-9])\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])"
            r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![0-9A-Za-z])"
        ),
        # Bank card numbers: 13-19 digits, compact or in groups split by one kind of
        # space or hyphen (4-4-4-4, 4-4-4-4-3, 4-6-5). Only numbers that pass
        # _is_bank_card are redacted, so order numbers and timestamps stay.
        "bank_card": re.compile(
            r"(?<![0-9A-Za-z])"
            r"(?:[0-9]{13,19}"
            r"|[0-9]{4}([ -])[0-9]{4}\1[0-9]{4}\1[0-9]{1,4}(?:\1[0-9]{1,3})?"
            r"|[0-9]{4}([ -])[0-9]{6}\2[0-9]{4,5})"
            r"(?![0-9A-Za-z])"
        ),
        # PEM / SSH keys & certs (strip whole block first)
        "pem_block": re.compile(
            r"-----BEGIN [A-Z0-9 -]+-----[\s\S]*?-----END [A-Z0-9 -]+-----",
            re.MULTILINE,
        ),
        # Typical JWS (header often starts with eyJ = {"alg"...)
        "jwt": re.compile(
            r"(?a:\b)eyJ[A-Za-z0-9_=-]+\.[A-Za-z0-9_=-]+\.[A-Za-z0-9_=-]+" + end,
        ),
        # http(s) URLs (query strings may carry tokens)
        "url": re.compile(r"https?://[^\s\"'<>]+"),
        "ipv4": re.compile(ipv4),
        # Bracketed IPv6 + optional :port. The brackets must hold "::" or at least six
        # colons, so [123], [cafe] and [12:01:33] are left alone.
        "ipv6": re.compile(
            r"\[(?=[0-9a-fA-F:.]*::|(?:[0-9a-fA-F.]*:){6})[0-9a-fA-F:.]{3,}\](?::\d{1,5}(?!\d))?",
        ),
        "mac": re.compile(
            r"[0-9A-Fa-f](?<![0-9A-Fa-f:][0-9A-Fa-f])[0-9A-Fa-f][:-]" r"(?:[0-9A-Fa-f]{2}[:-]){4}[0-9A-Fa-f]{2}" + end,
        ),
    }


@OPERATORS.register_module(OP_NAME)
class PiiRedactionMapper(Mapper):
    """Redact PII in text and optionally in messages/query/response.

    Covers paths (Unix/Windows), emails, secrets, IDs, phones, bank card
    numbers, agent channel identifiers (飞书/钉钉/企业微信 open_id, channel:
    feishu|dingtalk|email).
    Optional: PEM blocks, JWT-shaped tokens, http(s) URLs, IPv4, bracketed
    IPv6, MAC addresses (see ``mask_extended_pii`` or individual flags).
    Use redact_keys to apply to text, query, response, and/or messages (recursive).
    """

    def __init__(
        self,
        mask_paths: bool = True,
        mask_emails: bool = True,
        mask_secrets: bool = True,
        mask_ids: bool = True,
        mask_phones: bool = True,
        mask_id_cards: bool = True,
        mask_channel_ids: bool = True,
        mask_platform_open_ids: bool = True,
        mask_pem: bool = True,
        mask_jwt: bool = True,
        mask_urls: bool = False,
        mask_ips: bool = True,
        mask_macs: bool = True,
        mask_bank_cards: bool = True,
        path_replacement: str = PLACEHOLDER_PATH,
        email_replacement: str = PLACEHOLDER_EMAIL,
        secret_replacement: str = PLACEHOLDER_SECRET,
        id_replacement: str = PLACEHOLDER_ID,
        phone_replacement: str = PLACEHOLDER_PHONE,
        id_card_replacement: str = PLACEHOLDER_ID_CARD,
        channel_id_replacement: str = PLACEHOLDER_CHANNEL_ID,
        pem_replacement: str = PLACEHOLDER_PEM,
        jwt_replacement: str = PLACEHOLDER_JWT,
        url_replacement: str = PLACEHOLDER_URL,
        ip_replacement: str = PLACEHOLDER_IP,
        mac_replacement: str = PLACEHOLDER_MAC,
        bank_card_replacement: str = PLACEHOLDER_BANK_CARD,
        extra_patterns: Optional[List[Tuple[str, str]]] = None,
        text_key: str = "text",
        redact_keys: Optional[List[str]] = None,
        messages_key: Optional[str] = "messages",
        **kwargs,
    ):
        super().__init__(text_key=text_key, **kwargs)
        self.mask_paths = mask_paths
        self.mask_emails = mask_emails
        self.mask_secrets = mask_secrets
        self.mask_ids = mask_ids
        self.mask_phones = mask_phones
        self.mask_id_cards = mask_id_cards
        self.mask_channel_ids = mask_channel_ids
        self.mask_platform_open_ids = mask_platform_open_ids
        self.mask_pem = mask_pem
        self.mask_jwt = mask_jwt
        self.mask_urls = mask_urls
        self.mask_ips = mask_ips
        self.mask_macs = mask_macs
        self.mask_bank_cards = mask_bank_cards
        self.path_replacement = path_replacement
        self.email_replacement = email_replacement
        self.secret_replacement = secret_replacement
        self.id_replacement = id_replacement
        self.phone_replacement = phone_replacement
        self.id_card_replacement = id_card_replacement
        self.channel_id_replacement = channel_id_replacement
        self.pem_replacement = pem_replacement
        self.jwt_replacement = jwt_replacement
        self.url_replacement = url_replacement
        self.ip_replacement = ip_replacement
        self.mac_replacement = mac_replacement
        self.bank_card_replacement = bank_card_replacement
        self.extra_patterns = extra_patterns or []
        if redact_keys is not None:
            self.redact_keys = redact_keys
        else:
            self.redact_keys = [
                text_key,
                "query",
                "response",
                "dialog_history",
                "messages",
            ]
            # the messages are read from messages_key, so redact that field
            # too; "messages" stays in the list for records that carry both
            if messages_key and messages_key not in self.redact_keys:
                self.redact_keys.append(messages_key)
        self.messages_key = messages_key

        patterns = _compile_patterns()
        self._path_unix = patterns["path_unix"]
        self._path_win = patterns["path_win"]
        self._path_win_unc = patterns["path_win_unc"]
        self._email_re = patterns["email"]
        self._secret_kv = patterns["secret_kv"]
        self._id_kv = patterns["id_kv"]
        self._channel_kv = patterns["channel_kv"]
        self._feishu_open_id = patterns["feishu_open_id"]
        self._platform_open_id = patterns["platform_open_id"]
        self._phone_cn = patterns["phone_cn"]
        self._phone_intl = patterns["phone_intl"]
        self._id_card_cn = patterns["id_card_cn"]
        self._pem_block = patterns["pem_block"]
        self._jwt_re = patterns["jwt"]
        self._url_re = patterns["url"]
        self._ipv4_re = patterns["ipv4"]
        self._ipv6_re = patterns["ipv6"]
        self._mac_re = patterns["mac"]
        self._bank_card_re = patterns["bank_card"]

        self._extra_compiled = []
        for pat_str, repl in self.extra_patterns:
            # fail at setup: dropping a broken pattern would leave the data
            # it was meant to hide readable without any sign of it
            try:
                self._extra_compiled.append((re.compile(pat_str), repl))
            except re.error as e:
                raise ValueError(f"Invalid regex in extra_patterns: {pat_str!r} ({e})") from e

    def _redact_text(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return text
        markers = {}
        plain_text = type(text) is str

        def substitute(pattern, replacement, required, ignore_case=False):
            nonlocal text, plain_text
            possible = True
            if plain_text:
                possible = False
                search_text = text
                if ignore_case:
                    search_text = markers.get(None)
                    if search_text is None:
                        # Case folding covers the extra Unicode letters matched by
                        # IGNORECASE; removing dots also covers dotted capital I.
                        search_text = text.casefold().replace("\u0307", "").replace("ı", "i")
                        markers[None] = search_text
                for marker in required:
                    cache_key = (marker, ignore_case)
                    present = markers.get(cache_key)
                    if present is None:
                        present = markers[cache_key] = marker in search_text
                    if present:
                        possible = True
                        break
            if possible:
                result = pattern.sub(replacement, text)
                if result is not text:
                    markers.clear()
                    plain_text = type(result) is str
                text = result
            elif type(replacement) is not str or "\\" in replacement:
                # Validate replacement templates even when no match is possible.
                pattern.sub(replacement, "")

        # Order: broad blocks / URL-like first, then finer tokens.
        if self.mask_pem:
            substitute(self._pem_block, self.pem_replacement, ("-----BEGIN ",))
        if self.mask_jwt:
            substitute(self._jwt_re, self.jwt_replacement, ("eyJ",))
        if self.mask_urls:
            substitute(self._url_re, self.url_replacement, ("http",))
        if self.mask_ips:
            substitute(self._ipv4_re, self.ip_replacement, (".",))
            substitute(self._ipv6_re, self.ip_replacement, ("[",))
        if self.mask_macs:
            substitute(self._mac_re, self.mac_replacement, (":", "-"))
        if self.mask_paths:
            substitute(
                self._path_unix,
                r"\1" + self.path_replacement,
                ("/User", "/home", "/tmp", "/etc", "/var", "/opt", "/Applications"),
            )
            substitute(self._path_win, r"\1" + self.path_replacement, (":\\",))
            substitute(self._path_win_unc, r"\1" + self.path_replacement, ("\\\\",))
        if self.mask_emails:
            substitute(self._email_re, self.email_replacement, ("@",))
        if self.mask_secrets:
            substitute(
                self._secret_kv,
                r"\1" + self.secret_replacement,
                ("key", "pass", "token", "secret", "credential", "auth"),
                ignore_case=True,
            )
        if self.mask_ids:
            substitute(self._id_kv, r"\1" + self.id_replacement, ("id",), ignore_case=True)
        if self.mask_channel_ids:
            substitute(self._channel_kv, r"\1" + self.channel_id_replacement, ("channel",), ignore_case=True)
        if self.mask_platform_open_ids:
            substitute(self._feishu_open_id, self.channel_id_replacement, ("_",))
            substitute(self._platform_open_id, self.channel_id_replacement, ("_",))
        if self.mask_phones:
            substitute(self._phone_cn, self.phone_replacement, ("13", "14", "15", "16", "17", "18", "19"))
            substitute(self._phone_intl, self.phone_replacement, ("+",))
        if self.mask_id_cards:
            substitute(self._id_card_cn, self.id_card_replacement, ("19", "20"))
        # After ID cards: an 18-digit ID number can start with 62 and pass Luhn.
        if self.mask_bank_cards:
            substitute(self._bank_card_re, self._redact_bank_card, ("2", "3", "4", "5", "6"))
        for pat, repl in self._extra_compiled:
            text = pat.sub(repl, text)
        return text

    def _redact_bank_card(self, match) -> str:
        number = match.group(0)
        return self.bank_card_replacement if _is_bank_card(number) else number

    def _names_secret_or_id(self, pattern, key: str) -> bool:
        """Whether ``key=x`` would have x redacted as a whole by secret_kv or id_kv."""
        probe = key + "=x"
        match = pattern.search(probe)
        return match is not None and match.end() == len(probe)

    def _redact_entry(self, key: Any, value: str) -> str:
        """Redact a string value of a dict.

        In a JSON string such as ``{"password": "x"}`` the secret and ID patterns
        see the key next to its value. A dict value has no key in its text, so the
        key is checked on its own and the whole value is replaced when the key
        names a secret or an ID.
        """
        if value and isinstance(key, str):
            if self.mask_secrets and self._names_secret_or_id(self._secret_kv, key):
                return self.secret_replacement
            if self.mask_ids and self._names_secret_or_id(self._id_kv, key):
                return self.id_replacement
        if key == "arguments":
            return self._redact_json_text(value)
        return self._redact_text(value)

    def _redact_number(self, key: Any, number: Any) -> Any:
        """Redact a JSON number like the text it is written as."""
        text = json.dumps(number)
        redacted = self._redact_entry(key, text)
        return number if redacted == text else redacted

    def _redact_json_text(self, text: str) -> str:
        r"""Redact a string that may hold JSON, such as tool call arguments or tool output.

        In JSON text an escape such as ``\n`` or ``\u624b`` sits right before
        the next token, so a pattern misses the token (``\n13800138000``) or
        matches from inside the escape and breaks the JSON (``\nbob@x.com``
        becomes ``\[EMAIL_REDACTED]``). A JSON object or array is decoded,
        redacted like dict arguments and encoded again if anything changed,
        keeping a compact or 2/4-space indented layout. Numbers are redacted
        too, since the result is text again. Object keys are redacted in the
        JSON text, so keys that end up equal stay separate. An object with
        duplicate keys is decoded as ordered pairs and its decoded keys and
        values are redacted, so no entry is dropped and escapes such as
        ``\\u0040`` cannot hide a token or break the JSON. Other strings are
        redacted as plain text.
        """
        body = text.strip(" \t\n\r")
        if body[:1] not in ("{", "["):
            return self._redact_text(text)
        keys = set()
        duplicates = []

        def collect_keys(pairs):
            names = [key for key, _ in pairs]
            if len(set(names)) != len(names):
                duplicates.append(True)
            keys.update(names)
            return dict(pairs)

        try:
            data = json.loads(body, object_pairs_hook=collect_keys)
        except ValueError:
            return self._redact_text(text)
        if duplicates:
            # A dict would drop the repeated keys' values, so decode again as
            # ordered pairs, redact the decoded keys and values, and encode
            # the pairs back, keeping every entry in order.
            data = json.loads(body, object_pairs_hook=_JsonObject)
            options = {"ensure_ascii": body.isascii()}
            for layout in ({"separators": (",", ":")}, {"indent": 2}, {"indent": 4}):
                if self._dumps_json(data, **layout, **options) == body:
                    options.update(layout)
                    break
            before = self._dumps_json(data, **options)
            self._redact_value(data, redact_strings=True, redact_numbers=True)
            after = self._dumps_json(data, **options)
            if after == before:
                return text
            start = len(text) - len(text.lstrip(" \t\n\r"))
            return text[:start] + after + text[start + len(body) :]
        options = {"ensure_ascii": body.isascii()}
        for layout in ({"separators": (",", ":")}, {"indent": 2}, {"indent": 4}):
            if json.dumps(data, **layout, **options) == body:
                options.update(layout)
                break
        before = json.dumps(data, **options)
        self._redact_value(data, redact_strings=True, redact_numbers=True)
        after = json.dumps(data, **options)
        if after != before:
            start = len(text) - len(text.lstrip(" \t\n\r"))
            text = text[:start] + after + text[start + len(body) :]
        renamed = {}
        for key in keys:
            redacted = self._redact_text(key)
            if redacted != key:
                renamed[key] = redacted
        return self._rename_json_keys(text, renamed) if renamed else text

    @staticmethod
    def _rename_json_keys(text: str, renamed: dict) -> str:
        """Replace object keys in JSON text, e.g. ``{"dev@example.com": 3}``."""

        def rename(match):
            if match.group(2) is not None:
                token = match.group(1)
                key = json.loads(token)
                if key in renamed:
                    return json.dumps(renamed[key], ensure_ascii=token.isascii()) + match.group(2)
            return match.group(0)

        return _JSON_STRING.sub(rename, text)

    @staticmethod
    def _dumps_json(value: Any, ensure_ascii: bool = True, indent: int = None, separators: tuple = None) -> str:
        """Encode decoded JSON like ``json.dumps``, keeping _JsonObject pairs.

        ``json.dumps`` cannot write an object with duplicate keys, so objects
        and arrays are encoded here and scalars/strings by ``json.dumps``.
        """

        def encode(val: Any, level: int) -> str:
            if isinstance(val, _JsonObject):
                items = [encode(key, level + 1) + key_sep + encode(item, level + 1) for key, item in val]
                opening, closing = "{", "}"
            elif isinstance(val, list):
                items = [encode(item, level + 1) for item in val]
                opening, closing = "[", "]"
            else:
                return json.dumps(val, ensure_ascii=ensure_ascii)
            if not items:
                return opening + closing
            if indent is None:
                return opening + item_sep.join(items) + closing
            pad = " " * indent * (level + 1)
            return opening + "\n" + pad + (",\n" + pad).join(items) + "\n" + " " * indent * level + closing

        item_sep, key_sep = separators if separators is not None else (", ", ": ")
        if indent is not None:
            key_sep = ": "
        return encode(value, 0)

    def _redact_value(self, val: Any, redact_strings: bool = False, redact_numbers: bool = False) -> None:
        """Recursively redact PII in dict/list; in-place. For str, use _redact_text.

        Strings in lists and dicts are redacted when they are anywhere below a
        PII_VALUE_KEYS key (such as tool call ``arguments``) or ``redact_strings``
        is set. Other strings, such as media paths in ``images``, are left alone.
        ``redact_numbers`` also replaces numbers, e.g. ``{"user_id": 42}``.
        """
        if isinstance(val, _JsonObject):
            for i, (k, v) in enumerate(val):
                if isinstance(v, str):
                    if redact_strings or k in PII_VALUE_KEYS:
                        v = self._redact_entry(k, v)
                elif redact_numbers and type(v) in (int, float):
                    v = self._redact_number(k, v)
                else:
                    self._redact_value(v, redact_strings or k in PII_VALUE_KEYS, redact_numbers)
                val[i] = (self._redact_text(k) if redact_strings else k, v)
        elif isinstance(val, dict):
            for k, v in list(val.items()):
                if isinstance(v, str):
                    if redact_strings or k in PII_VALUE_KEYS:
                        val[k] = self._redact_entry(k, v)
                elif redact_numbers and type(v) in (int, float):
                    val[k] = self._redact_number(k, v)
                else:
                    self._redact_value(v, redact_strings or k in PII_VALUE_KEYS, redact_numbers)
        elif isinstance(val, list):
            for i, item in enumerate(val):
                if isinstance(item, str):
                    if redact_strings:
                        val[i] = self._redact_text(item)
                elif redact_numbers and type(item) in (int, float):
                    val[i] = self._redact_number(None, item)
                else:
                    self._redact_value(item, redact_strings, redact_numbers)

    def _redact_content_blocks(self, blocks: list, tool_output: bool = False) -> None:
        """In-place redact a list of content blocks.

        Covers text blocks, the ``input`` of tool_use blocks and the nested
        ``content`` list of tool_result blocks. Text in tool output (a tool
        message or a tool_result block) may be JSON, so it is redacted with
        ``_redact_json_text``.
        """
        for i, block in enumerate(blocks):
            if isinstance(block, dict):
                in_tool_output = tool_output or block.get("type") == "tool_result"
                redact = self._redact_json_text if in_tool_output else self._redact_text
                for k in ("text", "content"):
                    if k in block and isinstance(block[k], str):
                        block[k] = redact(block[k])
                if isinstance(block.get("content"), list):
                    self._redact_content_blocks(block["content"], in_tool_output)
                tool_input = block.get("input")
                if isinstance(tool_input, str):
                    block["input"] = self._redact_json_text(tool_input)
                elif isinstance(tool_input, (dict, list)):
                    self._redact_value(tool_input, redact_strings=True)
            elif isinstance(block, str):
                blocks[i] = self._redact_json_text(block) if tool_output else self._redact_text(block)

    def _redact_messages(self, messages: Any) -> None:
        """In-place redact all string content inside messages (list of msg)."""
        if not isinstance(messages, list):
            return
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            tool_output = msg.get("role") in TOOL_ROLES
            if content is not None:
                if isinstance(content, str):
                    msg["content"] = self._redact_json_text(content) if tool_output else self._redact_text(content)
                elif isinstance(content, list):
                    self._redact_content_blocks(content, tool_output)
            # Redact tool_calls / tool_use (e.g. function.arguments with path/email)
            for key in ("tool_calls", "tool_use"):
                calls = msg.get(key)
                if not isinstance(calls, list):
                    continue
                for call in calls:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function") or call.get("function_call")
                    if isinstance(fn, dict):
                        args = fn.get("arguments")
                        if isinstance(args, str):
                            fn["arguments"] = self._redact_json_text(args)
                        elif isinstance(args, dict):
                            self._redact_value(args, redact_strings=True)
                    # Some formats put arguments at top level of call
                    args = call.get("arguments")
                    if isinstance(args, str):
                        call["arguments"] = self._redact_json_text(args)
                    elif isinstance(args, dict):
                        self._redact_value(args, redact_strings=True)

    def process_single(self, sample: dict) -> dict:
        for key in self.redact_keys:
            if key not in sample:
                continue
            val = sample[key]
            if key == self.messages_key and isinstance(val, list):
                self._redact_messages(val)
                continue
            if isinstance(val, str):
                sample[key] = self._redact_text(val)
            elif isinstance(val, list) and key == "dialog_history":
                new_history = []
                for pair in val:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        q, r = pair[0], pair[1]
                        if isinstance(q, str):
                            q = self._redact_text(q)
                        if isinstance(r, str):
                            r = self._redact_text(r)
                        new_history.append((q, r))
                    else:
                        new_history.append(pair)
                sample[key] = new_history
            elif isinstance(val, (list, tuple)) and len(val) == 2:
                q, r = val[0], val[1]
                redacted_q = self._redact_text(q) if isinstance(q, str) else q
                redacted_r = self._redact_text(r) if isinstance(r, str) else r
                if redacted_q is not q or redacted_r is not r:
                    # Preserve list vs. tuple (old code always wrote a tuple).
                    sample[key] = type(val)((redacted_q, redacted_r))
                for part in (q, r):
                    self._redact_value(part, redact_strings=True)
            elif isinstance(val, (list, dict)):
                self._redact_value(val, redact_strings=True)
        # Redact PII in nested file_path/path/arguments anywhere in sample
        self._redact_value(sample)
        return sample
