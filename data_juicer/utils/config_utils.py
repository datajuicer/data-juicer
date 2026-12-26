"""
Configuration utilities for handling both dict and object-style configs.
"""

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote_plus

from jsonargparse import Namespace

_REDACTED = "***"
_NLP_SPECIAL_TOKEN_PREFIXES = frozenset(
    {"bos", "eos", "pad", "sep", "unk", "cls", "mask", "stop", "special", "newline"}
)
_URI_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s<>'\"]+")
_USERINFO_PATTERN = re.compile(r"(?<=://)[^/?#\s]+@")
_QUERY_PARAMETER_PATTERN = re.compile(r"([?&])([^=&#]+)=([^&#]*)")


def _credential_key(key, *, for_manifest=False):
    """Recognize common credential names, including dotted and camelCase options."""
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", str(key))
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    words = re.findall(r"[a-z0-9]+", name.lower())
    if not words:
        return False
    if any(word in {"password", "passwd", "secret", "credential", "credentials", "authorization"} for word in words):
        return True
    credential_pairs = (["access", "key"], ["account", "key"], ["api", "key"], ["private", "key"], ["sas", "key"])
    if for_manifest:
        if any(word in {"pwd", "passphrase", "auth", "cookie", "bearer"} for word in words):
            return True
        credential_pairs += (["encryption", "key"], ["signing", "key"], ["wandb", "key"])
    if words[-1] == "sas":
        return True
    if words[-1] == "token" and not (for_manifest and len(words) >= 2 and words[-2] in _NLP_SPECIAL_TOKEN_PREFIXES):
        return True
    return (
        any(words[i : i + 2] in credential_pairs for i in range(len(words) - 1))
        or words[-2:] in (["connection", "string"], ["master", "key"], ["customer", "key"])
        or words[-3:] == ["sse", "c", "key"]
        or "".join(words)
        in {
            "apikey",
            "accesskey",
            "awsaccesskeyid",
            "secretkey",
            "accountkey",
            "privatekey",
            "clientsecret",
            "accesstoken",
            "sessiontoken",
            "refreshtoken",
            "bearertoken",
            "sastoken",
            "sharedaccesssignature",
        }
    )


def _redact_uri(match, *, mask=_REDACTED, credential_key=_credential_key):
    uri = _USERINFO_PATTERN.sub(mask + "@", match.group())

    def redact_parameter(parameter):
        separator, key, value = parameter.groups()
        decoded = unquote_plus(key)
        if credential_key(decoded) or decoded.lower() in {"sig", "signature", "x-amz-signature", "x-goog-signature"}:
            value = mask
        return f"{separator}{key}={value}"

    # Only redact parameters in the URI query, preserving its path and fragment.
    uri, separator, fragment = uri.partition("#")
    path, query_separator, query = uri.partition("?")
    if query_separator:
        path += _QUERY_PARAMETER_PATTERN.sub(redact_parameter, "?" + query)
    return path + separator + fragment


def redact_sensitive_config(value: Any) -> Any:
    """Return a diagnostic copy with recognized credentials and URI secrets hidden.

    Use this at logging boundaries. Keep the original configuration for execution
    and intentional configuration persistence.
    """
    if isinstance(value, Namespace):
        value = value.as_dict()
    if isinstance(value, Mapping):
        return {
            key: _REDACTED if _credential_key(key) else redact_sensitive_config(item) for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_sensitive_config(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_sensitive_config(item) for item in value)
    if isinstance(value, str):
        return _URI_PATTERN.sub(_redact_uri, value)
    return value


class ConfigAccessor:
    """Utility for accessing configuration values that may be dicts or objects."""

    @staticmethod
    def get(config: Any, key: str, default: Any = None) -> Any:
        """
        Get a configuration value from either a dict or object.

        Args:
            config: Configuration object (dict or object with attributes)
            key: Key/attribute name to retrieve
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        if config is None:
            return default
        if isinstance(config, dict):
            return config.get(key, default)
        return getattr(config, key, default)

    @staticmethod
    def get_nested(config: Any, *keys: str, default: Any = None) -> Any:
        """
        Get a nested configuration value.

        Example:
            get_nested(cfg, 'partition', 'mode', default='auto')

        Args:
            config: Configuration object
            keys: Series of keys to traverse
            default: Default value if path not found

        Returns:
            Configuration value or default
        """
        current = config
        for key in keys:
            if current is None:
                return default
            current = ConfigAccessor.get(current, key)
        return current if current is not None else default
