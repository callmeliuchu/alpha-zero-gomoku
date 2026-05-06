from __future__ import annotations

from typing import Callable, TypeVar
from urllib.parse import parse_qs, urlparse

T = TypeVar("T")

ENGINE_OPTIONS = (
    {"key": "rule_based", "label": "脚本规则下"},
    {"key": "model_medium", "label": "模型1号（中等）"},
    {"key": "model_strong", "label": "模型2号（强）"},
)


def engine_for_skill_level(skill_level: str, advanced_agent: str) -> str:
    if skill_level == "basic":
        return "rule_based"
    return advanced_agent


def choose_action_for_skill_level(
    *,
    skill_level: str,
    advanced_agent: str,
    choose_basic: Callable[[], T],
    choose_advanced: Callable[[], T],
) -> tuple[T, str]:
    if skill_level == "basic":
        return choose_basic(), "rule_based"
    return choose_advanced(), advanced_agent


def allowed_engine_keys_for_skill_level(skill_level: str) -> tuple[str, ...]:
    if skill_level == "basic":
        return ("rule_based",)
    return tuple(option["key"] for option in ENGINE_OPTIONS)


def default_engine_key_for_skill_level(skill_level: str) -> str:
    if skill_level == "basic":
        return "rule_based"
    return "model_medium"


def resolve_engine_choice(skill_level: str, requested_engine: object | None) -> str:
    if requested_engine is None or requested_engine == "":
        return default_engine_key_for_skill_level(skill_level)

    if not isinstance(requested_engine, str):
        raise ValueError("engine_key must be a string")

    engine_key = requested_engine.strip()
    valid_keys = {option["key"] for option in ENGINE_OPTIONS}
    if engine_key not in valid_keys:
        raise ValueError("unsupported engine_key")

    allowed_keys = allowed_engine_keys_for_skill_level(skill_level)
    if engine_key not in allowed_keys:
        raise ValueError("selected engine is not allowed for this ticket")

    return engine_key


def extract_ticket(payload: dict[str, object], headers, request_path: str, *, required: bool = True) -> str:
    ticket = payload.get("ticket")
    if isinstance(ticket, str) and ticket.strip():
        return ticket.strip()

    header_ticket = headers.get("x-gomoku-ticket")
    if header_ticket:
        return header_ticket.strip()

    query_ticket = parse_qs(urlparse(request_path).query).get("ticket", [])
    if query_ticket:
        return query_ticket[0].strip()

    if not required:
        return ""
    raise ValueError("ticket is required")
