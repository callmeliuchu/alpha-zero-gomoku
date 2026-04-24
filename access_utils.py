from __future__ import annotations

from typing import Callable, TypeVar
from urllib.parse import parse_qs, urlparse

T = TypeVar("T")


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
