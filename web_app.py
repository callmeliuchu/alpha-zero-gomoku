#!/usr/bin/env python3
"""Minimal web UI for playing Gomoku against a pure AlphaZero model."""

from __future__ import annotations

import argparse
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from access_utils import (
    ENGINE_OPTIONS,
    allowed_engine_keys_for_skill_level,
    default_engine_key_for_skill_level,
    engine_for_skill_level,
    extract_ticket,
    resolve_engine_choice,
)
from gomoku_alphazero import (
    action_to_coords,
    choose_ai_action,
    choose_heuristic_action,
    choose_device,
    count_parameters,
    parameter_size_mib,
    resolve_game_config,
)


INDEX_HTML_PATH = Path(__file__).with_name("web").joinpath("index.html")
SKILL_MD_PATH = Path(__file__).with_name("skill.md")
SKILL2_MD_PATH = Path(__file__).with_name("skill2.md")
DEFAULT_STRONG_CHECKPOINT = Path("models/gomoku_az_15x15_5_from_9x9_edge_phase3_last.pt")

SKILL_LEVEL_TO_ENGINE = {"basic": "rule_based", "advanced": "neural"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Gomoku against a pure AlphaZero model in the browser")
    parser.add_argument("--checkpoint", type=Path, default=Path("gomoku_az_15x15_5.pt"))
    parser.add_argument("--strong-checkpoint", type=Path, default=DEFAULT_STRONG_CHECKPOINT)
    parser.add_argument("--board-size", type=int, default=None)
    parser.add_argument("--win-length", type=int, default=None)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--conv-layers", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--agent", choices=["policy", "mcts"], default="mcts")
    parser.add_argument("--mcts-sims", type=int, default=32)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8009)
    return parser.parse_args()


class WebGameController:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = choose_device(args.device)
        self.service_slug = os.environ.get("SERVICE_SLUG", "arena-gomoku").strip() or "arena-gomoku"
        self.gateway_verify_url = os.environ.get("GATEWAY_VERIFY_URL", "").strip()
        self.service_verify_secret = os.environ.get("SERVICE_VERIFY_SECRET", "").strip()
        self.medium_policy, self.board_size, self.win_length = resolve_game_config(
            checkpoint_path=args.checkpoint,
            arg_board_size=args.board_size,
            arg_win_length=args.win_length,
            arg_channels=args.channels,
            arg_conv_layers=args.conv_layers,
            device=self.device,
        )
        self.strong_policy, strong_board_size, strong_win_length = resolve_game_config(
            checkpoint_path=args.strong_checkpoint,
            arg_board_size=self.board_size,
            arg_win_length=self.win_length,
            arg_channels=args.channels,
            arg_conv_layers=args.conv_layers,
            device=self.device,
        )
        if strong_board_size != self.board_size or strong_win_length != self.win_length:
            raise ValueError("strong checkpoint board configuration must match the primary checkpoint")
        self.medium_params = count_parameters(self.medium_policy)
        self.strong_params = count_parameters(self.strong_policy)

    def config(self) -> dict[str, object]:
        return {
            "board_size": self.board_size,
            "win_length": self.win_length,
            "device": str(self.device),
            "agent": self.args.agent,
            "mcts_sims": self.args.mcts_sims,
            "checkpoint": str(self.args.checkpoint),
            "strong_checkpoint": str(self.args.strong_checkpoint),
            "params": self.medium_params,
            "approx_mib": round(parameter_size_mib(self.medium_params), 2),
            "service_slug": self.service_slug,
            "gateway_verify_enabled": bool(self.gateway_verify_url and self.service_verify_secret),
            "engine_options": list(ENGINE_OPTIONS),
            "default_engine_key": "model_medium",
            "models": {
                "model_medium": {
                    "checkpoint": str(self.args.checkpoint),
                    "params": self.medium_params,
                    "approx_mib": round(parameter_size_mib(self.medium_params), 2),
                },
                "model_strong": {
                    "checkpoint": str(self.args.strong_checkpoint),
                    "params": self.strong_params,
                    "approx_mib": round(parameter_size_mib(self.strong_params), 2),
                },
            },
        }

    def resolve_access(self, ticket: str) -> dict[str, object]:
        if not ticket.strip():
            return {
                "skillLevel": "advanced",
                "subjectType": "direct",
                "subjectId": "direct-player",
                "displayName": "本地玩家",
            }
        if not self.gateway_verify_url:
            raise ValueError("GATEWAY_VERIFY_URL is not configured")
        if not self.service_verify_secret:
            raise ValueError("SERVICE_VERIFY_SECRET is not configured")

        body = json.dumps({"ticket": ticket}).encode("utf-8")
        request = Request(
            self.gateway_verify_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-service-secret": self.service_verify_secret,
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=8) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise ValueError(f"ticket verification failed: {detail or exc.reason}") from exc
        except URLError as exc:
            raise ValueError(f"gateway verify unavailable: {exc.reason}") from exc

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise ValueError("gateway verify returned invalid payload")
        skill_level = str(data.get("skillLevel") or "advanced")
        if skill_level not in SKILL_LEVEL_TO_ENGINE:
            raise ValueError("unsupported skill level in ticket")
        return data

    def describe_access(self, ticket: str) -> dict[str, object]:
        access = self.resolve_access(ticket)
        skill_level = str(access.get("skillLevel") or "advanced")
        return {
            "skill_level": skill_level,
            "engine": engine_for_skill_level(skill_level, self.args.agent),
            "default_engine_key": default_engine_key_for_skill_level(skill_level),
            "allowed_engine_keys": list(allowed_engine_keys_for_skill_level(skill_level)),
            "subject_type": access.get("subjectType", "unknown"),
            "subject_id": access.get("subjectId"),
            "display_name": access.get("displayName"),
        }

    def report_game(self, payload: dict[str, object]) -> dict[str, object]:
        winner_payload = payload.get("winner")
        ai_player_payload = payload.get("ai_player")
        if winner_payload is None or ai_player_payload is None:
            raise ValueError("winner and ai_player are required")
        try:
            winner = int(winner_payload)
            ai_player = int(ai_player_payload)
        except (TypeError, ValueError) as exc:
            raise ValueError("winner and ai_player must be integers in {-1, 0, 1}") from exc
        if winner not in (-1, 0, 1) or ai_player not in (-1, 1):
            raise ValueError("winner must be in {-1, 0, 1}; ai_player must be in {-1, 1}")

        # Only persist games where model (AI side) loses.
        if winner == 0 or winner == ai_player:
            return {"recorded": False, "reason": "model_not_lost"}

        board_payload = payload.get("board")
        moves_payload = payload.get("moves")
        if not isinstance(board_payload, list) or not isinstance(moves_payload, list):
            raise ValueError("board and moves are required")

        loss_dir = Path(os.environ.get("LOSS_GAMES_DIR", "/app/data/loss_games"))
        loss_dir.mkdir(parents=True, exist_ok=True)
        day_file = loss_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "board_size": self.board_size,
            "win_length": self.win_length,
            "checkpoint": str(self.args.checkpoint),
            "agent": self.args.agent,
            "mcts_sims": self.args.mcts_sims,
            "c_puct": self.args.c_puct,
            "winner": winner,
            "ai_player": ai_player,
            "human_player": -ai_player,
            "board": board_payload,
            "moves": moves_payload,
            "source": "web_ui",
        }
        with day_file.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=True) + "\n")
        return {"recorded": True, "path": str(day_file)}

    def suggest_move(
        self,
        board_payload: object,
        ticket: str,
        engine_key_payload: object | None = None,
        current_player_payload: object | None = None,
        mcts_sims_payload: object | None = None,
        c_puct_payload: object | None = None,
    ) -> dict[str, object]:
        access = self.resolve_access(ticket)
        skill_level = str(access.get("skillLevel") or "advanced")
        engine_key = resolve_engine_choice(skill_level, engine_key_payload)
        if not isinstance(board_payload, list) or len(board_payload) != self.board_size:
            raise ValueError(f"board must be a {self.board_size}x{self.board_size} nested list")
        if any(not isinstance(row, list) or len(row) != self.board_size for row in board_payload):
            raise ValueError(f"board must be a {self.board_size}x{self.board_size} nested list")

        try:
            flat_values = [int(cell) for row in board_payload for cell in row]
        except (TypeError, ValueError) as exc:
            raise ValueError("board cells must be integers in {-1, 0, 1}") from exc
        if any(cell not in (-1, 0, 1) for cell in flat_values):
            raise ValueError("board cells must be integers in {-1, 0, 1}")

        board = np.asarray(board_payload, dtype=np.int8)
        if board.shape != (self.board_size, self.board_size):
            raise ValueError(f"board must be a {self.board_size}x{self.board_size} nested list")

        if not (board == 0).any():
            raise ValueError("board has no legal moves left")

        if current_player_payload is None:
            x_count = int((board == 1).sum())
            o_count = int((board == -1).sum())
            if x_count == o_count:
                current_player = 1
            elif x_count == o_count + 1:
                current_player = -1
            else:
                raise ValueError("cannot infer current_player from board; please provide 1 or -1 explicitly")
        else:
            try:
                current_player = int(current_player_payload)
            except (TypeError, ValueError) as exc:
                raise ValueError("current_player must be 1 (black/X) or -1 (white/O)") from exc
            if current_player not in (1, -1):
                raise ValueError("current_player must be 1 (black/X) or -1 (white/O)")

        try:
            mcts_sims = int(mcts_sims_payload) if mcts_sims_payload is not None else int(self.args.mcts_sims)
            c_puct = float(c_puct_payload) if c_puct_payload is not None else float(self.args.c_puct)
        except (TypeError, ValueError) as exc:
            raise ValueError("mcts_sims must be int and c_puct must be float") from exc

        if engine_key == "rule_based":
            action = choose_heuristic_action(
                board=board,
                current_player=current_player,
                win_length=self.win_length,
            )
        else:
            policy = self.medium_policy if engine_key == "model_medium" else self.strong_policy
            action = choose_ai_action(
                policy=policy,
                board=board,
                current_player=current_player,
                win_length=self.win_length,
                device=self.device,
                agent=self.args.agent,
                mcts_sims=mcts_sims,
                c_puct=c_puct,
            )[0]
        row, col = action_to_coords(action, self.board_size)
        return {
            "row": int(row),
            "col": int(col),
            "action": int(action),
            "player": "X" if current_player == 1 else "O",
            "player_value": int(current_player),
            "engine": engine_key,
            "skill_level": skill_level,
            "subject_type": access.get("subjectType", "unknown"),
            "subject_id": access.get("subjectId"),
            "display_name": access.get("displayName"),
        }

class WebHandler(BaseHTTPRequestHandler):
    controller: WebGameController
    index_html: bytes

    def _send_json(self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _resolve_base_url(self) -> str:
        host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host")
        if not host:
            host = f"{self.controller.args.host}:{self.controller.args.port}"
        proto = self.headers.get("X-Forwarded-Proto", "http")
        return f"{proto}://{host}"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/enter"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(self.index_html)))
            self.end_headers()
            self.wfile.write(self.index_html)
            return
        if parsed.path == "/skill.md":
            skill_md = SKILL_MD_PATH.read_text(encoding="utf-8")
            rendered = skill_md.replace("{{BASE_URL}}", self._resolve_base_url())
            body = rendered.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/skill2.md":
            skill_md = SKILL2_MD_PATH.read_text(encoding="utf-8")
            rendered = skill_md.replace("{{BASE_URL}}", self._resolve_base_url())
            body = rendered.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/config":
            self._send_json(self.controller.config())
            return
        if parsed.path == "/api/access":
            try:
                ticket = extract_ticket({}, self.headers, self.path, required=False)
                result = self.controller.describe_access(ticket)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(result)
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/report_game":
            payload = self._read_json()
            try:
                result = self.controller.report_game(payload)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(result)
            return
        if parsed.path == "/api/suggest_move":
            payload = self._read_json()
            try:
                ticket = extract_ticket(payload, self.headers, self.path, required=False)
                result = self.controller.suggest_move(
                    board_payload=payload.get("board"),
                    ticket=ticket,
                    engine_key_payload=payload.get("engine_key"),
                    current_player_payload=payload.get("current_player"),
                    mcts_sims_payload=payload.get("mcts_sims"),
                    c_puct_payload=payload.get("c_puct"),
                )
            except ValueError as exc:
                status = HTTPStatus.UNAUTHORIZED if "ticket" in str(exc).lower() or "gateway verify" in str(exc).lower() else HTTPStatus.BAD_REQUEST
                self._send_json({"error": str(exc)}, status=status)
                return
            self._send_json(result)
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    if not args.strong_checkpoint.exists():
        raise SystemExit(f"strong checkpoint not found: {args.strong_checkpoint}")
    controller = WebGameController(args)
    index_html = INDEX_HTML_PATH.read_bytes()
    WebHandler.controller = controller
    WebHandler.index_html = index_html
    server = ThreadingHTTPServer((args.host, args.port), WebHandler)
    print(
        f"serving pure_alphazero web app on http://{args.host}:{args.port} "
        f"device={controller.device} board={controller.board_size} win={controller.win_length} "
        f"agent={args.agent} medium_params={controller.medium_params} "
        f"strong_params={controller.strong_params}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
