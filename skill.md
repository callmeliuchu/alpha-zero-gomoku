# Gomoku Stateless API Skill

## Purpose

Use this skill when an agent needs to play Gomoku via HTTP APIs, request model move suggestions, and report games where the model loses for future training.

This project is designed as **stateless inference**:

- Frontend/client owns full board state.
- Backend only computes next move suggestion from request payload.
- Backend records only model-lost games when explicitly reported.

## Service Base URL

When consumed via backend endpoint `GET /skill.md`, `{{BASE_URL}}` is replaced dynamically using request host headers, so agents can read a runtime-correct URL without hardcoding.

Use the deployed service URL:

- `{{BASE_URL}}`

Current default runtime values in this project:

- `PORT=8009`
- Example: `{{BASE_URL}}` (when running default port, like `http://<host>:8009`)

Do **not** hardcode a specific IP in automation unless explicitly provided by the deployment environment.
The caller should obtain base URL from one of:

- deployment output / ops config
- environment variable (recommended: `GOMOKU_BASE_URL`)
- service discovery / gateway config

## Endpoints

### 1) Get model/game config

- Method: `GET`
- Path: `/api/config`
- Full URL example: `{{BASE_URL}}/api/config`

Response fields include:

- `board_size`
- `win_length`
- `agent`
- `mcts_sims`
- `checkpoint`

Example:

```bash
curl -s "${GOMOKU_BASE_URL}/api/config"
```

---

### 2) Suggest next move (stateless core API)

- Method: `POST`
- Path: `/api/suggest_move`
- Full URL example: `{{BASE_URL}}/api/suggest_move`

Request JSON:

- `board` (required): `board_size x board_size` nested list with values in `-1, 0, 1`
- `current_player` (optional): `1` for black/X, `-1` for white/O
- `agent` (optional): `"mcts"` or `"policy"`
- `mcts_sims` (optional): integer
- `c_puct` (optional): float

Response JSON:

- `row`, `col`, `action`
- `player`, `player_value`
- `agent`

Example:

```bash
curl -s -X POST "${GOMOKU_BASE_URL}/api/suggest_move" \
  -H "Content-Type: application/json" \
  -d '{
    "board": [
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,-1,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
    ],
    "current_player": 1,
    "agent": "mcts",
    "mcts_sims": 128,
    "c_puct": 1.5
  }'
```

---

### 3) Report finished game (records only model-lost games)

- Method: `POST`
- Path: `/api/report_game`
- Full URL example: `{{BASE_URL}}/api/report_game`

Request JSON:

- `winner` (required): `1`, `-1`, or `0`
- `ai_player` (required): `1` or `-1`
- `board` (required): final board
- `moves` (required): move list

Behavior:

- If model did **not** lose (draw or model win), response returns:
  - `{"recorded": false, "reason": "model_not_lost"}`
- If model lost, record is appended to JSONL file and response returns:
  - `{"recorded": true, "path": ".../YYYY-MM-DD.jsonl"}`

Example:

```bash
curl -s -X POST "${GOMOKU_BASE_URL}/api/report_game" \
  -H "Content-Type: application/json" \
  -d '{
    "winner": 1,
    "ai_player": -1,
    "board": [[0]],
    "moves": [{"player":"X","row":7,"col":7}]
  }'
```

## Deployment Notes (Docker)

Use `docker-compose.yml` in this project.

Key env vars:

- `CHECKPOINT` (default `/app/models/gomoku_az_15x15_5.pt`)
- `PORT` (default `8009`)
- `LOSS_GAMES_DIR` (default `/app/data/loss_games`)

Host mounts:

- `./models -> /app/models` (model weights)
- `./docker-data -> /app/data` (persistent data)

Model-lost logs are persisted on host at:

- `./docker-data/loss_games/*.jsonl`

## Agent Usage Checklist

1. Call `/api/config` once to discover board size.
2. Maintain board state client-side.
3. For each AI turn, call `/api/suggest_move` with full board.
4. On game end, call `/api/report_game`.
5. Treat `recorded=false` as expected when model did not lose.

