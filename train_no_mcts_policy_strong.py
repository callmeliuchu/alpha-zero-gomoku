#!/usr/bin/env python3
"""Train a stronger pure-policy Gomoku model for the notebook interaction."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BOARD_SIZE = 5
WIN_LENGTH = 4
CHANNELS = 64
LAYERS = 5
DATA_PATH = Path("gomoku_policy_strong_data.npz")
CHECKPOINT_PATH = Path("gomoku_no_mcts_5x5_4_policy_strong.pt")


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def action_to_rc(action: int, n: int = BOARD_SIZE) -> tuple[int, int]:
    return divmod(int(action), n)


def rc_to_action(r: int, c: int, n: int = BOARD_SIZE) -> int:
    return r * n + c


def legal_actions(board: np.ndarray) -> np.ndarray:
    return np.flatnonzero(board.reshape(-1) == 0)


def is_win(board: np.ndarray, r: int, c: int, player: int, win_len: int = WIN_LENGTH) -> bool:
    for dr, dc in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        count = 1
        for sign in [1, -1]:
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < board.shape[0] and 0 <= cc < board.shape[1] and board[rr, cc] == player:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= win_len:
            return True
    return False


def step(board: np.ndarray, player: int, action: int) -> tuple[np.ndarray, int, bool, int]:
    r, c = action_to_rc(action, board.shape[0])
    if board[r, c] != 0:
        raise ValueError("illegal move")
    next_board = board.copy()
    next_board[r, c] = player
    if is_win(next_board, r, c, player):
        return next_board, -player, True, player
    if len(legal_actions(next_board)) == 0:
        return next_board, -player, True, 0
    return next_board, -player, False, 0


def encode_state(board: np.ndarray, player: int) -> np.ndarray:
    return np.stack([board == player, board == -player, board == 0]).astype(np.float32)


def immediate_winning_actions(board: np.ndarray, player: int) -> list[int]:
    wins: list[int] = []
    for action in legal_actions(board):
        r, c = action_to_rc(int(action), board.shape[0])
        trial = board.copy()
        trial[r, c] = player
        if is_win(trial, r, c, player):
            wins.append(int(action))
    return wins


def count_one_side_with_open_end(
    board: np.ndarray,
    row: int,
    col: int,
    dr: int,
    dc: int,
    player: int,
) -> tuple[int, bool]:
    total = 0
    r, c = row + dr, col + dc
    while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == player:
        total += 1
        r += dr
        c += dc
    open_end = 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == 0
    return total, open_end


def pattern_score(length: int, open_ends: int) -> float:
    if length >= WIN_LENGTH:
        return 1_000_000.0
    if length == WIN_LENGTH - 1:
        return 120_000.0 if open_ends == 2 else 35_000.0
    if length == WIN_LENGTH - 2:
        return 8_000.0 if open_ends == 2 else 1_800.0
    if length == WIN_LENGTH - 3:
        return 500.0 if open_ends == 2 else 120.0
    return float(length * length)


def score_move(board: np.ndarray, action: int, player: int) -> float:
    row, col = action_to_rc(action, BOARD_SIZE)
    trial = board.copy()
    trial[row, col] = player
    score = 0.0
    for dr, dc in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        f_count, f_open = count_one_side_with_open_end(trial, row, col, dr, dc, player)
        b_count, b_open = count_one_side_with_open_end(trial, row, col, -dr, -dc, player)
        score += pattern_score(1 + f_count + b_count, int(f_open) + int(b_open))
    center = (BOARD_SIZE - 1) / 2
    score += 5.0 * (BOARD_SIZE - (abs(row - center) + abs(col - center)))
    score += 4.0 * np.count_nonzero(board[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2])
    return score


def choose_teacher_action(board: np.ndarray, player: int) -> int:
    own_wins = immediate_winning_actions(board, player)
    if own_wins:
        return own_wins[0]
    opp_wins = set(immediate_winning_actions(board, -player))
    if opp_wins:
        return sorted(opp_wins)[0]
    acts = [int(a) for a in legal_actions(board)]
    best_action = acts[0]
    best_score = -float("inf")
    for action in acts:
        own_score = score_move(board, action, player)
        opp_score = score_move(board, action, -player)
        score = own_score + 1.25 * opp_score
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


def random_valid_position(max_moves: int | None = None) -> tuple[np.ndarray, int, bool]:
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    player = 1
    done = False
    move_limit = random.randint(0, BOARD_SIZE * BOARD_SIZE - 1) if max_moves is None else max_moves
    for _ in range(move_limit):
        if done:
            break
        if random.random() < 0.72:
            action = choose_teacher_action(board, player)
        else:
            action = int(np.random.choice(legal_actions(board)))
        board, player, done, _ = step(board, player, action)
    return board, player, done


def apply_state_symmetry(state: np.ndarray, symmetry: int) -> np.ndarray:
    transformed = state
    rotations = symmetry % 4
    if rotations:
        transformed = np.rot90(transformed, k=rotations, axes=(-2, -1))
    if symmetry >= 4:
        transformed = np.flip(transformed, axis=-1)
    return np.ascontiguousarray(transformed, dtype=np.float32)


def apply_action_symmetry(action: int, symmetry: int) -> int:
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    r, c = action_to_rc(action)
    board[r, c] = 1
    rotations = symmetry % 4
    if rotations:
        board = np.rot90(board, k=rotations)
    if symmetry >= 4:
        board = np.flip(board, axis=1)
    rr, cc = np.argwhere(board == 1)[0]
    return rc_to_action(int(rr), int(cc))


def tactical_positions() -> list[tuple[np.ndarray, int]]:
    examples: list[tuple[np.ndarray, int]] = []
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for player in [1, -1]:
        for owner in [player, -player]:
            for dr, dc in directions:
                for r in range(BOARD_SIZE):
                    for c in range(BOARD_SIZE):
                        cells = [(r + i * dr, c + i * dc) for i in range(WIN_LENGTH)]
                        if any(rr < 0 or rr >= BOARD_SIZE or cc < 0 or cc >= BOARD_SIZE for rr, cc in cells):
                            continue
                        for missing in range(WIN_LENGTH):
                            board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
                            for i, (rr, cc) in enumerate(cells):
                                if i != missing:
                                    board[rr, cc] = owner
                            action = choose_teacher_action(board, player)
                            examples.append((encode_state(board, player), action))
    return examples


def build_dataset(target_random: int = 140_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if DATA_PATH.exists():
        arr = np.load(DATA_PATH)
        return arr["states"], arr["actions"], arr["values"]

    states: list[np.ndarray] = []
    actions: list[int] = []
    values: list[float] = []

    for state, action in tactical_positions():
        for sym in range(8):
            states.append(apply_state_symmetry(state, sym))
            actions.append(apply_action_symmetry(action, sym))
            values.append(0.0)

    start = time.perf_counter()
    while len(states) < target_random:
        board, player, done = random_valid_position()
        if done or len(legal_actions(board)) == 0:
            continue
        action = choose_teacher_action(board, player)
        state = encode_state(board, player)
        sym = random.randrange(8)
        states.append(apply_state_symmetry(state, sym))
        actions.append(apply_action_symmetry(action, sym))
        values.append(0.0)
        if len(states) % 20_000 == 0:
            print(f"generated={len(states)} elapsed={time.perf_counter() - start:.1f}s", flush=True)

    state_arr = np.stack(states).astype(np.float32)
    action_arr = np.asarray(actions, dtype=np.int64)
    value_arr = np.asarray(values, dtype=np.float32)
    np.savez_compressed(DATA_PATH, states=state_arr, actions=action_arr, values=value_arr)
    return state_arr, action_arr, value_arr


class PolicyValueNet(nn.Module):
    def __init__(self, channels: int = CHANNELS, layers: int = LAYERS):
        super().__init__()
        blocks: list[nn.Module] = [nn.Conv2d(3, channels, 3, padding=1), nn.ReLU()]
        for _ in range(layers - 1):
            blocks += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()]
        self.trunk = nn.Sequential(*blocks)
        self.policy = nn.Conv2d(channels, 1, 1)
        self.value = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Linear(channels, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.policy(h).flatten(1), self.value(h).squeeze(-1)


def evaluate_policy_accuracy(model: PolicyValueNet, states: torch.Tensor, actions: torch.Tensor, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(states), 4096):
            x = states[start : start + 4096].to(device)
            y = actions[start : start + 4096].to(device)
            logits, _ = model(x)
            legal_mask = x[:, 2].reshape(x.shape[0], -1).bool()
            pred = logits.masked_fill(~legal_mask, -1e9).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += len(y)
    return correct / max(total, 1)


def main() -> None:
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    device = choose_device()
    print(f"device={device}")

    states_np, actions_np, values_np = build_dataset()
    perm = np.random.permutation(len(states_np))
    split = int(len(perm) * 0.92)
    train_idx, val_idx = perm[:split], perm[split:]

    train_ds = TensorDataset(
        torch.tensor(states_np[train_idx], dtype=torch.float32),
        torch.tensor(actions_np[train_idx], dtype=torch.long),
        torch.tensor(values_np[train_idx], dtype=torch.float32),
    )
    val_states = torch.tensor(states_np[val_idx], dtype=torch.float32)
    val_actions = torch.tensor(actions_np[val_idx], dtype=torch.long)
    loader = DataLoader(train_ds, batch_size=512, shuffle=True, drop_last=True)

    model = PolicyValueNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val_acc = 0.0
    logs: list[dict[str, float]] = []

    for epoch in range(1, 121):
        model.train()
        losses: list[float] = []
        policy_losses: list[float] = []
        value_losses: list[float] = []
        for states, actions, values in loader:
            states = states.to(device)
            actions = actions.to(device)
            values = values.to(device)
            logits, pred_values = model(states)
            legal_mask = states[:, 2].reshape(states.shape[0], -1).bool()
            masked_logits = logits.masked_fill(~legal_mask, -1e9)
            policy_loss = nn.functional.cross_entropy(masked_logits, actions)
            value_loss = ((pred_values - values) ** 2).mean()
            loss = policy_loss + 0.02 * value_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            losses.append(float(loss.item()))
            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))

        val_acc = evaluate_policy_accuracy(model, val_states, val_actions, device)
        avg_loss = float(np.mean(losses))
        avg_policy = float(np.mean(policy_losses))
        avg_value = float(np.mean(value_losses))
        logs.append({"epoch": epoch, "loss": avg_loss, "policy_loss": avg_policy, "value_loss": avg_value, "val_acc": val_acc})
        print(
            f"epoch={epoch:03d} loss={avg_loss:.4f} policy={avg_policy:.4f} "
            f"value={avg_value:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "board_size": BOARD_SIZE,
                    "win_length": WIN_LENGTH,
                    "channels": CHANNELS,
                    "layers": LAYERS,
                    "logs": logs,
                    "data_path": str(DATA_PATH),
                    "pure_policy": True,
                },
                CHECKPOINT_PATH,
            )
        if avg_loss <= 0.10 and avg_policy <= 0.10:
            print("target loss reached")
            break

    print(f"saved {CHECKPOINT_PATH} best_val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
