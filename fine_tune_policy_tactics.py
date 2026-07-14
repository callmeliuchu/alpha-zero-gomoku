#!/usr/bin/env python3
"""Fine-tune the pure-policy model on tactical win/block positions."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train_no_mcts_policy_strong as base


def build_tactical_dataset(target_random: int = 30_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states: list[np.ndarray] = []
    actions: list[int] = []
    values: list[float] = []

    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    templates: list[tuple[np.ndarray, int, int]] = []
    for player in [1, -1]:
        for owner in [player, -player]:
            for dr, dc in directions:
                for r in range(base.BOARD_SIZE):
                    for c in range(base.BOARD_SIZE):
                        cells = [(r + i * dr, c + i * dc) for i in range(base.WIN_LENGTH)]
                        if any(
                            rr < 0 or rr >= base.BOARD_SIZE or cc < 0 or cc >= base.BOARD_SIZE
                            for rr, cc in cells
                        ):
                            continue
                        for missing in range(base.WIN_LENGTH):
                            board = np.zeros((base.BOARD_SIZE, base.BOARD_SIZE), dtype=np.int8)
                            for i, (rr, cc) in enumerate(cells):
                                if i != missing:
                                    board[rr, cc] = owner
                            mr, mc = cells[missing]
                            templates.append((board, player, base.rc_to_action(mr, mc)))

    while len(states) < target_random:
        board, player, action = random.choice(templates)
        board = board.copy()
        state = base.encode_state(board, player)
        sym = random.randrange(8)
        acceptable = base.immediate_winning_actions(board, player)
        if not acceptable:
            acceptable = base.immediate_winning_actions(board, -player)
        if len(acceptable) != 1:
            continue
        states.append(base.apply_state_symmetry(state, sym))
        actions.append(base.apply_action_symmetry(acceptable[0], sym))
        values.append(0.0)

    return (
        np.stack(states).astype(np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(values, dtype=np.float32),
    )


def main() -> None:
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    device = base.choose_device()
    print(f"device={device}")

    if not base.CHECKPOINT_PATH.exists():
        raise FileNotFoundError(base.CHECKPOINT_PATH)

    checkpoint = torch.load(base.CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = base.PolicyValueNet(
        channels=int(checkpoint.get("channels", base.CHANNELS)),
        layers=int(checkpoint.get("layers", base.LAYERS)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    states_np, actions_np, values_np = build_tactical_dataset()
    states = torch.tensor(states_np, dtype=torch.float32)
    actions = torch.tensor(actions_np, dtype=torch.long)
    values = torch.tensor(values_np, dtype=torch.float32)
    loader = DataLoader(TensorDataset(states, actions, values), batch_size=512, shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    final_loss = 999.0
    logs = list(checkpoint.get("logs", []))
    for epoch in range(1, 301):
        model.train()
        losses: list[float] = []
        correct = 0
        seen = 0
        for batch_states, batch_actions, batch_values in loader:
            batch_states = batch_states.to(device)
            batch_actions = batch_actions.to(device)
            batch_values = batch_values.to(device)
            logits, pred_values = model(batch_states)
            legal_mask = batch_states[:, 2].reshape(batch_states.shape[0], -1).bool()
            masked_logits = logits.masked_fill(~legal_mask, -1e9)
            policy_loss = nn.functional.cross_entropy(masked_logits, batch_actions)
            value_loss = ((pred_values - batch_values) ** 2).mean()
            loss = policy_loss + 0.02 * value_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            losses.append(float(loss.item()))
            pred = masked_logits.argmax(dim=1)
            correct += int((pred == batch_actions).sum().item())
            seen += len(batch_actions)

        final_loss = float(np.mean(losses))
        acc = correct / max(seen, 1)
        logs.append({"tactical_epoch": epoch, "loss": final_loss, "tactical_acc": acc})
        print(f"tactical_epoch={epoch:03d} loss={final_loss:.4f} acc={acc:.4f}", flush=True)
        if final_loss <= 0.10 and acc >= 0.97:
            break

    torch.save(
        {
            "state_dict": model.state_dict(),
            "board_size": base.BOARD_SIZE,
            "win_length": base.WIN_LENGTH,
            "channels": int(checkpoint.get("channels", base.CHANNELS)),
            "layers": int(checkpoint.get("layers", base.LAYERS)),
            "logs": logs,
            "pure_policy": True,
            "final_tactical_loss": final_loss,
        },
        base.CHECKPOINT_PATH,
    )
    print(f"saved {base.CHECKPOINT_PATH} final_tactical_loss={final_loss:.4f}")


if __name__ == "__main__":
    main()
