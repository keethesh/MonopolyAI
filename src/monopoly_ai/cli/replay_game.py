"""CLI for seeded game replay."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..arena import play_match
from ..baselines import GreedyBuyerAgent, RandomLegalAgent, ValueInvestorAgent
from ..env import MonopolyAECEnv
from ..models import GameConfig
from ..trainer import load_torch_policy


def _make_agent(name: str, checkpoint: str | None, seed: int):
    if name == "random":
        return RandomLegalAgent(seed=seed)
    if name == "greedy":
        return GreedyBuyerAgent()
    if name == "value":
        return ValueInvestorAgent()
    if name == "checkpoint":
        if checkpoint is None:
            raise ValueError("--checkpoint is required when either side uses the checkpoint policy.")
        env = MonopolyAECEnv(GameConfig())
        env.reset(seed=seed)
        obs_dim = env.observe("player_0")["obs"].shape[0]
        action_dim = env.action_space("player_0").n
        return load_torch_policy(Path(checkpoint), obs_dim, action_dim)
    raise ValueError(f"Unknown agent type: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a seeded Monopoly match.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the game.")
    parser.add_argument("--left", choices=["random", "greedy", "value", "checkpoint"], default="value")
    parser.add_argument("--right", choices=["random", "greedy", "value", "checkpoint"], default="greedy")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint for checkpoint-controlled seats.")
    args = parser.parse_args()

    left = _make_agent(args.left, args.checkpoint, args.seed)
    right = _make_agent(args.right, args.checkpoint, args.seed + 1)
    match = play_match({"player_0": left, "player_1": right}, config=GameConfig(), seed=args.seed)
    print(f"Winner: {match.winner_id}")
    print(f"Steps: {match.steps}")
    print("\n".join(match.event_log))


if __name__ == "__main__":
    main()
