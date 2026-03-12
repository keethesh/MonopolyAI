"""CLI for self-play PPO training."""

from __future__ import annotations

import argparse
import json

from ..models import GameConfig
from ..trainer import SelfPlayConfig, train_selfplay


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a self-play PPO Monopoly agent.")
    parser.add_argument("--steps", type=int, default=25_000, help="Total learner decisions to collect.")
    parser.add_argument("--batch-size", type=int, default=512, help="Transitions per PPO update.")
    parser.add_argument("--seed", type=int, default=0, help="Global RNG seed.")
    parser.add_argument("--max-rounds", type=int, default=200, help="Round cap before net-worth tiebreak.")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Directory for checkpoints and manifests.")
    parser.add_argument("--trade-enabled", action="store_true", help="Enable trade actions in the environment.")
    args = parser.parse_args()

    trainer_config = SelfPlayConfig(
        total_steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    game_config = GameConfig(max_rounds=args.max_rounds, trade_enabled=args.trade_enabled)
    manifest = train_selfplay(trainer_config, game_config=game_config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
