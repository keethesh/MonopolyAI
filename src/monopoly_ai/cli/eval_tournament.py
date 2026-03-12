"""CLI for scripted or checkpoint tournaments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..arena import play_match, round_robin
from ..baselines import GreedyBuyerAgent, RandomLegalAgent, ValueInvestorAgent
from ..env import MonopolyAECEnv
from ..models import GameConfig
from ..trainer import load_torch_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Monopoly agents in a tournament.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional PPO checkpoint path.")
    parser.add_argument("--games", type=int, default=20, help="Games per matchup.")
    parser.add_argument("--seed", type=int, default=0, help="Seed offset.")
    args = parser.parse_args()

    config = GameConfig()
    if args.checkpoint:
        env = MonopolyAECEnv(config)
        env.reset(seed=args.seed)
        obs_dim = env.observe("player_0")["obs"].shape[0]
        action_dim = env.action_space("player_0").n
        checkpoint_agent = load_torch_policy(Path(args.checkpoint), obs_dim, action_dim)
        report = []
        for name, factory in {
            "random_legal": lambda: RandomLegalAgent(seed=17),
            "greedy_buyer": GreedyBuyerAgent,
            "value_investor": ValueInvestorAgent,
        }.items():
            wins = 0
            for seed in range(args.seed, args.seed + args.games):
                match = play_match(
                    policies={"player_0": checkpoint_agent, "player_1": factory()},
                    config=config,
                    seed=seed,
                )
                wins += int(match.winner_id == 0)
            report.append({"opponent": name, "wins": wins, "games": args.games, "win_rate": wins / args.games})
        print(json.dumps(report, indent=2))
        return

    results = round_robin(
        policy_factories={
            "random_legal": lambda: RandomLegalAgent(seed=13),
            "greedy_buyer": GreedyBuyerAgent,
            "value_investor": ValueInvestorAgent,
        },
        config=config,
        seeds=range(args.seed, args.seed + args.games),
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
