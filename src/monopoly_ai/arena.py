"""Shared match runner for evaluation and replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

from .baselines import AgentPolicy
from .env import MonopolyAECEnv
from .models import GameConfig


@dataclass
class MatchResult:
    winner_id: Optional[int]
    steps: int
    rewards: Dict[str, float]
    event_log: List[str]


def play_match(
    policies: Dict[str, AgentPolicy],
    config: Optional[GameConfig] = None,
    seed: int = 0,
    max_steps: int = 10_000,
) -> MatchResult:
    env = MonopolyAECEnv(config=config or GameConfig())
    env.reset(seed=seed)
    steps = 0
    while env.engine.state is not None and env.engine.state.phase.value != "terminal" and steps < max_steps:
        agent = env.agent_selection
        observation = env.observe(agent)
        action = policies[agent].act(
            observation=observation["obs"],
            action_mask=observation["action_mask"],
            state=env.engine.state,
        )
        env.step(action)
        steps += 1
        if all(env.terminations.values()):
            break
    winner_id = env.engine.state.winner_id if env.engine.state is not None else None
    return MatchResult(
        winner_id=winner_id,
        steps=steps,
        rewards=dict(env.rewards),
        event_log=list(env.engine.state.event_log if env.engine.state is not None else []),
    )


def round_robin(
    policy_factories: Dict[str, Callable[[], AgentPolicy]],
    config: Optional[GameConfig] = None,
    seeds: Iterable[int] = range(10),
) -> list[dict]:
    names = list(policy_factories)
    results: list[dict] = []
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            wins = {left_name: 0, right_name: 0}
            for seed in seeds:
                left = policy_factories[left_name]()
                right = policy_factories[right_name]()
                match = play_match(
                    policies={"player_0": left, "player_1": right},
                    config=config,
                    seed=int(seed),
                )
                if match.winner_id == 0:
                    wins[left_name] += 1
                elif match.winner_id == 1:
                    wins[right_name] += 1
            results.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "left_wins": wins[left_name],
                    "right_wins": wins[right_name],
                }
            )
    return results
