from __future__ import annotations

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("gymnasium")

from monopoly_ai.actions import ActionKind, encode_action
from monopoly_ai.env import MonopolyAECEnv


def test_env_exposes_obs_and_action_mask() -> None:
    env = MonopolyAECEnv()
    env.reset(seed=9)

    observation = env.observe("player_0")

    assert observation["obs"].ndim == 1
    assert observation["action_mask"].shape[0] == env.action_space("player_0").n
    assert observation["action_mask"][encode_action(ActionKind.ROLL)] == 1
