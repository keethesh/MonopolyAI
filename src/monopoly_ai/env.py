"""PettingZoo AEC environment wrapper."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .actions import ACTION_SPACE_SIZE
from .board import PROPERTY_INDICES
from .engine import MonopolyEngine
from .models import GameConfig, TurnPhase

try:  # pragma: no cover - optional runtime dependency
    from gymnasium.spaces import Box, Dict as DictSpace, Discrete
    from pettingzoo import AECEnv
except ImportError:  # pragma: no cover - optional runtime dependency
    AECEnv = object  # type: ignore[assignment]
    Box = None  # type: ignore[assignment]
    DictSpace = None  # type: ignore[assignment]
    Discrete = None  # type: ignore[assignment]


class MonopolyAECEnv(AECEnv):
    metadata = {"name": "monopoly_ai_v0", "is_parallelizable": False}

    def __init__(self, config: Optional[GameConfig] = None, reward_scale: float = 0.05) -> None:
        if Box is None or DictSpace is None or Discrete is None:
            raise ImportError("MonopolyAECEnv requires gymnasium and pettingzoo to be installed.")
        super().__init__()
        self.config = config or GameConfig()
        self.engine = MonopolyEngine(self.config)
        self.reward_scale = reward_scale
        self.possible_agents = [f"player_{player_id}" for player_id in range(self.config.num_players)]
        self.agents: List[str] = []
        self.agent_name_mapping = {name: index for index, name in enumerate(self.possible_agents)}
        obs_size = self._observation_size()
        self._observation_space = DictSpace(
            {
                "obs": Box(low=-10.0, high=10.0, shape=(obs_size,), dtype=np.float32),
                "action_mask": Box(low=0, high=1, shape=(ACTION_SPACE_SIZE,), dtype=np.int8),
            }
        )
        self._action_space = Discrete(ACTION_SPACE_SIZE)
        self.rewards: Dict[str, float] = {}
        self._cumulative_rewards: Dict[str, float] = {}
        self.terminations: Dict[str, bool] = {}
        self.truncations: Dict[str, bool] = {}
        self.infos: Dict[str, dict] = {}
        self.agent_selection = self.possible_agents[0]
        self._last_net_worth: Dict[str, float] = {}

    def observation_space(self, agent: str):
        return self._observation_space

    def action_space(self, agent: str):
        return self._action_space

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        self.engine.reset(seed=seed)
        self.agents = list(self.possible_agents)
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self.agent_selection = self.possible_agents[self.engine.state.current_player]
        self._last_net_worth = {agent: float(self.engine.net_worth(self.agent_name_mapping[agent])) for agent in self.agents}

    def observe(self, agent: str):
        obs = self._encode_observation(self.agent_name_mapping[agent])
        if self.engine.state is None:
            mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        elif agent == self.agent_selection and not self.terminations[agent]:
            mask = self.engine.legal_actions(self.agent_name_mapping[agent])
        else:
            mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        return {"obs": obs, "action_mask": mask}

    def step(self, action: int) -> None:
        if self.engine.state is None:
            raise RuntimeError("Environment must be reset before stepping.")
        current_agent = self.agent_selection
        if self.terminations[current_agent] or self.truncations[current_agent]:
            return
        for agent in self.agents:
            self.rewards[agent] = 0.0
        result = self.engine.step(action)
        self._apply_shaping_rewards()
        if result.done:
            winner_name = self.possible_agents[result.winner_id] if result.winner_id is not None else None
            for agent in self.agents:
                if winner_name is None:
                    self.rewards[agent] += 0.0
                elif agent == winner_name:
                    self.rewards[agent] += 1.0
                else:
                    self.rewards[agent] -= 1.0
                self.terminations[agent] = True
            self.agent_selection = current_agent
        else:
            self.agent_selection = self.possible_agents[self.engine.state.current_player]
        for agent in self.agents:
            self._cumulative_rewards[agent] += self.rewards[agent]
            self.infos[agent] = {
                "phase": self.engine.state.phase.value,
                "current_player": self.engine.state.current_player,
                "winner_id": self.engine.state.winner_id,
            }

    def render(self) -> str:
        if self.engine.state is None:
            return ""
        return "\n".join(self.engine.state.event_log[-20:])

    def close(self) -> None:
        return None

    def _apply_shaping_rewards(self) -> None:
        for agent in self.agents:
            player_id = self.agent_name_mapping[agent]
            worth = float(self.engine.net_worth(player_id))
            delta = (worth - self._last_net_worth[agent]) / 1000.0
            self.rewards[agent] += float(np.clip(delta, -1.0, 1.0) * self.reward_scale)
            self._last_net_worth[agent] = worth

    def _observation_size(self) -> int:
        num_others = max(0, self.config.num_players - 1)
        return 6 + num_others * 6 + len(PROPERTY_INDICES) * 3 + len(TurnPhase) + 5

    def _encode_observation(self, player_id: int) -> np.ndarray:
        if self.engine.state is None:
            return np.zeros(self._observation_size(), dtype=np.float32)
        state = self.engine.state
        player = state.players[player_id]
        values: List[float] = [
            player.cash / 2000.0,
            player.position / 39.0,
            float(player.in_jail),
            player.jail_turns / 3.0,
            player.get_out_of_jail_cards / 2.0,
            float(player.bankrupt),
        ]
        for other in state.players:
            if other.player_id == player_id:
                continue
            values.extend(
                [
                    other.cash / 2000.0,
                    other.position / 39.0,
                    float(other.in_jail),
                    other.jail_turns / 3.0,
                    other.get_out_of_jail_cards / 2.0,
                    float(other.bankrupt),
                ]
            )
        for index in PROPERTY_INDICES:
            prop = state.properties[index]
            owner = prop.owner_id
            owner_rel = 0.0 if owner is None else (1.0 if owner == player_id else -1.0)
            values.extend([owner_rel, float(prop.mortgaged), prop.houses / 5.0])
        phase_one_hot = [0.0 for _ in TurnPhase]
        phase_one_hot[list(TurnPhase).index(state.phase)] = 1.0
        values.extend(phase_one_hot)
        pending_price = float(state.pending_purchase.price) / 500.0 if state.pending_purchase is not None else 0.0
        auction_bid = float(state.auction.current_bid) / 500.0 if state.auction is not None else 0.0
        trade_offer = float(state.trade.offer_cash) / 500.0 if state.trade is not None else 0.0
        trade_request = float(state.trade.request_cash) / 500.0 if state.trade is not None else 0.0
        values.extend(
            [
                pending_price,
                auction_bid,
                trade_offer,
                trade_request,
                float(state.extra_roll_pending),
            ]
        )
        return np.asarray(values, dtype=np.float32)
