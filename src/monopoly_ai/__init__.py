"""Monopoly AI package."""

from .actions import ACTION_SPACE_SIZE, ActionKind, decode_action
from .baselines import AgentPolicy, GreedyBuyerAgent, RandomLegalAgent, ValueInvestorAgent
from .engine import MonopolyEngine
from .models import GameConfig, GameState, StepResult

try:
    from .env import MonopolyAECEnv
except ImportError:  # pragma: no cover - optional runtime dependency
    MonopolyAECEnv = None  # type: ignore[assignment]

__all__ = [
    "ACTION_SPACE_SIZE",
    "ActionKind",
    "AgentPolicy",
    "GameConfig",
    "GameState",
    "GreedyBuyerAgent",
    "MonopolyAECEnv",
    "MonopolyEngine",
    "RandomLegalAgent",
    "StepResult",
    "ValueInvestorAgent",
    "decode_action",
]
