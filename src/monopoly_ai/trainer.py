"""Self-play PPO trainer for the Monopoly environment."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .arena import play_match
from .baselines import AgentPolicy, GreedyBuyerAgent, RandomLegalAgent, ValueInvestorAgent
from .env import MonopolyAECEnv
from .models import GameConfig


@dataclass
class SelfPlayConfig:
    total_steps: int = 25_000
    batch_size: int = 512
    ppo_epochs: int = 4
    minibatch_size: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    learning_rate: float = 3e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    hidden_size: int = 256
    hidden_layers: int = 2
    snapshot_interval: int = 5
    eval_games: int = 12
    seed: int = 0
    output_dir: str = "artifacts"
    max_env_steps_per_game: int = 5_000


class MaskedActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_size: int = 256, hidden_layers: int = 2) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        last_dim = obs_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(last_dim, hidden_size), nn.Tanh()])
            last_dim = hidden_size
        self.shared = nn.Sequential(*layers)
        self.actor = nn.Linear(last_dim, action_dim)
        self.critic = nn.Linear(last_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.shared(obs)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)

    def masked_distribution(self, obs: torch.Tensor, action_mask: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        logits, value = self.forward(obs)
        masked_logits = logits.masked_fill(action_mask <= 0, -1e9)
        return Categorical(logits=masked_logits), value

    def act(self, obs: torch.Tensor, action_mask: torch.Tensor, deterministic: bool = False) -> tuple[int, float, float]:
        dist, value = self.masked_distribution(obs, action_mask)
        if deterministic:
            action = torch.argmax(dist.logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def evaluate(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self.masked_distribution(obs, action_mask)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value


class TorchPolicyAgent(AgentPolicy):
    def __init__(self, model: MaskedActorCritic, deterministic: bool = False, device: str = "cpu", name: str = "ppo") -> None:
        super().__init__(name=name)
        self.model = model
        self.deterministic = deterministic
        self.device = device

    def act(self, observation: np.ndarray, action_mask: np.ndarray, state=None) -> int:
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_tensor = torch.as_tensor(action_mask, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _, _ = self.model.act(obs_tensor, mask_tensor, deterministic=self.deterministic)
        return action


@dataclass
class Transition:
    obs: np.ndarray
    action_mask: np.ndarray
    action: int
    log_prob: float
    value: float
    reward: float
    done: bool
    next_value: float


def train_selfplay(config: SelfPlayConfig, game_config: Optional[GameConfig] = None) -> dict:
    rng = np.random.default_rng(config.seed)
    game_config = game_config or GameConfig()
    bootstrap_env = MonopolyAECEnv(game_config)
    bootstrap_env.reset(seed=config.seed)
    obs_dim = bootstrap_env.observe("player_0")["obs"].shape[0]
    action_dim = bootstrap_env.action_space("player_0").n
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MaskedActorCritic(obs_dim, action_dim, config.hidden_size, config.hidden_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scripted_factories = [
        lambda: RandomLegalAgent(seed=int(rng.integers(1, 1_000_000))),
        GreedyBuyerAgent,
        ValueInvestorAgent,
    ]
    snapshots: List[dict] = []
    best_snapshot: Optional[dict] = None
    total_steps = 0
    update_index = 0
    summary: list[dict] = []

    while total_steps < config.total_steps:
        transitions: List[Transition] = []
        while len(transitions) < config.batch_size:
            learner_seat = int(rng.integers(0, 2))
            learner_name = f"player_{learner_seat}"
            opponent_name = f"player_{1 - learner_seat}"
            opponent = _sample_opponent(rng, snapshots, best_snapshot, scripted_factories, obs_dim, action_dim, device)
            episode = _collect_episode(
                model=model,
                opponent=opponent,
                learner_name=learner_name,
                opponent_name=opponent_name,
                seed=int(rng.integers(0, 10_000_000)),
                game_config=game_config,
                device=device,
                max_steps=config.max_env_steps_per_game,
            )
            transitions.extend(episode)
            total_steps += len(episode)

        stats = _ppo_update(model, optimizer, transitions[: config.batch_size], config, device)
        update_index += 1
        snapshot_written = None
        if update_index % config.snapshot_interval == 0:
            snapshot_written = _write_snapshot(output_dir, model, update_index, total_steps, config, stats)
            snapshots.append(
                {
                    "path": snapshot_written,
                    "state_dict": deepcopy(model.state_dict()),
                    "hidden_size": config.hidden_size,
                    "hidden_layers": config.hidden_layers,
                }
            )
            snapshots[:] = snapshots[-10:]
            win_rate = _evaluate_model(model, game_config, config.eval_games, device)
            stats["eval_win_rate"] = win_rate
            if best_snapshot is None or win_rate >= best_snapshot["score"]:
                best_snapshot = {
                    "score": win_rate,
                    "state_dict": deepcopy(model.state_dict()),
                    "path": snapshot_written,
                    "hidden_size": config.hidden_size,
                    "hidden_layers": config.hidden_layers,
                }
        summary.append({"update": update_index, "steps": total_steps, **stats})

    latest_path = _write_snapshot(output_dir, model, update_index, total_steps, config, summary[-1] if summary else {})
    manifest = {
        "config": asdict(config),
        "game_config": asdict(game_config),
        "latest_checkpoint": str(latest_path),
        "best_checkpoint": str(best_snapshot["path"]) if best_snapshot is not None else str(latest_path),
        "updates": summary,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_torch_policy(checkpoint_path: str | Path, obs_dim: int, action_dim: int, device: str = "cpu", deterministic: bool = True) -> TorchPolicyAgent:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint["trainer_config"]
    model = MaskedActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_size=cfg["hidden_size"],
        hidden_layers=cfg["hidden_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return TorchPolicyAgent(model=model, deterministic=deterministic, device=device, name="ppo_checkpoint")


def _collect_episode(
    model: MaskedActorCritic,
    opponent: AgentPolicy,
    learner_name: str,
    opponent_name: str,
    seed: int,
    game_config: GameConfig,
    device: str,
    max_steps: int,
) -> List[Transition]:
    env = MonopolyAECEnv(game_config)
    env.reset(seed=seed)
    pending: Optional[dict] = None
    pending_reward = 0.0
    transitions: List[Transition] = []
    steps = 0
    while steps < max_steps and not all(env.terminations.values()):
        agent = env.agent_selection
        observation = env.observe(agent)
        if agent == learner_name:
            obs_tensor = torch.as_tensor(observation["obs"], dtype=torch.float32, device=device).unsqueeze(0)
            mask_tensor = torch.as_tensor(observation["action_mask"], dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, value = model.act(obs_tensor, mask_tensor, deterministic=False)
            if pending is not None:
                transitions.append(
                    Transition(
                        obs=pending["obs"],
                        action_mask=pending["mask"],
                        action=pending["action"],
                        log_prob=pending["log_prob"],
                        value=pending["value"],
                        reward=pending_reward,
                        done=False,
                        next_value=value,
                    )
                )
                pending_reward = 0.0
            pending = {
                "obs": observation["obs"].copy(),
                "mask": observation["action_mask"].copy(),
                "action": action,
                "log_prob": log_prob,
                "value": value,
            }
        else:
            action = opponent.act(observation["obs"], observation["action_mask"], state=env.engine.state)
        env.step(action)
        pending_reward += env.rewards[learner_name]
        steps += 1
        if all(env.terminations.values()):
            break
    if pending is not None:
        transitions.append(
            Transition(
                obs=pending["obs"],
                action_mask=pending["mask"],
                action=pending["action"],
                log_prob=pending["log_prob"],
                value=pending["value"],
                reward=pending_reward,
                done=True,
                next_value=0.0,
            )
        )
    return transitions


def _ppo_update(
    model: MaskedActorCritic,
    optimizer: torch.optim.Optimizer,
    transitions: List[Transition],
    config: SelfPlayConfig,
    device: str,
) -> dict:
    obs = torch.as_tensor(np.asarray([transition.obs for transition in transitions]), dtype=torch.float32, device=device)
    masks = torch.as_tensor(np.asarray([transition.action_mask for transition in transitions]), dtype=torch.float32, device=device)
    actions = torch.as_tensor(np.asarray([transition.action for transition in transitions]), dtype=torch.int64, device=device)
    old_log_probs = torch.as_tensor(np.asarray([transition.log_prob for transition in transitions]), dtype=torch.float32, device=device)
    values = np.asarray([transition.value for transition in transitions], dtype=np.float32)
    rewards = np.asarray([transition.reward for transition in transitions], dtype=np.float32)
    dones = np.asarray([transition.done for transition in transitions], dtype=np.float32)
    next_values = np.asarray([transition.next_value for transition in transitions], dtype=np.float32)

    advantages = np.zeros_like(rewards)
    gae = 0.0
    for index in range(len(transitions) - 1, -1, -1):
        mask = 1.0 - dones[index]
        delta = rewards[index] + config.gamma * next_values[index] * mask - values[index]
        gae = delta + config.gamma * config.gae_lambda * mask * gae
        advantages[index] = gae
    returns = advantages + values
    advantages_tensor = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=device)
    advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)

    total_actor_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    indices = np.arange(len(transitions))
    for _ in range(config.ppo_epochs):
        np.random.shuffle(indices)
        for start in range(0, len(transitions), config.minibatch_size):
            batch_indices = indices[start : start + config.minibatch_size]
            batch_obs = obs[batch_indices]
            batch_masks = masks[batch_indices]
            batch_actions = actions[batch_indices]
            batch_old_log_probs = old_log_probs[batch_indices]
            batch_advantages = advantages_tensor[batch_indices]
            batch_returns = returns_tensor[batch_indices]

            new_log_probs, entropy, new_values = model.evaluate(batch_obs, batch_masks, batch_actions)
            ratio = torch.exp(new_log_probs - batch_old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
            actor_loss = -torch.min(ratio * batch_advantages, clipped_ratio * batch_advantages).mean()
            value_loss = torch.nn.functional.mse_loss(new_values, batch_returns)
            entropy_loss = entropy.mean()
            loss = actor_loss + config.value_coef * value_loss - config.entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            total_actor_loss += float(actor_loss.item())
            total_value_loss += float(value_loss.item())
            total_entropy += float(entropy_loss.item())
    steps = max(1, config.ppo_epochs * int(np.ceil(len(transitions) / config.minibatch_size)))
    return {
        "actor_loss": total_actor_loss / steps,
        "value_loss": total_value_loss / steps,
        "entropy": total_entropy / steps,
    }


def _sample_opponent(
    rng: np.random.Generator,
    snapshots: List[dict],
    best_snapshot: Optional[dict],
    scripted_factories: List,
    obs_dim: int,
    action_dim: int,
    device: str,
) -> AgentPolicy:
    roll = float(rng.random())
    if snapshots and roll < 0.50:
        return _agent_from_state_dict(snapshots[-1], obs_dim, action_dim, device)
    if best_snapshot is not None and roll < 0.75:
        return _agent_from_state_dict(best_snapshot, obs_dim, action_dim, device)
    factory = scripted_factories[int(rng.integers(0, len(scripted_factories)))]
    return factory() if callable(factory) else factory


def _agent_from_state_dict(snapshot: dict, obs_dim: int, action_dim: int, device: str) -> TorchPolicyAgent:
    sample_model = MaskedActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_size=snapshot["hidden_size"],
        hidden_layers=snapshot["hidden_layers"],
    ).to(device)
    sample_model.load_state_dict(snapshot["state_dict"], strict=True)
    sample_model.eval()
    return TorchPolicyAgent(model=sample_model, deterministic=False, device=device, name="snapshot")


def _write_snapshot(
    output_dir: Path,
    model: MaskedActorCritic,
    update_index: int,
    total_steps: int,
    config: SelfPlayConfig,
    stats: dict,
) -> Path:
    checkpoint_path = output_dir / f"checkpoint_update_{update_index:04d}.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "trainer_config": asdict(config),
            "update": update_index,
            "total_steps": total_steps,
            "stats": stats,
        },
        checkpoint_path,
    )
    return checkpoint_path


def _evaluate_model(model: MaskedActorCritic, game_config: GameConfig, eval_games: int, device: str) -> float:
    opponents = [RandomLegalAgent(seed=7), GreedyBuyerAgent(), ValueInvestorAgent()]
    wins = 0
    total = 0
    learner = TorchPolicyAgent(model=model, deterministic=True, device=device, name="eval_ppo")
    for opponent in opponents:
        for seed in range(eval_games):
            match = play_match(
                policies={"player_0": learner, "player_1": deepcopy(opponent)},
                config=game_config,
                seed=seed,
            )
            wins += int(match.winner_id == 0)
            total += 1
    return wins / max(1, total)
