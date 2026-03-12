"""Scripted baseline policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .actions import ACTION_SPACE_SIZE, ActionKind, decode_action, encode_action
from .board import COLOR_GROUPS, get_square
from .models import GameState, TurnPhase


@dataclass
class AgentPolicy:
    name: str

    def act(self, observation: np.ndarray, action_mask: np.ndarray, state: Optional[GameState] = None) -> int:
        raise NotImplementedError

    def _legal_actions(self, action_mask: np.ndarray) -> List[int]:
        return [index for index in range(min(len(action_mask), ACTION_SPACE_SIZE)) if int(action_mask[index]) == 1]


class RandomLegalAgent(AgentPolicy):
    def __init__(self, seed: int = 0) -> None:
        super().__init__(name="random_legal")
        self._rng = np.random.default_rng(seed)

    def act(self, observation: np.ndarray, action_mask: np.ndarray, state: Optional[GameState] = None) -> int:
        legal = self._legal_actions(action_mask)
        if not legal:
            raise RuntimeError("RandomLegalAgent received an empty legal-action mask.")
        return int(self._rng.choice(legal))


class GreedyBuyerAgent(AgentPolicy):
    def __init__(self, cash_floor: int = 150) -> None:
        super().__init__(name="greedy_buyer")
        self.cash_floor = cash_floor

    def act(self, observation: np.ndarray, action_mask: np.ndarray, state: Optional[GameState] = None) -> int:
        legal = self._legal_actions(action_mask)
        if state is None:
            return legal[0]
        player = state.players[state.current_player]
        if state.phase == TurnPhase.RESOLVE_PROPERTY and state.pending_purchase is not None:
            if player.cash - state.pending_purchase.price >= self.cash_floor:
                buy = encode_action(ActionKind.BUY_PENDING)
                if buy in legal:
                    return buy
        if state.phase == TurnPhase.AUCTION and state.auction is not None:
            max_bid = max(0, player.cash - self.cash_floor)
            candidates = [
                action_id
                for action_id in legal
                if decode_action(action_id).kind == ActionKind.BID_AUCTION
                and (decode_action(action_id).value or 0) <= max_bid
            ]
            if candidates:
                return max(candidates, key=lambda action_id: decode_action(action_id).value or 0)
        build_actions = [action_id for action_id in legal if decode_action(action_id).kind == ActionKind.BUILD]
        if build_actions:
            return build_actions[0]
        unmortgage_actions = [action_id for action_id in legal if decode_action(action_id).kind == ActionKind.UNMORTGAGE]
        if unmortgage_actions and player.cash > 400:
            return unmortgage_actions[0]
        return legal[0]


class ValueInvestorAgent(AgentPolicy):
    def __init__(self, cash_floor: int = 250) -> None:
        super().__init__(name="value_investor")
        self.cash_floor = cash_floor

    def act(self, observation: np.ndarray, action_mask: np.ndarray, state: Optional[GameState] = None) -> int:
        legal = self._legal_actions(action_mask)
        if state is None:
            return legal[0]
        player = state.players[state.current_player]
        if state.phase == TurnPhase.DEBT:
            sell_actions = [action_id for action_id in legal if decode_action(action_id).kind == ActionKind.SELL_BUILDING]
            if sell_actions:
                return sell_actions[0]
            mortgage_actions = [action_id for action_id in legal if decode_action(action_id).kind == ActionKind.MORTGAGE]
            if mortgage_actions:
                return self._pick_worst_property(mortgage_actions, state)
            return legal[0]
        if state.phase == TurnPhase.RESOLVE_PROPERTY and state.pending_purchase is not None:
            square = get_square(state.pending_purchase.property_index)
            if player.cash - state.pending_purchase.price >= self.cash_floor and self._has_synergy(state, player.player_id, square.index):
                buy = encode_action(ActionKind.BUY_PENDING)
                if buy in legal:
                    return buy
        build_actions = [action_id for action_id in legal if decode_action(action_id).kind == ActionKind.BUILD]
        if build_actions:
            return self._pick_best_build(build_actions, state)
        unmortgage_actions = [action_id for action_id in legal if decode_action(action_id).kind == ActionKind.UNMORTGAGE]
        if unmortgage_actions and player.cash > 500:
            return self._pick_best_unmortgage(unmortgage_actions, state)
        if state.phase == TurnPhase.AUCTION and state.auction is not None:
            reserve = max(0, player.cash - self.cash_floor)
            bids = [
                action_id
                for action_id in legal
                if decode_action(action_id).kind == ActionKind.BID_AUCTION
                and (decode_action(action_id).value or 0) <= reserve
            ]
            if bids:
                property_index = state.auction.property_index
                square = get_square(property_index)
                target = square.price if square.kind != "railroad" else square.price + 40
                return min(bids, key=lambda action_id: abs((decode_action(action_id).value or 0) - target))
        return legal[0]

    def _has_synergy(self, state: GameState, player_id: int, property_index: int) -> bool:
        square = get_square(property_index)
        if square.color is None:
            return square.kind in {"railroad", "utility"}
        owned = sum(1 for index in COLOR_GROUPS[square.color] if state.properties[index].owner_id == player_id)
        return owned >= len(COLOR_GROUPS[square.color]) - 1

    def _pick_worst_property(self, action_ids: List[int], state: GameState) -> int:
        return min(action_ids, key=lambda action_id: get_square(decode_action(action_id).value or 0).price)

    def _pick_best_build(self, action_ids: List[int], state: GameState) -> int:
        return max(action_ids, key=lambda action_id: get_square(decode_action(action_id).value or 0).rent[1])

    def _pick_best_unmortgage(self, action_ids: List[int], state: GameState) -> int:
        return max(action_ids, key=lambda action_id: get_square(decode_action(action_id).value or 0).price)
