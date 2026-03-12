"""Deterministic Monopoly rules engine."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Optional

import numpy as np

from .actions import ACTION_SPACE_SIZE, ActionKind, decode_action
from .board import BOARD, BUILDABLE_INDICES, CHANCE_CARDS, COLOR_GROUPS, COMMUNITY_CHEST_CARDS, PROPERTY_INDICES, get_square
from .models import (
    AuctionState,
    DebtCreditor,
    DebtState,
    GameConfig,
    GameState,
    PendingPurchase,
    PlayerState,
    PropertyState,
    StepResult,
    TradeProposal,
    TurnPhase,
)


class MonopolyEngine:
    """Pure rules engine for deterministic Monopoly games."""

    def __init__(self, config: Optional[GameConfig] = None) -> None:
        self.config = config or GameConfig()
        self.state: Optional[GameState] = None
        self._rng = random.Random()

    def reset(self, seed: int | None = None) -> GameState:
        actual_seed = 0 if seed is None else seed
        self._rng = random.Random(actual_seed)
        chance_deck = list(CHANCE_CARDS)
        community_deck = list(COMMUNITY_CHEST_CARDS)
        self._rng.shuffle(chance_deck)
        self._rng.shuffle(community_deck)
        players = [
            PlayerState(player_id=player_id, cash=self.config.starting_cash)
            for player_id in range(self.config.num_players)
        ]
        properties = {index: PropertyState() for index in PROPERTY_INDICES}
        self.state = GameState(
            config=replace(self.config),
            seed=actual_seed,
            current_player=0,
            phase=TurnPhase.ROLL,
            players=players,
            properties=properties,
            chance_deck=chance_deck,
            community_deck=community_deck,
        )
        return self.state

    def legal_actions(self, player_id: int | None = None) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("Engine must be reset before legal actions are queried.")
        state = self.state
        actor = state.current_player if player_id is None else player_id
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        if actor != state.current_player or state.phase == TurnPhase.TERMINAL:
            return mask
        player = state.players[state.current_player]
        for action_id in range(ACTION_SPACE_SIZE):
            token = decode_action(action_id)
            if self._is_action_legal(token.kind, token.value, player):
                mask[action_id] = 1
        return mask

    def step(self, action_id: int) -> StepResult:
        if self.state is None:
            raise RuntimeError("Engine must be reset before stepping.")
        mask = self.legal_actions(self.state.current_player)
        if action_id < 0 or action_id >= ACTION_SPACE_SIZE or not mask[action_id]:
            raise ValueError(f"Action {action_id} is illegal in phase {self.state.phase}.")
        token = decode_action(action_id)
        state = self.state
        acting_player = state.current_player
        previous_player = acting_player
        start_events = len(state.event_log)
        self._dispatch(token.kind, token.value)
        self._check_terminal_conditions()
        if self.state.phase != TurnPhase.TERMINAL and self.state.rounds_completed >= self.state.config.max_rounds:
            self._end_by_net_worth()
        events = self.state.event_log[start_events:]
        return StepResult(
            state=self.state,
            acting_player=acting_player,
            phase=self.state.phase,
            changed_player=previous_player != self.state.current_player,
            events=events,
            done=self.state.phase == TurnPhase.TERMINAL,
            winner_id=self.state.winner_id,
        )

    def net_worth(self, player_id: int) -> int:
        if self.state is None:
            raise RuntimeError("Engine must be reset before net worth is queried.")
        player = self.state.players[player_id]
        total = player.cash
        for index, prop in self.state.properties.items():
            if prop.owner_id != player_id:
                continue
            square = get_square(index)
            total += square.price
            if prop.houses > 0:
                if prop.houses == 5:
                    total += square.house_cost * 5 // 2
                else:
                    total += square.house_cost * prop.houses // 2
        return total

    def _dispatch(self, kind: ActionKind, value: int | None) -> None:
        if kind == ActionKind.ROLL:
            self._handle_roll()
        elif kind == ActionKind.BUY_PENDING:
            self._buy_pending_property()
        elif kind == ActionKind.DECLINE_PENDING:
            self._decline_pending_property()
        elif kind == ActionKind.PAY_BAIL:
            self._pay_bail()
        elif kind == ActionKind.USE_JAIL_CARD:
            self._use_jail_card()
        elif kind == ActionKind.PASS_AUCTION:
            self._auction_pass()
        elif kind == ActionKind.BID_AUCTION:
            self._auction_bid(int(value or 0))
        elif kind == ActionKind.END_TURN:
            self._end_turn()
        elif kind == ActionKind.MORTGAGE:
            self._mortgage_property(int(value))
        elif kind == ActionKind.UNMORTGAGE:
            self._unmortgage_property(int(value))
        elif kind == ActionKind.BUILD:
            self._build_house(int(value))
        elif kind == ActionKind.SELL_BUILDING:
            self._sell_building(int(value))
        elif kind == ActionKind.DECLARE_BANKRUPTCY:
            self._declare_bankruptcy()
        elif kind == ActionKind.START_TRADE:
            self._start_trade()
        elif kind == ActionKind.SELECT_TRADE_PARTNER:
            self._select_trade_partner(int(value))
        elif kind == ActionKind.OFFER_PROPERTY:
            self._toggle_trade_property(int(value), offered=True)
        elif kind == ActionKind.REQUEST_PROPERTY:
            self._toggle_trade_property(int(value), offered=False)
        elif kind == ActionKind.SET_OFFER_CASH:
            self._set_trade_cash(int(value), offered=True)
        elif kind == ActionKind.SET_REQUEST_CASH:
            self._set_trade_cash(int(value), offered=False)
        elif kind == ActionKind.OFFER_JAIL_CARD:
            self._set_trade_jail_cards(int(value), offered=True)
        elif kind == ActionKind.REQUEST_JAIL_CARD:
            self._set_trade_jail_cards(int(value), offered=False)
        elif kind == ActionKind.CANCEL_TRADE:
            self._cancel_trade()
        elif kind == ActionKind.FINALIZE_TRADE:
            self._finalize_trade()
        elif kind == ActionKind.ACCEPT_TRADE:
            self._respond_trade(True)
        elif kind == ActionKind.REJECT_TRADE:
            self._respond_trade(False)
        else:
            raise NotImplementedError(f"Unsupported action kind {kind}.")

    def _is_action_legal(self, kind: ActionKind, value: int | None, player: PlayerState) -> bool:
        state = self.state
        assert state is not None
        if player.bankrupt:
            return False
        phase = state.phase
        if phase == TurnPhase.ROLL:
            return kind == ActionKind.ROLL
        if phase == TurnPhase.IN_JAIL_DECISION:
            if kind == ActionKind.ROLL:
                return True
            if kind == ActionKind.PAY_BAIL:
                return player.cash >= 50
            if kind == ActionKind.USE_JAIL_CARD:
                return player.get_out_of_jail_cards > 0
            return False
        if phase == TurnPhase.RESOLVE_PROPERTY:
            if kind == ActionKind.DECLINE_PENDING:
                return state.pending_purchase is not None
            if kind == ActionKind.BUY_PENDING and state.pending_purchase is not None:
                return player.cash >= state.pending_purchase.price
            return False
        if phase == TurnPhase.AUCTION:
            auction = state.auction
            if auction is None:
                return False
            if kind == ActionKind.PASS_AUCTION:
                return player.player_id in auction.active_bidders
            if kind == ActionKind.BID_AUCTION:
                return (
                    value is not None
                    and player.player_id in auction.active_bidders
                    and value > auction.current_bid
                    and value <= player.cash
                )
            return False
        if phase == TurnPhase.MANAGE:
            if kind == ActionKind.END_TURN:
                return not state.extra_roll_pending
            if kind == ActionKind.ROLL:
                return state.extra_roll_pending
            if kind == ActionKind.MORTGAGE and value is not None:
                return self._can_mortgage(player.player_id, value)
            if kind == ActionKind.UNMORTGAGE and value is not None:
                return self._can_unmortgage(player.player_id, value)
            if kind == ActionKind.BUILD and value is not None:
                return self._can_build(player.player_id, value)
            if kind == ActionKind.SELL_BUILDING and value is not None:
                return self._can_sell_building(player.player_id, value)
            if kind == ActionKind.START_TRADE:
                return state.config.trade_enabled and any(
                    not other.bankrupt and other.player_id != player.player_id for other in state.players
                )
            return False
        if phase == TurnPhase.DEBT:
            if kind == ActionKind.MORTGAGE and value is not None:
                return self._can_mortgage(player.player_id, value)
            if kind == ActionKind.SELL_BUILDING and value is not None:
                return self._can_sell_building(player.player_id, value)
            if kind == ActionKind.DECLARE_BANKRUPTCY:
                return True
            return False
        if phase == TurnPhase.TRADE_SELECT_PARTNER:
            if kind == ActionKind.CANCEL_TRADE:
                return state.trade is not None
            if kind == ActionKind.SELECT_TRADE_PARTNER and value is not None:
                return self._can_select_trade_partner(player.player_id, value)
            return False
        if phase == TurnPhase.TRADE_BUILD_OFFER:
            trade = state.trade
            if trade is None or trade.proposer_id != player.player_id:
                return False
            if kind == ActionKind.CANCEL_TRADE:
                return True
            if kind == ActionKind.FINALIZE_TRADE:
                return self._trade_has_content(trade)
            if kind == ActionKind.OFFER_PROPERTY and value is not None:
                return self._can_toggle_trade_property(trade, value, offered=True)
            if kind == ActionKind.REQUEST_PROPERTY and value is not None:
                return self._can_toggle_trade_property(trade, value, offered=False)
            if kind == ActionKind.SET_OFFER_CASH and value is not None:
                return value <= self.state.players[trade.proposer_id].cash
            if kind == ActionKind.SET_REQUEST_CASH and value is not None:
                return value <= self.state.players[trade.partner_id].cash
            if kind == ActionKind.OFFER_JAIL_CARD and value is not None:
                return value <= self.state.players[trade.proposer_id].get_out_of_jail_cards
            if kind == ActionKind.REQUEST_JAIL_CARD and value is not None:
                return value <= self.state.players[trade.partner_id].get_out_of_jail_cards
            return False
        if phase == TurnPhase.TRADE_RESPONSE:
            trade = state.trade
            if trade is None or trade.partner_id != player.player_id:
                return False
            return kind in {ActionKind.ACCEPT_TRADE, ActionKind.REJECT_TRADE}
        return False

    def _handle_roll(self) -> None:
        state = self.state
        assert state is not None
        player = state.players[state.current_player]
        if state.phase == TurnPhase.MANAGE:
            state.extra_roll_pending = False
        d1 = self._rng.randint(1, 6)
        d2 = self._rng.randint(1, 6)
        total = d1 + d2
        state.last_roll = [d1, d2]
        state.event_log.append(f"Player {player.player_id} rolled {d1}+{d2}={total}.")
        if player.in_jail:
            self._handle_jail_roll(player, d1, d2, total)
            return
        is_double = d1 == d2
        state.doubles_count = state.doubles_count + 1 if is_double else 0
        if state.doubles_count >= 3:
            state.event_log.append(f"Player {player.player_id} rolled three doubles and goes to jail.")
            self._send_to_jail(player.player_id)
            self._advance_turn()
            return
        state.extra_roll_pending = is_double
        self._move_player(player.player_id, total, collect_go=True)
        self._resolve_current_square(total, special_rent_multiplier=None, extra_turn_from_doubles=is_double)

    def _buy_pending_property(self) -> None:
        state = self.state
        assert state is not None
        purchase = state.pending_purchase
        if purchase is None:
            raise RuntimeError("No property is pending purchase.")
        player = state.players[state.current_player]
        self._transfer_property_to_player(purchase.property_index, player.player_id)
        player.cash -= purchase.price
        state.pending_purchase = None
        state.phase = TurnPhase.MANAGE
        state.event_log.append(f"Player {player.player_id} bought {get_square(purchase.property_index).name} for ${purchase.price}.")
        self._resume_manage_phase()

    def _decline_pending_property(self) -> None:
        state = self.state
        assert state is not None
        purchase = state.pending_purchase
        if purchase is None:
            raise RuntimeError("No property is pending purchase.")
        property_index = purchase.property_index
        initiator = state.current_player
        state.pending_purchase = None
        state.event_log.append(f"Player {initiator} declined {get_square(property_index).name}.")
        if state.config.auction_enabled:
            bidders = [player.player_id for player in state.players if not player.bankrupt]
            state.auction = AuctionState(
                property_index=property_index,
                initiator_id=initiator,
                current_bidder=initiator,
                active_bidders=bidders,
            )
            state.phase = TurnPhase.AUCTION
            state.event_log.append(f"Auction started for {get_square(property_index).name}.")
            return
        state.phase = TurnPhase.MANAGE
        self._resume_manage_phase()

    def _pay_bail(self) -> None:
        state = self.state
        assert state is not None
        player = state.players[state.current_player]
        self._charge_player(player.player_id, 50, DebtCreditor.BANK, None, "bail")
        if state.phase == TurnPhase.DEBT:
            return
        player.in_jail = False
        player.jail_turns = 0
        state.phase = TurnPhase.ROLL
        state.event_log.append(f"Player {player.player_id} paid bail.")

    def _use_jail_card(self) -> None:
        state = self.state
        assert state is not None
        player = state.players[state.current_player]
        player.get_out_of_jail_cards -= 1
        player.in_jail = False
        player.jail_turns = 0
        state.phase = TurnPhase.ROLL
        state.event_log.append(f"Player {player.player_id} used a Get Out of Jail Free card.")

    def _auction_pass(self) -> None:
        state = self.state
        assert state is not None and state.auction is not None
        auction = state.auction
        bidder = state.current_player
        state.event_log.append(f"Player {bidder} passed in the auction.")
        if bidder in auction.active_bidders:
            auction.active_bidders.remove(bidder)
        if len(auction.active_bidders) == 0:
            state.event_log.append("Auction ended with no buyer.")
            state.auction = None
            state.current_player = auction.initiator_id
            state.phase = TurnPhase.MANAGE
            self._resume_manage_phase()
            return
        if len(auction.active_bidders) == 1 and auction.highest_bidder is not None:
            self._finalize_auction()
            return
        auction.current_bidder = self._next_active_bidder(auction, bidder)
        state.current_player = auction.current_bidder

    def _auction_bid(self, amount: int) -> None:
        state = self.state
        assert state is not None and state.auction is not None
        auction = state.auction
        bidder = state.current_player
        auction.current_bid = amount
        auction.highest_bidder = bidder
        auction.has_started = True
        state.event_log.append(f"Player {bidder} bid ${amount} for {get_square(auction.property_index).name}.")
        if len(auction.active_bidders) == 1:
            self._finalize_auction()
            return
        auction.current_bidder = self._next_active_bidder(auction, bidder)
        state.current_player = auction.current_bidder

    def _mortgage_property(self, property_index: int) -> None:
        state = self.state
        assert state is not None
        prop = state.properties[property_index]
        square = get_square(property_index)
        prop.mortgaged = True
        state.players[state.current_player].cash += square.mortgage_value
        state.event_log.append(f"Player {state.current_player} mortgaged {square.name}.")
        self._resolve_debt_if_possible()

    def _unmortgage_property(self, property_index: int) -> None:
        state = self.state
        assert state is not None
        prop = state.properties[property_index]
        square = get_square(property_index)
        prop.mortgaged = False
        state.players[state.current_player].cash -= square.unmortgage_cost
        state.event_log.append(f"Player {state.current_player} unmortgaged {square.name}.")

    def _build_house(self, property_index: int) -> None:
        state = self.state
        assert state is not None
        square = get_square(property_index)
        prop = state.properties[property_index]
        prop.houses += 1
        if prop.houses == 5:
            state.hotel_supply -= 1
            state.house_supply += 4
        else:
            state.house_supply -= 1
        state.players[state.current_player].cash -= square.house_cost
        state.event_log.append(f"Player {state.current_player} built on {square.name}.")

    def _sell_building(self, property_index: int) -> None:
        state = self.state
        assert state is not None
        square = get_square(property_index)
        prop = state.properties[property_index]
        if prop.houses == 5:
            state.hotel_supply += 1
            state.house_supply -= 4
        else:
            state.house_supply += 1
        prop.houses -= 1
        state.players[state.current_player].cash += square.house_cost // 2
        state.event_log.append(f"Player {state.current_player} sold a building on {square.name}.")
        self._resolve_debt_if_possible()

    def _declare_bankruptcy(self) -> None:
        state = self.state
        assert state is not None
        player_id = state.current_player
        creditor_id = state.debt.creditor_id if state.debt is not None else None
        creditor_kind = state.debt.creditor_kind if state.debt is not None else DebtCreditor.BANK
        self._bankrupt_player(player_id, creditor_kind, creditor_id)

    def _start_trade(self) -> None:
        state = self.state
        assert state is not None
        state.trade = TradeProposal(proposer_id=state.current_player, partner_id=-1)
        state.phase = TurnPhase.TRADE_SELECT_PARTNER
        state.event_log.append(f"Player {state.current_player} started a trade.")

    def _select_trade_partner(self, player_id: int) -> None:
        state = self.state
        assert state is not None and state.trade is not None
        state.trade.partner_id = player_id
        state.phase = TurnPhase.TRADE_BUILD_OFFER
        state.event_log.append(f"Player {state.current_player} selected Player {player_id} as trade partner.")

    def _toggle_trade_property(self, property_index: int, offered: bool) -> None:
        state = self.state
        assert state is not None and state.trade is not None
        target = state.trade.offer_properties if offered else state.trade.request_properties
        if property_index in target:
            target.remove(property_index)
        else:
            target.append(property_index)
        verb = "offer" if offered else "request"
        state.event_log.append(f"Player {state.trade.proposer_id} toggled {get_square(property_index).name} in trade {verb}.")

    def _set_trade_cash(self, amount: int, offered: bool) -> None:
        state = self.state
        assert state is not None and state.trade is not None
        if offered:
            state.trade.offer_cash = amount
        else:
            state.trade.request_cash = amount
        verb = "offer" if offered else "request"
        state.event_log.append(f"Player {state.trade.proposer_id} set trade {verb} cash to ${amount}.")

    def _set_trade_jail_cards(self, count: int, offered: bool) -> None:
        state = self.state
        assert state is not None and state.trade is not None
        if offered:
            state.trade.offer_jail_cards = count
        else:
            state.trade.request_jail_cards = count
        verb = "offer" if offered else "request"
        state.event_log.append(f"Player {state.trade.proposer_id} set trade {verb} jail cards to {count}.")

    def _cancel_trade(self) -> None:
        state = self.state
        assert state is not None
        proposer = state.trade.proposer_id if state.trade is not None else state.current_player
        state.trade = None
        state.current_player = proposer
        state.phase = TurnPhase.MANAGE
        state.event_log.append(f"Player {proposer} cancelled the trade.")

    def _finalize_trade(self) -> None:
        state = self.state
        assert state is not None and state.trade is not None
        state.current_player = state.trade.partner_id
        state.phase = TurnPhase.TRADE_RESPONSE
        state.event_log.append(
            f"Player {state.trade.proposer_id} proposed a trade to Player {state.trade.partner_id}."
        )

    def _respond_trade(self, accepted: bool) -> None:
        state = self.state
        assert state is not None and state.trade is not None
        trade = state.trade
        proposer_id = trade.proposer_id
        partner_id = trade.partner_id
        if accepted and self._trade_is_executable(trade):
            self._execute_trade(trade)
            state.event_log.append(f"Player {partner_id} accepted the trade from Player {proposer_id}.")
        else:
            state.event_log.append(f"Player {partner_id} rejected the trade from Player {proposer_id}.")
        state.trade = None
        state.current_player = proposer_id
        state.phase = TurnPhase.MANAGE

    def _end_turn(self) -> None:
        self._advance_turn()

    def _check_terminal_conditions(self) -> None:
        state = self.state
        assert state is not None
        alive = [player.player_id for player in state.players if not player.bankrupt]
        if len(alive) == 1:
            state.phase = TurnPhase.TERMINAL
            state.winner_id = alive[0]
            state.event_log.append(f"Player {alive[0]} won the game.")

    def _end_by_net_worth(self) -> None:
        state = self.state
        assert state is not None
        standings = sorted(
            (
                (self.net_worth(player.player_id), player.cash, player.player_id)
                for player in state.players
                if not player.bankrupt
            ),
            reverse=True,
        )
        winner = standings[0][2] if standings else None
        state.phase = TurnPhase.TERMINAL
        state.winner_id = winner
        state.event_log.append("Game ended by round cap.")
        if winner is not None:
            state.event_log.append(f"Player {winner} won on net worth tiebreak.")

    def _handle_jail_roll(self, player: PlayerState, d1: int, d2: int, total: int) -> None:
        state = self.state
        assert state is not None
        if d1 == d2:
            state.event_log.append(f"Player {player.player_id} rolled doubles and leaves jail.")
            player.in_jail = False
            player.jail_turns = 0
            state.doubles_count = 0
            state.extra_roll_pending = False
            self._move_player(player.player_id, total, collect_go=True)
            self._resolve_current_square(total, special_rent_multiplier=None, extra_turn_from_doubles=False)
            return
        player.jail_turns += 1
        state.event_log.append(f"Player {player.player_id} failed to roll doubles in jail.")
        if player.jail_turns >= 3:
            player.in_jail = False
            player.jail_turns = 0
            self._charge_player(player.player_id, 50, DebtCreditor.BANK, None, "third_jail_turn")
            if state.phase == TurnPhase.DEBT:
                return
            self._move_player(player.player_id, total, collect_go=True)
            self._resolve_current_square(total, special_rent_multiplier=None, extra_turn_from_doubles=False)
            return
        state.extra_roll_pending = False
        self._advance_turn()

    def _finalize_auction(self) -> None:
        state = self.state
        assert state is not None and state.auction is not None
        auction = state.auction
        winner_id = auction.highest_bidder
        if winner_id is None:
            state.auction = None
            state.current_player = auction.initiator_id
            state.phase = TurnPhase.MANAGE
            self._resume_manage_phase()
            return
        winner = state.players[winner_id]
        winner.cash -= auction.current_bid
        self._transfer_property_to_player(auction.property_index, winner_id)
        state.event_log.append(
            f"Player {winner_id} won the auction for {get_square(auction.property_index).name} at ${auction.current_bid}."
        )
        state.auction = None
        state.current_player = auction.initiator_id
        state.phase = TurnPhase.MANAGE
        self._resume_manage_phase()

    def _advance_turn(self) -> None:
        state = self.state
        assert state is not None
        current = state.current_player
        next_player = current
        for _ in range(len(state.players)):
            next_player = (next_player + 1) % len(state.players)
            if not state.players[next_player].bankrupt:
                break
        if next_player <= current:
            state.rounds_completed += 1
        state.turn_count += 1
        state.current_player = next_player
        state.pending_purchase = None
        state.auction = None
        state.debt = None
        state.trade = None
        state.doubles_count = 0
        state.extra_roll_pending = False
        player = state.players[next_player]
        state.phase = TurnPhase.IN_JAIL_DECISION if player.in_jail else TurnPhase.ROLL
        state.event_log.append(f"Turn advanced to Player {next_player}.")

    def _resume_manage_phase(self) -> None:
        state = self.state
        assert state is not None
        if state.debt is not None:
            state.phase = TurnPhase.DEBT
            return
        state.phase = TurnPhase.MANAGE

    def _move_player(self, player_id: int, spaces: int, collect_go: bool) -> None:
        state = self.state
        assert state is not None
        player = state.players[player_id]
        previous = player.position
        player.position = (player.position + spaces) % len(BOARD)
        if collect_go and previous + spaces >= len(BOARD):
            player.cash += 200
            state.event_log.append(f"Player {player_id} collected $200 for passing GO.")

    def _move_player_to(self, player_id: int, position: int, collect_go: bool) -> None:
        state = self.state
        assert state is not None
        player = state.players[player_id]
        if collect_go and position < player.position:
            player.cash += 200
            state.event_log.append(f"Player {player_id} collected $200 for passing GO.")
        player.position = position

    def _resolve_current_square(
        self,
        rolled_total: int,
        special_rent_multiplier: int | None,
        extra_turn_from_doubles: bool,
    ) -> None:
        state = self.state
        assert state is not None
        player = state.players[state.current_player]
        square = get_square(player.position)
        state.event_log.append(f"Player {player.player_id} landed on {square.name}.")
        if square.kind in {"street", "railroad", "utility"}:
            prop = state.properties[square.index]
            if prop.owner_id is None:
                state.pending_purchase = PendingPurchase(property_index=square.index, price=square.price)
                state.phase = TurnPhase.RESOLVE_PROPERTY
                return
            if prop.owner_id != player.player_id and not prop.mortgaged:
                rent = self._calculate_rent(square.index, rolled_total, special_rent_multiplier)
                self._charge_player(player.player_id, rent, DebtCreditor.PLAYER, prop.owner_id, f"rent:{square.index}")
                if state.phase == TurnPhase.DEBT:
                    return
        elif square.kind == "tax":
            self._charge_player(player.player_id, square.tax_amount, DebtCreditor.BANK, None, f"tax:{square.index}")
            if state.phase == TurnPhase.DEBT:
                return
        elif square.kind == "chance":
            self._apply_drawn_card(deck="chance")
            if state.phase in {TurnPhase.RESOLVE_PROPERTY, TurnPhase.AUCTION, TurnPhase.DEBT, TurnPhase.TERMINAL}:
                return
        elif square.kind == "community_chest":
            self._apply_drawn_card(deck="community")
            if state.phase in {TurnPhase.RESOLVE_PROPERTY, TurnPhase.AUCTION, TurnPhase.DEBT, TurnPhase.TERMINAL}:
                return
        elif square.kind == "go_to_jail":
            self._send_to_jail(player.player_id)
            self._advance_turn()
            return
        state.phase = TurnPhase.MANAGE
        state.extra_roll_pending = extra_turn_from_doubles

    def _apply_drawn_card(self, deck: str) -> None:
        state = self.state
        assert state is not None
        if deck == "chance":
            card = state.chance_deck.pop(0)
            if card != "get_out_of_jail_free":
                state.chance_deck.append(card)
        else:
            card = state.community_deck.pop(0)
            if card != "get_out_of_jail_free":
                state.community_deck.append(card)
        state.event_log.append(f"Player {state.current_player} drew {deck} card: {card}.")
        self._resolve_card(card, deck)

    def _resolve_card(self, card: str, deck: str) -> None:
        state = self.state
        assert state is not None
        player_id = state.current_player
        player = state.players[player_id]
        if card == "advance_to_go":
            self._move_player_to(player_id, 0, collect_go=True)
        elif card == "advance_to_illinois":
            self._move_player_to(player_id, 24, collect_go=True)
            self._resolve_current_square(sum(state.last_roll), None, False)
            return
        elif card == "advance_to_st_charles":
            self._move_player_to(player_id, 11, collect_go=True)
            self._resolve_current_square(sum(state.last_roll), None, False)
            return
        elif card == "advance_to_nearest_utility":
            target = 12 if player.position < 12 or player.position >= 28 else 28
            self._move_player_to(player_id, target, collect_go=target < player.position)
            self._resolve_current_square(sum(state.last_roll), 10, False)
            return
        elif card == "advance_to_nearest_railroad":
            if player.position < 5 or player.position >= 35:
                target = 5
            elif player.position < 15:
                target = 15
            elif player.position < 25:
                target = 25
            else:
                target = 35
            self._move_player_to(player_id, target, collect_go=target < player.position)
            self._resolve_current_square(sum(state.last_roll), 2, False)
            return
        elif card == "bank_pays_dividend":
            player.cash += 50
        elif card == "get_out_of_jail_free":
            player.get_out_of_jail_cards += 1
        elif card == "go_back_three_spaces":
            player.position = (player.position - 3) % len(BOARD)
            self._resolve_current_square(sum(state.last_roll), None, False)
            return
        elif card == "go_to_jail":
            self._send_to_jail(player_id)
            self._advance_turn()
            return
        elif card == "pay_poor_tax":
            self._charge_player(player_id, 15, DebtCreditor.BANK, None, "poor_tax")
        elif card == "take_trip_to_reading":
            self._move_player_to(player_id, 5, collect_go=True)
            self._resolve_current_square(sum(state.last_roll), None, False)
            return
        elif card == "advance_to_boardwalk":
            self._move_player_to(player_id, 39, collect_go=True)
            self._resolve_current_square(sum(state.last_roll), None, False)
            return
        elif card == "chairman_of_the_board":
            for other in state.players:
                if other.player_id == player_id or other.bankrupt:
                    continue
                player.cash -= 50
                other.cash += 50
            if player.cash < 0:
                self._enter_debt(player_id, DebtCreditor.BANK, None, "chairman")
        elif card == "building_loan_matures":
            player.cash += 150
        elif card == "general_repairs":
            repairs = self._building_repair_cost(player_id, 25, 100)
            self._charge_player(player_id, repairs, DebtCreditor.BANK, None, "general_repairs")
        elif card == "crossword_competition":
            player.cash += 100
        elif card == "bank_error_in_your_favor":
            player.cash += 200
        elif card == "doctor_fees":
            self._charge_player(player_id, 50, DebtCreditor.BANK, None, "doctor_fees")
        elif card == "from_sale_of_stock":
            player.cash += 50
        elif card == "grand_opera_night":
            for other in state.players:
                if other.player_id == player_id or other.bankrupt:
                    continue
                payment = min(other.cash, 50)
                other.cash -= payment
                player.cash += payment
        elif card == "holiday_fund_matures":
            player.cash += 100
        elif card == "income_tax_refund":
            player.cash += 20
        elif card == "life_insurance_matures":
            player.cash += 100
        elif card == "hospital_fees":
            self._charge_player(player_id, 100, DebtCreditor.BANK, None, "hospital_fees")
        elif card == "school_fees":
            self._charge_player(player_id, 50, DebtCreditor.BANK, None, "school_fees")
        elif card == "consultancy_fee":
            player.cash += 25
        elif card == "street_repairs":
            repairs = self._building_repair_cost(player_id, 40, 115)
            self._charge_player(player_id, repairs, DebtCreditor.BANK, None, "street_repairs")
        elif card == "beauty_contest":
            player.cash += 10
        elif card == "inherit":
            player.cash += 100
        else:
            raise NotImplementedError(f"Unhandled {deck} card {card}.")
        if state.phase != TurnPhase.DEBT:
            state.phase = TurnPhase.MANAGE

    def _send_to_jail(self, player_id: int) -> None:
        state = self.state
        assert state is not None
        player = state.players[player_id]
        player.position = 10
        player.in_jail = True
        player.jail_turns = 0
        state.doubles_count = 0
        state.extra_roll_pending = False
        state.event_log.append(f"Player {player_id} was sent to jail.")

    def _charge_player(
        self,
        player_id: int,
        amount: int,
        creditor_kind: DebtCreditor,
        creditor_id: int | None,
        reason: str,
    ) -> None:
        state = self.state
        assert state is not None
        player = state.players[player_id]
        player.cash -= amount
        if creditor_kind == DebtCreditor.PLAYER and creditor_id is not None:
            state.players[creditor_id].cash += amount
        state.event_log.append(f"Player {player_id} paid ${amount} for {reason}.")
        if player.cash < 0:
            self._enter_debt(player_id, creditor_kind, creditor_id, reason)

    def _enter_debt(
        self,
        player_id: int,
        creditor_kind: DebtCreditor,
        creditor_id: int | None,
        reason: str,
    ) -> None:
        state = self.state
        assert state is not None
        player = state.players[player_id]
        amount = -player.cash
        if player_id != state.current_player:
            self._bankrupt_player(player_id, creditor_kind, creditor_id)
            return
        state.debt = DebtState(amount=amount, creditor_kind=creditor_kind, creditor_id=creditor_id, reason=reason)
        state.phase = TurnPhase.DEBT
        state.extra_roll_pending = False
        state.event_log.append(f"Player {player_id} entered debt resolution for ${amount}.")

    def _resolve_debt_if_possible(self) -> None:
        state = self.state
        assert state is not None
        if state.debt is None:
            return
        player = state.players[state.current_player]
        if player.cash >= 0:
            state.event_log.append(f"Player {player.player_id} resolved debt.")
            state.debt = None
            state.phase = TurnPhase.MANAGE

    def _bankrupt_player(
        self,
        player_id: int,
        creditor_kind: DebtCreditor,
        creditor_id: int | None,
    ) -> None:
        state = self.state
        assert state is not None
        player = state.players[player_id]
        self._liquidate_all_buildings(player_id)
        if creditor_kind == DebtCreditor.PLAYER and creditor_id is not None:
            receiver = state.players[creditor_id]
            if player.cash > 0:
                receiver.cash += player.cash
            for index, prop in state.properties.items():
                if prop.owner_id == player_id:
                    prop.owner_id = creditor_id
        else:
            for index, prop in state.properties.items():
                if prop.owner_id == player_id:
                    prop.owner_id = None
                    prop.mortgaged = False
        player.cash = 0
        player.bankrupt = True
        player.eliminated_by = creditor_id
        player.in_jail = False
        player.get_out_of_jail_cards = 0
        state.debt = None
        state.pending_purchase = None
        state.trade = None
        state.event_log.append(f"Player {player_id} went bankrupt.")
        if state.current_player == player_id:
            self._check_terminal_conditions()
            if self.state.phase != TurnPhase.TERMINAL:
                self._advance_turn()

    def _liquidate_all_buildings(self, player_id: int) -> None:
        state = self.state
        assert state is not None
        for index in BUILDABLE_INDICES:
            prop = state.properties[index]
            if prop.owner_id != player_id or prop.houses == 0:
                continue
            square = get_square(index)
            if prop.houses == 5:
                state.players[player_id].cash += square.house_cost * 5 // 2
                state.hotel_supply += 1
                state.house_supply -= 4
            else:
                state.players[player_id].cash += square.house_cost * prop.houses // 2
                state.house_supply += prop.houses
            prop.houses = 0

    def _calculate_rent(self, property_index: int, rolled_total: int, special_multiplier: int | None) -> int:
        state = self.state
        assert state is not None
        prop = state.properties[property_index]
        square = get_square(property_index)
        owner_id = prop.owner_id
        if owner_id is None:
            return 0
        if square.kind == "street":
            if prop.houses > 0:
                return square.rent[prop.houses]
            owns_group = self._owns_full_group(owner_id, square.color or "")
            return square.rent[0] * (2 if owns_group else 1)
        if square.kind == "railroad":
            owned = sum(
                1
                for index, other_prop in state.properties.items()
                if other_prop.owner_id == owner_id and get_square(index).kind == "railroad"
            )
            rent = square.railroad_rent[max(0, owned - 1)]
            return rent * (special_multiplier or 1)
        if square.kind == "utility":
            owned = sum(
                1
                for index, other_prop in state.properties.items()
                if other_prop.owner_id == owner_id and get_square(index).kind == "utility"
            )
            multiplier = special_multiplier or square.utility_multiplier[max(0, owned - 1)]
            return rolled_total * multiplier
        return 0

    def _owns_full_group(self, player_id: int, color: str) -> bool:
        state = self.state
        assert state is not None
        for index in COLOR_GROUPS[color]:
            prop = state.properties[index]
            if prop.owner_id != player_id or prop.mortgaged:
                return False
        return True

    def _can_mortgage(self, player_id: int, property_index: int) -> bool:
        state = self.state
        assert state is not None
        prop = state.properties[property_index]
        if prop.owner_id != player_id or prop.mortgaged:
            return False
        square = get_square(property_index)
        if square.kind == "street" and any(state.properties[index].houses > 0 for index in COLOR_GROUPS[square.color or ""]):
            return False
        return True

    def _can_unmortgage(self, player_id: int, property_index: int) -> bool:
        state = self.state
        assert state is not None
        prop = state.properties[property_index]
        square = get_square(property_index)
        player = state.players[player_id]
        return prop.owner_id == player_id and prop.mortgaged and player.cash >= square.unmortgage_cost

    def _can_build(self, player_id: int, property_index: int) -> bool:
        state = self.state
        assert state is not None
        if property_index not in BUILDABLE_INDICES:
            return False
        prop = state.properties[property_index]
        square = get_square(property_index)
        player = state.players[player_id]
        if prop.owner_id != player_id or prop.mortgaged:
            return False
        if not self._owns_full_group(player_id, square.color or ""):
            return False
        if player.cash < square.house_cost:
            return False
        if prop.houses >= 5:
            return False
        group = COLOR_GROUPS[square.color or ""]
        levels = [state.properties[index].houses for index in group]
        if prop.houses > min(levels):
            return False
        if prop.houses == 4:
            return state.hotel_supply > 0 and state.house_supply >= 4
        return state.house_supply > 0

    def _can_sell_building(self, player_id: int, property_index: int) -> bool:
        state = self.state
        assert state is not None
        if property_index not in BUILDABLE_INDICES:
            return False
        prop = state.properties[property_index]
        square = get_square(property_index)
        if prop.owner_id != player_id or prop.houses == 0:
            return False
        group = COLOR_GROUPS[square.color or ""]
        levels = [state.properties[index].houses for index in group]
        return prop.houses == max(levels)

    def _transfer_property_to_player(self, property_index: int, player_id: int) -> None:
        state = self.state
        assert state is not None
        prop = state.properties[property_index]
        prop.owner_id = player_id
        prop.mortgaged = False

    def _next_active_bidder(self, auction: AuctionState, current_bidder: int) -> int:
        if not auction.active_bidders:
            return auction.initiator_id
        ordered = sorted(auction.active_bidders)
        for bidder in ordered:
            if bidder > current_bidder:
                return bidder
        return ordered[0]

    def _can_select_trade_partner(self, player_id: int, partner_id: int) -> bool:
        state = self.state
        assert state is not None
        if partner_id >= len(state.players) or partner_id == player_id:
            return False
        partner = state.players[partner_id]
        return not partner.bankrupt

    def _trade_has_content(self, trade: TradeProposal) -> bool:
        return bool(
            trade.offer_properties
            or trade.request_properties
            or trade.offer_cash
            or trade.request_cash
            or trade.offer_jail_cards
            or trade.request_jail_cards
        )

    def _can_toggle_trade_property(self, trade: TradeProposal, property_index: int, offered: bool) -> bool:
        state = self.state
        assert state is not None
        prop = state.properties[property_index]
        owner = trade.proposer_id if offered else trade.partner_id
        return prop.owner_id == owner and prop.houses == 0

    def _trade_is_executable(self, trade: TradeProposal) -> bool:
        state = self.state
        assert state is not None
        proposer = state.players[trade.proposer_id]
        partner = state.players[trade.partner_id]
        if proposer.cash < trade.offer_cash or partner.cash < trade.request_cash:
            return False
        if proposer.get_out_of_jail_cards < trade.offer_jail_cards:
            return False
        if partner.get_out_of_jail_cards < trade.request_jail_cards:
            return False
        return all(self._can_toggle_trade_property(trade, index, offered=True) for index in trade.offer_properties) and all(
            self._can_toggle_trade_property(trade, index, offered=False) for index in trade.request_properties
        )

    def _execute_trade(self, trade: TradeProposal) -> None:
        state = self.state
        assert state is not None
        proposer = state.players[trade.proposer_id]
        partner = state.players[trade.partner_id]
        proposer.cash -= trade.offer_cash
        proposer.cash += trade.request_cash
        partner.cash += trade.offer_cash
        partner.cash -= trade.request_cash
        proposer.get_out_of_jail_cards -= trade.offer_jail_cards
        proposer.get_out_of_jail_cards += trade.request_jail_cards
        partner.get_out_of_jail_cards += trade.offer_jail_cards
        partner.get_out_of_jail_cards -= trade.request_jail_cards
        for index in trade.offer_properties:
            state.properties[index].owner_id = trade.partner_id
        for index in trade.request_properties:
            state.properties[index].owner_id = trade.proposer_id

    def _building_repair_cost(self, player_id: int, per_house: int, per_hotel: int) -> int:
        state = self.state
        assert state is not None
        total = 0
        for index in BUILDABLE_INDICES:
            prop = state.properties[index]
            if prop.owner_id != player_id:
                continue
            if prop.houses == 5:
                total += per_hotel
            else:
                total += prop.houses * per_house
        return total
