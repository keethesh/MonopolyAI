"""Fixed discrete action vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .board import BUILDABLE_INDICES, PROPERTY_INDICES


class ActionKind(str, Enum):
    ROLL = "roll"
    END_TURN = "end_turn"
    BUY_PENDING = "buy_pending"
    DECLINE_PENDING = "decline_pending"
    PAY_BAIL = "pay_bail"
    USE_JAIL_CARD = "use_jail_card"
    PASS_AUCTION = "pass_auction"
    BID_AUCTION = "bid_auction"
    DECLARE_BANKRUPTCY = "declare_bankruptcy"
    START_TRADE = "start_trade"
    CANCEL_TRADE = "cancel_trade"
    FINALIZE_TRADE = "finalize_trade"
    ACCEPT_TRADE = "accept_trade"
    REJECT_TRADE = "reject_trade"
    MORTGAGE = "mortgage"
    UNMORTGAGE = "unmortgage"
    BUILD = "build"
    SELL_BUILDING = "sell_building"
    OFFER_PROPERTY = "offer_property"
    REQUEST_PROPERTY = "request_property"
    SET_OFFER_CASH = "set_offer_cash"
    SET_REQUEST_CASH = "set_request_cash"
    OFFER_JAIL_CARD = "offer_jail_card"
    REQUEST_JAIL_CARD = "request_jail_card"
    SELECT_TRADE_PARTNER = "select_trade_partner"


@dataclass(frozen=True)
class ActionToken:
    kind: ActionKind
    value: int | None = None


GLOBAL_ACTIONS = [
    ActionToken(ActionKind.ROLL),
    ActionToken(ActionKind.END_TURN),
    ActionToken(ActionKind.BUY_PENDING),
    ActionToken(ActionKind.DECLINE_PENDING),
    ActionToken(ActionKind.PAY_BAIL),
    ActionToken(ActionKind.USE_JAIL_CARD),
    ActionToken(ActionKind.PASS_AUCTION),
    ActionToken(ActionKind.DECLARE_BANKRUPTCY),
    ActionToken(ActionKind.START_TRADE),
    ActionToken(ActionKind.CANCEL_TRADE),
    ActionToken(ActionKind.FINALIZE_TRADE),
    ActionToken(ActionKind.ACCEPT_TRADE),
    ActionToken(ActionKind.REJECT_TRADE),
]

_ACTION_TABLE: list[ActionToken] = list(GLOBAL_ACTIONS)
_ACTION_TABLE.extend(ActionToken(ActionKind.MORTGAGE, index) for index in PROPERTY_INDICES)
_ACTION_TABLE.extend(ActionToken(ActionKind.UNMORTGAGE, index) for index in PROPERTY_INDICES)
_ACTION_TABLE.extend(ActionToken(ActionKind.BUILD, index) for index in BUILDABLE_INDICES)
_ACTION_TABLE.extend(ActionToken(ActionKind.SELL_BUILDING, index) for index in BUILDABLE_INDICES)
_ACTION_TABLE.extend(ActionToken(ActionKind.OFFER_PROPERTY, index) for index in PROPERTY_INDICES)
_ACTION_TABLE.extend(ActionToken(ActionKind.REQUEST_PROPERTY, index) for index in PROPERTY_INDICES)
_ACTION_TABLE.extend(ActionToken(ActionKind.SET_OFFER_CASH, amount) for amount in range(0, 2001, 50))
_ACTION_TABLE.extend(ActionToken(ActionKind.SET_REQUEST_CASH, amount) for amount in range(0, 2001, 50))
_ACTION_TABLE.extend(ActionToken(ActionKind.BID_AUCTION, amount) for amount in range(10, 2001, 10))
_ACTION_TABLE.extend(ActionToken(ActionKind.OFFER_JAIL_CARD, count) for count in (0, 1))
_ACTION_TABLE.extend(ActionToken(ActionKind.REQUEST_JAIL_CARD, count) for count in (0, 1))
_ACTION_TABLE.extend(ActionToken(ActionKind.SELECT_TRADE_PARTNER, player_id) for player_id in range(0, 4))

ACTION_TABLE: tuple[ActionToken, ...] = tuple(_ACTION_TABLE)
ACTION_SPACE_SIZE = len(ACTION_TABLE)


def decode_action(action_id: int) -> ActionToken:
    if action_id < 0 or action_id >= ACTION_SPACE_SIZE:
        raise IndexError(f"Action id {action_id} is outside the fixed action space.")
    return ACTION_TABLE[action_id]


def encode_action(kind: ActionKind, value: int | None = None) -> int:
    target = ActionToken(kind, value)
    return ACTION_TABLE.index(target)
