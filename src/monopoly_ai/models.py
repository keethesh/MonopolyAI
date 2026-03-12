"""Core dataclasses for engine state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TurnPhase(str, Enum):
    IN_JAIL_DECISION = "in_jail_decision"
    ROLL = "roll"
    RESOLVE_PROPERTY = "resolve_property"
    AUCTION = "auction"
    MANAGE = "manage"
    DEBT = "debt"
    TRADE_SELECT_PARTNER = "trade_select_partner"
    TRADE_BUILD_OFFER = "trade_build_offer"
    TRADE_RESPONSE = "trade_response"
    TERMINAL = "terminal"


class DebtCreditor(str, Enum):
    BANK = "bank"
    PLAYER = "player"


@dataclass
class GameConfig:
    num_players: int = 2
    starting_cash: int = 1500
    max_rounds: int = 200
    trade_enabled: bool = False
    auction_enabled: bool = True
    free_parking_jackpot: bool = False


@dataclass
class PropertyState:
    owner_id: Optional[int] = None
    houses: int = 0
    mortgaged: bool = False


@dataclass
class PlayerState:
    player_id: int
    position: int = 0
    cash: int = 1500
    in_jail: bool = False
    jail_turns: int = 0
    get_out_of_jail_cards: int = 0
    bankrupt: bool = False
    eliminated_by: Optional[int] = None


@dataclass
class PendingPurchase:
    property_index: int
    price: int


@dataclass
class DebtState:
    amount: int
    creditor_kind: DebtCreditor
    creditor_id: Optional[int] = None
    reason: str = ""


@dataclass
class AuctionState:
    property_index: int
    initiator_id: int
    current_bid: int = 0
    highest_bidder: Optional[int] = None
    current_bidder: int = 0
    active_bidders: List[int] = field(default_factory=list)
    has_started: bool = False
    consecutive_passes: int = 0


@dataclass
class TradeProposal:
    proposer_id: int
    partner_id: int
    offer_properties: List[int] = field(default_factory=list)
    request_properties: List[int] = field(default_factory=list)
    offer_cash: int = 0
    request_cash: int = 0
    offer_jail_cards: int = 0
    request_jail_cards: int = 0


@dataclass
class GameState:
    config: GameConfig
    seed: int
    current_player: int
    phase: TurnPhase
    players: List[PlayerState]
    properties: Dict[int, PropertyState]
    chance_deck: List[str]
    community_deck: List[str]
    chance_index: int = 0
    community_index: int = 0
    pending_purchase: Optional[PendingPurchase] = None
    debt: Optional[DebtState] = None
    auction: Optional[AuctionState] = None
    trade: Optional[TradeProposal] = None
    rounds_completed: int = 0
    house_supply: int = 32
    hotel_supply: int = 12
    turn_count: int = 0
    last_roll: List[int] = field(default_factory=list)
    doubles_count: int = 0
    extra_roll_pending: bool = False
    winner_id: Optional[int] = None
    event_log: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StepResult:
    state: GameState
    acting_player: int
    phase: TurnPhase
    changed_player: bool
    events: List[str]
    done: bool
    winner_id: Optional[int]
