from __future__ import annotations

from monopoly_ai.actions import ActionKind, encode_action
from monopoly_ai.engine import MonopolyEngine
from monopoly_ai.models import DebtCreditor, DebtState, GameConfig, PendingPurchase, TurnPhase


def test_reset_and_roll_are_deterministic() -> None:
    left = MonopolyEngine()
    right = MonopolyEngine()
    left.reset(seed=7)
    right.reset(seed=7)

    left_result = left.step(encode_action(ActionKind.ROLL))
    right_result = right.step(encode_action(ActionKind.ROLL))

    assert left_result.state.to_dict() == right_result.state.to_dict()
    assert left_result.events == right_result.events


def test_decline_purchase_starts_and_resolves_auction() -> None:
    engine = MonopolyEngine()
    state = engine.reset(seed=1)
    state.phase = TurnPhase.RESOLVE_PROPERTY
    state.pending_purchase = PendingPurchase(property_index=1, price=60)

    engine.step(encode_action(ActionKind.DECLINE_PENDING))
    assert state.phase == TurnPhase.AUCTION
    assert state.auction is not None
    assert state.current_player == 0

    engine.step(encode_action(ActionKind.BID_AUCTION, 60))
    assert state.current_player == 1
    engine.step(encode_action(ActionKind.PASS_AUCTION))

    assert state.phase == TurnPhase.MANAGE
    assert state.properties[1].owner_id == 0
    assert state.players[0].cash == 1440


def test_even_building_rules_are_enforced() -> None:
    engine = MonopolyEngine()
    state = engine.reset(seed=2)
    state.phase = TurnPhase.MANAGE
    state.properties[1].owner_id = 0
    state.properties[3].owner_id = 0
    state.players[0].cash = 1_000

    build_med = encode_action(ActionKind.BUILD, 1)
    build_baltic = encode_action(ActionKind.BUILD, 3)

    mask = engine.legal_actions()
    assert mask[build_med] == 1
    assert mask[build_baltic] == 1

    engine.step(build_med)
    mask = engine.legal_actions()
    assert mask[build_med] == 0
    assert mask[build_baltic] == 1


def test_mortgage_can_resolve_debt() -> None:
    engine = MonopolyEngine()
    state = engine.reset(seed=3)
    state.phase = TurnPhase.DEBT
    state.players[0].cash = -40
    state.properties[5].owner_id = 0
    state.debt = DebtState(amount=40, creditor_kind=DebtCreditor.BANK, creditor_id=None, reason="tax")

    engine.step(encode_action(ActionKind.MORTGAGE, 5))

    assert state.properties[5].mortgaged is True
    assert state.debt is None
    assert state.phase == TurnPhase.MANAGE
    assert state.players[0].cash == 60


def test_trade_flow_swaps_properties() -> None:
    engine = MonopolyEngine(GameConfig(trade_enabled=True))
    state = engine.reset(seed=4)
    state.phase = TurnPhase.MANAGE
    state.properties[1].owner_id = 0
    state.properties[3].owner_id = 1

    engine.step(encode_action(ActionKind.START_TRADE))
    assert state.phase == TurnPhase.TRADE_SELECT_PARTNER

    engine.step(encode_action(ActionKind.SELECT_TRADE_PARTNER, 1))
    engine.step(encode_action(ActionKind.OFFER_PROPERTY, 1))
    engine.step(encode_action(ActionKind.REQUEST_PROPERTY, 3))
    engine.step(encode_action(ActionKind.FINALIZE_TRADE))
    assert state.phase == TurnPhase.TRADE_RESPONSE
    assert state.current_player == 1

    engine.step(encode_action(ActionKind.ACCEPT_TRADE))
    assert state.phase == TurnPhase.MANAGE
    assert state.current_player == 0
    assert state.properties[1].owner_id == 1
    assert state.properties[3].owner_id == 0
