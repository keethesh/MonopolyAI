"""Board constants and helpers for Monopoly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence


@dataclass(frozen=True)
class Square:
    index: int
    name: str
    kind: str
    price: int = 0
    color: str | None = None
    rent: Sequence[int] = ()
    house_cost: int = 0
    mortgage_value: int = 0
    unmortgage_cost: int = 0
    railroad_rent: Sequence[int] = ()
    utility_multiplier: Sequence[int] = ()
    tax_amount: int = 0


BOARD: List[Square] = [
    Square(0, "GO", "go"),
    Square(1, "Mediterranean Avenue", "street", 60, "brown", (2, 10, 30, 90, 160, 250), 50, 30, 33),
    Square(2, "Community Chest", "community_chest"),
    Square(3, "Baltic Avenue", "street", 60, "brown", (4, 20, 60, 180, 320, 450), 50, 30, 33),
    Square(4, "Income Tax", "tax", tax_amount=200),
    Square(5, "Reading Railroad", "railroad", 200, mortgage_value=100, unmortgage_cost=110, railroad_rent=(25, 50, 100, 200)),
    Square(6, "Oriental Avenue", "street", 100, "light_blue", (6, 30, 90, 270, 400, 550), 50, 50, 55),
    Square(7, "Chance", "chance"),
    Square(8, "Vermont Avenue", "street", 100, "light_blue", (6, 30, 90, 270, 400, 550), 50, 50, 55),
    Square(9, "Connecticut Avenue", "street", 120, "light_blue", (8, 40, 100, 300, 450, 600), 50, 60, 66),
    Square(10, "Jail / Just Visiting", "jail"),
    Square(11, "St. Charles Place", "street", 140, "pink", (10, 50, 150, 450, 625, 750), 100, 70, 77),
    Square(12, "Electric Company", "utility", 150, mortgage_value=75, unmortgage_cost=83, utility_multiplier=(4, 10)),
    Square(13, "States Avenue", "street", 140, "pink", (10, 50, 150, 450, 625, 750), 100, 70, 77),
    Square(14, "Virginia Avenue", "street", 160, "pink", (12, 60, 180, 500, 700, 900), 100, 80, 88),
    Square(15, "Pennsylvania Railroad", "railroad", 200, mortgage_value=100, unmortgage_cost=110, railroad_rent=(25, 50, 100, 200)),
    Square(16, "St. James Place", "street", 180, "orange", (14, 70, 200, 550, 750, 950), 100, 90, 99),
    Square(17, "Community Chest", "community_chest"),
    Square(18, "Tennessee Avenue", "street", 180, "orange", (14, 70, 200, 550, 750, 950), 100, 90, 99),
    Square(19, "New York Avenue", "street", 200, "orange", (16, 80, 220, 600, 800, 1000), 100, 100, 110),
    Square(20, "Free Parking", "free_parking"),
    Square(21, "Kentucky Avenue", "street", 220, "red", (18, 90, 250, 700, 875, 1050), 150, 110, 121),
    Square(22, "Chance", "chance"),
    Square(23, "Indiana Avenue", "street", 220, "red", (18, 90, 250, 700, 875, 1050), 150, 110, 121),
    Square(24, "Illinois Avenue", "street", 240, "red", (20, 100, 300, 750, 925, 1100), 150, 120, 132),
    Square(25, "B&O Railroad", "railroad", 200, mortgage_value=100, unmortgage_cost=110, railroad_rent=(25, 50, 100, 200)),
    Square(26, "Atlantic Avenue", "street", 260, "yellow", (22, 110, 330, 800, 975, 1150), 150, 130, 143),
    Square(27, "Ventnor Avenue", "street", 260, "yellow", (22, 110, 330, 800, 975, 1150), 150, 130, 143),
    Square(28, "Water Works", "utility", 150, mortgage_value=75, unmortgage_cost=83, utility_multiplier=(4, 10)),
    Square(29, "Marvin Gardens", "street", 280, "yellow", (24, 120, 360, 850, 1025, 1200), 150, 140, 154),
    Square(30, "Go To Jail", "go_to_jail"),
    Square(31, "Pacific Avenue", "street", 300, "green", (26, 130, 390, 900, 1100, 1275), 200, 150, 165),
    Square(32, "North Carolina Avenue", "street", 300, "green", (26, 130, 390, 900, 1100, 1275), 200, 150, 165),
    Square(33, "Community Chest", "community_chest"),
    Square(34, "Pennsylvania Avenue", "street", 320, "green", (28, 150, 450, 1000, 1200, 1400), 200, 160, 176),
    Square(35, "Short Line", "railroad", 200, mortgage_value=100, unmortgage_cost=110, railroad_rent=(25, 50, 100, 200)),
    Square(36, "Chance", "chance"),
    Square(37, "Park Place", "street", 350, "dark_blue", (35, 175, 500, 1100, 1300, 1500), 200, 175, 193),
    Square(38, "Luxury Tax", "tax", tax_amount=100),
    Square(39, "Boardwalk", "street", 400, "dark_blue", (50, 200, 600, 1400, 1700, 2000), 200, 200, 220),
]

BOARD_BY_INDEX: Dict[int, Square] = {square.index: square for square in BOARD}
PROPERTY_INDICES: List[int] = [square.index for square in BOARD if square.kind in {"street", "railroad", "utility"}]
BUILDABLE_INDICES: List[int] = [square.index for square in BOARD if square.kind == "street"]

COLOR_GROUPS: Dict[str, List[int]] = {}
for square in BOARD:
    if square.color is not None:
        COLOR_GROUPS.setdefault(square.color, []).append(square.index)


CHANCE_CARDS: List[str] = [
    "advance_to_go",
    "advance_to_illinois",
    "advance_to_st_charles",
    "advance_to_nearest_utility",
    "advance_to_nearest_railroad",
    "bank_pays_dividend",
    "get_out_of_jail_free",
    "go_back_three_spaces",
    "go_to_jail",
    "pay_poor_tax",
    "take_trip_to_reading",
    "advance_to_boardwalk",
    "chairman_of_the_board",
    "building_loan_matures",
    "general_repairs",
    "crossword_competition",
]

COMMUNITY_CHEST_CARDS: List[str] = [
    "advance_to_go",
    "bank_error_in_your_favor",
    "doctor_fees",
    "from_sale_of_stock",
    "get_out_of_jail_free",
    "go_to_jail",
    "grand_opera_night",
    "holiday_fund_matures",
    "income_tax_refund",
    "life_insurance_matures",
    "hospital_fees",
    "school_fees",
    "consultancy_fee",
    "street_repairs",
    "beauty_contest",
    "inherit",
]


def get_square(index: int) -> Square:
    return BOARD_BY_INDEX[index]


def iter_properties(indices: Iterable[int]) -> List[Square]:
    return [BOARD_BY_INDEX[index] for index in indices]
