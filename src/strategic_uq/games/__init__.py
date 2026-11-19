from .auctions import FirstPriceAuction, SecondPriceAuction
from .base import Game, Instance
from .blotto import BlottoGame
from .matrix import MatrixGame
from .oligopoly import CournotGame, StackelbergGame

GAMES = {g.name: g for g in (MatrixGame(), BlottoGame(), FirstPriceAuction(),
                             SecondPriceAuction(), CournotGame(), StackelbergGame())}


def get_game(name: str) -> Game:
    if name not in GAMES:
        raise ValueError(f"unknown game {name!r}; choose from {sorted(GAMES)}")
    return GAMES[name]
