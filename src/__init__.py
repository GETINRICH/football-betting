"""football-data.co.uk ベースのサッカー予測モデル。"""

from .data_loader import load_matches, list_seasons
from .model import PoissonRatingModel
from . import predictors

__all__ = ["load_matches", "list_seasons", "PoissonRatingModel", "predictors"]
