"""Price forecasters: two simple baselines and one gradient-boosted model."""
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FEATURES


def predict_same_as_yesterday(features):
    return features["lag_1d"].to_numpy()


def predict_same_as_last_week(features):
    return features["lag_7d"].to_numpy()


class GradientBoostedForecaster:
    def __init__(self, seed=0):
        self.model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                   max_leaf_nodes=15, random_state=seed)

    def fit(self, features):
        rows = features[features["target"].notna()]
        self.model.fit(rows[FEATURES], rows["target"])
        return self

    def predict(self, features):
        return self.model.predict(features[FEATURES])
