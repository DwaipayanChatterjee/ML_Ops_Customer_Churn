from abc import ABC, abstractmethod

import optuna
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score


class BaseHyperparameterTuner(ABC):
    """
    Abstract base class for hyperparameter tuning.
    """

    @abstractmethod
    def tune(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Tune model hyperparameters.

        Args:
            X (pd.DataFrame): Feature matrix.
            y (pd.Series): Target labels.

        Returns:
            dict: Best hyperparameters.
        """
        pass


class OptunaXGBoostTuner(BaseHyperparameterTuner):
    """
    Concrete implementation for tuning an XGBoost model using Optuna.
    """

    def __init__(self, n_trials: int = 20):
        self.n_trials = n_trials

    def tune(self, X: pd.DataFrame, y: pd.Series) -> dict:

        def objective(trial):

            params = {
                "n_estimators": trial.suggest_int(
                    "n_estimators",
                    300,
                    800
                ),
                "learning_rate": trial.suggest_float(
                    "learning_rate",
                    0.01,
                    0.2
                ),
                "max_depth": trial.suggest_int(
                    "max_depth",
                    3,
                    10
                ),
                "subsample": trial.suggest_float(
                    "subsample",
                    0.5,
                    1.0
                ),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree",
                    0.5,
                    1.0
                ),
                "random_state": 42,
                "n_jobs": -1,
                "eval_metric": "logloss"
            }

            model = XGBClassifier(**params)

            scores = cross_val_score(
                model,
                X,
                y,
                cv=3,
                scoring="recall"
            )

            return scores.mean()

        study = optuna.create_study(direction="maximize")

        study.optimize(
            objective,
            n_trials=self.n_trials
        )

        print("Best Parameters:", study.best_params)

        return study.best_params