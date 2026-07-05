from abc import ABC, abstractmethod

import mlflow
import mlflow.xgboost
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score


class BaseModelTrainer(ABC):
    """
    Abstract base class for model training.
    """

    @abstractmethod
    def train(self, df: pd.DataFrame):
        """
        Train a machine learning model.

        Args:
            df (pd.DataFrame): Feature engineered dataset.

        Returns:
            tuple: Trained model and train/test splits.
        """
        pass


class XGBoostModelTrainer(BaseModelTrainer):
    """
    Concrete implementation for training an XGBoost classifier.
    """

    def __init__(self, target_col: str):
        self.target_col = target_col

    def train(self, df: pd.DataFrame):

        # Split features and target
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]

        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        # Initialize Model
        model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss"
        )

        # MLflow Experiment Tracking
        with mlflow.start_run():

            # Train Model
            model.fit(X_train, y_train)

            # Predictions
            predictions = model.predict(X_test)

            # Metrics
            accuracy = accuracy_score(y_test, predictions)
            recall = recall_score(y_test, predictions)

            # Log Parameters
            mlflow.log_params({
                "n_estimators": 300,
                "learning_rate": 0.1,
                "max_depth": 6,
                "random_state": 42
            })

            # Log Metrics
            mlflow.log_metrics({
                "accuracy": accuracy,
                "recall": recall
            })

            # Log Model
            mlflow.xgboost.log_model(
                model,
                artifact_path="model"
            )

            # Log Dataset
            dataset = mlflow.data.from_pandas(
                df,
                source="training_data"
            )

            mlflow.log_input(
                dataset,
                context="training"
            )

            print(
                f"Training completed | "
                f"Accuracy: {accuracy:.4f} | "
                f"Recall: {recall:.4f}"
            )

        return (
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )