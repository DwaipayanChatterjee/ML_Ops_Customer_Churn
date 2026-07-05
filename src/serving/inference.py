from abc import ABC, abstractmethod
import os
import glob
import pandas as pd
import mlflow


class BaseInferencePipeline(ABC):
    """
    Abstract base class for inference pipelines.
    """

    @abstractmethod
    def load_model(self):
        """Load the trained model."""
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply feature transformations before inference."""
        pass

    @abstractmethod
    def predict(self, input_data: dict):
        """Generate prediction."""
        pass


class TelcoChurnInferencePipeline(BaseInferencePipeline):
    """
    Production inference pipeline for the Telco Churn model.
    """

    MODEL_DIR = "/app/model"

    BINARY_MAP = {
        "gender": {"Female": 0, "Male": 1},
        "Partner": {"No": 0, "Yes": 1},
        "Dependents": {"No": 0, "Yes": 1},
        "PhoneService": {"No": 0, "Yes": 1},
        "PaperlessBilling": {"No": 0, "Yes": 1},
    }

    NUMERIC_COLUMNS = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    def __init__(self):

        self.model = self.load_model()
        self.feature_columns = self.load_feature_columns()

    def load_model(self):

        try:
            model = mlflow.pyfunc.load_model(self.MODEL_DIR)
            print(f"Model loaded from {self.MODEL_DIR}")
            return model

        except Exception:

            local_models = glob.glob("./mlruns/*/*/artifacts/model")

            if not local_models:
                raise FileNotFoundError("No MLflow model found.")

            latest_model = max(local_models, key=os.path.getmtime)

            self.MODEL_DIR = latest_model

            print(f"Loaded fallback model from {latest_model}")

            return mlflow.pyfunc.load_model(latest_model)

    def load_feature_columns(self):

        feature_file = os.path.join(
            self.MODEL_DIR,
            "feature_columns.txt"
        )

        with open(feature_file) as file:
            return [
                line.strip()
                for line in file
                if line.strip()
            ]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        df.columns = df.columns.str.strip()

        # Numeric conversion
        for column in self.NUMERIC_COLUMNS:

            if column in df.columns:

                df[column] = (
                    pd.to_numeric(
                        df[column],
                        errors="coerce"
                    )
                    .fillna(0)
                )

        # Binary Encoding
        for column, mapping in self.BINARY_MAP.items():

            if column in df.columns:

                df[column] = (
                    df[column]
                    .astype(str)
                    .str.strip()
                    .map(mapping)
                    .fillna(0)
                    .astype(int)
                )

        # One-Hot Encoding
        categorical_columns = df.select_dtypes(
            include=["object"]
        ).columns.tolist()

        if categorical_columns:

            df = pd.get_dummies(
                df,
                columns=categorical_columns,
                drop_first=True
            )

        # Boolean → Integer
        boolean_columns = df.select_dtypes(
            include=["bool"]
        ).columns

        if len(boolean_columns):

            df[boolean_columns] = (
                df[boolean_columns]
                .astype(int)
            )

        # Align Feature Order
        df = df.reindex(
            columns=self.feature_columns,
            fill_value=0
        )

        return df

    def predict(self, input_data: dict) -> str:

        df = pd.DataFrame([input_data])

        df = self.transform(df)

        prediction = self.model.predict(df)

        if hasattr(prediction, "tolist"):
            prediction = prediction.tolist()

        prediction = prediction[0]

        return (
            "Likely to churn"
            if prediction == 1
            else "Not likely to churn"
        )