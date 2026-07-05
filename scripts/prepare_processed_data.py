import os
import sys
import pandas as pd

# Make src package importable
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from src.data.csv_loader import CSVDataLoader
from src.data.preprocess import TelcoDataPreprocessor
from src.features.build_features import TelcoFeatureEngineer


class DataProcessingPipeline:
    """
    End-to-end data processing pipeline.

    Pipeline Steps:
        1. Load raw data
        2. Preprocess dataset
        3. Perform feature engineering
        4. Save processed dataset
    """

    def __init__(
        self,
        loader,
        preprocessor,
        feature_engineer,
        output_path: str
    ):
        self.loader = loader
        self.preprocessor = preprocessor
        self.feature_engineer = feature_engineer
        self.output_path = output_path

    def run(self):

        # Step 1: Load Data
        df = self.loader.load_data()

        # Step 2: Preprocess
        df = self.preprocessor.preprocess(df)

        # Step 3: Target Validation
        if "Churn" in df.columns and df["Churn"].dtype == "object":
            df["Churn"] = (
                df["Churn"]
                .str.strip()
                .map({"No": 0, "Yes": 1})
                .astype("Int64")
            )

        assert df["Churn"].isna().sum() == 0, \
            "Target column contains missing values."

        assert set(df["Churn"].unique()) <= {0, 1}, \
            "Target column is not binary."

        # Step 4: Feature Engineering
        df = self.feature_engineer.build_features(df)

        # Step 5: Save Processed Dataset
        os.makedirs(
            os.path.dirname(self.output_path),
            exist_ok=True
        )

        df.to_csv(
            self.output_path,
            index=False
        )

        print(
            f"Processed dataset saved to "
            f"{self.output_path} | Shape: {df.shape}"
        )


if __name__ == "__main__":

    pipeline = DataProcessingPipeline(
        loader=CSVDataLoader(
            "data/raw/Telco-Customer-Churn.csv"
        ),
        preprocessor=TelcoDataPreprocessor(
            target_col="Churn"
        ),
        feature_engineer=TelcoFeatureEngineer(
            target_col="Churn"
        ),
        output_path="data/processed/telco_churn_processed.csv"
    )

    pipeline.run()