from abc import ABC, abstractmethod
import pandas as pd


class BasePreprocessor(ABC):
    """
    Abstract base class for data preprocessing.
    """

    @abstractmethod
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess the input DataFrame.

        Args:
            df (pd.DataFrame): Raw input data.

        Returns:
            pd.DataFrame: Preprocessed data.
        """
        pass


class TelcoDataPreprocessor(BasePreprocessor):
    """
    Concrete implementation for preprocessing the Telco Churn dataset.
    """

    def __init__(self, target_col: str = "Churn"):
        self.target_col = target_col

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform data cleaning and preprocessing.
        """

        # Remove leading/trailing whitespace from column names
        df.columns = df.columns.str.strip()

        # Drop customer ID columns if present
        for col in ["customerID", "CustomerID", "customer_id"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        # Convert target column from Yes/No to 1/0
        if self.target_col in df.columns and df[self.target_col].dtype == "object":
            df[self.target_col] = (
                df[self.target_col]
                .str.strip()
                .map({"No": 0, "Yes": 1})
            )

        # Convert TotalCharges to numeric
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(
                df["TotalCharges"],
                errors="coerce"
            )

        # Ensure SeniorCitizen is integer
        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = (
                df["SeniorCitizen"]
                .fillna(0)
                .astype(int)
            )

        # Fill missing values in numeric columns
        numeric_columns = df.select_dtypes(include=["number"]).columns
        df[numeric_columns] = df[numeric_columns].fillna(0)

        return df