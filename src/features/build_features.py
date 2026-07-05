from abc import ABC, abstractmethod
import pandas as pd


class BaseFeatureEngineer(ABC):
    """
    Abstract base class for feature engineering.
    """

    @abstractmethod
    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate model-ready features.

        Args:
            df (pd.DataFrame): Preprocessed dataset.

        Returns:
            pd.DataFrame: Feature engineered dataset.
        """
        pass


class TelcoFeatureEngineer(BaseFeatureEngineer):
    """
    Feature engineering implementation for the Telco Churn dataset.
    """

    def __init__(self, target_col: str = "Churn"):
        self.target_col = target_col

    def _map_binary_series(self, s: pd.Series) -> pd.Series:
        """
        Convert binary categorical features to deterministic 0/1 encoding.
        """

        values = list(pd.Series(s.dropna().unique()).astype(str))
        value_set = set(values)

        # Yes / No
        if value_set == {"Yes", "No"}:
            return s.map({"No": 0, "Yes": 1}).astype("Int64")

        # Male / Female
        if value_set == {"Male", "Female"}:
            return s.map({"Female": 0, "Male": 1}).astype("Int64")

        # Generic binary mapping
        if len(values) == 2:
            sorted_values = sorted(values)
            mapping = {
                sorted_values[0]: 0,
                sorted_values[1]: 1
            }
            return s.astype(str).map(mapping).astype("Int64")

        return s

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform feature engineering on the dataset.
        """

        df = df.copy()

        # Identify categorical and numeric columns
        categorical_columns = [
            col
            for col in df.select_dtypes(include=["object"]).columns
            if col != self.target_col
        ]

        binary_columns = [
            col
            for col in categorical_columns
            if df[col].dropna().nunique() == 2
        ]

        multi_category_columns = [
            col
            for col in categorical_columns
            if df[col].dropna().nunique() > 2
        ]

        # Binary Encoding
        for column in binary_columns:
            df[column] = self._map_binary_series(df[column].astype(str))

        # Convert boolean columns to integers
        boolean_columns = df.select_dtypes(include=["bool"]).columns

        if len(boolean_columns):
            df[boolean_columns] = df[boolean_columns].astype(int)

        # One-Hot Encoding
        if multi_category_columns:
            df = pd.get_dummies(
                df,
                columns=multi_category_columns,
                drop_first=True
            )

        # Convert nullable integers to standard integers
        for column in binary_columns:
            if pd.api.types.is_integer_dtype(df[column]):
                df[column] = df[column].fillna(0).astype(int)

        return df