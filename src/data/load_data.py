from abc import ABC, abstractmethod
import os
import pandas as pd


class BaseDataLoader(ABC):
    """
    Abstract base class for loading data.
    """

    @abstractmethod
    def load_data(self) -> pd.DataFrame:
        """
        Loads data from the source.

        Returns:
            pd.DataFrame: Loaded dataset.
        """
        pass


class CSVDataLoader(BaseDataLoader):
    """
    Concrete implementation for loading CSV data.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load_data(self) -> pd.DataFrame:
        """
        Loads CSV data into a pandas DataFrame.

        Returns:
            pd.DataFrame: Loaded dataset.
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")

        return pd.read_csv(self.file_path)