from abc import ABC, abstractmethod
from typing import Tuple, List

import great_expectations as ge
import pandas as pd


class BaseDataValidator(ABC):
    """
    Abstract base class for data validation.
    """

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate the input dataset.

        Args:
            df (pd.DataFrame): Input dataset.

        Returns:
            Tuple[bool, List[str]]:
                Validation status and failed expectations.
        """
        pass


class TelcoDataValidator(BaseDataValidator):
    """
    Concrete implementation for validating the Telco Customer Churn dataset.
    """

    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:

        ge_df = ge.dataset.PandasDataset(df)

        # -----------------------------
        # Schema Validation
        # -----------------------------
        ge_df.expect_column_to_exist("customerID")
        ge_df.expect_column_values_to_not_be_null("customerID")

        ge_df.expect_column_to_exist("gender")
        ge_df.expect_column_to_exist("Partner")
        ge_df.expect_column_to_exist("Dependents")
        ge_df.expect_column_to_exist("PhoneService")
        ge_df.expect_column_to_exist("InternetService")
        ge_df.expect_column_to_exist("Contract")
        ge_df.expect_column_to_exist("tenure")
        ge_df.expect_column_to_exist("MonthlyCharges")
        ge_df.expect_column_to_exist("TotalCharges")

        # -----------------------------
        # Business Rules
        # -----------------------------
        ge_df.expect_column_values_to_be_in_set(
            "gender",
            ["Male", "Female"]
        )

        ge_df.expect_column_values_to_be_in_set(
            "Partner",
            ["Yes", "No"]
        )

        ge_df.expect_column_values_to_be_in_set(
            "Dependents",
            ["Yes", "No"]
        )

        ge_df.expect_column_values_to_be_in_set(
            "PhoneService",
            ["Yes", "No"]
        )

        ge_df.expect_column_values_to_be_in_set(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        ge_df.expect_column_values_to_be_in_set(
            "InternetService",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )

        # -----------------------------
        # Numeric Validation
        # -----------------------------
        ge_df.expect_column_values_to_be_between(
            "tenure",
            min_value=0,
            max_value=120
        )

        ge_df.expect_column_values_to_be_between(
            "MonthlyCharges",
            min_value=0,
            max_value=200
        )

        ge_df.expect_column_values_to_be_between(
            "TotalCharges",
            min_value=0
        )

        ge_df.expect_column_values_to_not_be_null("tenure")
        ge_df.expect_column_values_to_not_be_null("MonthlyCharges")

        # -----------------------------
        # Data Consistency
        # -----------------------------
        ge_df.expect_column_pair_values_A_to_be_greater_than_B(
            column_A="TotalCharges",
            column_B="MonthlyCharges",
            or_equal=True,
            mostly=0.95
        )

        # -----------------------------
        # Execute Validation
        # -----------------------------
        results = ge_df.validate()

        failed_expectations = [
            result["expectation_config"]["expectation_type"]
            for result in results["results"]
            if not result["success"]
        ]

        if results["success"]:
            print("Data validation passed.")
        else:
            print("Data validation failed.")
            print("Failed Expectations:", failed_expectations)

        return results["success"], failed_expectations