"""
Linear Regression model for time series forecasting.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from typing import Tuple, Optional


class LinearRegressionModel:
    """Linear Regression forecasting model."""

    def __init__(self):
        self.model = LinearRegression()
        self.is_fitted = False

    def fit(self, train_data: pd.DataFrame) -> None:
        """
        Fit the linear regression model.

        Args:
            train_data: Training data with DatetimeIndex and 'value' column
        """
        # Create time-based features (days since start)
        X = np.arange(len(train_data)).reshape(-1, 1)
        y = train_data['value'].values

        self.model.fit(X, y)
        self.train_size = len(train_data)
        self.is_fitted = True

    def predict(self, steps: int) -> np.ndarray:
        """
        Generate forecast for specified number of steps.

        Args:
            steps: Number of future steps to predict

        Returns:
            Array of predicted values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Generate future time indices
        X_future = np.arange(self.train_size, self.train_size + steps).reshape(-1, 1)
        predictions = self.model.predict(X_future)

        return predictions

    def predict_test(self, test_data: pd.DataFrame) -> np.ndarray:
        """
        Predict values for test dataset.

        Args:
            test_data: Test data with DatetimeIndex

        Returns:
            Array of predicted values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_test = np.arange(self.train_size, self.train_size + len(test_data)).reshape(-1, 1)
        predictions = self.model.predict(X_test)

        return predictions

    def get_model_name(self) -> str:
        """Return model name."""
        return "Linear Regression"
