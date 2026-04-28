"""
ARIMA model for time series forecasting.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import warnings
from typing import Optional

warnings.filterwarnings('ignore')


class ARIMAModel:
    """ARIMA forecasting model with automatic parameter selection."""

    def __init__(self, order: tuple = (1, 1, 1)):
        """
        Initialize ARIMA model.

        Args:
            order: ARIMA order (p, d, q). Default is (1, 1, 1)
        """
        self.order = order
        self.model = None
        self.model_fit = None
        self.is_fitted = False

    def fit(self, train_data: pd.DataFrame) -> None:
        """
        Fit the ARIMA model.

        Args:
            train_data: Training data with DatetimeIndex and 'value' column
        """
        try:
            # Fit ARIMA model
            self.model = ARIMA(train_data['value'], order=self.order)
            self.model_fit = self.model.fit()
            self.is_fitted = True
        except Exception as e:
            # If fitting fails, try simpler model
            try:
                self.order = (1, 0, 1)
                self.model = ARIMA(train_data['value'], order=self.order)
                self.model_fit = self.model.fit()
                self.is_fitted = True
            except:
                raise ValueError(f"Failed to fit ARIMA model: {str(e)}")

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

        forecast = self.model_fit.forecast(steps=steps)
        return forecast.values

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

        predictions = self.model_fit.forecast(steps=len(test_data))
        return predictions.values

    def get_model_name(self) -> str:
        """Return model name with parameters."""
        return f"ARIMA{self.order}"

    @staticmethod
    def check_stationarity(data: pd.Series) -> bool:
        """
        Check if time series is stationary using ADF test.

        Args:
            data: Time series data

        Returns:
            True if stationary, False otherwise
        """
        try:
            result = adfuller(data.dropna())
            return result[1] < 0.05  # p-value < 0.05 means stationary
        except:
            return False
