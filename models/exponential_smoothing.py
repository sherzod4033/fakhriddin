"""
Exponential Smoothing model for time series forecasting.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
from typing import Optional

warnings.filterwarnings('ignore')


class ExponentialSmoothingModel:
    """Exponential Smoothing forecasting model (Holt-Winters)."""

    def __init__(self, seasonal_periods: Optional[int] = None, trend: str = 'add', seasonal: Optional[str] = None):
        """
        Initialize Exponential Smoothing model.

        Args:
            seasonal_periods: Number of periods in a season (e.g., 12 for monthly data with yearly seasonality)
            trend: Type of trend component ('add', 'mul', or None)
            seasonal: Type of seasonal component ('add', 'mul', or None)
        """
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.model = None
        self.model_fit = None
        self.is_fitted = False

    def fit(self, train_data: pd.DataFrame) -> None:
        """
        Fit the Exponential Smoothing model.

        Args:
            train_data: Training data with DatetimeIndex and 'value' column
        """
        try:
            # Try with specified parameters
            self.model = ExponentialSmoothing(
                train_data['value'],
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods
            )
            self.model_fit = self.model.fit()
            self.is_fitted = True
        except Exception as e:
            # If fitting fails, try simple exponential smoothing
            try:
                self.model = ExponentialSmoothing(
                    train_data['value'],
                    trend='add',
                    seasonal=None
                )
                self.model_fit = self.model.fit()
                self.trend = 'add'
                self.seasonal = None
                self.is_fitted = True
            except:
                raise ValueError(f"Failed to fit Exponential Smoothing model: {str(e)}")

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
        if self.seasonal:
            return f"Holt-Winters (trend={self.trend}, seasonal={self.seasonal})"
        elif self.trend:
            return f"Holt's Linear (trend={self.trend})"
        else:
            return "Simple Exponential Smoothing"
