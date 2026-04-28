"""
Data validation module for checking data quality and requirements.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate uploaded DataFrame for basic requirements.

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []

    # Check if DataFrame is empty
    if df.empty:
        errors.append("Файл не содержит данных")
        return False, errors

    # Check minimum number of rows
    if len(df) < 12:
        errors.append(f"Недостаточно данных для анализа. Минимум 12 записей, загружено: {len(df)}")

    # Check for columns
    if len(df.columns) < 2:
        errors.append("Файл должен содержать минимум 2 колонки (дата и значение)")

    return len(errors) == 0, errors


def validate_time_series(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate time series data after preparation.

    Args:
        df: Time series DataFrame with DatetimeIndex

    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    warnings = []

    # Check for missing values
    missing_count = df['value'].isna().sum()
    if missing_count > 0:
        errors.append(f"Обнаружено {missing_count} пропущенных значений")

    # Check for negative values
    negative_count = (df['value'] < 0).sum()
    if negative_count > 0:
        warnings.append(f"Обнаружено {negative_count} отрицательных значений дохода")

    # Check for zero values
    zero_count = (df['value'] == 0).sum()
    if zero_count > len(df) * 0.5:
        warnings.append(f"Более 50% значений равны нулю ({zero_count} из {len(df)})")

    # Check for outliers using IQR method
    Q1 = df['value'].quantile(0.25)
    Q3 = df['value'].quantile(0.75)
    IQR = Q3 - Q1
    outliers = ((df['value'] < (Q1 - 1.5 * IQR)) | (df['value'] > (Q3 + 1.5 * IQR))).sum()
    if outliers > 0:
        warnings.append(f"Обнаружено {outliers} потенциальных выбросов")

    # Check data frequency
    if len(df) > 1:
        date_diffs = df.index.to_series().diff().dropna()
        if date_diffs.nunique() > len(df) * 0.3:
            warnings.append("Данные имеют нерегулярную частоту")

    # Combine errors and warnings
    all_messages = errors + warnings

    return len(errors) == 0, all_messages


def check_minimum_data_requirements(df: pd.DataFrame, min_points: int = 12) -> bool:
    """
    Check if dataset has minimum required data points.

    Args:
        df: Time series DataFrame
        min_points: Minimum required data points

    Returns:
        True if requirements met, False otherwise
    """
    return len(df) >= min_points


def detect_frequency(df: pd.DataFrame) -> str:
    """
    Detect the frequency of time series data.

    Args:
        df: Time series DataFrame with DatetimeIndex

    Returns:
        String describing frequency ('daily', 'weekly', 'monthly', 'irregular')
    """
    if len(df) < 2:
        return 'unknown'

    date_diffs = df.index.to_series().diff().dropna()
    median_diff = date_diffs.median()

    if median_diff <= pd.Timedelta(days=1):
        return 'daily'
    elif median_diff <= pd.Timedelta(days=7):
        return 'weekly'
    elif median_diff <= pd.Timedelta(days=31):
        return 'monthly'
    else:
        return 'irregular'
