"""
Data loader module for handling CSV/Excel files and manual data input.
"""
import pandas as pd
import streamlit as st
from typing import Optional, Tuple
from io import BytesIO


def load_file(uploaded_file) -> Optional[pd.DataFrame]:
    """
    Load data from uploaded CSV or Excel file.

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        DataFrame with loaded data or None if error
    """
    try:
        file_extension = uploaded_file.name.split('.')[-1].lower()

        if file_extension == 'csv':
            df = pd.read_csv(uploaded_file)
        elif file_extension in ['xlsx', 'xls']:
            df = pd.read_excel(uploaded_file)
        else:
            st.error(f"Неподдерживаемый формат файла: {file_extension}")
            return None

        return df
    except Exception as e:
        st.error(f"Ошибка при загрузке файла: {str(e)}")
        return None


def prepare_time_series(df: pd.DataFrame, date_col: str, value_col: str) -> Optional[pd.DataFrame]:
    """
    Prepare time series data with proper date index and sorted values.

    Args:
        df: Input DataFrame
        date_col: Name of date column
        value_col: Name of value column

    Returns:
        Prepared DataFrame with DatetimeIndex or None if error
    """
    try:
        # Create a copy to avoid modifying original
        ts_df = df[[date_col, value_col]].copy()

        # Convert date column to datetime
        ts_df[date_col] = pd.to_datetime(ts_df[date_col])

        # Sort by date
        ts_df = ts_df.sort_values(date_col)

        # Set date as index
        ts_df.set_index(date_col, inplace=True)

        # Rename value column to 'value'
        ts_df.columns = ['value']

        # Remove duplicates, keeping last
        ts_df = ts_df[~ts_df.index.duplicated(keep='last')]

        return ts_df
    except Exception as e:
        st.error(f"Ошибка при подготовке данных: {str(e)}")
        return None


def get_data_statistics(df: pd.DataFrame) -> dict:
    """
    Calculate basic statistics for time series data.

    Args:
        df: DataFrame with time series data

    Returns:
        Dictionary with statistics
    """
    stats = {
        'count': len(df),
        'start_date': df.index.min(),
        'end_date': df.index.max(),
        'min_value': df['value'].min(),
        'max_value': df['value'].max(),
        'mean_value': df['value'].mean(),
        'std_value': df['value'].std(),
        'median_value': df['value'].median()
    }
    return stats


def create_manual_dataframe(dates: list, values: list) -> pd.DataFrame:
    """
    Create DataFrame from manually entered dates and values.

    Args:
        dates: List of date strings
        values: List of numeric values

    Returns:
        DataFrame with time series data
    """
    df = pd.DataFrame({
        'date': pd.to_datetime(dates),
        'value': values
    })
    df.set_index('date', inplace=True)
    df = df.sort_index()
    return df


def split_train_test(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data into train and test sets.

    Args:
        df: Time series DataFrame
        test_size: Proportion of data for testing (default 0.2)

    Returns:
        Tuple of (train_df, test_df)
    """
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test
