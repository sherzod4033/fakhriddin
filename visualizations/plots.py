"""
Visualization module for creating interactive and premium plots.
"""
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Optional, List

# Premium color palette
COLORS = {
    'primary': '#6366f1',    # Indigo 500
    'secondary': '#10b981',  # Emerald 500
    'tertiary': '#f43f5e',   # Rose 500
    'quaternary': '#f59e0b', # Amber 500
    'quinary': '#8b5cf6',    # Violet 500
    'text': '#0f172a',       # Slate 900
    'grid': '#e2e8f0',       # Slate 200
    'bg_transparent': 'rgba(0,0,0,0)'
}

# Common layout configuration for premium look
def get_premium_layout(title: str, xaxis_title: str, yaxis_title: str) -> dict:
    return dict(
        title=dict(
            text=title,
            font=dict(family="Outfit, sans-serif", size=20, color=COLORS['text']),
            pad=dict(b=20)
        ),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=COLORS['text']),
        hovermode='x unified',
        template='plotly_white',
        paper_bgcolor=COLORS['bg_transparent'],
        plot_bgcolor=COLORS['bg_transparent'],
        xaxis=dict(
            showgrid=True,
            gridcolor=COLORS['grid'],
            zerolinecolor=COLORS['grid'],
            showline=True,
            linecolor=COLORS['grid'],
            tickfont=dict(color='#64748b')
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLORS['grid'],
            zerolinecolor=COLORS['grid'],
            showline=True,
            linecolor=COLORS['grid'],
            tickfont=dict(color='#64748b')
        ),
        margin=dict(l=40, r=20, t=60, b=40),
        hoverlabel=dict(
            bgcolor="white",
            font_size=14,
            font_family="Plus Jakarta Sans, sans-serif",
            bordercolor=COLORS['grid']
        )
    )

def plot_time_series(df: pd.DataFrame, title: str = "Исторические данные о доходах") -> go.Figure:
    """
    Create interactive line plot for time series data.
    """
    fig = go.Figure()

    # Fill to zero for a slight gradient effect
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['value'],
        mode='lines',
        name='Доход',
        line=dict(color=COLORS['primary'], width=3, shape='spline'),
        fill='tozeroy',
        fillcolor='rgba(99, 102, 241, 0.1)',
        marker=dict(size=0)
    ))

    fig.update_layout(
        **get_premium_layout(title, "Дата", "Доход"),
        height=450
    )

    return fig


def plot_forecast(
    historical_df: pd.DataFrame,
    forecast_dates: pd.DatetimeIndex,
    forecast_values: np.ndarray,
    model_name: str,
    confidence_interval: Optional[tuple] = None
) -> go.Figure:
    """
    Create plot with historical data and forecast.
    """
    fig = go.Figure()

    # Historical data (solid smooth line)
    fig.add_trace(go.Scatter(
        x=historical_df.index,
        y=historical_df['value'],
        mode='lines',
        name='Исторические данные',
        line=dict(color='#94a3b8', width=2, shape='spline') # Slate 400
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=forecast_values,
        mode='lines+markers',
        name=f'Прогноз ({model_name})',
        line=dict(color=COLORS['primary'], width=3, dash='dash', shape='spline'),
        marker=dict(size=8, symbol='circle', color=COLORS['primary'], line=dict(color='white', width=2))
    ))

    # Confidence interval if provided
    if confidence_interval is not None:
        lower_bound, upper_bound = confidence_interval

        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=upper_bound,
            mode='lines',
            name='Верхняя граница',
            line=dict(width=0, shape='spline'),
            showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=lower_bound,
            mode='lines',
            name='Доверительный интервал',
            line=dict(width=0, shape='spline'),
            fillcolor='rgba(99, 102, 241, 0.15)',
            fill='tonexty'
        ))

    fig.update_layout(
        **get_premium_layout(f"Прогноз дохода: {model_name}", "Дата", "Доход"),
        height=500
    )

    return fig


def plot_model_comparison(
    historical_df: pd.DataFrame,
    forecasts: dict,
    forecast_dates: pd.DatetimeIndex
) -> go.Figure:
    """
    Create plot comparing multiple model forecasts.
    """
    fig = go.Figure()

    # Historical data
    fig.add_trace(go.Scatter(
        x=historical_df.index,
        y=historical_df['value'],
        mode='lines',
        name='Факт',
        line=dict(color='#cbd5e1', width=3, shape='spline') # Slate 300
    ))

    # Premium color palette for different models
    model_colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary'], COLORS['quaternary'], COLORS['quinary']]

    # Add forecast for each model
    for idx, (model_name, forecast_values) in enumerate(forecasts.items()):
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_values,
            mode='lines+markers',
            name=f'{model_name}',
            line=dict(color=model_colors[idx % len(model_colors)], width=2.5, shape='spline'),
            marker=dict(size=6, line=dict(color='white', width=1))
        ))

    fig.update_layout(
        **get_premium_layout("Сравнение прогнозов моделей", "Дата", "Доход"),
        height=550,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(family="Plus Jakarta Sans", size=12),
            bgcolor=COLORS['bg_transparent']
        )
    )

    return fig


def plot_residuals(residuals: np.ndarray, model_name: str) -> go.Figure:
    """
    Create residual plot for model diagnostics.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=residuals,
        mode='markers',
        name='Остатки',
        marker=dict(
            size=10, 
            color='rgba(99, 102, 241, 0.6)', 
            line=dict(color=COLORS['primary'], width=1)
        )
    ))

    fig.add_hline(y=0, line_dash="dash", line_color=COLORS['tertiary'], line_width=2)

    fig.update_layout(
        **get_premium_layout(f"Остатки модели: {model_name}", "Индекс", "Остаток"),
        height=400
    )

    return fig
