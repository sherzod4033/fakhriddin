"""
Financial Forecasting Application
Streamlit app for analyzing and forecasting financial revenue using regression models and time series analysis.
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Import custom modules
from utils.data_loader import load_file, prepare_time_series, get_data_statistics, split_train_test
from utils.data_validator import validate_dataframe, validate_time_series, detect_frequency
from utils.metrics import calculate_all_metrics, format_metrics
from models.linear_regression import LinearRegressionModel
from models.arima_model import ARIMAModel
from models.exponential_smoothing import ExponentialSmoothingModel
from visualizations.plots import plot_time_series, plot_forecast, plot_model_comparison

# Page configuration
st.set_page_config(
    page_title="Прогнозирование финансового дохода",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load custom CSS
def load_css():
    """Load custom CSS for Swiss Clean design."""
    try:
        with open('style.css') as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        pass  # CSS file not found, use default styling


# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'ts_data' not in st.session_state:
    st.session_state.ts_data = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False


def main():
    """Main application function."""

    # Load custom CSS
    load_css()

    # Title
    st.title("Прогнозирование дохода")
    st.markdown('<p style="color: #7A7A7A; font-size: 14px; margin-top: -10px;">Анализ и прогнозирование финансовых показателей</p>', unsafe_allow_html=True)

    # Sidebar for data input
    with st.sidebar:
        st.markdown("### FinForecast")
        st.markdown("---")

        st.subheader("Загрузка данных")

        # Data input method
        input_method = st.radio(
            "Способ ввода данных:",
            ["Загрузить файл", "Ручной ввод"]
        )

        if input_method == "Загрузить файл":
            uploaded_file = st.file_uploader(
                "Выберите CSV или Excel файл",
                type=['csv', 'xlsx', 'xls'],
                help="Файл должен содержать колонки с датами и значениями дохода"
            )

            if uploaded_file is not None:
                # Load file
                df = load_file(uploaded_file)

                if df is not None:
                    # Validate DataFrame
                    is_valid, errors = validate_dataframe(df)

                    if not is_valid:
                        for error in errors:
                            st.error(error)
                    else:
                        # Column selection
                        st.subheader("Выбор колонок")
                        date_col = st.selectbox("Колонка с датами:", df.columns)
                        value_col = st.selectbox("Колонка с доходом:", df.columns)

                        if st.button("Загрузить данные", type="primary", use_container_width=True):
                            # Prepare time series
                            ts_data = prepare_time_series(df, date_col, value_col)

                            if ts_data is not None:
                                # Validate time series
                                is_valid, messages = validate_time_series(ts_data)

                                if messages:
                                    for msg in messages:
                                        if "Ошибка" in msg or "Недостаточно" in msg:
                                            st.error(msg)
                                        else:
                                            st.warning(msg)

                                if is_valid:
                                    st.session_state.ts_data = ts_data
                                    st.session_state.data_loaded = True
                                    st.session_state.models_trained = False
                                    st.success("✅ Данные успешно загружены!")

        else:  # Manual input
            st.subheader("Ручной ввод данных")
            st.info("Введите данные в формате: дата, значение")

            manual_data = st.text_area(
                "Данные (каждая строка: YYYY-MM-DD, значение):",
                height=200,
                placeholder="2024-01-01, 10000\n2024-02-01, 12000\n2024-03-01, 11500"
            )

            if st.button("Загрузить данные", type="primary", use_container_width=True):
                if manual_data.strip():
                    try:
                        lines = manual_data.strip().split('\n')
                        dates = []
                        values = []

                        for line in lines:
                            parts = line.split(',')
                            if len(parts) == 2:
                                dates.append(parts[0].strip())
                                values.append(float(parts[1].strip()))

                        if len(dates) >= 12:
                            ts_data = pd.DataFrame({
                                'value': values
                            }, index=pd.to_datetime(dates))
                            ts_data = ts_data.sort_index()

                            st.session_state.ts_data = ts_data
                            st.session_state.data_loaded = True
                            st.session_state.models_trained = False
                            st.success("✅ Данные успешно загружены!")
                        else:
                            st.error("Необходимо минимум 12 записей")
                    except Exception as e:
                        st.error(f"Ошибка при обработке данных: {str(e)}")
                else:
                    st.warning("Введите данные")

        # Forecasting parameters
        if st.session_state.data_loaded:
            st.markdown("---")
            st.subheader("Параметры прогнозирования")

            forecast_months = st.slider(
                "Горизонт прогноза (месяцы):",
                min_value=1,
                max_value=3,
                value=1,
                help="Количество месяцев для прогнозирования"
            )

            st.session_state.forecast_months = forecast_months

    # Main content area
    if not st.session_state.data_loaded:
        # Welcome screen
        st.info("👈 Загрузите данные через боковую панель для начала работы")

        st.markdown("""
        ### Возможности системы:
        - 📊 Загрузка данных из CSV/Excel файлов
        - ✍️ Ручной ввод данных
        - 📈 Визуализация исторических данных и трендов
        - 🤖 Прогнозирование с использованием нескольких моделей:
          - Линейная регрессия
          - ARIMA
          - Экспоненциальное сглаживание
        - 📉 Сравнение точности моделей
        - 🎯 Краткосрочные прогнозы (1-3 месяца)
        """)

    else:
        # Create tabs
        tab1, tab2, tab3 = st.tabs(["📊 Данные", "📈 Визуализация", "🔮 Прогнозирование"])

        ts_data = st.session_state.ts_data

        # Tab 1: Data
        with tab1:
            st.header("Загруженные данные")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Таблица данных")
                st.dataframe(ts_data, use_container_width=True)

            with col2:
                st.subheader("Статистика")
                stats = get_data_statistics(ts_data)

                st.metric("Количество записей", stats['count'])
                st.metric("Период данных",
                         f"{stats['start_date'].strftime('%Y-%m-%d')} - {stats['end_date'].strftime('%Y-%m-%d')}")

                col2_1, col2_2 = st.columns(2)
                with col2_1:
                    st.metric("Минимум", f"{stats['min_value']:.2f}")
                    st.metric("Среднее", f"{stats['mean_value']:.2f}")
                with col2_2:
                    st.metric("Максимум", f"{stats['max_value']:.2f}")
                    st.metric("Медиана", f"{stats['median_value']:.2f}")

                # Frequency detection
                freq = detect_frequency(ts_data)
                st.info(f"Обнаруженная частота данных: **{freq}**")

        # Tab 2: Visualization
        with tab2:
            st.header("Визуализация данных")

            fig = plot_time_series(ts_data)
            st.plotly_chart(fig, use_container_width=True)

            # Additional statistics
            st.subheader("Анализ тренда")
            col1, col2, col3 = st.columns(3)

            with col1:
                # Calculate trend
                x = np.arange(len(ts_data))
                y = ts_data['value'].values
                z = np.polyfit(x, y, 1)
                trend_direction = "📈 Восходящий" if z[0] > 0 else "📉 Нисходящий"
                st.metric("Направление тренда", trend_direction)

            with col2:
                # Volatility
                volatility = ts_data['value'].std() / ts_data['value'].mean() * 100
                st.metric("Волатильность", f"{volatility:.2f}%")

            with col3:
                # Growth rate
                if len(ts_data) > 1:
                    growth = ((ts_data['value'].iloc[-1] - ts_data['value'].iloc[0]) /
                             ts_data['value'].iloc[0] * 100)
                    st.metric("Общий рост", f"{growth:.2f}%")

        # Tab 3: Forecasting
        with tab3:
            st.header("Прогнозирование дохода")

            if st.button("🚀 Обучить модели и создать прогноз", type="primary", use_container_width=True):
                with st.spinner("Обучение моделей..."):
                    try:
                        # Split data
                        train_data, test_data = split_train_test(ts_data, test_size=0.2)

                        # Initialize models
                        models = {
                            'Linear Regression': LinearRegressionModel(),
                            'ARIMA(1,1,1)': ARIMAModel(order=(1, 1, 1)),
                            'Exponential Smoothing': ExponentialSmoothingModel(trend='add')
                        }

                        # Train models and calculate metrics
                        model_results = {}
                        model_predictions = {}

                        for model_name, model in models.items():
                            try:
                                # Fit model
                                model.fit(train_data)

                                # Predict on test set
                                test_pred = model.predict_test(test_data)

                                # Calculate metrics
                                metrics = calculate_all_metrics(
                                    test_data['value'].values,
                                    test_pred
                                )

                                model_results[model_name] = {
                                    'model': model,
                                    'metrics': metrics,
                                    'test_predictions': test_pred
                                }

                            except Exception as e:
                                st.warning(f"Не удалось обучить модель {model_name}: {str(e)}")

                        if model_results:
                            st.session_state.model_results = model_results
                            st.session_state.train_data = train_data
                            st.session_state.test_data = test_data
                            st.session_state.models_trained = True
                            st.success("✅ Модели успешно обучены!")
                        else:
                            st.error("Не удалось обучить ни одну модель")

                    except Exception as e:
                        st.error(f"Ошибка при обучении моделей: {str(e)}")

            # Display results if models are trained
            if st.session_state.models_trained:
                st.markdown("---")

                # Model comparison table
                st.subheader("📊 Сравнение моделей")

                model_results = st.session_state.model_results
                comparison_data = []

                for model_name, result in model_results.items():
                    metrics = result['metrics']
                    comparison_data.append({
                        'Модель': model_name,
                        'MAE': f"{metrics['MAE']:.2f}",
                        'RMSE': f"{metrics['RMSE']:.2f}",
                        'MAPE': f"{metrics['MAPE']:.2f}%"
                    })

                comparison_df = pd.DataFrame(comparison_data)

                # Find best model (lowest MAPE)
                best_model_idx = min(range(len(model_results)),
                                    key=lambda i: list(model_results.values())[i]['metrics']['MAPE'])
                best_model_name = list(model_results.keys())[best_model_idx]

                st.dataframe(comparison_df, use_container_width=True)
                st.success(f"🏆 Лучшая модель: **{best_model_name}** (наименьшая MAPE)")

                # Forecast generation
                st.markdown("---")
                st.subheader("🔮 Прогноз")

                # Model selection
                selected_model = st.selectbox(
                    "Выберите модель для прогнозирования:",
                    list(model_results.keys()),
                    index=best_model_idx
                )

                # Generate forecast
                forecast_months = st.session_state.forecast_months
                model = model_results[selected_model]['model']

                # Calculate forecast steps based on data frequency
                freq = detect_frequency(ts_data)
                if freq == 'daily':
                    forecast_steps = forecast_months * 30
                elif freq == 'weekly':
                    forecast_steps = forecast_months * 4
                else:  # monthly or irregular
                    forecast_steps = forecast_months

                # Generate forecast
                forecast_values = model.predict(forecast_steps)

                # Create forecast dates
                last_date = ts_data.index[-1]
                if freq == 'daily':
                    forecast_dates = pd.date_range(
                        start=last_date + timedelta(days=1),
                        periods=forecast_steps,
                        freq='D'
                    )
                elif freq == 'weekly':
                    forecast_dates = pd.date_range(
                        start=last_date + timedelta(weeks=1),
                        periods=forecast_steps,
                        freq='W'
                    )
                else:
                    forecast_dates = pd.date_range(
                        start=last_date + pd.DateOffset(months=1),
                        periods=forecast_steps,
                        freq='MS'
                    )

                # Plot forecast
                fig_forecast = plot_forecast(
                    ts_data,
                    forecast_dates,
                    forecast_values,
                    selected_model
                )
                st.plotly_chart(fig_forecast, use_container_width=True)

                # Forecast table
                st.subheader("📋 Прогнозные значения")
                forecast_df = pd.DataFrame({
                    'Дата': forecast_dates,
                    'Прогноз дохода': forecast_values
                })
                forecast_df['Прогноз дохода'] = forecast_df['Прогноз дохода'].round(2)
                st.dataframe(forecast_df, use_container_width=True)

                # Summary statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Средний прогноз", f"{forecast_values.mean():.2f}")
                with col2:
                    st.metric("Минимум", f"{forecast_values.min():.2f}")
                with col3:
                    st.metric("Максимум", f"{forecast_values.max():.2f}")

                # Model comparison visualization
                st.markdown("---")
                st.subheader("📊 Сравнение прогнозов всех моделей")

                all_forecasts = {}
                for model_name, result in model_results.items():
                    model_obj = result['model']
                    forecast = model_obj.predict(forecast_steps)
                    all_forecasts[model_name] = forecast

                fig_comparison = plot_model_comparison(
                    ts_data,
                    all_forecasts,
                    forecast_dates
                )
                st.plotly_chart(fig_comparison, use_container_width=True)


if __name__ == "__main__":
    main()
