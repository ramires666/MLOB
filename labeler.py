import pandas as pd
import numpy as np

def generate_labels(df_features: pd.DataFrame, df_trades: pd.DataFrame, 
                   momentum_window_min=15, future_horizon_min=15) -> pd.DataFrame:
    """
    Генерирует псевдо-разметку (trading labels) для оценки найденных аномалий.
    Это необходимо для бэктеста: если ML выявит выброс (аномалию), 
    будет ли вход в контр-позицию прибыльным?
    
    Args:
        df_features: Датафрейм с признаками, индекс = time (шаг 30s).
        df_trades: Сырые сделки; нужны для получения 'Close' цены.
        momentum_window_min: Окно для расчета направления тренда (momentum) в минутах.
        future_horizon_min: Горизонт для расчета будущей доходности в минутах.
    """
    print("Generating trade labels...")
    df_labelled = df_features.copy()
    
    # 1. Извлечение Close (последней цены сделки в 30s окне)
    df_trades = df_trades.sort_index()
    # Округляем вверх до 30s, чтобы найти последнюю цену внутри каждого интервала
    df_trades['interval_30s'] = df_trades.index.ceil('30s')
    
    # Берем последнюю цену
    close_prices = df_trades.groupby('interval_30s')['price'].last()
    
    # Джойним цены к фичам (forward fill для окон, где не было сделок)
    df_labelled['close'] = df_labelled.index.map(close_prices)
    df_labelled['close'] = df_labelled['close'].ffill()
    # Базовое заполнение backward, если в начале были пропуски
    df_labelled['close'] = df_labelled['close'].bfill()
    
    # 2. Расчет Momentum (направление тренда)
    # 1 период = 30 секунд.
    mom_periods = int(momentum_window_min * 2) 
    # Momentum = Percentage change over the window
    df_labelled['momentum'] = df_labelled['close'].pct_change(periods=mom_periods).fillna(0)
    
    # 3. Расчет Future Return (что будет с ценой через horizon минут)
    fut_periods = int(future_horizon_min * 2)
    # Фьючерсный ретурн: (Price(T+H) - Price(T)) / Price(T)
    # (Отрицательный shift, т.к. "заглядываем в будущее" для разметки)
    df_labelled['future_return'] = df_labelled['close'].shift(-fut_periods) / df_labelled['close'] - 1.0
    
    # 4. Классификация "успешности" сигнала (Label)
    # Статья использует Mean-reversion стратегию: если обнаружен выброс,
    # мы идем против Momentum.
    # Значит, если momentum > 0 (рост), мы шортим -> прибыльным исходом будет будущий return < 0.
    # Если momentum < 0 (падение), мы лонгуем -> прибыльный исход: return > 0.
    
    # Создаем бинарную разметку "Is Profitable Counter-Trend Trade?"
    # (Это не подается в обучающую выборку ML, нужно только для оценки!)
    conditions = [
        (df_labelled['momentum'] > 0) & (df_labelled['future_return'] < 0), # Short profit
        (df_labelled['momentum'] < 0) & (df_labelled['future_return'] > 0)  # Long profit
    ]
    df_labelled['profitable_reversion'] = np.select(conditions, [1, 1], default=0)
    
    # Аналогично сделаем continuous metric - PnL от возврата к среднему
    # profit_pnl = future_return * -1 (если long/short выбирается по momentum)
    # -np.sign(momentum)
    df_labelled['reversion_pnl'] = df_labelled['future_return'] * (-np.sign(df_labelled['momentum']))
    
    # В самом конце (для последних строк) future_return будет NaN, заполним 0
    df_labelled = df_labelled.fillna({'future_return': 0, 'reversion_pnl': 0})
    
    return df_labelled

if __name__ == "__main__":
    from data_loader import fetch_orderbook_depth, fetch_agg_trades
    from feature_builder import build_features
    
    symbol = 'BTCUSDT'
    start = '2026-01-02 00:00:00+00:00'
    end = '2026-01-02 04:00:00+00:00' # Возьмем 4 часа для проверки shift(15m)
    
    df_lob = fetch_orderbook_depth(symbol, start, end)
    df_trades = fetch_agg_trades(symbol, start, end)
    
    if not df_lob.empty and not df_trades.empty:
        df_feats = build_features(df_lob, df_trades)
        df_labels = generate_labels(df_feats, df_trades)
        
        print("\nLabels Head:")
        print(df_labels[['close', 'momentum', 'future_return', 'reversion_pnl', 'profitable_reversion']].head(mom_periods_plus=40))
        print("\nLabels shape:", df_labels.shape)
