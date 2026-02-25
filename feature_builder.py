import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

def build_features(df_lob: pd.DataFrame, df_trades: pd.DataFrame) -> pd.DataFrame:
    """
    Создает признаки (features) для обнаружения аномалий, 
    синхронизируя 30-секундные снапшоты стакана с миллисекундными сделками.
    
    Для realtime ready дизайна: признаки в момент времени T 
    вычисляются только на основе данных из интервала (T-30s, T].
    """
    print("Building features...")
    # Копируем структуру LOB как основу, куда будем джойнить агрегаты trades
    df_features = df_lob.copy()
    
    # 1. Агрегация Trades
    # Нам нужно агрегировать trades для каждого timestamp в df_lob.
    # df_lob индекс: TimeStamp, шаг 30s. Например T1, T2.
    # В df_trades мы берем сделки, где time > T_prev и time <= T
    
    # Подготавливаем Series для новых фичей
    vol_30s = pd.Series(index=df_lob.index, dtype=float)
    avg_arr_time = pd.Series(index=df_lob.index, dtype=float)
    max_gap_time = pd.Series(index=df_lob.index, dtype=float)
    immed_volat = pd.Series(index=df_lob.index, dtype=float)
    amihud_liq = pd.Series(index=df_lob.index, dtype=float)
    
    # Сортируем сделки по времени (они уже должны быть отсортированы)
    df_trades = df_trades.sort_index()

    # Быстрый способ агрегации (pandas asof или группировка). 
    # Так как df_lob содержит точные 30s метки, мы можем округлить время в df_trades до 30s ВПЕРЕД 
    # (Ceiling), чтобы сделка попала в следующий снапшот.
    # time.ceil('30s')
    df_trades['interval_30s'] = df_trades.index.ceil('30s')
    
    # Вычисляем Inter-arrival time (ms) для всех сделок
    # Разница в миллисекундах между соседними тиками
    df_trades['time_diff_ms'] = df_trades.index.to_series().diff().dt.total_seconds() * 1000
    df_trades['time_diff_ms'] = df_trades['time_diff_ms'].clip(lower=0)
    
    # Группируем сделки по интервалам
    grouped = df_trades.groupby('interval_30s')
    
    trade_vol = grouped['quantity'].sum()
    trade_std = grouped['price'].std()
    trade_first = grouped['price'].first()
    trade_last = grouped['price'].last()
    
    trade_arr_mean = grouped['time_diff_ms'].mean()
    trade_arr_max = grouped['time_diff_ms'].max()
    
    # Маппинг агрегатов на df_features
    df_features['trade_volume_30s'] = df_features.index.map(trade_vol).fillna(0)
    df_features['immediate_volatility'] = df_features.index.map(trade_std).fillna(0)
    
    df_features['avg_inter_arrival_ms'] = df_features.index.map(trade_arr_mean).fillna(0)
    df_features['max_time_gap_ms'] = df_features.index.map(trade_arr_max).fillna(0)
    
    # Amihud Illiquidity Ratio = |log_return| / volume
    # log_return(30s) = log(price_last / price_first)
    f_price = df_features.index.map(trade_first)
    l_price = df_features.index.map(trade_last)
    
    # Избегаем деления на ноль для цены
    f_price = f_price.replace(0, np.nan)
    log_ret = np.abs(np.log(l_price / f_price))
    
    amihud = log_ret / df_features['trade_volume_30s'].replace(0, np.nan)
    df_features['amihud_illiquidity'] = amihud.fillna(0)
    
    # 2. Фичи LOB (Order Book Imbalance и Ladder Metrics)
    # Находим колонки Depth для Bids (отрицательные percentage) и Asks (положительные)
    vol_cols = [c for c in df_features.columns if c.startswith('depth_vol_')]
    
    bid_cols = [c for c in vol_cols if float(c.split('_')[-1]) < 0]
    ask_cols = [c for c in vol_cols if float(c.split('_')[-1]) > 0]
    
    # Общий объем bids и asks в снапшоте
    total_bids = df_features[bid_cols].sum(axis=1)
    total_asks = df_features[ask_cols].sum(axis=1)
    
    # Imbalance: (B - A) / (B + A)
    df_features['imbalance_ratio'] = (total_bids - total_asks) / (total_bids + total_asks).replace(0, np.nan)
    df_features['imbalance_ratio'] = df_features['imbalance_ratio'].fillna(0)
    
    # Изменения глубины стакана (Delta Depth) -> Liquidity Withdrawal/Artificial Depth
    df_features['total_depth'] = total_bids + total_asks
    df_features['depth_decline_30s'] = df_features['total_depth'].diff().fillna(0)
    
    # Важные метрики объема по первым уровням ("внутренний спред")
    # Берем +/- 1%
    if 'depth_vol_-1.0' in df_features.columns and 'depth_vol_1.0' in df_features.columns:
        df_features['inner_imbalance_1pct'] = (df_features['depth_vol_-1.0'] - df_features['depth_vol_1.0']) / \
                                            (df_features['depth_vol_-1.0'] + df_features['depth_vol_1.0']).replace(0, np.nan)
        df_features['inner_imbalance_1pct'] = df_features['inner_imbalance_1pct'].fillna(0)
        
    print(f"Built {len(df_features.columns)} features.")
    
    # Удалим сырые колонки с notional (оставим vol_ и созданные агрегаты)
    cols_to_drop = [c for c in df_features.columns if c.startswith('depth_notional_')]
    df_features = df_features.drop(columns=cols_to_drop)
    
    # Dropna: удаляет самую первую строку, если там diff() создал NaN
    return df_features.dropna()

if __name__ == "__main__":
    from data_loader import fetch_orderbook_depth, fetch_agg_trades
    
    symbol = 'BTCUSDT'
    start = '2026-01-02 00:00:00+00:00'
    end = '2026-01-02 01:00:00+00:00'
    
    # Загружаем
    df_lob = fetch_orderbook_depth(symbol, start, end)
    df_trades = fetch_agg_trades(symbol, start, end)
    
    # Строим фичи
    if not df_lob.empty and not df_trades.empty:
        df_feats = build_features(df_lob, df_trades)
        print("Features Head:\n", df_feats[['trade_volume_30s', 'avg_inter_arrival_ms', 'imbalance_ratio', 'amihud_illiquidity']].head())
        print("Features shape:", df_feats.shape)
        
        # Сохраним тест
        df_feats.to_parquet("features_test.parquet")
        print("Saved to features_test.parquet")
