import pandas as pd
import numpy as np
from numba import njit
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# ВЫСОКОПРОИЗВОДИТЕЛЬНЫЕ ФУНКЦИИ NUMBA (JIT КОМПИЛЯЦИЯ)
# ==============================================================================
# Numba njit (No Python mode) превращает эти Python функции в
# высокооптимизированный машинный C-код. Это дает ускорение до 100x
# при работе с большими массивами numpy, особенно при циклах.
# Мы применяем Numba для ресурсоемких агрегаций, которые Pandas делает медленно
# (например, расчет сложных метрик внутри интервалов времени).

@njit
def calc_inter_arrival_metrics_numba(trade_timestamps_ms, interval_indices):
    """
    Рассчитывает метрики времени между сделками (Inter-arrival time)
    внутри каждого 30-секундного окна с использованием сверхбыстрого 
    компилируемого кода (Numba).
    
    Аргументы:
    trade_timestamps_ms: NumPy массив (float64), содержащий время сделок в миллисекундах от эпохи.
    interval_indices: NumPy массив (int64), указывающий к какому "главному" интервалу 
                      (снапшоту стакана) относится каждая сделка. Например, 
                      сделки 0,1,2 принадлежат интервалу 0.
                      
    Возвращает:
    Кортеж из двух NumPy массивов (mean_gap, max_gap), где каждый
    элемент соответствует метрикам внутри конкретного интервала.
    """
    # Найдем количество уникальных интервалов вывода (размер LOB-датасета)
    # Предполагаем, что interval_indices отсортированы и идут от 0 до N
    num_intervals = np.max(interval_indices) + 1
    
    # Инициализируем выходные массивы нулями
    mean_gaps = np.zeros(num_intervals, dtype=np.float64)
    max_gaps = np.zeros(num_intervals, dtype=np.float64)
    
    # Вспомогательные переменные для итерации по сделкам одного окна
    current_interval = interval_indices[0]
    # Начинаем с первой сделки в интервале
    start_idx = 0
    
    # Проходим по всем сделкам один раз (O(N) сложность - молниеносно)
    for i in range(1, len(trade_timestamps_ms) + 1):
        # Если интервал сменился или мы дошли до конца массива
        if i == len(trade_timestamps_ms) or interval_indices[i] != current_interval:
            
            # Получаем все сделки внутри текущего интервала [start_idx, i)
            # Количество сделок в окне:
            n_trades = i - start_idx
            
            # Если сделка всего одна (или ноль), gap = 0 по умолчанию (mean_gaps уже 0)
            if n_trades > 1:
                # Массив временных меток текущего окна
                window_ts = trade_timestamps_ms[start_idx:i]
                
                # Считаем разницу во времени между соседними сделками (gaps)
                # diff = ts[k] - ts[k-1]
                gaps = window_ts[1:] - window_ts[:-1]
                
                # Записываем агрегированные результаты для интервала
                mean_gaps[current_interval] = np.mean(gaps)
                max_gaps[current_interval] = np.max(gaps)
            
            # Обновляем счетчики для следующего окна
            if i < len(trade_timestamps_ms):
                current_interval = interval_indices[i]
                start_idx = i
                
    return mean_gaps, max_gaps

# ==============================================================================
# ГЛАВНЫЙ МОДУЛЬ FEATURE ENGINEERING
# ==============================================================================

def build_features(df_lob: pd.DataFrame, df_trades: pd.DataFrame) -> pd.DataFrame:
    """
    Генерирует признаки (features) для Machine Learning модели обнаружения аномалий (LOB Outliers), 
    описанных в статье Letteri et al. (2025). ПРИМЕНЕНЫ ВЕКТОРИЗАЦИЯ PANDAS И NUMBA JIT.
    
    ИНСТРУКЦИЯ ПО REAL-TIME (NO LOOK-AHEAD BIAS):
    Каждая строка результирующего признака для момента времени T создается
    ИСКЛЮЧИТЕЛЬНО на основе данных стакана в момент T и сделок, произошедших ДО момента T 
    (в интервале (T-30s, T]). Модель "не заглядывает" в будущее. Подходит для Live-торговли.
    """
    print("🚀 [Feature Builder] Starting fast feature engineering...")
    
    # --------------------------------------------------------------------------
    # 1. ПОДГОТОВКА И БАЗОВЫЕ КОПИИ
    # --------------------------------------------------------------------------
    # Копируем структуру LOB (индексы - это моменты времени 30s снапшотов)
    df_features = df_lob.copy()
    
    # Сортируем сделки в хронологическом порядке для корректной агрегации
    df_trades = df_trades.sort_index()

    # Быстрый способ маппинга: находим для каждой сделки "ее" 30-секундный снапшот LOB.
    # Метод `.ceil('30s')` округляет время сделки вперед до ближайших 30 секунд.
    # Пример: Сделка в 12:00:15 -> попадает в окно 12:00:30 (interval_30s)
    df_trades['interval_30s'] = df_trades.index.ceil('30s')
    
    # --------------------------------------------------------------------------
    # 2. РАСЧЕТ ИСТИННЫХ ВРЕМЕННЫХ ЗАТРАТ С ПОМОЩЬЮ NUMBA (Temporal Outliers)
    # --------------------------------------------------------------------------
    # Для максимального ускорения извлекаем сырые данные в Numpy массивы,
    # так как Numba работает именно с ними.
    
    # 2.1 Подготавливаем массив меток, чтобы Numba поняла, какие сделки 
    #     соответствуют какому индексу LOB dataframe.
    # df_features.index.get_indexer(...) быстро находит целочисленные индексы окон.
    lob_indices = df_features.index.get_indexer(df_trades['interval_30s'])
    
    # Отфильтруем сделки, которые "вывалились" за границы LOB датафрейма 
    # (индекс = -1 означает, что такого окна нет в df_features)
    valid_mask = lob_indices >= 0
    df_trades_valid = df_trades.iloc[valid_mask]
    lob_indices_valid = lob_indices[valid_mask]
    
    # Преобразуем datetime индекс сделок в миллисекунды (float64) для Numba
    trade_ts_ms = df_trades_valid.index.view(np.int64).astype(np.float64) / 1e6
    
    # Запускаем сверхбыстрый Numba-код! C-level execution.
    mean_gaps, max_gaps = calc_inter_arrival_metrics_numba(trade_ts_ms, lob_indices_valid)
    
    # Назначаем полученные массивы прямо в колонки pandas
    df_features['avg_inter_arrival_ms'] = mean_gaps
    df_features['max_time_gap_ms'] = max_gaps

    # --------------------------------------------------------------------------
    # 3. АГРЕГАЦИЯ ОБЪЕМОВ И ВОЛАТИЛЬНОСТИ PANDAS ВЕКТОРИЗАЦИЕЙ (Volume & Volatility)
    # --------------------------------------------------------------------------
    # Группируем отфильтрованные легитимные сделки по 30с окнам
    grouped = df_trades_valid.groupby('interval_30s')
    
    # Суммарный объем сделок (Volume Spike)
    trade_vol = grouped['quantity'].sum()
    # Стандартное отклонение цены (Immediate Volatility)
    trade_std = grouped['price'].std()
    
    # Векторизованный маппинг агрегатов прямо в фичи
    df_features['trade_volume_30s'] = df_features.index.map(trade_vol).fillna(0)
    df_features['immediate_volatility'] = df_features.index.map(trade_std).fillna(0)
    
    # --------------------------------------------------------------------------
    # 4. РАСЧЕТ ИНДЕКСА АМИХУДА (Amihud Illiquidity Index)
    # --------------------------------------------------------------------------
    # Индекс Амихуда показывает, как сильно сделки влияют на цену. 
    # Формула: |Log(Price_Last / Price_First)| / Volume
    
    trade_first = grouped['price'].first()
    trade_last  = grouped['price'].last()
    
    f_price = df_features.index.map(trade_first).replace(0, np.nan)
    l_price = df_features.index.map(trade_last)
    
    # Вычисление абсолютного логарифмического дохода (формула непрерывного начисления)
    log_ret = np.abs(np.log(l_price / f_price))
    
    # Делим на объем. Если объем 0, заменяем на NaN, а затем на 0.
    amihud = log_ret / df_features['trade_volume_30s'].replace(0, np.nan)
    df_features['amihud_illiquidity'] = amihud.fillna(0)
    
    # --------------------------------------------------------------------------
    # 5. МЕТРИКИ СТАКАНА И ЛИКВИДНОСТИ (LOB Mictrostructure / Ladder Depth)
    # --------------------------------------------------------------------------
    
    # Находим все колонки объемов стакана (сгенерированные pivot в data_loader)
    vol_cols = [c for c in df_features.columns if c.startswith('depth_vol_')]
    
    # Определяем "столбцы покупателей" (Bid - отрицательный percentage)
    bid_cols = [c for c in vol_cols if float(c.split('_')[-1]) < 0]
    # Определяем "столбцы продавцов" (Ask - положительный percentage)
    ask_cols = [c for c in vol_cols if float(c.split('_')[-1]) > 0]
    
    # Общая плотность (глубина) бидов и асков
    total_bids = df_features[bid_cols].sum(axis=1)
    total_asks = df_features[ask_cols].sum(axis=1)
    
    # Imbalance Ratio: Индикатор дисбаланса сил. 
    # Ближе к 1 = прессинг покупателей, ближе к -1 = прессинг продавцов
    df_features['imbalance_ratio'] = (total_bids - total_asks) / (total_bids + total_asks).replace(0, np.nan)
    df_features['imbalance_ratio'] = df_features['imbalance_ratio'].fillna(0)
    
    # Depth Decline (Ликвидный Шок / Внезапный отзыв заявок)
    # Считаем разницу суммарного объема стакана между текущим и прошлым снапшотом
    df_features['total_depth'] = total_bids + total_asks
    df_features['depth_decline_30s'] = df_features['total_depth'].diff().fillna(0)
    
    # Inner Spread Imbalance (Ближний бой - уровень +/- 1%)
    # Если в стакане присутствует уровень 1%, вычисляем локальный микро-имбаланс
    if 'depth_vol_-1.0' in df_features.columns and 'depth_vol_1.0' in df_features.columns:
        df_features['inner_imbalance_1pct'] = (df_features['depth_vol_-1.0'] - df_features['depth_vol_1.0']) / \
                                            (df_features['depth_vol_-1.0'] + df_features['depth_vol_1.0']).replace(0, np.nan)
        df_features['inner_imbalance_1pct'] = df_features['inner_imbalance_1pct'].fillna(0)
        
    print(f"✅ [Feature Builder] Successfully built {len(df_features.columns)} high-quality features.")
    
    # --------------------------------------------------------------------------
    # 6. ЧИСТКА МУСОРА
    # --------------------------------------------------------------------------
    # Удаляем сырые колонки `notional` (стоимость в USDT), оставляем только `vol` (в BTC),
    # чтобы избежать мультиколлинеарности (сильной корреляции) признаков в ML-моделях.
    cols_to_drop = [c for c in df_features.columns if c.startswith('depth_notional_')]
    df_features = df_features.drop(columns=cols_to_drop)
    
    # Метод diff() в Depth Decline создает 1 NaN значение в самой первой строке.
    # Дропаем все NaN для чистой тренировки.
    return df_features.dropna()

if __name__ == "__main__":
    # Локальный блок тестирования
    import sys
    import os
    # Добавляем корень проекта в путь, чтобы импорты из соседних папок работали
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from data_pipeline.data_loader import fetch_orderbook_depth, fetch_agg_trades
    
    symbol = 'BTCUSDT'
    start = '2026-01-02 00:00:00+00:00'
    end = '2026-01-02 01:00:00+00:00'
    
    df_lob = fetch_orderbook_depth(symbol, start, end)
    df_trades = fetch_agg_trades(symbol, start, end)
    
    if not df_lob.empty and not df_trades.empty:
        df_feats = build_features(df_lob, df_trades)
        print("\nFeatures Head:")
        print(df_feats[['trade_volume_30s', 'avg_inter_arrival_ms', 'imbalance_ratio', 'amihud_illiquidity', 'depth_decline_30s']].head())
        print("Features shape:", df_feats.shape)
