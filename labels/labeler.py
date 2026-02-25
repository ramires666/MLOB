import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# МОДУЛЬ ГЕНЕРАЦИИ РАЗМЕТКИ (TRADE LABELS)
# ==============================================================================
# Внимание: Эта разметка (y_true) НЕ подается на вход Unsupervised ML моделям 
# (EC, CBLOF, SVM) во время обучения! Модели ищут аномалии (выбросы) "в слепую".
#
# Цель этого модуля: создать метрики будущей доходности (Future Return) для 
# БЭКТЕСТИРОВАНИЯ. Когда ML-модель говорит "Тут аномалия!", мы проверяем 
# по этой разметке: "А принесла бы контр-трендовая сделка прибыль?".
#
# ПОЛНОСТЬЮ ВЕКТОРИЗОВАННЫЙ R-СТАЙЛ ПАНДАС КОД ДЛЯ ПРОИЗВОДИТЕЛЬНОСТИ.
# ==============================================================================

def generate_labels(df_features: pd.DataFrame, df_trades: pd.DataFrame, 
                   momentum_window_min=15, future_horizon_min=15) -> pd.DataFrame:
    """
    Генерирует псевдо-разметку (trading labels) для оценки найденных аномалий.
    
    Аргументы:
        df_features: DataFrame с признаками, где индекс = время снапшота (шаг 30s).
        df_trades: Сырые сделки (из БД). Нужны для получения точной последней 
                   торгуемой цены ('price') в моменте.
        momentum_window_min: Окно в прошлом для определения рыночного 
                             тренда/моментума (в минутах).
        future_horizon_min: Окно в будущем для расчета, какой профит мы бы 
                            забрали от сделки (в минутах).
                            
    Возвращает:
        DataFrame, обогащенный колонками 'momentum', 'future_return', 'reversion_pnl'
    """
    print(f"🎯 [Labeler] Generating trade labels (Mom={momentum_window_min}m, Horiz={future_horizon_min}m)...")
    df_labelled = df_features.copy()
    
    # --------------------------------------------------------------------------
    # 1. СИНХРОНИЗАЦИЯ ЦЕН И СТАКАНА
    # --------------------------------------------------------------------------
    # Нам нужна точная цена (Close) на момент каждого LOB-снапшота (интервал 30с).
    # Сделки не всегда происходят строго каждые 30с, поэтому используем pandas rounding.
    df_trades = df_trades.sort_index()
    # Смещение сделки в ближайшее окно 30с (как в feature builder)
    df_trades['interval_30s'] = df_trades.index.ceil('30s')
    
    # Группируем сделки по 30с и берем последнюю проторгованную цену
    close_prices = df_trades.groupby('interval_30s')['price'].last()
    
    # Джойним цены к основной таблице признаков.
    # Метод .map(close_prices) подтягивает цену для каждого времени из df_features.index.
    df_labelled['close'] = df_labelled.index.map(close_prices)
    
    # Если в каком-то 30-секундном окне не было торгов, цена будет NaN.
    # В реальности цена просто не изменилась. Делаем Forward Fill (ffill), 
    # чтобы продлить предыдущую проторгованную цену вперед.
    df_labelled['close'] = df_labelled['close'].ffill()
    # На всякий случай делаем Backward Fill (bfill) для самого начала массива.
    df_labelled['close'] = df_labelled['close'].bfill()
    
    # --------------------------------------------------------------------------
    # 2. РАСЧЕТ ПРОШЛОГО МОМЕНТУМА (Price Momentum)
    # --------------------------------------------------------------------------
    # Мы торгуем стратегий "Возврат к среднему" (Mean-Reversion) при аномалиях.
    # Нам нужно знать, куда шел тренд ДО аномалии.
    
    # 1 период в df_labelled равен 30 секундам.
    # Следовательно, 15 минут = 15 * 2 = 30 периодов.
    mom_periods = int(momentum_window_min * 2) 
    
    # Моментум = Процентное изменение цены от точки (T - window) до точки T
    # Используем метод pct_change(), это работает быстрее цикла.
    df_labelled['momentum'] = df_labelled['close'].pct_change(periods=mom_periods).fillna(0)
    
    # --------------------------------------------------------------------------
    # 3. РАСЧЕТ БУДУЩЕЙ ДОХОДНОСТИ (Future Return / Look-Ahead PnL)
    # --------------------------------------------------------------------------
    # ВЕЛИКОЕ ПРЕДВИДЕНИЕ! ТОЛЬКО ДЛЯ АНАЛИЗА МОДЕЛИ, НЕ ДЛЯ ОБУЧЕНИЯ.
    # Что будет с ценой через future_horizon_min минут от текущего момента T?
    
    fut_periods = int(future_horizon_min * 2)
    # Фьючерсный ретурн = ( Price(T + horizon) - Price(T) ) / Price(T)
    # Используем shift(-fut_periods), отрицательный сдвиг тянет данные из будущего.
    df_labelled['future_return'] = df_labelled['close'].shift(-fut_periods) / df_labelled['close'] - 1.0
    
    # В самом конце списка (последние часы загруженного куска) мы не знаем будущего.
    # Заменяем образовавшиеся NaN нулями.
    df_labelled['future_return'] = df_labelled['future_return'].fillna(0)
    
    # --------------------------------------------------------------------------
    # 4. РАСЧЕТ ПРИБЫЛИ ПО КОНТР-ТРЕНДУ (Reversion PnL)
    # --------------------------------------------------------------------------
    # Логика статьи (Trading Rule):
    # - Если LOB аномален и рынок до этого рос (momentum > 0) -> Открываем SHORT.
    # - Если LOB аномален и рынок до этого падал (momentum < 0) -> Открываем LONG.
    
    # Значит, если мы стоим в Шорт (направление -1), то мы заработаем, 
    # если цена упадет (future_return < 0). PnL = future_return * -1.
    # Если стоим в Лонг (направление +1), то мы заработаем, 
    # если цена вырастет (future_return > 0). PnL = future_return * +1.
    
    # Векторизованный подсчет PnL одним действием:
    # np.sign(momentum) возвращает 1 (если рост), -1 (если падение), 0 (если флэт).
    df_labelled['reversion_pnl'] = df_labelled['future_return'] * (-np.sign(df_labelled['momentum']))
    
    # Вывод: 'reversion_pnl' > 0 означает УСПЕШНУЮ контр-трендовую сделку.
    
    print(f"✅ [Labeler] Added labels to {len(df_labelled)} snapshots.")
    
    return df_labelled

if __name__ == "__main__":
    # Локальный скрипт тестирования генерации разметки
    import sys
    import os
    # Путь для импорта модулей из соседних директорий
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from data_pipeline.data_loader import fetch_orderbook_depth, fetch_agg_trades
    from features.feature_builder import build_features
    
    symbol = 'BTCUSDT'
    # Берем минимум 1 час, чтобы 15-минутные моментум/будущее смогли рассчитаться
    start = '2026-01-02 00:00:00+00:00'
    end   = '2026-01-02 01:00:00+00:00'
    
    df_lob = fetch_orderbook_depth(symbol, start, end)
    df_trades = fetch_agg_trades(symbol, start, end)
    
    if not df_lob.empty and not df_trades.empty:
        df_feats = build_features(df_lob, df_trades)
        df_labels = generate_labels(df_feats, df_trades, momentum_window_min=10, future_horizon_min=10)
        
        # Посмотрим на строку в середине часа, где есть и прошлое (моментум), и будущее
        print("\nLabels Sample (Mid-Hour):")
        mid_idx = len(df_labels) // 2
        print(df_labels[['close', 'momentum', 'future_return', 'reversion_pnl']].iloc[mid_idx:mid_idx+5])
        
        print("\nLabels shape:", df_labels.shape)
