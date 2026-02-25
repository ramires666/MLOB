import psycopg2
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import os
from dotenv import load_dotenv

load_dotenv()

DB_HOST = os.getenv('DB_HOST', '127.0.0.1')
DB_PORT = os.getenv('DB_PORT', '54320')
DB_NAME = os.getenv('DB_NAME', 'hedge')
DB_USER = os.getenv('DB_USER', 'hedge_quant')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'hEdG3_Qu4nT_2026!xK9m')

def get_db_connection():
    """Создает соединение с базой данных PostgreSQL."""
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )

def fetch_orderbook_depth(symbol: str, start_time: str, end_time: str) -> pd.DataFrame:
    """
    Загружает данные глубины стакана за указанный период.
    """
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading orderbook_depth_30s for {symbol} from {start_time} to {end_time}...")
    
    query = """
        SELECT time, percentage, depth, notional 
        FROM orderbook_depth_30s 
        WHERE symbol=%s AND time >= %s AND time < %s
        ORDER BY time ASC;
    """
    
    conn = get_db_connection()
    try:
        # Используем pandas для удобства чтения в DataFrame
        df = pd.read_sql_query(query, conn, params=(symbol, start_time, end_time))
        
        if df.empty:
            print("Warning: No orderbook data found for the given period.")
            return df
            
        # Убедимся, что time - это datetime с таймзоной (UTC)
        df['time'] = pd.to_datetime(df['time'], utc=True)
        
        # Пивотируем (Pivot) данные, чтобы одна строка соответствовала одному моменту времени.
        # Структура стакана (Ladder) станет столбцами: depth_minus_5.0, depth_plus_5.0 и т.д.
        # Так как уровни могут слегка "плыть", округлим percentage до 1 знака.
        df['percentage'] = df['percentage'].round(1)
        
        # Создаем pivot table для depth и notional
        df_pivot_depth = df.pivot(index='time', columns='percentage', values='depth')
        df_pivot_depth.columns = [f"depth_vol_{pct}" for pct in df_pivot_depth.columns]
        
        df_pivot_notional = df.pivot(index='time', columns='percentage', values='notional')
        df_pivot_notional.columns = [f"depth_notional_{pct}" for pct in df_pivot_notional.columns]
        
        # Объединяем оба пивота
        df_final = pd.concat([df_pivot_depth, df_pivot_notional], axis=1)
        
        # Заполняем NaN нулями (если на каком-то уровне нет объема)
        df_final = df_final.fillna(0)
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Loaded {len(df_final)} LOB snapshots.")
        return df_final

    finally:
        conn.close()

def fetch_agg_trades(symbol: str, start_time: str, end_time: str) -> pd.DataFrame:
    """
    Загружает агрегированные сделки за указанный период.
    """
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading agg_trades for {symbol} from {start_time} to {end_time}...")
    
    query = """
        SELECT time, price, quantity, is_buyer_maker 
        FROM agg_trades 
        WHERE symbol=%s AND time >= %s AND time < %s
        ORDER BY time ASC;
    """
    
    conn = get_db_connection()
    try:
        df = pd.read_sql_query(query, conn, params=(symbol, start_time, end_time))
        
        if df.empty:
            print("Warning: No agg_trades data found for the given period.")
            return df
            
        # Убедимся, что time - это datetime (для сделок это субсекундная точность)
        df['time'] = pd.to_datetime(df['time'], utc=True)
        
        # Индексируем по времени
        df.set_index('time', inplace=True)
        
        # Добавляем direction: is_buyer_maker=True означает, что maker был покупателем -> сделка по Bid (SELL)
        # В Binance и многих других: is_buyer_maker = True -> Market Sell; = False -> Market Buy
        df['direction'] = np.where(df['is_buyer_maker'], -1, 1) # -1 sell, 1 buy
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Loaded {len(df)} trades.")
        return df

    finally:
        conn.close()

if __name__ == "__main__":
    # Тест загрузчика на 1 часе данных
    symbol = 'BTCUSDT'
    start = '2026-01-02 00:00:00+00:00'
    end = '2026-01-02 01:00:00+00:00'
    
    # 1. Загрузка стакана
    df_lob = fetch_orderbook_depth(symbol, start, end)
    print("\nLOB Shape:", df_lob.shape)
    if not df_lob.empty: print(df_lob.head(2))
    
    # 2. Загрузка сделок
    df_trades = fetch_agg_trades(symbol, start, end)
    print("\nTrades Shape:", df_trades.shape)
    if not df_trades.empty: print(df_trades.head(2))
