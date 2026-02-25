import psycopg2
import pandas as pd
import numpy as np
import os
from datetime import datetime, timezone
import warnings
from dotenv import load_dotenv

# Игнорируем предупреждения pandas относительно SQLAlchemy, так как мы 
# намеренно используем "чистый" psycopg2 для снижения оверхеда.
warnings.filterwarnings('ignore', category=UserWarning)

# Загружаем переменные окружения, где хранятся доступы к базе данных.
# Это хорошая практика безопасности, чтобы не хардкодить пароли.
load_dotenv()

# ==============================================================================
# КОНФИГУРАЦИЯ БАЗЫ ДАННЫХ И ПУТЕЙ
# ==============================================================================
DB_HOST = os.getenv('DB_HOST', '127.0.0.1')
DB_PORT = os.getenv('DB_PORT', '54320')
DB_NAME = os.getenv('DB_NAME', 'hedge')
DB_USER = os.getenv('DB_USER', 'hedge_quant')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'hEdG3_Qu4nT_2026!xK9m')

# Указываем папку для временных файлов (кэш в формате Parquet), 
# чтобы корень проекта оставался чистым, как просил пользователь.
TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'temp_data')
os.makedirs(TEMP_DIR, exist_ok=True)

def get_db_connection():
    """
    Устанавливает и возвращает объект соединения с PostgreSQL.
    Функция инкапсулирует логику подключения, чтобы ее можно было
    переиспользовать в различных функциях загрузки.
    """
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )

def _get_cache_path(table_name: str, symbol: str, start_time: str, end_time: str) -> str:
    """
    Хелпер для генерации уникального имени файла кэша Parquet.
    Имя файла формируется из названия таблицы, символа и временного отрезка.
    Заменяет двоеточия и пробелы в датах для совместимости с файловой системой Windows.
    """
    safe_start = start_time.replace(':', '').replace(' ', 'T').replace('+', 'Z')
    safe_end = end_time.replace(':', '').replace(' ', 'T').replace('+', 'Z')
    filename = f"{table_name}_{symbol}_{safe_start}_{safe_end}.parquet"
    return os.path.join(TEMP_DIR, filename)

def fetch_orderbook_depth(symbol: str, start_time: str, end_time: str) -> pd.DataFrame:
    """
    Загружает данные об уровнях стакана (limit order book depth) за указанный период.
    
    ОСНОВНАЯ ЛОГИКА:
    1. Сначала проверяется наличие закэшированного Parquet-файла для данного запроса.
       Если файл есть, данные грузятся мгновенно из него (пропускаем базу данных).
    2. Если кэша нет, выполняется тяжелый SQL запрос к PostgreSQL.
    3. Полученные данные преобразуются из "длинного" формата (где каждый уровень стакана 
       лежит в новой строке) в "широкий" формат (Pivot table).
    4. Строки группируются по меткам времени, а столбцы становятся глубиной на 
       определенных процентах от Mid Price (например, depth_vol_5.0, depth_vol_-2.0).
    5. Результат сохраняется в Parquet для будущих мгновенных загрузок!
    """
    cache_path = _get_cache_path('orderbook_depth_30s', symbol, start_time, end_time)
    
    # --------------------------------------------------------------------------
    # ШАГ 1: ПОПЫТКА ЧТЕНИЯ ИЗ КЭША (PARQUET)
    # --------------------------------------------------------------------------
    if os.path.exists(cache_path):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] CACHE HIT! Loading {symbol} LOB from: {cache_path}")
        return pd.read_parquet(cache_path)
        
    print(f"[{datetime.now().strftime('%H:%M:%S')}] CACHE MISS. Loading orderbook_depth_30s from DB (PostgreSQL)...")
    
    # --------------------------------------------------------------------------
    # ШАГ 2: ВЫПОЛНЕНИЕ SQL ЗАПРОСА
    # --------------------------------------------------------------------------
    query = """
        SELECT time, percentage, depth, notional 
        FROM orderbook_depth_30s 
        WHERE symbol=%s AND time >= %s AND time < %s
        ORDER BY time ASC;
    """
    
    conn = get_db_connection()
    try:
        # Читаем SQL напрямую в DataFrame для максимальной скорости интеграции
        df = pd.read_sql_query(query, conn, params=(symbol, start_time, end_time))
        
        if df.empty:
            print("Warning: No orderbook data found in the database for the given period.")
            return df
            
        # ----------------------------------------------------------------------
        # ШАГ 3: ПРЕПРОЦЕССИНГ И PIVOTING ДАННЫХ
        # ----------------------------------------------------------------------
        # Конвертация строки в объект datetime с осведомленностью о часовых поясах (UTC)
        df['time'] = pd.to_datetime(df['time'], utc=True)
        
        # Округляем процентные уровни стакана до 1 знака. Это нужно, чтобы 
        # избавиться от мусорных хвостов (например, 1.0000001 -> 1.0) и 
        # нормально сгруппировать стакан по уровням.
        df['percentage'] = df['percentage'].round(1)
        
        # Разворачиваем (pivot) столбец depth. В результате индекс = время (time), 
        # столбцы = уровни percentage, значения = объем depth на уровне.
        df_pivot_depth = df.pivot(index='time', columns='percentage', values='depth')
        # Переименуем колонки для читаемости (добавим префикс)
        df_pivot_depth.columns = [f"depth_vol_{pct}" for pct in df_pivot_depth.columns]
        
        # Разворачиваем (pivot) столбец notional аналогичным образом
        df_pivot_notional = df.pivot(index='time', columns='percentage', values='notional')
        df_pivot_notional.columns = [f"depth_notional_{pct}" for pct in df_pivot_notional.columns]
        
        # Объединяем depth и notional в единый датафрейм (горизонтальное слияние axis=1)
        df_final = pd.concat([df_pivot_depth, df_pivot_notional], axis=1)
        
        # Если стакан неполный (например, нет уровня -5%), pivot поставит NaN.
        # Заменяем все NaN нулями, так как отсутствие плотности значит нулевой объем.
        df_final = df_final.fillna(0)
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Loaded and pivoted {len(df_final)} LOB snapshots.")
        
        # ----------------------------------------------------------------------
        # ШАГ 4: КЭШИРОВАНИЕ РЕЗУЛЬТАТА В PARQUET
        # ----------------------------------------------------------------------
        df_final.to_parquet(cache_path)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Data cached successfully to: {cache_path}")
        
        return df_final

    finally:
        # Всегда закрываем соединение, чтобы не плодить зомби-процессы в СУБД
        conn.close()

def fetch_agg_trades(symbol: str, start_time: str, end_time: str) -> pd.DataFrame:
    """
    Загружает миллисекундные/микросекундные агрегированные сделки за указанный период.
    Внедрено кэширование в Parquet для мгновенного доступа при повторных запусках (на этапе бэктеста/ГридСерча).
    """
    cache_path = _get_cache_path('agg_trades', symbol, start_time, end_time)
    
    if os.path.exists(cache_path):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] CACHE HIT! Loading {symbol} Trades from: {cache_path}")
        return pd.read_parquet(cache_path)
        
    print(f"[{datetime.now().strftime('%H:%M:%S')}] CACHE MISS. Loading agg_trades from DB (PostgreSQL)...")
    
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
            print("Warning: No agg_trades data found in the database for the given period.")
            return df
            
        # Устанавливаем принудительный UTC таймзон
        df['time'] = pd.to_datetime(df['time'], utc=True)
        # Устанавливаем индекс по метке времени сделки
        df.set_index('time', inplace=True)
        
        # Определение направления сделки (Buy / Sell)
        # Флаг is_buyer_maker = True означает, что маркетмейкер выступил в роли покупателя.
        # Значит, рыночный игрок (тэйкер) продал -> Рыночная продажа (SELL).
        # direction: -1 = sell (Ask hit), 1 = buy (Bid hit)
        df['direction'] = np.where(df['is_buyer_maker'], -1, 1)
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Loaded {len(df)} trades.")
        
        # Сохранение обработанных сделок в кэш Parquet
        df.to_parquet(cache_path)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Data cached successfully to: {cache_path}")
        
        return df

    finally:
        conn.close()

if __name__ == "__main__":
    # Локальный блок тестирования модуля. Сработает только при прямом запуске.
    symbol = 'BTCUSDT'
    start = '2026-01-02 00:00:00+00:00'
    end = '2026-01-02 01:00:00+00:00'
    
    print("--- FIRST RUN (DB Hits) ---")
    df_lob1 = fetch_orderbook_depth(symbol, start, end)
    df_trades1 = fetch_agg_trades(symbol, start, end)
    
    print("\n--- SECOND RUN (Cache Hits expected) ---")
    df_lob2 = fetch_orderbook_depth(symbol, start, end)
    df_trades2 = fetch_agg_trades(symbol, start, end)
