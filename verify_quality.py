import psycopg2
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta

def verify():
    conn = psycopg2.connect(
        host='127.0.0.1',
        port='54320',
        dbname='hedge',
        user='hedge_quant',
        password='hEdG3_Qu4nT_2026!xK9m'
    )
    
    report = {}

    # 1. Orderbook Depth 30s Check
    print("Checking orderbook_depth_30s...")
    query = """
    SELECT time, bids, asks 
    FROM orderbook_depth_30s 
    WHERE symbol='BTCUSDT' 
    ORDER BY time ASC;
    """
    df_depth = pd.read_sql(query, conn)
    
    if not df_depth.empty:
        min_t = df_depth['time'].min()
        max_t = df_depth['time'].max()
        count = len(df_depth)
        
        # Expected count for 30s interval
        total_seconds = (max_t - min_t).total_seconds()
        expected_count = int(total_seconds / 30) + 1
        completeness = (count / expected_count) * 100 if expected_count > 0 else 0
        
        # Sanity check: bid < ask
        sanity_errors = 0
        for idx, row in df_depth.head(100).iterrows():
            if row['bids'] and row['asks']:
                # bids/asks are usually jsonb lists of [price, size]
                best_bid = float(row['bids'][0][0])
                best_ask = float(row['asks'][0][0])
                if best_bid >= best_ask:
                    sanity_errors += 1
        
        report['orderbook_depth_30s'] = {
            'min_time': str(min_t),
            'max_time': str(max_t),
            'actual_count': count,
            'expected_count': expected_count,
            'completeness_pct': round(completeness, 2),
            'sanity_check_top_100': "Passed" if sanity_errors == 0 else f"Failed ({sanity_errors} errors)",
            'rows_sample': df_depth.head(3).to_dict(orient='records')
        }
    else:
        report['orderbook_depth_30s'] = "No data found for BTCUSDT"

    # 2. Agg Trades Check
    print("Checking agg_trades...")
    query = """
    SELECT MIN(time) as min_t, MAX(time) as max_t, COUNT(*) as cnt, SUM(quantity) as total_vol
    FROM agg_trades 
    WHERE symbol='BTCUSDT';
    """
    cur = conn.cursor()
    cur.execute(query)
    res = cur.fetchone()
    
    if res and res[2] > 0:
        report['agg_trades'] = {
            'min_time': str(res[0]),
            'max_time': str(res[1]),
            'count': res[2],
            'total_quantity': float(res[3])
        }
        
        # Check a sample of recent trades
        cur.execute("SELECT * FROM agg_trades WHERE symbol='BTCUSDT' LIMIT 5;")
        report['agg_trades_sample'] = [str(r) for r in cur.fetchall()]
    else:
        report['agg_trades'] = "No data found for BTCUSDT"

    # 3. Macro 1m Check (for completeness comparison)
    print("Checking macro_aligned_1m...")
    cur.execute("SELECT MIN(time), MAX(time), COUNT(*) FROM macro_aligned_1m WHERE symbol='BTCUSDT';")
    m_res = cur.fetchone()
    report['macro_aligned_1m'] = {
        'min_time': str(m_res[0]),
        'max_time': str(m_res[1]),
        'count': m_res[2]
    }

    with open('data_quality_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4, default=str)
    
    print("Report generated: data_quality_report.json")

if __name__ == "__main__":
    verify()
