import psycopg2
import json

def deep_check():
    conn = psycopg2.connect(
        host='127.0.0.1',
        port='54320',
        dbname='hedge',
        user='hedge_quant',
        password='hEdG3_Qu4nT_2026!xK9m'
    )
    cur = conn.cursor()
    
    report = {}
    
    # 1. Check orderbook_depth_30s granularity
    print("Checking orderbook_depth_30s granularity...")
    # Get distinct percentages for a single point in time
    cur.execute("""
        SELECT time, COUNT(percentage), array_agg(percentage ORDER BY percentage) as pct_list
        FROM orderbook_depth_30s 
        WHERE symbol='BTCUSDT' 
        GROUP BY time 
        LIMIT 5;
    """)
    rows = cur.fetchall()
    report['depth_granularity_sample'] = [
        {'time': str(r[0]), 'count': r[1], 'percentages': r[2]} for r in rows
    ]
    
    # 2. Check trades frequency
    print("Checking agg_trades frequency...")
    cur.execute("""
        SELECT time, COUNT(*) 
        FROM agg_trades 
        WHERE symbol='BTCUSDT' 
        GROUP BY time 
        ORDER BY time DESC 
        LIMIT 5;
    """)
    report['trades_frequency_sample'] = [
        {'time': str(r[0]), 'count': r[1]} for r in cur.fetchall()
    ]
    
    # 3. Check for specific day completeness (e.g., 2026-01-15)
    print("Checking completeness for 2026-01-15...")
    target_date = '2026-01-15'
    cur.execute(f"SELECT COUNT(DISTINCT time) FROM orderbook_depth_30s WHERE symbol='BTCUSDT' AND time::date = '{target_date}';")
    depth_day_count = cur.fetchone()[0]
    # 24 * 60 * 2 = 2880 (for 30s)
    
    report['completeness_2026_01_15'] = {
        'depth_30s_distinct_timestamps': depth_day_count,
        'expected_timestamps': 2880,
        'missing': 2880 - depth_day_count
    }

    with open('deep_data_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4)

if __name__ == "__main__":
    deep_check()
