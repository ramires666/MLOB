import psycopg2
import json

def explore_btc():
    conn = psycopg2.connect(
        host='127.0.0.1',
        port='54320',
        dbname='hedge',
        user='hedge_quant',
        password='hEdG3_Qu4nT_2026!xK9m'
    )
    cur = conn.cursor()
    
    results = {}
    
    tables = ['klines_1m', 'macro_aligned_1m']
    
    for table in tables:
        cur.execute(f"SELECT MIN(time), MAX(time), COUNT(*) FROM {table} WHERE symbol='BTCUSDT';")
        res = cur.fetchone()
        results[table] = {
            'min_time': str(res[0]),
            'max_time': str(res[1]),
            'count': res[2]
        }
    
    with open('btc_stats.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    explore_btc()
