import psycopg2
import json

def explore_new():
    conn = psycopg2.connect(
        host='127.0.0.1',
        port='54320',
        dbname='hedge',
        user='hedge_quant',
        password='hEdG3_Qu4nT_2026!xK9m'
    )
    cur = conn.cursor()
    
    tables = [
        'orderbook_depth_30s', 
        'agg_trades', 
        'ml_model_metrics', 
        'funding_rates_8h', 
        'trading_signals_labels',
        'pairs_metadata'
    ]
    
    report = {}
    
    for table in tables:
        cur.execute(f"SELECT column_name, data_type FROM information_schema.columns WHERE table_name='{table}' ORDER BY ordinal_position;")
        cols = cur.fetchall()
        report[table] = {'columns': cols}
        
        # Check if symbol column exists
        cur.execute(f"SELECT column_name FROM information_schema.columns WHERE table_name='{table}' AND column_name='symbol';")
        has_symbol = cur.fetchone()
        
        if has_symbol:
            # Check time column name
            time_col = None
            for c in ['time', 'timestamp', 'created_at']:
                cur.execute(f"SELECT column_name FROM information_schema.columns WHERE table_name='{table}' AND column_name='{c}';")
                if cur.fetchone():
                    time_col = c
                    break
            
            if time_col:
                try:
                    cur.execute(f"SELECT MIN({time_col}), MAX({time_col}), COUNT(*) FROM {table} WHERE symbol='BTCUSDT';")
                    res = cur.fetchone()
                    report[table]['btc_stats'] = {
                        'min': str(res[0]),
                        'max': str(res[1]),
                        'count': res[2]
                    }
                except:
                    conn.rollback()
                    report[table]['btc_stats'] = "Error querying stats"
        
        # Get one row example
        try:
            cur.execute(f"SELECT * FROM {table} LIMIT 1;")
            report[table]['example_row'] = str(cur.fetchone())
        except:
            conn.rollback()
    
    with open('explore_missed_tables.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4)

if __name__ == "__main__":
    explore_new()
