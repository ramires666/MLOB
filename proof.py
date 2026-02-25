import psycopg2
import json

def proof():
    conn = psycopg2.connect(
        host='127.0.0.1', port='54320', dbname='hedge', user='hedge_quant', password='hEdG3_Qu4nT_2026!xK9m'
    )
    cur = conn.cursor()
    
    report = []
    
    # Check 1: Real Orderbook Depth 30s levels
    cur.execute("""
        SELECT time, percentage, depth, notional 
        FROM orderbook_depth_30s 
        WHERE symbol='BTCUSDT' 
        ORDER BY time DESC, percentage ASC 
        LIMIT 20;
    """)
    report.append({"type": "depth_sample", "data": [str(r) for r in cur.fetchall()]})

    # Check 2: Real Agg Trades
    cur.execute("""
        SELECT time, price, quantity 
        FROM agg_trades 
        WHERE symbol='BTCUSDT' 
        ORDER BY time DESC 
        LIMIT 10;
    """)
    report.append({"type": "trades_sample", "data": [str(r) for r in cur.fetchall()]})
            
    # Check 3: Estimates
    cur.execute("SELECT reltuples::bigint FROM pg_class WHERE relname='orderbook_depth_30s';")
    depth_est = cur.fetchone()[0]
    cur.execute("SELECT reltuples::bigint FROM pg_class WHERE relname='agg_trades';")
    trades_est = cur.fetchone()[0]
    
    report.append({"type": "estimates", "depth": depth_est, "trades": trades_est})

    with open('final_proof.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4)

if __name__ == "__main__":
    proof()
 Broadway
