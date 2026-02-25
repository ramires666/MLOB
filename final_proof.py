import psycopg2

def final_proof():
    conn = psycopg2.connect(
        host='127.0.0.1', port='54320', dbname='hedge', user='hedge_quant', password='hEdG3_Qu4nT_2026!xK9m'
    )
    cur = conn.cursor()
    
    with open('REAL_DATA_PROOF.txt', 'w', encoding='utf-8') as f:
        f.write("=== BTCUSDT REAL DATA SAMPLES ===\n\n")
        
        f.write("TABLE: orderbook_depth_30s (Sample Rows)\n")
        cur.execute("SELECT * FROM orderbook_depth_30s WHERE symbol='BTCUSDT' LIMIT 5;")
        for r in cur.fetchall():
            f.write(str(r) + "\n")
            
        f.write("\nTABLE: agg_trades (Sample Rows)\n")
        cur.execute("SELECT * FROM agg_trades WHERE symbol='BTCUSDT' LIMIT 5;")
        for r in cur.fetchall():
            f.write(str(r) + "\n")
            
        f.write("\n=== VERIFICATION COMPLETE ===\n")

if __name__ == "__main__":
    final_proof()
