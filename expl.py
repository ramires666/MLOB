import psycopg2

def explore():
    conn = psycopg2.connect(
        host='127.0.0.1',
        port='54320',
        dbname='hedge',
        user='hedge_quant',
        password='hEdG3_Qu4nT_2026!xK9m'
    )
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public';")
    tables = cur.fetchall()
    
    with open('explore_db.txt', 'w', encoding='utf-8') as f:
        f.write("Tables in DB:\n")
        f.flush()
        for (table,) in tables:
            f.write(f"- {table}\n")
            cur.execute(f"SELECT column_name, data_type FROM information_schema.columns WHERE table_schema='public' AND table_name='{table}';")
            cols = cur.fetchall()
            for c_name, d_type in cols:
                f.write(f"  * {c_name} ({d_type})\n")
            
            # Estimate rows efficiently instead of COUNT(*)
            cur.execute(f"SELECT reltuples::bigint AS estimate FROM pg_class WHERE relname='{table}';")
            count_est = cur.fetchone()
            if count_est:
                f.write(f"  Estimated Count: {count_est[0]}\n")
            
            # Limits
            try:
                cur.execute(f"SELECT * FROM \"{table}\" LIMIT 1;")
                row = cur.fetchone()
                f.write(f"  First row: {row}\n")
            except Exception as e:
                conn.rollback()
                f.write(f"  Error reading row: {e}\n")
            f.flush()

if __name__ == "__main__":
    explore()
