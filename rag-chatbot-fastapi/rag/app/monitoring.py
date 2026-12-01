"""Token usage + cost tracking in SQLite."""
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


class UsageTracker:
    def __init__(self, db_path: str, pricing_file: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        p = Path(pricing_file)
        self.pricing = json.loads(p.read_text()) if p.exists() else {"default": {"input": 0, "output": 0}}
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS usage(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, day TEXT, request_id TEXT, model TEXT,
                input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, latency_ms REAL,
                groundedness REAL, flagged INTEGER)""")

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price = self.pricing.get(model, self.pricing.get("default", {"input": 0, "output": 0}))
        return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000

    def record(self, request_id, model, input_tokens, output_tokens, latency_ms,
               groundedness=None, flagged=False) -> float:
        cost = self.cost(model, input_tokens, output_tokens)
        now = time.time()
        day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO usage(ts,day,request_id,model,input_tokens,output_tokens,cost_usd,"
                      "latency_ms,groundedness,flagged) VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (now, day, request_id, model, input_tokens, output_tokens, cost, latency_ms,
                       groundedness, int(flagged)))
        return cost

    def today_cost(self) -> float:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._conn() as c:
            return c.execute("SELECT COALESCE(SUM(cost_usd),0) FROM usage WHERE day=?", (day,)).fetchone()[0]

    def summary(self) -> dict:
        with self._conn() as c:
            t = c.execute("SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0),"
                          "COALESCE(SUM(cost_usd),0), COALESCE(AVG(latency_ms),0), COALESCE(SUM(flagged),0),"
                          "AVG(groundedness) FROM usage").fetchone()
            daily = c.execute("SELECT day, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_usd) "
                              "FROM usage GROUP BY day ORDER BY day DESC LIMIT 14").fetchall()
        n = t[0]
        return {
            "requests": n,
            "input_tokens": t[1],
            "output_tokens": t[2],
            "total_cost_usd": round(t[3], 6),
            "avg_cost_per_request_usd": round(t[3] / n, 6) if n else 0,
            "avg_latency_ms": round(t[4], 1),
            "flagged_responses": t[5],
            "avg_groundedness": round(t[6], 3) if t[6] is not None else None,
            "daily": [{"day": d, "requests": r, "input_tokens": i, "output_tokens": o,
                       "cost_usd": round(c_, 6)} for d, r, i, o, c_ in daily],
        }
