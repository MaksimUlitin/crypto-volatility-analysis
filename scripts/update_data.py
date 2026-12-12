"""Обновление данных курсового проекта без запуска ноутбука.

Что делает:
1. Дозагружает новые дневные свечи 12 монет из Binance API в SQLite (data/processed/crypto.db,
   таблица daily_prices) через INSERT ... ON CONFLICT DO UPDATE (UPSERT): повторный запуск не создаёт дублей.
2. Перекачивает индекс страха и жадности (alternative.me) и курсы ЦБ РФ в кеш data/raw,
   чтобы ноутбук при следующем запуске взял свежие значения.

Запуск:  python scripts/update_data.py
По расписанию (каждый день в 03:00 UTC), строка для crontab:
    0 3 * * * cd /path/to/crypto-volatility-analysis && .venv/bin/python scripts/update_data.py
"""
import json
import sqlite3
import time
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1]
RAW, PROC = BASE / "data" / "raw", BASE / "data" / "processed"
SYMBOLS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "LTC", "LINK", "AVAX", "DOT", "TRX"]
HEADERS = {"User-Agent": "Mozilla/5.0 (coursework; educational use)"}


def get(url, params=None, as_bytes=False, retries=5):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r.content if as_bytes else r.json()
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"не удалось загрузить {url}")


def upsert_prices(con):
    total = 0
    for s in SYMBOLS:
        last = con.execute("SELECT MAX(date) FROM daily_prices WHERE symbol = ?", (s,)).fetchone()[0]
        start = pd.Timestamp(last) + pd.Timedelta(days=1) if last else pd.Timestamp("2020-01-01")
        rows = []
        while True:
            batch = get("https://data-api.binance.vision/api/v3/klines",
                        {"symbol": f"{s}USDT", "interval": "1d", "startTime": int(start.timestamp() * 1000), "limit": 1000})
            # последняя свеча ещё не закрыта (текущие сутки), её не сохраняем
            closed = [k for k in batch if k[6] < time.time() * 1000]
            rows += [(s, pd.to_datetime(k[0], unit="ms").strftime("%Y-%m-%d"), float(k[1]), float(k[2]), float(k[3]),
                      float(k[4]), float(k[5]), float(k[7]), int(k[8])) for k in closed]
            if len(batch) < 1000:
                break
            start = pd.to_datetime(batch[-1][0], unit="ms") + pd.Timedelta(days=1)
        con.executemany("""
            INSERT INTO daily_prices (symbol, date, open, high, low, close, volume_base, volume_usdt, trades)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, date) DO UPDATE SET
              open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close,
              volume_base=excluded.volume_base, volume_usdt=excluded.volume_usdt, trades=excluded.trades
        """, rows)
        total += len(rows)
        print(f"{s}: +{len(rows)} дней")
    con.commit()
    return total


def refresh_cache():
    fng = get("https://api.alternative.me/fng/", {"limit": 0, "format": "json"})
    (RAW / "fear_greed.json").write_text(json.dumps(fng), encoding="utf-8")
    d1 = "01/01/2020"
    d2 = pd.Timestamp.today().strftime("%d/%m/%Y")
    for code, iso in {"R01235": "USD", "R01239": "EUR", "R01375": "CNY"}.items():
        (RAW / f"cbr_{iso}.xml").write_bytes(get(
            f"https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1={d1}&date_req2={d2}&VAL_NM_RQ={code}", as_bytes=True))
    (RAW / "cbr_metals.xml").write_bytes(get(
        f"https://www.cbr.ru/scripts/xml_metall.asp?date_req1={d1}&date_req2={d2}", as_bytes=True))
    print("Кеш Fear & Greed и ЦБ РФ обновлён")


if __name__ == "__main__":
    db = PROC / "crypto.db"
    if not db.exists():
        raise SystemExit("База не найдена: сначала выполните ноутбук crypto_volatility.ipynb")
    with sqlite3.connect(db) as con:
        n = upsert_prices(con)
    print(f"Всего добавлено или обновлено строк: {n}")
    refresh_cache()
