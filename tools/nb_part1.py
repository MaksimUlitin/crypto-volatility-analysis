# %% [markdown]
# # Анализ данных криптовалютного рынка для обнаружения волатильных паттернов и корреляций
#
# **Курсовой проект по дисциплине «Технологии обработки больших данных»**
# Выполнил: Улитин Максим, группа ИД24-1. Научный руководитель: Рычаго М.Е.
#
# Ноутбук построен по этапам CRISP-DM. Каждый этап начинается с пояснения, что и зачем делается, и заканчивается выводом.
#
# | Этап CRISP-DM | Разделы ноутбука |
# |---|---|
# | 1. Понимание бизнеса (Business Understanding) | 1. Цели, объект, предмет, гипотеза |
# | 2. Понимание данных (Data Understanding) | 2. Загрузка и первичный анализ четырёх источников |
# | 3. Подготовка данных (Data Preparation) | 3. Очистка, обработка текста, шкалы, слияние, хранение |
# | 4. Моделирование (Modeling) | 4. Волатильность, корреляции, режимы, кластеризация, ML |
# | 5. Оценка (Evaluation) | 5. Сравнение методов по качеству и времени, проверка гипотезы |
# | 6. Внедрение (Deployment) | 6. Интерактивный дашборд и скрипт обновления данных |
#
# Ноутбук можно перезапустить целиком: сырые данные кешируются в папке `data/raw`. Чтобы скачать их заново, поставьте `REFRESH = True`.

# %% [markdown]
# ### Установка библиотек
#
# В Google Colab почти всё уже установлено, кроме `arch` (модели GARCH) и `vaderSentiment` (тональность новостей). Ячейка ставит их только если их нет, поэтому локально она ничего не делает.

# %%
import importlib.util, subprocess, sys
for pkg, module in [("arch", "arch"), ("vaderSentiment", "vaderSentiment")]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        print("установлен", pkg)

# %%
import os, io, re, csv, json, time, sqlite3, warnings
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from lxml import etree as LET

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

# Если ноутбук открыт отдельно от репозитория (например, в Google Colab), рядом нет папки data/raw
# со снимком сырых данных. Тогда клонируем репозиторий и работаем внутри него: так ноутбук проходит
# «Run all» с нуля и даёт те же цифры, что в пояснительной записке.
REPO_URL = "https://github.com/MaksimUlitin/crypto-volatility-analysis.git"
if not (Path.cwd() / "data" / "raw" / "binance_hourly.json").exists():
    repo_dir = Path.cwd() / "crypto-volatility-analysis"
    if not repo_dir.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)])
    os.chdir(repo_dir)
    print("Работаю в", repo_dir)

BASE = Path.cwd()
RAW = BASE / "data" / "raw"
PROC = BASE / "data" / "processed"
FIG = BASE / "figures"
for p in (RAW, PROC, FIG):
    p.mkdir(parents=True, exist_ok=True)

REFRESH = False          # True: скачать все источники заново
START = "2020-01-01"     # начало периода исследования
SEED = 42
HEADERS = {"User-Agent": "Mozilla/5.0 (coursework; educational use)"}
# Зеркало публичных рыночных данных Binance. Основной адрес api.binance.com отвечает HTTP 451
# на запросы из США (там работают серверы Google Colab), а data-api.binance.vision доступен везде.
BINANCE_API = "https://data-api.binance.vision/api/v3"
HOURLY_END = "2026-12-08 14:00"   # конец окна часовых свечей: фиксирован, чтобы результаты воспроизводились

# %% [markdown]
# ### Инструмент для замеров времени
#
# По требованию методички время обработки замеряем средствами стандартной библиотеки, а не магическими командами Jupyter. Использую `time.perf_counter()`: это монотонный таймер с самым высоким разрешением, на него не влияет перевод системных часов. Каждый замер записывается в общий журнал `TIMINGS` с указанием этапа (загрузка, подготовка, слияние, анализ) и метода. В разделе 5 журнал сводится в одну таблицу для сравнения.

# %%
TIMINGS = []

@contextmanager
def timer(stage, method, n_rows=None):
    """Замеряет время блока кода и записывает результат в журнал TIMINGS."""
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    TIMINGS.append({"этап": stage, "метод": method, "сек": round(dt, 4), "строк": n_rows})
    print(f"[{stage}] {method}: {dt:.3f} c")

def get(url, params=None, as_text=False, retries=5):
    """GET-запрос с повторами: открытые API иногда отвечают ошибкой 429/5xx или обрывают соединение."""
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r.text if as_text else r.json()
            last_err = f"HTTP {r.status_code}"
            if r.status_code == 429:         # превышен лимит запросов: ждём дольше
                time.sleep(20 * (attempt + 1))
                continue
        except requests.RequestException as e:
            last_err = e
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Не удалось загрузить {url}: {last_err}")

# %% [markdown]
# ## 1. Понимание бизнеса (Business Understanding)
#
# ### 1.1. Зачем это нужно
#
# Криптовалютный рынок торгуется круглосуточно и без выходных, а дневные колебания цен у крупных монет бывают такими, какие на фондовом рынке случаются раз в несколько лет. Для инвестора, фонда или биржи это прежде всего вопрос риска. Если знать, когда рынок переходит в «нервный» режим и насколько в этот момент монеты движутся вместе, можно вовремя снизить позицию, пересчитать маржинальные требования или перестать полагаться на диверсификацию, которая в кризис перестаёт работать.
#
# **Бизнес-цели:**
# 1. Научиться выделять периоды повышенной волатильности (режимы рынка) по историческим данным.
# 2. Оценить, насколько сильно криптовалюты связаны между собой и как эта связь меняется в спокойные и турбулентные периоды.
# 3. Понять, какие внешние факторы (настроение рынка, фондовый рынок, курсы валют и металлов, новостной фон) сопровождают турбулентные периоды и помогают их предсказать.
#
# **Критерии достижения бизнес-целей:**
# - режимы волатильности выделены не меньше чем тремя способами, и способы сопоставлены между собой;
# - построены матрицы корреляций отдельно для спокойного и турбулентного режима, разница между ними проверена статистически;
# - модель прогноза режима на следующий день обходит наивный прогноз («завтра будет как сегодня») по ROC-AUC на отложенной выборке;
# - результаты собраны в интерактивный дашборд, где гипотезу можно проверить минимум в пяти разрезах.
#
# ### 1.2. Границы исследования, объект и предмет
#
# - **Объект исследования:** рынок криптовалют, представленный двенадцатью ликвидными монетами, которые торгуются в паре с USDT на бирже Binance.
# - **Предмет исследования:** волатильность доходностей этих монет, взаимные корреляции и их связь с внешними факторами.
# - **Период:** с 1 января 2020 года по последнюю дату, за которую есть новостные данные (в 2025 году). Внутридневной анализ сделан по часовым данным за последний год.
# - **Гранулярность:** одна строка объединённого набора описывает один торговый день (дата UTC) одной монеты.
# - **Чего в работе нет:** торговой стратегии и прогноза самой цены. Прогнозируем только режим волатильности, это более устойчивая задача.
#
# ### 1.3. Аналитическая гипотеза
#
# **Основная гипотеза H.** Волатильность криптовалютного рынка имеет выраженные режимы. В турбулентные периоды монеты движутся заметно синхроннее, чем в спокойные, а наступление турбулентного периода можно распознать заранее по рыночным, макроэкономическим и новостным факторам лучше, чем только по прошлой волатильности.
#
# Чтобы гипотезу можно было опровергнуть, разбиваю её на четыре проверяемых утверждения (паспорт гипотезы):
#
# | № | Утверждение | Как проверяем | Когда считаем опровергнутым |
# |---|---|---|---|
# | H1 | Волатильность кластеризуется: за бурным днём чаще идёт бурный | автокорреляция квадратов доходностей, тест Льюнга-Бокса, тест ARCH-LM, GARCH(1,1) | p-value > 0,05 для большинства монет |
# | H2 | В турбулентном режиме средняя корреляция между монетами выше, чем в спокойном | матрицы Пирсона и Спирмена по режимам, z-преобразование Фишера, перестановочный тест | разница незначима или отрицательна |
# | H3 | Турбулентные периоды связаны с внешними факторами: страхом на рынке, падением фондового рынка, ростом VIX, новостным фоном | корреляции, сравнение средних по режимам, важность признаков | связи нет ни с одним фактором |
# | H4 | Добавление внешних факторов улучшает прогноз режима на завтра | логистическая регрессия, случайный лес, градиентный бустинг против наивной модели, ROC-AUC на хронологически отложенной выборке | AUC с факторами не выше AUC модели только на прошлой волатильности |
#
# Независимая переменная (фактор): внешние показатели и новостной фон. Зависимая (исход): реализованная волатильность и режим рынка на следующий день. Контрольные переменные: монета, день недели, прошлая волатильность.

# %% [markdown]
# ## 2. Понимание данных (Data Understanding)
#
# Методичка требует как минимум четыре вида источников. Я подобрал их так, чтобы они описывали и сам объект (цены монет), и факторы влияния (макроэкономика, настроение рынка, новости).
#
# | № | Вид источника | Источник | Что описывает | Роль в гипотезе |
# |---|---|---|---|---|
# | 1 | Реляционный (CSV → SQLite) | CryptoDataDownload, дневные свечи Binance | цены OHLC, объёмы и число сделок 12 монет | объект исследования |
# | 2 | Иерархический XML | Банк России: курсы валют и учётные цены драгоценных металлов | USD, EUR, CNY к рублю; золото, серебро, платина, палладий | макрофакторы |
# | 3 | API с JSON | Binance (часовые свечи), CoinGecko (рыночные метаданные), Alternative.me (индекс страха и жадности), Yahoo Finance (S&P 500, Nasdaq, VIX, индекс доллара, золото) | настроение рынка, фондовый рынок, свойства монет | факторы влияния и измерения |
# | 4 | Неструктурированный текст | Корпус новостей CoinDesk/CryptoCompare 2020–2025 (Hugging Face) | заголовки и тексты новостей с датой, источником и тегами | новостной фон |
#
# Список монет выбран так, чтобы в нём были разные типы активов: «цифровое золото» (BTC), платформы смарт-контрактов (ETH, SOL, ADA, AVAX, DOT, TRX), биржевой токен (BNB), платёжные монеты (XRP, LTC), мем-монета (DOGE) и оракул (LINK). Это даёт категориальные измерения для сравнения.

# %%
# Справочник монет: категориальные свойства, которых нет в ценовых данных.
# Составлен вручную по документации проектов и CoinGecko.
ASSETS = pd.DataFrame([
    # symbol, coingecko_id, name, сектор, консенсус, год запуска
    ("BTC",  "bitcoin",       "Bitcoin",   "Цифровое золото",       "PoW", 2009),
    ("ETH",  "ethereum",      "Ethereum",  "Смарт-контракты L1",    "PoS", 2015),
    ("BNB",  "binancecoin",   "BNB",       "Биржевой токен",        "PoSA", 2017),
    ("SOL",  "solana",        "Solana",    "Смарт-контракты L1",    "PoS", 2020),
    ("XRP",  "ripple",        "XRP",       "Платежи",               "Federated", 2012),
    ("ADA",  "cardano",       "Cardano",   "Смарт-контракты L1",    "PoS", 2017),
    ("DOGE", "dogecoin",      "Dogecoin",  "Мем-монеты",            "PoW", 2013),
    ("LTC",  "litecoin",      "Litecoin",  "Платежи",               "PoW", 2011),
    ("LINK", "chainlink",     "Chainlink", "Оракулы / DeFi",        "Token", 2017),
    ("AVAX", "avalanche-2",   "Avalanche", "Смарт-контракты L1",    "PoS", 2020),
    ("DOT",  "polkadot",      "Polkadot",  "Смарт-контракты L1",    "NPoS", 2020),
    ("TRX",  "tron",          "TRON",      "Смарт-контракты L1",    "DPoS", 2017),
], columns=["symbol", "cg_id", "name", "sector", "consensus", "launch_year"])
SYMBOLS = ASSETS["symbol"].tolist()
ASSETS

# %% [markdown]
# ### 2.1. Источник 1. Реляционный набор: дневные котировки (CSV → SQLite)
#
# CryptoDataDownload публикует выгрузки дневных свечей Binance в CSV. Первая строка файла служебная (ссылка на сайт), её пропускаем. Чтобы источник был именно реляционным, после загрузки раскладываю данные в базу SQLite из двух связанных таблиц: справочник `assets` (одна строка на монету) и таблица фактов `daily_prices` (одна строка на монету и день) со связью по `symbol`.
#
# Здесь же сравниваю три способа чтения CSV: модуль `csv` из стандартной библиотеки, `pandas.read_csv` с движком на C и с движком `pyarrow`.

# %%
def download_cdd(sym):
    path = RAW / f"Binance_{sym}USDT_d.csv"
    if REFRESH or not path.exists():
        txt = get(f"https://www.cryptodatadownload.com/cdd/Binance_{sym}USDT_d.csv", as_text=True)
        path.write_text(txt, encoding="utf-8")
        time.sleep(0.5)
    return path

with timer("загрузка", "CSV: скачивание 12 файлов CryptoDataDownload"):
    csv_paths = {s: download_cdd(s) for s in SYMBOLS}

# Способ 1: стандартный модуль csv
with timer("загрузка", "CSV: модуль csv (stdlib)"):
    rows_std = []
    for s, p in csv_paths.items():
        with open(p, encoding="utf-8") as f:
            next(f)                      # служебная строка
            rows_std.extend(csv.DictReader(f))

# Способ 2: pandas, движок C
with timer("загрузка", "CSV: pandas.read_csv (engine=c)"):
    frames = [pd.read_csv(p, skiprows=1) for p in csv_paths.values()]
    prices_raw = pd.concat(frames, ignore_index=True)

# Способ 3: pandas, движок pyarrow
with timer("загрузка", "CSV: pandas.read_csv (engine=pyarrow)"):
    prices_pa = pd.concat([pd.read_csv(p, header=1, engine="pyarrow") for p in csv_paths.values()], ignore_index=True)

print(len(rows_std), len(prices_raw), len(prices_pa))
prices_raw.head()

# %% [markdown]
# Все три способа прочитали одинаковое число строк. Модуль `csv` возвращает строки текста, и каждую колонку потом пришлось бы вручную приводить к числу и дате. `pandas` сразу определяет типы. Дальше работаю с результатом `pandas`.
#
# Колонки объёма называются по-разному у разных монет (`Volume BTC`, `Volume ETH` и т.д.), поэтому привожу их к общему имени `volume_base`. Объём в USDT у всех одинаково называется `Volume USDT`, он и пригодится для сравнения монет между собой.

# %%
def normalize_cdd(df):
    df = df.copy()
    base_cols = [c for c in df.columns if c.startswith("Volume ") and c != "Volume USDT"]
    df["volume_base"] = df[base_cols].bfill(axis=1).iloc[:, 0]
    df = df.rename(columns={"Date": "date", "Symbol": "pair", "Open": "open", "High": "high",
                            "Low": "low", "Close": "close", "Volume USDT": "volume_usdt",
                            "tradecount": "trades"})
    df["symbol"] = df["pair"].str.replace("USDT", "", regex=False)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df[["symbol", "date", "open", "high", "low", "close", "volume_base", "volume_usdt", "trades"]]

prices_raw = normalize_cdd(prices_raw)

# Раскладываем в реляционную базу SQLite: справочник + факты
DB = PROC / "crypto.db"
with timer("загрузка", "SQLite: запись таблиц assets и daily_prices", len(prices_raw)):
    con = sqlite3.connect(DB)
    con.executescript("""
        DROP TABLE IF EXISTS daily_prices;
        DROP TABLE IF EXISTS assets;
        CREATE TABLE assets (
            symbol TEXT PRIMARY KEY, cg_id TEXT, name TEXT, sector TEXT,
            consensus TEXT, launch_year INTEGER);
        CREATE TABLE daily_prices (
            symbol TEXT REFERENCES assets(symbol), date TEXT,
            open REAL, high REAL, low REAL, close REAL,
            volume_base REAL, volume_usdt REAL, trades INTEGER,
            PRIMARY KEY (symbol, date));
    """)
    ASSETS.to_sql("assets", con, if_exists="append", index=False)
    tmp = prices_raw.assign(date=prices_raw["date"].dt.strftime("%Y-%m-%d"))
    tmp.to_sql("daily_prices", con, if_exists="append", index=False)
    con.commit()

# Пример реляционного запроса: соединение факта со справочником
q = """
SELECT a.sector, p.symbol, COUNT(*) AS days, MIN(p.date) AS first_day, MAX(p.date) AS last_day,
       ROUND(AVG(p.volume_usdt)/1e6, 1) AS avg_volume_musd
FROM daily_prices p JOIN assets a USING(symbol)
GROUP BY a.sector, p.symbol ORDER BY avg_volume_musd DESC
"""
pd.read_sql(q, con)

# %% [markdown]
# ### 2.2. Источник 2. Иерархический XML: Банк России
#
# Банк России отдаёт данные в XML через открытые скрипты:
# - `XML_dynamic.asp` возвращает динамику официального курса одной валюты за период (доллар `R01235`, евро `R01239`, юань `R01375`);
# - `xml_metall.asp` возвращает учётные цены драгоценных металлов: код 1 золото, 2 серебро, 3 платина, 4 палладий (рублей за грамм).
#
# Документы в кодировке windows-1251, а числа записаны с запятой. Структура иерархическая: корневой элемент `ValCurs` (или `Metall`) с атрибутами периода, внутри записи `Record` с атрибутами `Date`, `Id`/`Code` и вложенными элементами `Nominal`, `Value`, `VunitRate` (или `Buy`, `Sell`).
#
# Сравниваю три способа разбора XML: `xml.etree.ElementTree` (стандартная библиотека), `lxml` с XPath и `pandas.read_xml`.

# %%
CBR_CURRENCIES = {"R01235": "USD", "R01239": "EUR", "R01375": "CNY"}
METALS = {"1": "Золото", "2": "Серебро", "3": "Платина", "4": "Палладий"}
d1 = pd.Timestamp(START).strftime("%d/%m/%Y")
d2 = pd.Timestamp.today().strftime("%d/%m/%Y")

def download_xml(name, url):
    path = RAW / name
    if REFRESH or not path.exists():
        for attempt in range(5):
            try:
                r = requests.get(url, headers=HEADERS, timeout=120)
                if r.ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        path.write_bytes(r.content)      # сохраняем байты как есть, с исходной кодировкой
    return path

with timer("загрузка", "XML: скачивание ЦБ РФ (3 валюты + металлы)"):
    xml_paths = {code: download_xml(f"cbr_{iso}.xml",
                   f"https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1={d1}&date_req2={d2}&VAL_NM_RQ={code}")
                 for code, iso in CBR_CURRENCIES.items()}
    xml_paths["metals"] = download_xml("cbr_metals.xml",
                   f"https://www.cbr.ru/scripts/xml_metall.asp?date_req1={d1}&date_req2={d2}")

# Как выглядит документ
print(xml_paths["R01235"].read_bytes()[:420].decode("cp1251"))

# %%
def num(s):
    return float(s.replace(",", ".")) if s else np.nan

# Способ 1: ElementTree (stdlib)
with timer("загрузка", "XML: ElementTree (stdlib)"):
    recs = []
    for code, iso in CBR_CURRENCIES.items():
        root = ET.parse(xml_paths[code]).getroot()
        for r in root.findall("Record"):
            recs.append({"date": r.get("Date"), "currency": iso, "cbr_id": r.get("Id"),
                         "nominal": int(r.findtext("Nominal")), "value": num(r.findtext("Value")),
                         "vunit_rate": num(r.findtext("VunitRate"))})
    fx_et = pd.DataFrame(recs)

# Способ 2: lxml + XPath
with timer("загрузка", "XML: lxml + XPath"):
    recs = []
    for code, iso in CBR_CURRENCIES.items():
        tree = LET.parse(str(xml_paths[code]))
        for r in tree.xpath("/ValCurs/Record"):
            recs.append({"date": r.get("Date"), "currency": iso, "cbr_id": r.get("Id"),
                         "nominal": int(r.xpath("string(Nominal)")), "value": num(r.xpath("string(Value)")),
                         "vunit_rate": num(r.xpath("string(VunitRate)"))})
    fx_lxml = pd.DataFrame(recs)

# Способ 3: pandas.read_xml
with timer("загрузка", "XML: pandas.read_xml"):
    parts = []
    for code, iso in CBR_CURRENCIES.items():
        t = pd.read_xml(xml_paths[code], xpath="//Record", encoding="cp1251", dtype=str)
        t["currency"] = iso
        parts.append(t)
    fx_pd = pd.concat(parts, ignore_index=True)

print(len(fx_et), len(fx_lxml), len(fx_pd))
fx_raw = fx_et.copy()
fx_raw.head()

# %%
root = ET.parse(xml_paths["metals"]).getroot()
metals_raw = pd.DataFrame([{"date": r.get("Date"), "code": r.get("Code"), "metal": METALS[r.get("Code")],
                            "buy": num(r.findtext("Buy")), "sell": num(r.findtext("Sell"))}
                           for r in root.findall("Record")])
print(metals_raw.shape)
metals_raw.head(8)

# %% [markdown]
# ### 2.3. Источник 3. API с выдачей JSON
#
# Здесь четыре открытых API, все отдают JSON:
#
# 1. **Alternative.me Fear & Greed Index.** Ежедневный индекс настроения крипторынка от 0 (крайний страх) до 100 (крайняя жадность) с текстовой категорией. С 2018 года, без ключа.
# 2. **Yahoo Finance chart API.** Дневные котировки внешних рынков: S&P 500 (`^GSPC`), Nasdaq (`^IXIC`), индекс страха фондового рынка VIX (`^VIX`), индекс доллара (`DX-Y.NYB`), золото (`GC=F`). Ответ вложенный: `chart → result[0] → timestamp` и `indicators → quote[0] → open/high/low/close/volume`.
# 3. **CoinGecko.** Текущие рыночные метаданные монет: капитализация, ранг, предложение монет, исторический максимум, а из карточки монеты список категорий и алгоритм хеширования. Это вложенные объекты, их разворачиваю через `json_normalize`.
# 4. **Binance REST API.** Часовые свечи за год (с 08.12.2025 по 08.12.2026), чтобы посмотреть внутридневные паттерны (в какие часы рынок самый нервный). Ответ приходит массивом массивов, а за один запрос API отдаёт не больше 1000 свечей, так что приходится листать страницы.

# %%
def cached_json(name, fetch):
    path = RAW / name
    if REFRESH or not path.exists():
        path.write_text(json.dumps(fetch()), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))

with timer("загрузка", "JSON: Fear & Greed (alternative.me)"):
    fng_json = cached_json("fear_greed.json", lambda: get("https://api.alternative.me/fng/", {"limit": 0, "format": "json"}))
print(json.dumps(fng_json["data"][:2], ensure_ascii=False, indent=1))

fng_raw = pd.DataFrame(fng_json["data"])
fng_raw.head()

# %%
YAHOO = {"^GSPC": "SP500", "^IXIC": "NASDAQ", "^VIX": "VIX", "DX-Y.NYB": "DXY", "GC=F": "GOLD"}
p1 = int(pd.Timestamp(START).timestamp())
p2 = int(time.time())

def fetch_yahoo(tk):
    return get(f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(tk)}",
               {"period1": p1, "period2": p2, "interval": "1d"})

with timer("загрузка", "JSON: Yahoo Finance (5 индикаторов)"):
    yahoo_json = {name: cached_json(f"yahoo_{name}.json", lambda tk=tk: fetch_yahoo(tk)) for tk, name in YAHOO.items()}

# Разбор вложенной структуры: chart -> result[0] -> indicators -> quote[0]
def parse_yahoo(name, js):
    res = js["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    meta = res["meta"]
    return pd.DataFrame({"date": pd.to_datetime(res["timestamp"], unit="s").normalize(),
                         "ticker": meta["symbol"], "indicator": name,
                         "instrument_type": meta.get("instrumentType"), "exchange": meta.get("exchangeName"),
                         "currency": meta.get("currency"),
                         "open": q["open"], "high": q["high"], "low": q["low"],
                         "close": q["close"], "volume": q["volume"]})

macro_raw = pd.concat([parse_yahoo(n, js) for n, js in yahoo_json.items()], ignore_index=True)
print(macro_raw.shape)
macro_raw.groupby("indicator").head(1)

# %%
def fetch_cg_markets():
    return get("https://api.coingecko.com/api/v3/coins/markets",
               {"vs_currency": "usd", "ids": ",".join(ASSETS.cg_id), "price_change_percentage": "7d,30d,1y"})

def fetch_cg_details():
    out = {}
    for cid in ASSETS.cg_id:
        out[cid] = get(f"https://api.coingecko.com/api/v3/coins/{cid}",
                       {"localization": "false", "tickers": "false", "market_data": "false",
                        "community_data": "false", "developer_data": "false"})
        time.sleep(6)                    # бесплатный тариф CoinGecko строго ограничивает частоту запросов
    return out

with timer("загрузка", "JSON: CoinGecko markets + 12 карточек монет"):
    cg_markets = cached_json("coingecko_markets.json", fetch_cg_markets)
    cg_details = cached_json("coingecko_details.json", fetch_cg_details)

# Способ 1: ручной обход словарей
with timer("загрузка", "JSON: ручной разбор CoinGecko (dict)"):
    cg_manual = pd.DataFrame([{"cg_id": m["id"], "market_cap": m["market_cap"], "rank": m["market_cap_rank"]}
                              for m in cg_markets])
# Способ 2: pandas.json_normalize
with timer("загрузка", "JSON: pandas.json_normalize CoinGecko"):
    cg_raw = pd.json_normalize(cg_markets)

details = pd.json_normalize([{"cg_id": k, "categories": v.get("categories", []),
                              "hashing_algorithm": v.get("hashing_algorithm"),
                              "genesis_date": v.get("genesis_date"),
                              "country_origin": v.get("country_origin"),
                              "sentiment_votes_up_percentage": v.get("sentiment_votes_up_percentage"),
                              "watchlist_portfolio_users": v.get("watchlist_portfolio_users")}
                             for k, v in cg_details.items()])
cg_raw = cg_raw.rename(columns={"id": "cg_id"}).merge(details, on="cg_id", how="left")
cg_raw[["cg_id", "symbol", "market_cap_rank", "market_cap", "total_volume", "circulating_supply",
        "ath", "ath_change_percentage", "hashing_algorithm", "categories"]]

# %%
def fetch_binance_hourly(sym, days=365):
    end = int(pd.Timestamp(HOURLY_END, tz="UTC").timestamp() * 1000)
    start = end - days * 24 * 3600 * 1000
    rows = []
    while start < end:
        batch = get(f"{BINANCE_API}/klines",
                    {"symbol": f"{sym}USDT", "interval": "1h", "startTime": start, "limit": 1000})
        if not batch:
            break
        rows.extend(batch)
        start = batch[-1][0] + 3600 * 1000
        time.sleep(0.2)
    return rows

with timer("загрузка", "JSON: Binance klines 1h, 12 монет x 365 дней"):
    hourly_json = cached_json("binance_hourly.json", lambda: {s: fetch_binance_hourly(s) for s in SYMBOLS})

print("Пример свечи (массив без названий полей):", hourly_json["BTC"][0])
KL_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
           "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
hourly_raw = pd.concat([pd.DataFrame(v, columns=KL_COLS).assign(symbol=s) for s, v in hourly_json.items()],
                       ignore_index=True)
print(hourly_raw.shape)
hourly_raw.head(3)

# %% [markdown]
# ### 2.4. Источник 4. Неструктурированный текст: новости
#
# Новостные API (CryptoCompare, CoinDesk Data) теперь требуют ключ, а Reddit закрыл анонимный доступ. Поэтому беру готовый открытый корпус новостей на Hugging Face: `maryamfakhari/crypto-news-coindesk-2020-2025`. Это выгрузка новостной ленты CryptoCompare/CoinDesk, около 240 МБ. У каждой новости есть дата публикации, заголовок, полный текст, источник, теги, категории (в том числе тикеры монет) и голоса читателей.
#
# Файл большой, поэтому для сравнения читаю его двумя способами: целиком через `pandas` и потоково, кусками по 50 тысяч строк, оставляя только нужные колонки. Потоковое чтение не требует держать весь файл в памяти, так обычно и работают с данными, которые не помещаются в оперативную память.

# %%
NEWS_PATH = RAW / "coindesk_news_2020_2025.csv"
if REFRESH or not NEWS_PATH.exists():
    url = "https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025/resolve/main/coindesk-crypto-news-2020-2025.csv"
    with requests.get(url, headers=HEADERS, stream=True, timeout=600) as r, open(NEWS_PATH, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
print(f"Размер файла: {NEWS_PATH.stat().st_size / 2**20:.0f} МБ")

NEWS_COLS = ["id", "published_on", "title", "body", "tags", "categories", "source", "upvotes", "downvotes"]

with timer("загрузка", "Текст: pandas.read_csv целиком"):
    news_full = pd.read_csv(NEWS_PATH)

with timer("загрузка", "Текст: чтение кусками по 50 тыс. строк (usecols)"):
    news_raw = pd.concat(pd.read_csv(NEWS_PATH, usecols=NEWS_COLS, chunksize=50_000), ignore_index=True)

mem_full = news_full.memory_usage(deep=True).sum() / 2**20
mem_part = news_raw.memory_usage(deep=True).sum() / 2**20
print(f"Строк: {len(news_raw):,}. Память: весь файл {mem_full:.0f} МБ, только нужные колонки {mem_part:.0f} МБ")
del news_full
news_raw.head(3)
