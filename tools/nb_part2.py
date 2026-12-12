# %% [markdown]
# ### 2.5. Первичный анализ: объём, пропуски, смысл атрибутов
#
# Для каждого набора смотрю размер, период, пропуски и несколько строк. Затем составляю паспорт атрибутов: физический смысл, тип шкалы и аналитическую роль.
#
# Шкалы определяю по аналитической типологии из лекции (И.В. Волков, А.В. Коробко), а не по типу хранения в pandas. Например, `int64` у числа сделок означает абсолютную шкалу (счёт), а `int64` у года запуска относится к интервальной шкале. Всего восемь типов шкал:
# - **описательная ветвь:** номинальная (ID), контентная (текст, JSON);
# - **смысловая ветвь:** категориальная, дихотомическая, порядковая;
# - **измерительная ветвь:** интервальная, отношений, абсолютная.
#
# Аналитическая роль атрибута в многомерной модели бывает такой: **ключ** (по нему соединяем наборы), **измерение** (по нему группируем и фильтруем), **показатель** (его агрегируем и анализируем) или **контент** (сырьё для извлечения признаков).

# %%
def profile(df, name, date_col=None):
    """Короткий профиль набора: размер, память, период, пропуски, уникальные значения."""
    print(f"=== {name} ===")
    print(f"Строк: {len(df):,}, столбцов: {df.shape[1]}, память: {df.memory_usage(deep=True).sum()/2**20:.1f} МБ")
    if date_col is not None:
        d = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
        print(f"Период: {d.min():%Y-%m-%d} — {d.max():%Y-%m-%d}")
    info = pd.DataFrame({"тип": df.dtypes.astype(str),
                         "пропусков": df.isna().sum(),
                         "доля пропусков, %": (df.isna().mean() * 100).round(2),
                         "уникальных": df.nunique()})
    return info

profile(prices_raw, "Котировки (CSV/SQLite)", "date")

# %%
prices_raw.describe().T.round(3)

# %%
PASSPORT = []
def passport(dataset, rows):
    for attr, scale, role, meaning, importance in rows:
        PASSPORT.append({"набор": dataset, "атрибут": attr, "шкала": scale, "роль": role,
                         "смысл": meaning, "значимость для гипотезы": importance})

passport("Котировки", [
    ("symbol", "Категориальная", "ключ / измерение", "тикер монеты", "разрез по активам, ключ слияния"),
    ("date", "Интервальная", "ключ / измерение", "торговый день (UTC)", "ключ слияния по времени"),
    ("open, high, low, close", "Отношений", "показатель", "цены открытия, максимум, минимум, закрытие в USDT", "основа доходности и волатильности"),
    ("volume_base", "Отношений", "показатель", "объём торгов в монетах", "активность торгов"),
    ("volume_usdt", "Отношений", "показатель", "объём торгов в долларах", "сравнимая между монетами ликвидность"),
    ("trades", "Абсолютная", "показатель", "число сделок за день", "интенсивность торгов"),
])
passport("Справочник монет", [
    ("sector", "Категориальная", "измерение", "сектор рынка", "сравнение групп активов"),
    ("consensus", "Категориальная", "измерение", "алгоритм консенсуса", "сравнение групп активов"),
    ("launch_year", "Интервальная", "измерение", "год запуска сети", "молодые и старые монеты"),
])
pd.DataFrame(PASSPORT)

# %%
profile(fx_raw, "Курсы ЦБ РФ (XML)", "date")

# %%
display(profile(metals_raw, "Металлы ЦБ РФ (XML)", "date"))
passport("Курсы ЦБ (XML)", [
    ("date", "Интервальная", "ключ", "дата установления курса", "ключ слияния"),
    ("currency / cbr_id", "Категориальная / номинальная", "измерение", "валюта и её код в ЦБ", "разрез по валютам"),
    ("nominal", "Абсолютная", "служебный", "номинал (за сколько единиц валюты курс)", "нужен для пересчёта"),
    ("value, vunit_rate", "Отношений", "показатель", "курс в рублях", "фактор: ослабление рубля, бегство в доллар"),
])
passport("Металлы ЦБ (XML)", [
    ("date", "Интервальная", "ключ", "дата", "ключ слияния"),
    ("code / metal", "Категориальная", "измерение", "вид металла", "разрез по металлам"),
    ("buy, sell", "Отношений", "показатель", "учётная цена, руб./г", "фактор: защитные активы"),
])

# %%
display(profile(fng_raw, "Fear & Greed (JSON)"))
display(profile(macro_raw, "Фондовый рынок, Yahoo (JSON)", "date"))
display(profile(cg_raw[["cg_id", "symbol", "market_cap_rank", "market_cap", "total_volume", "circulating_supply",
                        "max_supply", "ath", "ath_change_percentage", "hashing_algorithm"]], "CoinGecko (JSON)"))
profile(hourly_raw, "Binance 1h (JSON)")

# %%
passport("Fear & Greed (JSON)", [
    ("timestamp", "Интервальная", "ключ", "дата (unix-время)", "ключ слияния"),
    ("value", "Порядковая (0–100)", "показатель", "индекс настроения рынка", "фактор: страх и жадность"),
    ("value_classification", "Порядковая", "измерение", "словесная категория индекса", "разрез по настроению"),
])
passport("Yahoo (JSON)", [
    ("date", "Интервальная", "ключ", "торговый день биржи", "ключ слияния"),
    ("indicator / ticker", "Категориальная", "измерение", "S&P 500, Nasdaq, VIX, DXY, золото", "разрез по внешним рынкам"),
    ("instrument_type, exchange, currency", "Категориальная", "измерение", "тип инструмента, биржа, валюта", "описание инструмента"),
    ("open, high, low, close", "Отношений (VIX: порядковая по смыслу)", "показатель", "цены и значения индексов", "фактор: риск-аппетит фондового рынка"),
    ("volume", "Абсолютная", "показатель", "объём торгов", "активность"),
])
passport("CoinGecko (JSON)", [
    ("cg_id, symbol", "Номинальная (ID)", "ключ", "идентификатор монеты", "связь со справочником"),
    ("hashing_algorithm, categories", "Категориальная / контентная", "измерение", "алгоритм и список категорий", "разрез по технологиям"),
    ("market_cap_rank", "Порядковая", "измерение", "место по капитализации", "крупные и мелкие монеты"),
    ("market_cap, total_volume, ath", "Отношений", "показатель", "капитализация, объём, исторический максимум", "размер актива"),
    ("circulating_supply", "Абсолютная", "показатель", "число монет в обращении", "эмиссия"),
])
passport("Binance 1h (JSON)", [
    ("open_time", "Интервальная", "ключ / измерение", "начало часа (мс)", "час суток и день недели"),
    ("symbol", "Категориальная", "ключ / измерение", "монета", "разрез по активам"),
    ("open, high, low, close, volume, quote_volume", "Отношений", "показатель", "часовая свеча", "внутридневная волатильность"),
    ("trades", "Абсолютная", "показатель", "число сделок за час", "интенсивность"),
])

# %%
display(profile(news_raw, "Новости (текст)", "published_on"))
print(news_raw.loc[0, "title"])
print(news_raw.loc[0, "body"][:400])
news_raw[["published_on", "source", "categories", "tags", "upvotes"]].sample(5, random_state=SEED)

# %%
passport("Новости (текст)", [
    ("id", "Номинальная (ID)", "ключ", "идентификатор новости", "удаление дублей"),
    ("published_on", "Интервальная", "ключ", "время публикации", "ключ слияния по дате"),
    ("title, body", "Контентная", "контент", "заголовок и текст", "тональность, темы, упоминания монет"),
    ("source", "Категориальная", "измерение", "издание", "разрез по источникам"),
    ("categories, tags", "Контентная (список)", "измерение", "тикеры и рубрики", "привязка новости к монете"),
    ("upvotes, downvotes", "Абсолютная", "показатель", "голоса читателей", "резонанс (почти всегда 0)"),
])
passport_df = pd.DataFrame(PASSPORT)
passport_df.to_csv(PROC / "attribute_passport.csv", index=False)
passport_df

# %% [markdown]
# **Выводы по первичному анализу.**
# - Котировки чистые: пропусков нет, но у монет разная глубина истории. SOL, AVAX и DOT появились на Binance только во второй половине 2020 года, поэтому в начале периода данных по ним нет. Это не ошибка, это нужно учитывать при расчёте корреляций (беру попарно полные наблюдения).
# - Курсы ЦБ публикуются только в рабочие дни. Курс, установленный на дату, действует с этой даты, а крипторынок работает и в выходные. На слиянии значения придётся протягивать вперёд (forward fill), но не назад, чтобы не заглядывать в будущее.
# - У Yahoo Finance тоже только торговые дни, плюс у разных инструментов разные календари (фьючерс на золото торгуется дольше индексов). Пропуски в выходные закономерны.
# - Fear & Greed почти без пропусков, но значения хранятся строками, а дата задана unix-временем. Нужна конвертация типов.
# - Новостей 229 тысяч, это самый большой набор. Период с конца 2019 по 1 февраля 2025 года, и именно он ограничивает общий период исследования. Колонки `upvotes` и `downvotes` почти всегда нулевые, для анализа они бесполезны.
# - Binance отдаёт свечи как массив без имён полей, а числа как строки. Имена колонок берутся из документации API.

# %% [markdown]
# ## 3. Подготовка данных (Data Preparation)
#
# ### 3.1. Очистка и приведение к единому формату
#
# Общий период исследования задаю как пересечение источников: с 01.01.2020 по последний полный месяц новостей (31.01.2025). Все даты привожу к типу `datetime64` без часового пояса, считая, что это сутки по UTC. Для котировок проверяю:
# - дубликаты по ключу (монета, дата);
# - логическую целостность свечи: `low ≤ open, close ≤ high`, цены больше нуля;
# - пропущенные дни в календаре;
# - выбросы доходности (дневное изменение больше 50% по модулю).

# %%
END = "2025-01-31"

with timer("подготовка", "Очистка котировок", len(prices_raw)):
    p = prices_raw[(prices_raw.date >= START) & (prices_raw.date <= END)].copy()
    n_dup = p.duplicated(["symbol", "date"]).sum()
    p = p.drop_duplicates(["symbol", "date"])
    bad = (p.low > p[["open", "close"]].min(axis=1)) | (p.high < p[["open", "close"]].max(axis=1)) | (p[["open", "high", "low", "close"]] <= 0).any(axis=1)
    n_bad = bad.sum()
    p = p[~bad]
    # полный календарь для каждой монеты с момента её листинга
    full = []
    for s, g in p.groupby("symbol"):
        idx = pd.date_range(g.date.min(), END, freq="D")
        full.append(g.set_index("date").reindex(idx).rename_axis("date").assign(symbol=s).reset_index())
    p = pd.concat(full, ignore_index=True).sort_values(["symbol", "date"])
    n_gaps = p.close.isna().sum()
    p[["open", "high", "low", "close"]] = p.groupby("symbol")[["open", "high", "low", "close"]].ffill()
    p[["volume_base", "volume_usdt", "trades"]] = p[["volume_base", "volume_usdt", "trades"]].fillna(0)
    p["log_ret"] = np.log(p.close / p.groupby("symbol").close.shift(1))
    prices = p.reset_index(drop=True)

print(f"Дубликатов: {n_dup}, некорректных свечей: {n_bad}, пропущенных дней (заполнены): {n_gaps}")
extreme = prices[prices.log_ret.abs() > np.log(1.5)]
print(f"Дней с изменением цены больше 50%: {len(extreme)}")
extreme[["symbol", "date", "close", "log_ret"]].sort_values("log_ret")

# %% [markdown]
# Резкие дневные движения больше 50% есть (31 случай), но это не ошибки данных, а реальные события: обвал 12 марта 2020 года на фоне пандемии (BTC за день потерял около 40%), обвал 19 мая 2021 года после заявлений китайских регуляторов, падение SOL 9 ноября 2022 года в день краха биржи FTX, рост DOGE почти в пять раз 28 января 2021 года на волне ажиотажа в Reddit. Для исследования волатильности это самые важные наблюдения, удалять их нельзя. Вместо этого дальше использую устойчивые методы: ранговую корреляцию Спирмена и деревья решений, которые не чувствительны к масштабу выбросов.

# %%
calendar = pd.DataFrame({"date": pd.date_range(START, END, freq="D")})

with timer("подготовка", "Курсы ЦБ: типы, разворот, протяжка на выходные", len(fx_raw)):
    fx = fx_raw.assign(date=pd.to_datetime(fx_raw.date, format="%d.%m.%Y"),
                       rate=fx_raw.value / fx_raw.nominal)
    fx = fx.pivot_table(index="date", columns="currency", values="rate").add_prefix("rub_per_")
    fx = calendar.merge(fx, left_on="date", right_index=True, how="left").set_index("date").ffill().bfill(limit=10)

with timer("подготовка", "Металлы ЦБ: разворот и протяжка", len(metals_raw)):
    met = metals_raw.assign(date=pd.to_datetime(metals_raw.date, format="%d.%m.%Y"))
    met = met.pivot_table(index="date", columns="metal", values="buy")
    met.columns = ["metal_" + {"Золото": "gold", "Серебро": "silver", "Платина": "platinum", "Палладий": "palladium"}[c] + "_rub_g" for c in met.columns]
    met = calendar.merge(met, left_on="date", right_index=True, how="left").set_index("date").ffill().bfill(limit=10)

with timer("подготовка", "Fear & Greed: типы и порядковая категория", len(fng_raw)):
    fng = fng_raw.assign(date=pd.to_datetime(fng_raw.timestamp.astype(int), unit="s").dt.normalize(),
                         fng=fng_raw.value.astype(int))
    FNG_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    fng["fng_class"] = pd.Categorical(fng.value_classification, categories=FNG_ORDER, ordered=True)
    fng = fng.drop_duplicates("date").set_index("date")[["fng", "fng_class"]].sort_index()
    fng = calendar.merge(fng, left_on="date", right_index=True, how="left").set_index("date")
    print("Пропусков Fear & Greed в периоде:", fng.fng.isna().sum())
    fng["fng"] = fng.fng.ffill()
    fng["fng_class"] = fng.fng_class.ffill()

with timer("подготовка", "Yahoo: разворот, флаг торгового дня, протяжка", len(macro_raw)):
    mac = macro_raw.dropna(subset=["close"]).drop_duplicates(["date", "indicator"])
    mac = mac.pivot_table(index="date", columns="indicator", values="close")
    mac.columns = [c.lower() for c in mac.columns]
    mac = calendar.merge(mac, left_on="date", right_index=True, how="left").set_index("date")
    mac["us_trading_day"] = mac.sp500.notna().astype(int)
    mac = mac.ffill()

print(fx.shape, met.shape, fng.shape, mac.shape)
pd.concat([fx, met, fng, mac], axis=1).loc["2020-03-09":"2020-03-16"]

# %% [markdown]
# В примере видна неделя мартовского обвала 2020 года: VIX подскочил выше 70, индекс страха крипторынка упал до 8–10, а рубль за неделю ослаб с 66 до 74 за доллар. В выходные значения фондового рынка и ЦБ протянуты с пятницы. Флаг `us_trading_day` позволяет отличить настоящие данные от протянутых.
#
# Часовые свечи Binance привожу к числам и добавляю временные измерения: час суток, день недели и торговую сессию (Азия, Европа, США).

# %%
with timer("подготовка", "Binance 1h: типы и временные измерения", len(hourly_raw)):
    h = hourly_raw.copy()
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote"]:
        h[c] = h[c].astype(float)
    h["ts"] = pd.to_datetime(h.open_time, unit="ms")
    h["hour"] = h.ts.dt.hour
    h["weekday"] = h.ts.dt.dayofweek
    h["session"] = pd.cut(h.hour, [-1, 7, 12, 20, 23], labels=["Азия (0–7 UTC)", "Европа (8–12)", "США (13–20)", "Ночь США (21–23)"])
    h["range_pct"] = (h.high - h.low) / h.open * 100           # размах часа в процентах
    h["ret"] = np.log(h.close / h.groupby("symbol").close.shift(1))
    h["taker_buy_share"] = h.taker_buy_quote / h.quote_volume
    hourly = h.drop(columns=["ignore", "close_time"])
hourly.head(3)

# %% [markdown]
# ### 3.2. Аннотирование и векторизация текстов
#
# Новости нужно превратить в числа, которые можно соединить с котировками по дате. Делаю это в четыре шага.
#
# 1. **Очистка.** Убираю HTML-сущности (`&apos;`, `&#8217;`), ссылки и хвосты «The post ... appeared first on», которые RSS-ленты добавляют к каждой статье. Удаляю дубликаты по заголовку: одна и та же новость часто приходит из нескольких лент.
# 2. **Аннотирование тональности.** Использую словарный анализатор VADER. Он разработан для коротких текстов из соцсетей и новостей, учитывает усилители («very»), отрицания и заглавные буквы. Результат: оценка `compound` от −1 до 1 и метка «позитив / нейтрально / негатив» по стандартным порогам ±0,05. Модель не требует обучения и работает на CPU быстро, а для 229 тысяч текстов это важно.
# 3. **Аннотирование сущностей и тем.** Монеты, о которых новость, беру из поля `categories` (там тикеры) и дополнительно ищу регулярными выражениями в заголовке. Темы размечаю по словарю ключевых слов: регулирование, взломы и мошенничество, ETF и институционалы, макроэкономика, биржи. Словарь составлен вручную, поэтому разметка грубая, но прозрачная и воспроизводимая.
# 4. **Векторизация.** TF-IDF по заголовкам (униграммы и биграммы), затем сжатие методом LSA (усечённое SVD) до 50 признаков. Отдельно сравниваю время `TfidfVectorizer` и `HashingVectorizer`: второй не хранит словарь и подходит для потоковой обработки.

# %%
import html
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.decomposition import TruncatedSVD, NMF

RE_URL = re.compile(r"https?://\S+")
RE_TAIL = re.compile(r"The post .*? appeared first on .*?$", re.S)
RE_SPACE = re.compile(r"\s+")

def clean_text(s):
    s = html.unescape(str(s))
    s = RE_TAIL.sub("", s)
    s = RE_URL.sub(" ", s)
    return RE_SPACE.sub(" ", s).strip()

with timer("подготовка", "Текст: очистка, фильтр периода, дубли", len(news_raw)):
    n0 = len(news_raw)
    nw = news_raw.copy()
    nw["published_on"] = pd.to_datetime(nw.published_on)
    nw = nw[(nw.published_on >= START) & (nw.published_on < pd.Timestamp(END) + pd.Timedelta(days=1))]
    nw = nw.dropna(subset=["title"])
    nw["title"] = nw.title.map(clean_text)
    nw["body"] = nw.body.fillna("").map(clean_text)
    nw = nw.drop_duplicates("title")
    nw["date"] = nw.published_on.dt.normalize()
    nw["n_words"] = nw.body.str.split().str.len()
print(f"Было {n0:,}, после фильтра периода и удаления дублей {len(nw):,}")

# %%
analyzer = SentimentIntensityAnalyzer()
with timer("подготовка", "Текст: тональность VADER (заголовок + начало текста)", len(nw)):
    texts = (nw.title + ". " + nw.body.str[:300]).tolist()
    nw["sentiment"] = [analyzer.polarity_scores(t)["compound"] for t in texts]
nw["sent_label"] = pd.cut(nw.sentiment, [-1.01, -0.05, 0.05, 1.01], labels=["негатив", "нейтрально", "позитив"])
nw.sent_label.value_counts(normalize=True).round(3)

# %%
# Примеры разметки: самые негативные и позитивные заголовки
pd.concat([nw.nsmallest(4, "sentiment"), nw.nlargest(4, "sentiment")])[["date", "title", "sentiment"]]

# %%
TOPICS = {
    "regulation": r"\b(sec|regulat\w*|lawsuit|ban|banned|cftc|gensler|congress|senate|law|court|sanction\w*|compliance|mica)\b",
    "hack_scam":  r"\b(hack\w*|exploit\w*|scam\w*|fraud\w*|stolen|theft|phishing|rug ?pull|ponzi|attack\w*)\b",
    "etf_inst":   r"\b(etf\w*|blackrock|grayscale|fidelity|institution\w*|microstrategy|saylor|treasury|fund)\b",
    "macro":      r"\b(fed|fomc|inflation|cpi|interest rate\w*|rate (hike|cut)\w*|recession|powell|dollar|jobs report|stock market)\b",
    "exchange":   r"\b(binance|coinbase|ftx|kraken|okx|bybit|exchange|listing|delist\w*|withdrawal\w*)\b",
    "crash_rally": r"\b(crash\w*|plunge\w*|dump\w*|sell-?off|liquidat\w*|surge\w*|soar\w*|rall(y|ies)|skyrocket\w*|all-time high|ath)\b",
}
COIN_PATTERNS = {"BTC": r"\b(btc|bitcoin)\b", "ETH": r"\b(eth|ethereum|ether)\b", "BNB": r"\b(bnb|binance coin)\b",
                 "SOL": r"\b(sol|solana)\b", "XRP": r"\b(xrp|ripple)\b", "ADA": r"\b(ada|cardano)\b",
                 "DOGE": r"\b(doge|dogecoin)\b", "LTC": r"\b(ltc|litecoin)\b", "LINK": r"\b(link|chainlink)\b",
                 "AVAX": r"\b(avax|avalanche)\b", "DOT": r"\b(dot|polkadot)\b", "TRX": r"\b(trx|tron)\b"}

with timer("подготовка", "Текст: разметка тем и монет (регулярные выражения)", len(nw)):
    low_title = nw.title.str.lower()
    low_text = low_title + " " + nw.body.str[:500].str.lower()
    for t, pat in TOPICS.items():
        nw[f"topic_{t}"] = low_text.str.contains(pat, regex=True).astype(int)
    cats = nw.categories.fillna("").str.upper().str.split("|")
    for s, pat in COIN_PATTERNS.items():
        nw[f"mention_{s}"] = (cats.map(lambda c, s=s: s in c) | low_title.str.contains(pat, regex=True)).astype(int)

topic_cols = [c for c in nw.columns if c.startswith("topic_")]
mention_cols = [c for c in nw.columns if c.startswith("mention_")]
print("Доля новостей по темам:")
print(nw[topic_cols].mean().round(3).sort_values(ascending=False))
print("\nДоля новостей с упоминанием монеты:")
print(nw[mention_cols].mean().round(3).sort_values(ascending=False))

# %%
titles = nw.title.tolist()
with timer("подготовка", "Текст: TfidfVectorizer (1-2 граммы)", len(titles)):
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5, stop_words="english", sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(titles)
with timer("подготовка", "Текст: HashingVectorizer (1-2 граммы)", len(titles)):
    X_hash = HashingVectorizer(n_features=2**18, ngram_range=(1, 2), stop_words="english", alternate_sign=False).transform(titles)
with timer("подготовка", "Текст: LSA (TruncatedSVD, 50 компонент)", len(titles)):
    svd = TruncatedSVD(n_components=50, random_state=SEED)
    X_lsa = svd.fit_transform(X_tfidf)
print("TF-IDF:", X_tfidf.shape, "| Hashing:", X_hash.shape, "| LSA:", X_lsa.shape,
      f"| LSA объясняет {svd.explained_variance_ratio_.sum():.1%} дисперсии")

# %% [markdown]
# Чтобы проверить словарную разметку тем, дополнительно выделяю темы без учителя: неотрицательное матричное разложение (NMF) матрицы TF-IDF на 8 тем. Для экономии времени обучаю его на случайной выборке из 40 тысяч заголовков. Если темы, найденные NMF, похожи на темы из моего словаря, значит словарь отражает то, о чём реально пишут.

# %%
with timer("подготовка", "Текст: NMF, 8 тем (выборка 40 тыс.)", 40000):
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(X_tfidf.shape[0], size=min(40000, X_tfidf.shape[0]), replace=False)
    nmf = NMF(n_components=8, random_state=SEED, init="nndsvda", max_iter=300)
    nmf.fit(X_tfidf[sample_idx])
terms = np.array(tfidf.get_feature_names_out())
nmf_topics = pd.DataFrame({f"Тема {i+1}": terms[np.argsort(comp)[::-1][:8]] for i, comp in enumerate(nmf.components_)})
nmf_topics

# %% [markdown]
# Темы NMF получились осмысленными: отдельно выделяются новости о биткоине и халвинге, о спотовых ETF (рядом с ними в той же теме SEC), об Ethereum, общие обзоры рынка, технический анализ, прогнозы цены и даже отдельная тема про мем-монету Shiba Inu. Темы «ETF и институционалы» и «резкие движения цены» из моего словаря здесь видны напрямую, так что ручная разметка совпадает с тем, о чём реально пишут.
#
# Важная оговорка про тональность: VADER считает позитивными около 60% новостей. Это перекос словаря: в крипто-новостях много слов вроде «best», «win», «gain», в том числе в рекламных статьях. Поэтому абсолютный уровень тональности я не интерпретирую, а смотрю на её изменения от дня ко дню и на долю негативных новостей.
#
# Теперь агрегирую новости до уровня дня (для всего рынка) и до уровня «день × монета» (для упоминаний конкретной монеты). Это и есть те общие атрибуты, по которым текстовые данные соединяются с числовыми.

# %%
with timer("подготовка", "Текст: агрегация до дня и до дня × монеты", len(nw)):
    news_daily = nw.groupby("date").agg(
        news_count=("id", "size"),
        news_sent_mean=("sentiment", "mean"),
        news_neg_share=("sent_label", lambda x: (x == "негатив").mean()),
        news_sources=("source", "nunique"),
        **{f"news_{c}": (c, "sum") for c in topic_cols})
    news_daily = calendar.merge(news_daily, left_on="date", right_index=True, how="left").set_index("date")
    news_daily["news_count"] = news_daily.news_count.fillna(0)

    m = nw[["date", "sentiment"] + mention_cols].melt(id_vars=["date", "sentiment"], var_name="symbol", value_name="m")
    m = m[m.m == 1]
    m["symbol"] = m.symbol.str.replace("mention_", "", regex=False)
    news_coin = m.groupby(["date", "symbol"]).agg(coin_news_count=("m", "size"),
                                                  coin_news_sent=("sentiment", "mean")).reset_index()
print(news_daily.shape, news_coin.shape)
news_daily.describe().T.round(3)

# %% [markdown]
# ### 3.3. Шкалы, аналитические роли и общие атрибуты для слияния
#
# Гранулярность наборов разная, поэтому перед слиянием важно договориться, что такое одна строка результата.
#
# | Набор | Гранулярность (одна строка) | Ключ слияния | Как привожу к общему уровню |
# |---|---|---|---|
# | Котировки | монета × день | (symbol, date) | уже на нужном уровне |
# | Справочник монет | монета | symbol | многие-к-одному, без размножения строк |
# | Курсы и металлы ЦБ | рабочий день | date | протяжка вперёд на выходные |
# | Yahoo | торговый день биржи США | date | протяжка вперёд, флаг торгового дня |
# | Fear & Greed | день | date | без изменений |
# | Новости | одна статья | date / (date, symbol) | агрегация: число, средняя тональность, доли тем |
# | Binance 1h | монета × час | (symbol, date) | агрегация часов в день, для дневного анализа не нужна |
#
# Итоговая структура хранения сделана по схеме «звезда»:
# - **таблица фактов** `fact_daily` (монета × день): цены, объёмы, доходность, новости о монете;
# - **измерение** `dim_asset`: свойства монеты из справочника и CoinGecko;
# - **измерение** `dim_date`: день недели, месяц, квартал, год, выходной;
# - **таблица рыночного контекста** `market_daily` (день): макрофакторы, Fear & Greed, агрегаты новостей.
#
# Почему звезда, а не одна широкая таблица: факторы рынка общие для всех монет, и в широкой таблице они повторяются 12 раз. В звезде каждое значение хранится один раз, а при обновлении меняется в одном месте. Широкую таблицу для машинного обучения собираю из звезды одним запросом, когда она нужна.

# %%
with timer("слияние", "Сборка market_daily (pandas.concat по индексу даты)"):
    market_daily = pd.concat([fx, met, mac, fng, news_daily], axis=1)
    market_daily.index.name = "date"

dim_date = calendar.assign(weekday=calendar.date.dt.dayofweek, weekday_name=calendar.date.dt.day_name(),
                           month=calendar.date.dt.month, quarter=calendar.date.dt.quarter,
                           year=calendar.date.dt.year, is_weekend=(calendar.date.dt.dayofweek >= 5).astype(int))

cg_cols = ["cg_id", "market_cap_rank", "market_cap", "total_volume", "circulating_supply", "max_supply",
           "ath", "ath_change_percentage", "hashing_algorithm"]
dim_asset = ASSETS.merge(cg_raw[cg_cols], on="cg_id", how="left")
dim_asset["n_categories"] = dim_asset.cg_id.map(cg_raw.set_index("cg_id").categories.map(len))

fact_daily = prices.merge(news_coin, on=["date", "symbol"], how="left")
fact_daily[["coin_news_count"]] = fact_daily[["coin_news_count"]].fillna(0)
assert len(fact_daily) == len(prices), "слияние размножило строки"
print("fact_daily:", fact_daily.shape, "| market_daily:", market_daily.shape, "| dim_asset:", dim_asset.shape, "| dim_date:", dim_date.shape)

# %% [markdown]
# Теперь собираю широкую аналитическую таблицу тремя способами и сравниваю время: `pandas.merge`, соединение по индексу через `DataFrame.join` и SQL-запрос `JOIN` внутри SQLite. После каждого слияния проверяю, что число строк не изменилось. Это главная проверка корректности по лекции о слиянии: если ключ в измерении не уникален, соединение размножит строки и исказит все средние.

# %%
with timer("слияние", "Широкая таблица: pandas.merge (3 соединения)", len(fact_daily)):
    wide_merge = (fact_daily.merge(dim_asset, on="symbol", how="left", validate="many_to_one")
                            .merge(dim_date, on="date", how="left", validate="many_to_one")
                            .merge(market_daily.reset_index(), on="date", how="left", validate="many_to_one"))

with timer("слияние", "Широкая таблица: DataFrame.join по индексу", len(fact_daily)):
    wide_join = (fact_daily.set_index("symbol").join(dim_asset.set_index("symbol")).reset_index()
                           .set_index("date").join(dim_date.set_index("date")).join(market_daily).reset_index())

# Загружаем звезду в SQLite
with timer("слияние", "SQLite: запись звезды (4 таблицы)", len(fact_daily)):
    star = sqlite3.connect(PROC / "crypto_star.db")
    def to_sql(df, name, key):
        out = df.copy()
        for c in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = out[c].dt.strftime("%Y-%m-%d")
            elif isinstance(out[c].dtype, pd.CategoricalDtype):
                out[c] = out[c].astype(str)
        out.to_sql(name, star, if_exists="replace", index=False)
        star.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS ix_{name} ON {name}({key})")
    to_sql(fact_daily, "fact_daily", "symbol, date")
    to_sql(dim_asset, "dim_asset", "symbol")
    to_sql(dim_date, "dim_date", "date")
    to_sql(market_daily.reset_index(), "market_daily", "date")
    star.commit()

with timer("слияние", "Широкая таблица: SQL JOIN в SQLite", len(fact_daily)):
    wide_sql = pd.read_sql("""
        SELECT f.*, a.sector, a.consensus, a.launch_year, a.market_cap_rank, d.weekday, d.month, d.year, d.is_weekend, m.*
        FROM fact_daily f
        JOIN dim_asset a ON a.symbol = f.symbol
        JOIN dim_date d ON d.date = f.date
        JOIN market_daily m ON m.date = f.date
    """, star)

print("Строк: merge", len(wide_merge), "| join", len(wide_join), "| SQL", len(wide_sql), "| факт", len(fact_daily))
wide = wide_merge
wide.head(3)

# %% [markdown]
# Все три способа дали одинаковое число строк, равное числу строк таблицы фактов, значит размножения нет. `pandas` работает быстрее всего, потому что данные уже в памяти. SQL-запрос медленнее из-за чтения с диска и преобразования типов, зато его можно выполнить без Python, например из BI-инструмента.
#
# ### 3.4. Выбор формата хранения
#
# Сравниваю форматы для широкой таблицы по трём критериям: время записи, время чтения и размер на диске. Каждую операцию повторяю три раза и беру медиану, потому что первый вызов включает загрузку библиотеки (например, pyarrow для Parquet) и искажает замер.

# %%
fmt_rows = []
wide_store = wide.copy()
for c in wide_store.select_dtypes("category").columns:
    wide_store[c] = wide_store[c].astype(str)

def bench_format(name, write, read, path, repeats=3):
    """Пишет и читает файл несколько раз и берёт медиану: первый запуск включает импорт библиотек."""
    tws, trs = [], []
    for _ in range(repeats):
        t0 = time.perf_counter(); write(); tws.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); df = read(); trs.append(time.perf_counter() - t0)
    tw, tr = float(np.median(tws)), float(np.median(trs))
    size = sum(f.stat().st_size for f in ([path] if path.is_file() else path.glob("*"))) / 2**20
    fmt_rows.append({"формат": name, "запись, с": round(tw, 3), "чтение, с": round(tr, 3), "размер, МБ": round(size, 2), "строк": len(df)})
    TIMINGS.append({"этап": "хранение", "метод": f"{name}: запись+чтение", "сек": round(tw + tr, 4), "строк": len(df)})

bench_format("CSV", lambda: wide_store.to_csv(PROC / "wide.csv", index=False),
             lambda: pd.read_csv(PROC / "wide.csv"), PROC / "wide.csv")
bench_format("Parquet (snappy)", lambda: wide_store.to_parquet(PROC / "wide.parquet", index=False),
             lambda: pd.read_parquet(PROC / "wide.parquet"), PROC / "wide.parquet")
bench_format("Pickle", lambda: wide_store.to_pickle(PROC / "wide.pkl"),
             lambda: pd.read_pickle(PROC / "wide.pkl"), PROC / "wide.pkl")
def _sqlite_write():
    c = sqlite3.connect(PROC / "wide.db"); wide_store.to_sql("wide", c, if_exists="replace", index=False); c.close()
def _sqlite_read():
    c = sqlite3.connect(PROC / "wide.db"); d = pd.read_sql("SELECT * FROM wide", c); c.close(); return d
bench_format("SQLite", _sqlite_write, _sqlite_read, PROC / "wide.db")
formats = pd.DataFrame(fmt_rows)
formats

# %% [markdown]
# **Решение по хранению.** Использую два уровня.
# 1. **SQLite со схемой «звезда»** (`crypto_star.db`) как основное хранилище. Это реляционная база в одном файле, которая не требует сервера. Она поддерживает первичные ключи (защищают от дублей при обновлении), операцию `UPSERT` для дозагрузки новых дней и SQL-запросы. Для 30 тысяч строк в таблице фактов этого достаточно с большим запасом.
# 2. **Parquet** для аналитической широкой таблицы. Формат колоночный и сжатый: файл в несколько раз меньше CSV и читается быстрее всех, кроме pickle. При этом, в отличие от pickle, Parquet не привязан к версии Python и pandas и читается Spark, DuckDB и Power BI. Если данных станет на порядки больше (например, минутные свечи по сотням монет), Parquet можно разбить на партиции по году и монете и обрабатывать в Spark без смены формата.
#
# CSV оставляю только для обмена: он самый большой и медленный и к тому же теряет типы (даты снова становятся строками).

# %%
wide_store.to_parquet(PROC / "wide.parquet", index=False)

# %% [markdown]
# ### 3.5. Скрипт обновления данных
#
# Методичка требует скрипты не только слияния, но и обновления. Ниже функция дозагрузки новых дневных свечей: она берёт из Binance API только дни после последней даты в базе и вставляет их через `INSERT ... ON CONFLICT DO UPDATE` (UPSERT). Если запустить её повторно, дублей не появится. Тот же код вынесен в файл `scripts/update_data.py`, чтобы обновление можно было запускать по расписанию (например, через cron) без ноутбука.

# %%
def upsert_new_days(con, symbols, until=None):
    """Дозагружает дневные свечи после последней даты в daily_prices. Возвращает число вставленных строк."""
    inserted = 0
    for s in symbols:
        last = con.execute("SELECT MAX(date) FROM daily_prices WHERE symbol = ?", (s,)).fetchone()[0]
        start_ms = int((pd.Timestamp(last) + pd.Timedelta(days=1)).timestamp() * 1000)
        batch = get("https://api.binance.com/api/v3/klines",
                    {"symbol": f"{s}USDT", "interval": "1d", "startTime": start_ms, "limit": 1000})
        rows = [(s, pd.to_datetime(k[0], unit="ms").strftime("%Y-%m-%d"), float(k[1]), float(k[2]), float(k[3]),
                 float(k[4]), float(k[5]), float(k[7]), int(k[8])) for k in batch
                if until is None or pd.to_datetime(k[0], unit="ms") <= pd.Timestamp(until)]
        con.executemany("""
            INSERT INTO daily_prices (symbol, date, open, high, low, close, volume_base, volume_usdt, trades)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, date) DO UPDATE SET
              open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close,
              volume_base=excluded.volume_base, volume_usdt=excluded.volume_usdt, trades=excluded.trades
        """, rows)
        inserted += len(rows)
    con.commit()
    return inserted

# Проверка: удаляю из базы последние 5 дней BTC и дозагружаю их обратно
before = con.execute("SELECT COUNT(*), MAX(date) FROM daily_prices WHERE symbol='BTC'").fetchone()
con.execute("DELETE FROM daily_prices WHERE symbol='BTC' AND date > date(?, '-5 day')", (before[1],))
mid = con.execute("SELECT COUNT(*), MAX(date) FROM daily_prices WHERE symbol='BTC'").fetchone()
with timer("обновление", "UPSERT новых дней из Binance API (BTC)"):
    n_new = upsert_new_days(con, ["BTC"], until=before[1])
after = con.execute("SELECT COUNT(*), MAX(date) FROM daily_prices WHERE symbol='BTC'").fetchone()
print(f"До: {before}, после удаления: {mid}, вставлено: {n_new}, после обновления: {after}")
