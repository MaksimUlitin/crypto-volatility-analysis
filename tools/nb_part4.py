# %% [markdown]
# ## 5. Оценка (Evaluation)
#
# ### 5.1. Сравнение методов по времени обработки
#
# Все замеры за время выполнения ноутбука собраны в журнале `TIMINGS`. Ниже сводка по этапам и сравнение альтернативных методов внутри каждой задачи. Замеры зависят от компьютера и от того, лежат ли данные в кеше, поэтому важны не абсолютные секунды, а соотношения между методами. Ноутбук выполнялся на MacBook Pro (Apple Silicon), Python 3.13, pandas 3.

# %%
tm = pd.DataFrame(TIMINGS)
stage_summary = tm.groupby("этап", sort=False)["сек"].agg(["count", "sum"]).rename(columns={"count": "операций", "sum": "всего, с"})
display(stage_summary.round(3))

COMPARISONS = {
    "Чтение CSV (12 файлов)": "^CSV: (модуль|pandas)",
    "Разбор XML ЦБ РФ": "XML: (ElementTree|lxml|pandas)",
    "Разбор JSON CoinGecko": "JSON: (ручной|pandas.json_normalize)",
    "Чтение корпуса новостей": "Текст: (pandas.read_csv|чтение кусками)",
    "Векторизация текста": "Текст: (Tfidf|Hashing)",
    "Слияние в широкую таблицу": "Широкая таблица",
    "Хранение (запись+чтение)": "(CSV|Parquet|Pickle|SQLite): запись\\+чтение",
    "Прогноз волатильности": "Прогноз волатильности",
    "Выделение режимов": "Режимы:",
    "Кластеризация монет": "Кластеризация монет",
    "Классификация (ML)": "ML: ",
    "Поиск аномалий": "Аномалии:",
}
comp_rows = []
for task, pat in COMPARISONS.items():
    sub = tm[tm.метод.str.contains(pat, regex=True) & ~tm.метод.str.contains("скачивание")]
    for _, r_ in sub.iterrows():
        comp_rows.append({"задача": task, "метод": r_.метод, "сек": r_.сек})
comp = pd.DataFrame(comp_rows)
comp["во сколько раз медленнее лучшего"] = (comp.сек / comp.groupby("задача").сек.transform("min").clip(lower=1e-4)).round(1)
comp

# %%
fig, ax = plt.subplots(figsize=(11, 9))
cc = comp.copy(); cc["подпись"] = cc.задача + " | " + cc.метод.str.replace(r"^[^:]+: ", "", regex=True).str[:45]
cc = cc.iloc[::-1]
palette = dict(zip(COMPARISONS, plt.cm.tab20.colors))
ax.barh(cc.подпись, cc.сек.clip(lower=1e-4), color=[palette[t] for t in cc.задача])
ax.set_xscale("log"); ax.set_xlabel("секунды (логарифмическая шкала)")
ax.set_title("Время выполнения альтернативных методов"); ax.tick_params(axis="y", labelsize=7)
plt.tight_layout(); plt.savefig(FIG / "fig10_timings.png", dpi=200); plt.show()

# %% [markdown]
# **Выводы по замерам времени.**
# - **Загрузка.** Дольше всего идут сетевые запросы к API с ограничением частоты (CoinGecko, постраничная выгрузка Binance), а не обработка: локально любой набор читается за доли секунды. Поэтому сырые ответы кешируются на диск. Для CSV движок `pandas` (C) быстрее модуля `csv`, и он сразу приводит типы. Движок `pyarrow` на маленьких файлах проигрывает из-за накладных расходов на запуск, его преимущество проявляется на файлах в сотни мегабайт.
# - **XML.** Все три способа разбирают документы ЦБ за сотые доли секунды. `ElementTree` из стандартной библиотеки не уступает `lxml`, а `pandas.read_xml` удобнее всего, но даёт строки, которые надо приводить к числам вручную (запятая в дробях).
# - **Текст.** Самые затратные этапы подготовки связаны с текстом: очистка регулярными выражениями, разметка тональности VADER и поиск тем. Это ожидаемо, текст здесь самый большой набор (225 тысяч статей). `HashingVectorizer` примерно вдвое быстрее `TfidfVectorizer`, потому что не строит словарь, но его признаки нельзя интерпретировать (нет обратного отображения в слова).
# - **Слияние.** Соединение в памяти (`merge`, `join`) занимает миллисекунды, SQL-запрос к SQLite в десятки раз дольше из-за чтения с диска и конвертации типов.
# - **Хранение.** Pickle быстрее всех, но привязан к версии Python. Parquet в несколько раз компактнее CSV при сопоставимой скорости.
# - **Анализ.** Простые методы (EWMA, квантили, логистическая регрессия) работают за миллисекунды, а сложные (GARCH, марковская модель, случайный лес, бустинг) в сотни и тысячи раз дольше. При этом выигрыш в качестве у сложных методов есть не всегда: в классификации логистическая регрессия не уступила ансамблям, а вот в прогнозе волатильности GARCH честно отработал своё время.

# %% [markdown]
# ### 5.2. Итоговая проверка гипотезы

# %%
best_auc = ml.loc[best, "ROC-AUC (тест)"]
verdicts = pd.DataFrame([
    {"гипотеза": "H1. Волатильность кластеризуется",
     "ключевой результат": f"ARCH-эффект значим у {share_arch:.0%} монет; медиана alpha+beta = {h1['alpha+beta'].median():.3f}; GARCH лучший по QLIKE у {int(fc_summary.loc['GARCH(1,1)', 'побед по QLIKE'])} из 12 монет",
     "вердикт": "подтверждена"},
    {"гипотеза": "H2. В турбулентный режим корреляции выше",
     "ключевой результат": f"средняя r: {h2.loc['pearson'].iloc[0]:.2f} → {h2.loc['pearson'].iloc[1]:.2f}; 1-я главная компонента {ar0:.0%} → {ar2:.0%}; "
                           f"значимый рост у {((pairs.z > 0) & (pairs.p < 0.05)).sum()} из 66 пар; перестановочный тест p = {p_perm:.2f}",
     "вердикт": "подтверждена частично"},
    {"гипотеза": "H3. Турбулентность связана с внешними факторами",
     "ключевой результат": f"значимы {(h3['значим'] == 'да').sum()} из {len(h3)} факторов (VIX, Fear & Greed, тональность и доля негативных новостей); "
                           f"по Грейнджеру волатильность опережает новости, а не наоборот",
     "вердикт": "подтверждена частично"},
    {"гипотеза": "H4. Факторы улучшают прогноз режима на завтра",
     "ключевой результат": f"AUC: наивная {ml.loc['Наивная (завтра как сегодня)', 'ROC-AUC (тест)']:.3f}, только волатильность {ml.loc['Логистическая регрессия, A', 'ROC-AUC (тест)']:.3f}, "
                           f"все факторы {best_auc:.3f}; прирост к модели A значим, к наивной на границе значимости",
     "вердикт": "подтверждена частично"},
]).set_index("гипотеза")
verdicts.to_csv(PROC / "verdicts.csv")
verdicts

# %% [markdown]
# **Общий вывод по основной гипотезе.** Первая часть гипотезы подтвердилась полностью: у волатильности криптовалют есть выраженные и устойчивые режимы. Вторая часть (монеты синхроннее в турбулентные периоды) подтвердилась по направлению и величине эффекта, но с умеренной статистической надёжностью. Третья часть (турбулентность можно распознать заранее по внешним факторам лучше, чем по прошлой волатильности) подтвердилась только частично: внешние факторы и новости действительно связаны с турбулентностью и немного улучшают прогноз, но главную информацию о завтрашнем дне несут сам рынок, его волатильность и объёмы торгов. Новости и индикаторы настроения в основном отражают то, что уже случилось.
#
# **Соответствие бизнес-целям.** Все критерии из раздела 1.1 выполнены: режимы выделены четырьмя методами, корреляции сравнены по режимам со статистической проверкой, лучшая модель обходит наивный прогноз по ROC-AUC на отложенном периоде, результаты собраны в дашборд.
#
# **Ограничения исследования:**
# - период 2020–2025 годов охватывает лишь несколько крупных кризисов, поэтому статистическая мощность выводов о режимах ограничена;
# - тональность определена словарным методом VADER, который не знает крипто-сленга («moon», «rekt», «HODL»); дообученная языковая модель (например, FinBERT) дала бы более точную разметку;
# - новостной корпус собран из англоязычных лент CryptoCompare/CoinDesk, и его объём заметно рос со временем;
# - справочник секторов составлен вручную, а данные CoinGecko описывают текущее состояние монет, а не историческое.

# %% [markdown]
# ## 6. Внедрение (Deployment): интерактивный дашборд
#
# ### 6.1. Устройство дашборда
#
# Дашборд собран на Plotly и сохраняется в один HTML-файл `dashboard.html`, который открывается в любом браузере без Python и без сервера. Все графики интерактивные: всплывающие подсказки, масштабирование, выбор периода, включение и выключение рядов кликом по легенде, переключатели. Дашборд показывает гипотезу в **девяти разрезах**:
#
# | № | Разрез | Вид графика | Почему такой вид (информационная ёмкость) |
# |---|---|---|---|
# | 1 | Время и режимы | линия + цветные полосы режимов, ползунок периода | динамика требует упорядоченной оси времени; цвет фона кодирует категориальный режим, не перекрывая основной ряд |
# | 2 | Отдельные монеты | линия цены (лог. шкала) и волатильности, выпадающий список монет | 12 монет на одном графике нечитаемы, выбор из списка сохраняет точность чтения |
# | 3 | Сектора и режимы | диаграмма размаха (box plot) | показывает медиану, квартили и выбросы распределения в каждой группе; среднее по столбикам скрыло бы разброс |
# | 4 | Корреляции по режимам | две тепловые карты с общей цветовой шкалой, переключатель Пирсон/Спирмен | матрица 12×12 из 66 значений компактно кодируется только цветом; общая шкала обеспечивает сравнимость |
# | 5 | Динамика корреляции | две линии с двумя осями | показывает совместное движение двух рядов во времени |
# | 6 | Внешние факторы | точечная диаграмма с переключением фактора, цвет = режим | связь двух числовых величин; третья (категориальная) переменная кодируется цветом |
# | 7 | Новостной фон | столбцы по месяцам и линия волатильности; сгруппированные столбцы тем по режимам | столбцы точнее всего передают сравнение величин (Cleveland & McGill) |
# | 8 | Внутридневные паттерны | тепловая карта «день недели × час» | две порядковые оси и один показатель: тепловая карта даёт 168 ячеек на одном экране |
# | 9 | Монеты и модели | точечная диаграмма кластеров; ROC-кривые; столбцы важности признаков | ROC-кривые стандарт для сравнения классификаторов; важность признаков отсортирована по длине столбца |
#
# Круговые диаграммы я сознательно не использую: доли по углу и площади воспринимаются хуже, чем длины столбцов, а большинство показателей здесь не являются частями целого.

# %%
import plotly.io as pio
pio.renderers.default = "notebook"
pio.templates.default = "plotly_white"
REG_COLORS = {"спокойный": "#27ae60", "обычный": "#f39c12", "турбулентный": "#c0392b"}
DASH = {}

# 1. Время и режимы
f1 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06,
                   subplot_titles=("Равновзвешенный индекс 12 монет (лог. шкала)", "Волатильность рынка за 7 дней, % годовых"))
f1.add_trace(go.Scatter(x=mkt.index, y=mkt.mkt_index, name="индекс", line=dict(color="#1f4e79")), 1, 1)
for k, name in REG_NAMES.items():
    yv_ = np.where(mkt.regime == k, mkt.mkt_vol7, np.nan)
    f1.add_trace(go.Bar(x=mkt.index, y=yv_, name=name, marker_color=REG_COLORS[name], marker_line_width=0, opacity=0.85), 2, 1)
f1.update_yaxes(type="log", row=1, col=1)
f1.update_layout(height=580, barmode="overlay", bargap=0, legend=dict(orientation="h", x=1, xanchor="right", y=1.16),
                 xaxis2=dict(rangeslider=dict(visible=True, thickness=0.05)))
DASH["1. Время и режимы рынка"] = (f1, "Цвет столбцов показывает режим (k-means). Турбулентные эпизоды короткие и редкие, а спокойные периоды длинные. Это и есть кластеризация волатильности (H1). Ползунок внизу позволяет выбрать период.")

# 2. Отдельные монеты
f2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=("Цена закрытия, USDT (лог. шкала)", "Волатильность Паркинсона, среднее за 30 дней, % годовых"))
for i, s in enumerate(SYMBOLS):
    g_ = wide[wide.symbol == s]
    f2.add_trace(go.Scatter(x=g_.date, y=g_.close, name=s, visible=(i == 0), line=dict(color="#1f4e79")), 1, 1)
    f2.add_trace(go.Scatter(x=g_.date, y=g_.vol_park30, name=s + " волат.", visible=(i == 0), line=dict(color="#c0392b")), 2, 1)
buttons = [dict(label=s, method="update", args=[{"visible": [j // 2 == i for j in range(2 * len(SYMBOLS))]}]) for i, s in enumerate(SYMBOLS)]
f2.update_layout(height=520, showlegend=False, updatemenus=[dict(buttons=buttons, x=1, y=1.17, xanchor="right", direction="down")])
f2.update_yaxes(type="log", row=1, col=1)
DASH["2. Отдельные монеты"] = (f2, "Выберите монету в списке справа сверху. Всплески волатильности у разных монет приходятся на одни и те же даты, и это видно, если переключать монеты.")

# 3. Сектора и режимы
box_df = wide.dropna(subset=["regime_name"])
f3 = px.box(box_df, x="sector", y="vol_park", color="regime_name", points=False, category_orders={"regime_name": list(REG_COLORS)},
            color_discrete_map=REG_COLORS, labels={"vol_park": "дневная волатильность Паркинсона, % годовых", "sector": "", "regime_name": "режим"})
f3.update_yaxes(range=[0, 300]); f3.update_layout(height=460)
DASH["3. Сектора и режимы"] = (f3, "Во всех секторах турбулентный режим поднимает волатильность в 2–3 раза. Самый спокойный сектор «цифровое золото» (BTC), самые волатильные мем-монеты и платформы смарт-контрактов.")

# 4. Корреляции по режимам
f4 = make_subplots(rows=1, cols=2, subplot_titles=("Спокойный режим", "Турбулентный режим"), horizontal_spacing=0.08)
traces = []
for method in ["pearson", "spearman"]:
    for col, k in [(1, 0), (2, 2)]:
        c = corr_tables[(method, k)].loc[SYMBOLS, SYMBOLS].round(2)
        f4.add_trace(go.Heatmap(z=c.values, x=SYMBOLS, y=SYMBOLS, zmin=0, zmax=1, colorscale="YlOrRd", text=c.values, texttemplate="%{text}",
                                textfont=dict(size=8), visible=(method == "pearson"), showscale=(col == 2),
                                hovertemplate="%{y} – %{x}: %{z}<extra></extra>"), 1, col)
f4.update_layout(height=480, updatemenus=[dict(type="buttons", direction="right", x=1, y=1.2, xanchor="right", buttons=[
    dict(label="Пирсон", method="update", args=[{"visible": [True, True, False, False]}]),
    dict(label="Спирмен", method="update", args=[{"visible": [False, False, True, True]}])])])
f4.update_yaxes(autorange="reversed")
DASH["4. Корреляции по режимам"] = (f4, f"Средняя попарная корреляция по Пирсону растёт с {h2.loc['pearson'].iloc[0]:.2f} в спокойном режиме до {h2.loc['pearson'].iloc[1]:.2f} в турбулентном (H2). Сильнее всего сближаются с рынком TRX и XRP, которые в спокойное время живут своей жизнью. DOGE, наоборот, и в турбулентные дни движется сам по себе.")

# 5. Динамика корреляции
f5 = make_subplots(specs=[[{"secondary_y": True}]])
f5.add_trace(go.Scatter(x=mkt.index, y=mkt.roll_corr60, name="средняя корреляция монет, 60д", line=dict(color="#1f4e79")), secondary_y=False)
f5.add_trace(go.Scatter(x=mkt.index, y=mkt.roll_vol60, name="волатильность рынка, 60д", line=dict(color="#c0392b"), opacity=0.7), secondary_y=True)
f5.update_yaxes(title_text="корреляция", secondary_y=False); f5.update_yaxes(title_text="% годовых", secondary_y=True)
f5.update_layout(height=400, legend=dict(orientation="h", y=1.12))
DASH["5. Динамика корреляции"] = (f5, f"Пики корреляции совпадают с крупными обвалами рынка. Ранговая корреляция двух рядов {rho_rc:.2f}: связь есть, но не жёсткая.")

# 6. Внешние факторы
fac_list = ["VIX", "Fear & Greed", "доля негативных новостей (откл.)", "тональность новостей (откл.)", "всплеск числа новостей", "USD/RUB (ЦБ), изм. %"]
fd = F[fac_list].assign(vol=mkt.mkt_vol.shift(-1), regime=mkt.regime_name).dropna()
f6 = go.Figure()
for i, fac in enumerate(fac_list):
    for name, col in REG_COLORS.items():
        sub = fd[fd.regime == name]
        f6.add_trace(go.Scatter(x=sub[fac], y=sub.vol, mode="markers", name=name, legendgroup=name, showlegend=(i == 0),
                                marker=dict(color=col, size=5, opacity=0.55), visible=(i == 0),
                                hovertemplate=f"{fac}: %{{x:.3f}}<br>волатильность завтра: %{{y:.0f}}%<br>%{{text}}<extra></extra>", text=sub.index.strftime("%Y-%m-%d")))
n_r = len(REG_COLORS)
f6.update_layout(height=460, yaxis=dict(title="волатильность рынка на следующий день, % годовых", type="log"),
                 updatemenus=[dict(x=1, y=1.15, xanchor="right", buttons=[
                     dict(label=fac, method="update", args=[{"visible": [j // n_r == i for j in range(n_r * len(fac_list))]}, {"xaxis.title.text": fac}])
                     for i, fac in enumerate(fac_list)])], xaxis_title=fac_list[0])
DASH["6. Внешние факторы"] = (f6, "Выберите фактор в списке. Турбулентные дни (красные) смещены в сторону высокого VIX, низкого индекса страха и жадности и более негативного новостного фона. Облака точек сильно перекрываются: связь есть, но она слабая (H3).")

# 7. Новостной фон
monthly = pd.DataFrame({"новостей": md.news_count, "доля негатива": md.news_neg_share, "волатильность": mkt.mkt_vol}).resample("MS").mean()
f7 = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], specs=[[{"secondary_y": True}, {}]],
                   subplot_titles=("Новостей в день (среднее по месяцу) и волатильность", "Доля тем новостей по режимам"))
f7.add_trace(go.Bar(x=monthly.index, y=monthly["новостей"], name="новостей в день", marker_color="#95a5a6"), 1, 1, secondary_y=False)
f7.add_trace(go.Scatter(x=monthly.index, y=monthly["волатильность"], name="волатильность рынка", line=dict(color="#c0392b")), 1, 1, secondary_y=True)
topic_share = pd.DataFrame({t: md[f"news_topic_{t}"] / md.news_count for t in ["regulation", "hack_scam", "etf_inst", "macro", "exchange", "crash_rally"]}).loc[mkt.index]
topic_share["regime"] = mkt.regime_name
ts_ = topic_share.groupby("regime").mean().T
TOPIC_RU = {"regulation": "регулирование", "hack_scam": "взломы, мошенничество", "etf_inst": "ETF, институционалы", "macro": "макроэкономика", "exchange": "биржи", "crash_rally": "обвалы и ралли"}
for name, col in REG_COLORS.items():
    f7.add_trace(go.Bar(x=[TOPIC_RU[t] for t in ts_.index], y=ts_[name], name=name, marker_color=col, showlegend=False), 1, 2)
f7.update_layout(height=440, legend=dict(orientation="h", y=1.15), barmode="group")
DASH["7. Новостной фон"] = (f7, "Число новостей в корпусе выросло в несколько раз за пять лет, поэтому для анализа я брал не абсолютное число, а всплески относительно последнего месяца. В турбулентные дни растёт доля новостей о биржах и об обвалах, а доля новостей про ETF и регулирование меньше.")

# 8. Внутридневные паттерны
f8 = go.Figure(go.Heatmap(z=heat.values, x=[f"{h_:02d}" for h_ in heat.columns], y=WD, colorscale="Magma_r",
                          hovertemplate="%{y}, %{x}:00 UTC<br>размах: %{z:.2f}%<extra></extra>", colorbar=dict(title="%")))
f8.update_layout(height=360, xaxis_title="час (UTC)", yaxis=dict(autorange="reversed"))
DASH["8. Внутридневные паттерны"] = (f8, "Самые нервные часы 13–16 UTC (16–19 по Москве), когда открываются американские биржи и выходит статистика США. В выходные рынок спокойнее на 20–25%.")

# 9. Монеты и модели
f9 = make_subplots(rows=1, cols=3, column_widths=[0.3, 0.3, 0.4], horizontal_spacing=0.2, subplot_titles=("Кластеры монет", "ROC-кривые на тесте", "Важность признаков"))
pdf = profile_df.reset_index()
CL_COLORS = ["#2e86c1", "#c0392b", "#27ae60", "#8e44ad", "#f39c12"]
for cl, g_ in pdf.groupby("кластер k-means"):
    f9.add_trace(go.Scatter(x=g_["корр. с BTC"], y=g_["волатильность"], mode="markers+text", text=g_.symbol, textposition="top center",
                            marker=dict(size=12, color=CL_COLORS[cl]), name=f"кластер {cl}", showlegend=False), 1, 1)
for name, p_ in probas.items():
    fpr, tpr, _ = roc_curve(test.y, p_)
    f9.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name}: {roc_auc_score(test.y, p_):.3f}", mode="lines"), 1, 2)
f9.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), showlegend=False), 1, 2)
top_ = imp.head(12).iloc[::-1]
f9.add_trace(go.Bar(x=top_["важность (падение AUC)"], y=top_["признак"], orientation="h", marker_color="#2e86c1", showlegend=False), 1, 3)
f9.update_xaxes(title_text="корреляция с BTC", row=1, col=1); f9.update_yaxes(title_text="волатильность, % годовых", row=1, col=1)
f9.update_xaxes(title_text="доля ложных тревог", row=1, col=2); f9.update_yaxes(title_text="доля пойманных", row=1, col=2)
f9.update_layout(height=470, legend=dict(orientation="h", y=-0.25, font=dict(size=10)))
DASH["9. Монеты и модели"] = (f9, f"Слева четыре группы монет по поведению. В центре ROC-кривые: все модели на полном наборе признаков (AUC около {best_auc:.2f}) немного обходят наивный прогноз. Справа видно, что главный признак это всплеск объёма торгов, а не внешние факторы (H4).")

for title, (fig_, note) in DASH.items():
    fig_.update_layout(title=dict(text=title, x=0.01, y=0.98, yanchor="top"), margin=dict(l=60, r=30, t=110, b=50))
print("Разрезов в дашборде:", len(DASH))

# %% [markdown]
# Сохраняю дашборд в HTML: шапка с гипотезой и ключевыми цифрами, таблица вердиктов и девять разрезов с пояснениями. Библиотека plotly.js встраивается в файл один раз, поэтому дашборд работает без интернета.

# %%
kpi = [("дней в исследовании", f"{len(mkt):,}".replace(",", " ")), ("монет", "12"), ("новостей", f"{len(nw):,}".replace(",", " ")),
       ("корреляция: спокойно → турбулентно", f"{h2.loc['pearson'].iloc[0]:.2f} → {h2.loc['pearson'].iloc[1]:.2f}"),
       ("ROC-AUC лучшей модели", f"{best_auc:.3f}"), ("турбулентных дней", f"{(mkt.regime == 2).mean():.0%}")]
kpi_html = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for l, v in kpi)
verd_html = "".join(f"<tr><td>{h}</td><td>{r_['ключевой результат']}</td><td class='{('ok' if r_['вердикт'] == 'подтверждена' else 'part')}'>{r_['вердикт']}</td></tr>"
                    for h, r_ in verdicts.iterrows())
sections = []
for i, (title, (fig_, note)) in enumerate(DASH.items()):
    sections.append(f'<section><p class="note">{note}</p>{fig_.to_html(full_html=False, include_plotlyjs=(i == 0), config={"displaylogo": False, "locale": "ru"})}</section>')
html_page = f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><title>Волатильность и корреляции криптовалютного рынка</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:0;background:#f4f6f8;color:#1d2731}}
header{{background:#1f2d3d;color:#fff;padding:28px 40px}} header h1{{margin:0 0 8px;font-size:26px}} header p{{margin:4px 0;opacity:.85;max-width:1100px;line-height:1.45}}
main{{max-width:1280px;margin:0 auto;padding:20px}} .kpis{{display:flex;flex-wrap:wrap;gap:12px;margin:-36px 0 18px}}
.kpi{{background:#fff;border-radius:8px;padding:14px 18px;flex:1 1 150px;box-shadow:0 1px 3px rgba(0,0,0,.08)}} .kpi .v{{font-size:22px;font-weight:600}} .kpi .l{{font-size:12px;color:#5d6d7e}}
section{{background:#fff;border-radius:8px;padding:12px 18px 6px;margin:0 0 18px;box-shadow:0 1px 3px rgba(0,0,0,.08)}}
.note{{color:#34495e;font-size:14px;line-height:1.45;margin:6px 0}} table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{border-bottom:1px solid #e5e8eb;padding:8px;text-align:left;vertical-align:top}} .ok{{color:#1e8449;font-weight:600}} .part{{color:#b9770e;font-weight:600}}
footer{{color:#7f8c8d;font-size:12px;text-align:center;padding:20px}}
</style></head><body>
<header><h1>Волатильность и корреляции криптовалютного рынка, 2020–2025</h1>
<p><b>Гипотеза:</b> волатильность крипторынка имеет выраженные режимы; в турбулентные периоды монеты движутся синхроннее, а наступление турбулентности можно распознать заранее по рыночным, макроэкономическим и новостным факторам лучше, чем только по прошлой волатильности.</p>
<p>Данные: котировки Binance (CSV/SQLite), Банк России (XML), Binance, CoinGecko, Alternative.me и Yahoo Finance (JSON API), 225 тыс. новостей CoinDesk/CryptoCompare (текст).</p></header>
<main><div class="kpis">{kpi_html}</div>
<section><h3>Проверка гипотезы</h3><table><tr><th>Утверждение</th><th>Результат</th><th>Вердикт</th></tr>{verd_html}</table></section>
{''.join(sections)}
</main><footer>Курсовой проект по дисциплине «Технологии обработки больших данных». Улитин М., ИД24-1, Финансовый университет, 2026. Сформировано {datetime.now():%d.%m.%Y %H:%M}.</footer></body></html>"""
(BASE / "dashboard.html").write_text(html_page, encoding="utf-8")
print(f"dashboard.html: {(BASE / 'dashboard.html').stat().st_size / 2**20:.1f} МБ")

# %% [markdown]
# Несколько разрезов дашборда прямо в ноутбуке (остальные в файле `dashboard.html`):

# %%
DASH["1. Время и режимы рынка"][0].show()
DASH["4. Корреляции по режимам"][0].show()
DASH["6. Внешние факторы"][0].show()

# %% [markdown]
# ### 6.2. Обновление данных и использование результатов
#
# Чтобы дашборд оставался актуальным, достаточно запускать скрипт `scripts/update_data.py` (например, раз в сутки через cron). Он дозагружает новые дневные свечи из Binance в SQLite через UPSERT и обновляет индекс страха и жадности, после чего ноутбук можно перезапустить с `REFRESH = False`: все остальные источники берутся из кеша или дозагружаются.
#
# Как это можно использовать на практике:
# - **риск-менеджмент:** когда модель даёт высокую вероятность турбулентности или резко растёт объём торгов, стоит снижать кредитное плечо и не рассчитывать на диверсификацию внутри крипторынка, потому что корреляции в такие дни растут;
# - **мониторинг:** EWMA-оценка волатильности и разметка режимов считаются за миллисекунды и подходят для ежедневного отчёта по сотням монет;
# - **анализ новостей:** связка «аномальный день → заголовки этого дня» помогает быстро объяснить, что произошло на рынке.
#
# ## Заключение
#
# В работе по методологии CRISP-DM собрана и проанализирована эмпирическая база из четырёх видов источников: реляционного (котировки 12 криптовалют в SQLite), иерархического XML (курсы валют и цены металлов Банка России), JSON API (Binance, CoinGecko, индекс страха и жадности, Yahoo Finance) и неструктурированного текста (225 тысяч новостей). Данные очищены, тексты аннотированы (тональность, темы, упоминания монет) и векторизованы (TF-IDF, LSA, NMF), всё объединено в схему «звезда» в SQLite с аналитической витриной в Parquet. На каждом этапе замерено время и сравнены альтернативные методы.
#
# Главные результаты: волатильность крипторынка кластеризуется и образует устойчивые режимы; в турбулентные периоды монеты движутся заметно синхроннее, и общий рыночный фактор объясняет до трёх четвертей их движения; турбулентность сопровождается ростом VIX, страхом на крипторынке и негативным новостным фоном, но эти факторы в основном реагируют на рынок, а не опережают его; модель на всех факторах лучше модели на одной прошлой волатильности, но главными предикторами остаются рыночные показатели, прежде всего всплеск объёма торгов.
