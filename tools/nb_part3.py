# %% [markdown]
# ## 4. Моделирование (Modeling)
#
# ### 4.1. Как измерять волатильность
#
# Волатильность нельзя наблюдать напрямую, её приходится оценивать. Сравниваю три классические оценки:
#
# 1. **Close-to-close:** стандартное отклонение логарифмических доходностей за скользящее окно (30 дней). Самая простая и самая шумная оценка, учитывает только цену закрытия.
# 2. **Паркинсона (Parkinson, 1980):** использует дневной размах `ln(High/Low)`. Даёт оценку волатильности по каждому дню отдельно и примерно в пять раз эффективнее close-to-close, потому что учитывает, как далеко цена уходила внутри дня.
# 3. **Гармана-Класса (Garman-Klass, 1980):** добавляет к размаху цены открытия и закрытия.
#
# Все значения перевожу в годовые проценты (умножаю на √365: крипторынок работает 365 дней в году).

# %%
ANN = np.sqrt(365)
with timer("анализ", "Оценки волатильности: close-to-close, Паркинсон, Гарман-Класс", len(wide)):
    w = wide.sort_values(["symbol", "date"]).copy()
    hl = np.log(w.high / w.low)
    co = np.log(w.close / w.open)
    w["vol_park"] = np.sqrt(hl**2 / (4 * np.log(2))) * ANN * 100
    w["vol_gk"] = np.sqrt((0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).clip(lower=0)) * ANN * 100
    w["vol_cc30"] = w.groupby("symbol").log_ret.transform(lambda r: r.rolling(30, min_periods=20).std()) * ANN * 100
    w["vol_park7"] = w.groupby("symbol").vol_park.transform(lambda v: v.rolling(7, min_periods=5).mean())
    w["vol_park30"] = w.groupby("symbol").vol_park.transform(lambda v: v.rolling(30, min_periods=20).mean())
    wide = w

est = wide.groupby("symbol")[["vol_cc30", "vol_park30", "vol_gk"]].median().round(1)
est.columns = ["close-to-close 30д", "Паркинсон (сред. 30д)", "Гарман-Класс (дневная)"]
print("Медианная годовая волатильность, %:")
display(est.sort_values("close-to-close 30д"))
print("Корреляция оценок между собой (Спирмен):")
wide[["vol_cc30", "vol_park30", "vol_gk"]].corr("spearman").round(3)

# %% [markdown]
# Все три оценки ранжируют монеты практически одинаково. Самая спокойная монета BTC (около 50% годовых), за ней TRX и BNB, самые волатильные SOL и AVAX (около 100%). Для сравнения: у индекса S&P 500 обычная волатильность 15–20% годовых, то есть даже биткоин колеблется в два-три раза сильнее фондового рынка. Скользящие оценки close-to-close и Паркинсона почти совпадают (ρ = 0,96). Дневная оценка Гармана-Класса коррелирует с ними слабее (около 0,63), потому что это значение за один день без сглаживания, и в нём больше шума. Дальше основной оценкой дневной волатильности беру оценку Паркинсона: она даёт значение по каждому дню и не требует окна.
#
# Для рынка в целом строю равновзвешенный индекс: средняя доходность и медианная волатильность Паркинсона по всем монетам, торговавшимся в этот день.

# %%
with timer("анализ", "Рыночный индекс и рыночная волатильность", len(wide)):
    rets = wide.pivot(index="date", columns="symbol", values="log_ret")
    vols = wide.pivot(index="date", columns="symbol", values="vol_park")
    mkt = pd.DataFrame({"mkt_ret": rets.mean(axis=1), "mkt_vol": vols.median(axis=1)})
    mkt["mkt_vol7"] = mkt.mkt_vol.rolling(7, min_periods=5).mean()
    mkt["mkt_vol30"] = mkt.mkt_ret.rolling(30, min_periods=20).std() * ANN * 100
    mkt["mkt_index"] = np.exp(mkt.mkt_ret.fillna(0).cumsum()) * 100

fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot(mkt.index, mkt.mkt_index, color="#1f4e79")
ax[0].set_yscale("log"); ax[0].set_title("Равновзвешенный индекс 12 монет (01.01.2020 = 100, лог. шкала)")
ax[1].plot(mkt.index, mkt.mkt_vol, color="#bbbbbb", lw=0.6, label="дневная (Паркинсон)")
ax[1].plot(mkt.index, mkt.mkt_vol7, color="#c0392b", lw=1.2, label="среднее за 7 дней")
ax[1].set_title("Медианная волатильность рынка, % годовых"); ax[1].legend()
plt.tight_layout(); plt.savefig(FIG / "fig01_index_vol.png", dpi=200); plt.show()

# %% [markdown]
# Уже на графике видно, что волатильность не постоянна: она собирается во всплески (март 2020, январь и май 2021, май и ноябрь 2022, март 2024), между которыми идут долгие спокойные периоды. Именно это свойство проверяет гипотеза H1.
#
# ### 4.2. Проверка H1: кластеризация волатильности
#
# Если волатильность кластеризуется, то сами доходности почти не автокоррелированы (иначе рынок был бы легко предсказуем), а вот их квадраты, то есть «сила» движения без знака, сильно автокоррелированы. Проверяю это тремя способами:
# - **тест Льюнга-Бокса** на автокорреляцию до 10-го лага для доходностей и для их квадратов;
# - **тест ARCH-LM Энгла**: нулевая гипотеза в том, что условная дисперсия постоянна;
# - **модель GARCH(1,1)** со скошенным t-распределением: параметр `alpha` показывает реакцию на вчерашний шок, `beta` показывает инерцию, а их сумма (персистентность) близка к 1, если всплески затухают медленно.

# %%
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf
from arch import arch_model

h1_rows = []
garch_models = {}
with timer("анализ", "H1: Льюнг-Бокс, ARCH-LM, GARCH(1,1) по 12 монетам"):
    for s in SYMBOLS:
        r = rets[s].dropna() * 100
        lb_r = acorr_ljungbox(r, lags=[10])["lb_pvalue"].iloc[0]
        lb_r2 = acorr_ljungbox(r**2, lags=[10])["lb_pvalue"].iloc[0]
        arch_p = het_arch(r, nlags=10)[1]
        res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="skewt").fit(disp="off")
        garch_models[s] = res
        a, b = res.params["alpha[1]"], res.params["beta[1]"]
        ab = a + b
        h1_rows.append({"монета": s, "наблюдений": len(r),
                        "ACF(1) доходностей": acf(r, nlags=1)[1], "ACF(1) квадратов": acf(r**2, nlags=1)[1],
                        "LB p (доходности)": lb_r, "LB p (квадраты)": lb_r2, "ARCH-LM p": arch_p,
                        "alpha": a, "beta": b, "alpha+beta": ab,
                        "полураспад шока, дней": f"{np.log(0.5) / np.log(ab):.0f}" if ab < 0.999 else "∞ (IGARCH)"})
h1 = pd.DataFrame(h1_rows).set_index("монета")
h1.round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
r = rets["BTC"].dropna()
lags = np.arange(1, 31)
ax[0].bar(lags, acf(r, nlags=30)[1:], color="#7f8c8d"); ax[0].set_title("BTC: автокорреляция доходностей")
ax[1].bar(lags, acf(r**2, nlags=30)[1:], color="#c0392b"); ax[1].set_title("BTC: автокорреляция квадратов доходностей")
for a_ in ax:
    a_.axhline(1.96 / np.sqrt(len(r)), ls="--", c="k", lw=0.8); a_.axhline(-1.96 / np.sqrt(len(r)), ls="--", c="k", lw=0.8)
    a_.set_xlabel("лаг, дней")
plt.tight_layout(); plt.savefig(FIG / "fig02_acf.png", dpi=200); plt.show()

share_arch = (h1["ARCH-LM p"] < 0.05).mean()
print(f"ARCH-эффект значим (p < 0,05) у {share_arch:.0%} монет; медианная персистентность alpha+beta = {h1['alpha+beta'].median():.3f}")

# %% [markdown]
# **Вывод по H1.** Тест ARCH-LM отвергает гипотезу о постоянной дисперсии у всех 12 монет. Тест Льюнга-Бокса для квадратов доходностей тоже значим у всех. Формально у большинства монет значима и автокорреляция самих доходностей, но по величине она слабая (ACF первого лага по модулю обычно меньше 0,1), и на графике для BTC видно, насколько автокорреляция квадратов выше и дольше держится.
#
# Сумма `alpha + beta` в GARCH(1,1) у всех монет от 0,96 до 1. У пяти монет (BTC, ETH, XRP, DOGE, TRX) она фактически равна 1: это так называемый интегрированный GARCH, при котором шок волатильности почти не затухает в пределах выборки. У остальных «полураспад» шока занимает от двух недель до нескольких месяцев. **H1 подтверждается:** за бурным днём действительно чаще следует бурный, и прошлую волатильность имеет смысл использовать для прогноза.
#
# Интересно разделение по параметрам. У BTC и ETH маленький `alpha` (около 0,07–0,09) и большой `beta`: их волатильность меняется плавно и медленно. У DOGE, XRP и TRX `alpha` в 2–5 раз больше: они резко реагируют на отдельные шоки. Это монеты, цена которых сильно зависит от собственных новостей (твиты о DOGE, суд SEC против Ripple).
#
# ### 4.3. Сравнение методов прогноза волатильности
#
# Раз волатильность кластеризуется, её можно прогнозировать. Сравниваю три метода прогноза волатильности на завтра:
# 1. **Скользящее окно**: стандартное отклонение за последние 30 дней. Все дни окна весят одинаково.
# 2. **EWMA (RiskMetrics, λ = 0,94)**: экспоненциальное сглаживание квадратов доходностей. Свежие дни весят больше.
# 3. **GARCH(1,1)**: параметры оцениваются на обучающем периоде (2020–2023), прогнозы на 2024 год и январь 2025 строятся с этими фиксированными параметрами.
#
# Фактом считаю волатильность Паркинсона следующего дня. Метрики: RMSE, корреляция прогноза с фактом и функция потерь QLIKE, которая устойчива к шуму в оценке факта и стандартна для сравнения прогнозов волатильности (Patton, 2011).

# %%
SPLIT = pd.Timestamp("2024-01-01")

def qlike(real_var, fc_var):
    return np.mean(real_var / fc_var - np.log(real_var / fc_var) - 1)

fc_rows = []
for s in SYMBOLS:
    r = rets[s].dropna() * 100
    real = (vols[s] / ANN).reindex(r.index)            # дневная волатильность Паркинсона в %
    target = real.shift(-1)                             # факт следующего дня
    test = (r.index >= SPLIT) & target.notna().values & (target > 0).values

    t0 = time.perf_counter()
    f_roll = r.rolling(30).std()
    t_roll = time.perf_counter() - t0

    t0 = time.perf_counter()
    f_ewma = np.sqrt((r**2).ewm(alpha=1 - 0.94, adjust=False).mean())
    t_ewma = time.perf_counter() - t0

    t0 = time.perf_counter()
    split_loc = int((r.index < SPLIT).sum())
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="skewt")
    res = am.fit(last_obs=split_loc, disp="off")
    f_g = np.sqrt(res.forecast(horizon=1, start=split_loc, reindex=True).variance["h.1"])
    t_garch = time.perf_counter() - t0

    for name, f, t in [("Скользящее окно 30д", f_roll, t_roll), ("EWMA λ=0.94", f_ewma, t_ewma), ("GARCH(1,1)", f_g, t_garch)]:
        y, yh = target[test], f[test]
        ok = yh.notna() & (yh > 0)
        y, yh = y[ok], yh[ok]
        fc_rows.append({"монета": s, "метод": name, "RMSE": np.sqrt(np.mean((y - yh) ** 2)),
                        "корреляция": np.corrcoef(y, yh)[0, 1], "QLIKE": qlike(y**2, yh**2), "время, с": t})

fc = pd.DataFrame(fc_rows)
for name, g in fc.groupby("метод"):
    TIMINGS.append({"этап": "анализ", "метод": f"Прогноз волатильности: {name} (12 монет)", "сек": round(g["время, с"].sum(), 4), "строк": len(wide)})
fc_summary = fc.groupby("метод")[["RMSE", "корреляция", "QLIKE", "время, с"]].mean()
fc_summary["побед по QLIKE"] = fc.loc[fc.groupby("монета").QLIKE.idxmin()].метод.value_counts()
fc_summary = fc_summary.fillna(0).sort_values("QLIKE")
fc_summary.round(4)

# %% [markdown]
# **Вывод.** GARCH(1,1) выиграл по QLIKE у всех 12 монет и дал самую высокую корреляцию прогноза с фактом (около 0,40 против 0,34 у EWMA и 0,28 у скользящего окна). По RMSE EWMA чуть лучше, но RMSE сильно зависит от нескольких дней с огромными выбросами, поэтому для волатильности его обычно не используют как основную метрику. Простое скользящее окно хуже по всем метрикам: оно одинаково учитывает вчерашний день и день месячной давности и поздно реагирует на смену режима.
#
# Цена точности в скорости: GARCH требует численной оптимизации и работает в сотни раз дольше, чем EWMA (сотые доли секунды на монету против долей миллисекунды). На 12 монетах это незаметно, но при мониторинге тысяч инструментов в реальном времени разница уже важна. Практический вывод: для массового мониторинга подойдёт EWMA, для точной оценки риска по ключевым активам GARCH.
#
# ### 4.4. Выделение режимов рынка: сравнение четырёх методов
#
# Чтобы проверить H2 и H3, нужно разметить каждый день как спокойный, обычный или турбулентный. Единственно правильной разметки не существует, поэтому сравниваю четыре метода:
#
# 1. **Квантили:** терцили средней за 7 дней волатильности рынка. Самый простой и прозрачный метод.
# 2. **K-means** (k = 3) по трём признакам: логарифмы волатильности за 7 и 30 дней и средний модуль доходности за 7 дней.
# 3. **Гауссова смесь (GMM)** на тех же признаках. В отличие от k-means, кластеры могут быть разного размера и формы, и для каждого дня есть вероятность принадлежности к режиму.
# 4. **Марковская модель переключения режимов** (Hamilton, 1989) на доходностях рынка с разной дисперсией в каждом режиме. Это единственный метод, который явно учитывает, что режимы держатся долго и переключаются с определённой вероятностью.
#
# Метки кластеров у k-means, GMM и марковской модели произвольные, поэтому упорядочиваю их по средней волатильности: 0 спокойный, 1 обычный, 2 турбулентный.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

REG_NAMES = {0: "спокойный", 1: "обычный", 2: "турбулентный"}
mk = mkt.dropna(subset=["mkt_vol7", "mkt_vol30"]).copy()
Xr = np.column_stack([np.log(mk.mkt_vol7), np.log(mk.mkt_vol30), mk.mkt_ret.abs().rolling(7, min_periods=1).mean()])
Xr = StandardScaler().fit_transform(Xr)

def order_labels(labels, vol):
    """Перенумеровывает кластеры по возрастанию средней волатильности."""
    order = pd.Series(vol).groupby(labels).mean().sort_values().index
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).values

regimes = pd.DataFrame(index=mk.index)
with timer("анализ", "Режимы: квантили (терцили)", len(mk)):
    regimes["квантили"] = pd.qcut(mk.mkt_vol7, 3, labels=False).values
with timer("анализ", "Режимы: k-means (k=3)", len(mk)):
    regimes["k-means"] = order_labels(KMeans(3, n_init=20, random_state=SEED).fit_predict(Xr), mk.mkt_vol7.values)
with timer("анализ", "Режимы: гауссова смесь (GMM)", len(mk)):
    gmm = GaussianMixture(3, covariance_type="full", n_init=5, random_state=SEED).fit(Xr)
    regimes["GMM"] = order_labels(gmm.predict(Xr), mk.mkt_vol7.values)
warnings.filterwarnings("ignore")
with timer("анализ", "Режимы: марковская модель переключения (3 режима)", len(mk)):
    msm = MarkovRegression(mk.mkt_ret * 100, k_regimes=3, trend="c", switching_variance=True).fit(disp=False, search_reps=10)
    regimes["Марков"] = order_labels(msm.smoothed_marginal_probabilities.values.argmax(axis=1), mk.mkt_vol7.values)

agree = pd.DataFrame(index=regimes.columns, columns=regimes.columns, dtype=float)
for a_ in regimes.columns:
    for b_ in regimes.columns:
        agree.loc[a_, b_] = adjusted_rand_score(regimes[a_], regimes[b_])
print("Доля дней в каждом режиме:")
display(regimes.apply(lambda c: c.map(REG_NAMES).value_counts(normalize=True)).round(3))
print("Согласованность разметок (скорректированный индекс Рэнда, 1 = полное совпадение):")
agree.round(3)

# %%
print("Средняя волатильность рынка и средняя продолжительность режима по методам:")
dur = {}
for col in regimes.columns:
    runs = (regimes[col] != regimes[col].shift()).cumsum()
    d = regimes.groupby(runs)[col].agg(["first", "size"]).groupby("first")["size"].mean()
    dur[col] = d.rename(REG_NAMES)
display(pd.DataFrame(dur).round(1).rename_axis("режим"))
sig = msm.params.filter(like="sigma2")
print("Марковская модель: волатильность в каждом режиме, % годовых:",
      np.round(np.sort(np.sqrt(sig.values)) * ANN, 1))
print("Средняя волатильность рынка за 7 дней по режимам (k-means), % годовых:")
mk.mkt_vol7.groupby(regimes["k-means"].map(REG_NAMES)).mean().round(1)

# %% [markdown]
# Методы согласуются умеренно (индекс Рэнда от 0,27 до 0,60), и это нормально: они по-разному понимают, что такое «турбулентность».
# - Квантили по построению делят дни на три равные части, поэтому турбулентным оказывается каждый третий день. Это слишком много для по-настоящему нервного рынка.
# - K-means и GMM сами находят границы: турбулентных дней у них 13% и 8%, и эти две разметки согласуются лучше всего (0,60).
# - Марковская модель работает с дневными доходностями без сглаживания, поэтому её «турбулентный» режим описывает только редкие дни обвалов (около 2% дней, в среднем по 2–3 дня подряд). Оценённая волатильность в её трёх режимах составляет примерно 39%, 83% и 256% годовых, то есть в кризисные дни рынок колеблется в шесть раз сильнее, чем в спокойные.
#
# По k-means средняя волатильность рынка за 7 дней в спокойном режиме около 51% годовых, в обычном около 82%, в турбулентном около 154%. Средняя продолжительность режимов от недели до двух: режим не переключается каждый день, и это ещё одно подтверждение H1.
#
# **Для дальнейшего анализа беру разметку k-means.** Она опирается на несколько признаков сразу (в отличие от квантилей), даёт устойчивые продолжительные режимы (в отличие от марковской модели) и не требует предположения о нормальности кластеров (в отличие от GMM). Терцили оставляю как проверку на устойчивость: ключевые выводы ниже я пересчитал и по ним.

# %%
REGIME_METHOD = "k-means"
mkt["regime"] = regimes[REGIME_METHOD].reindex(mkt.index)
mkt["regime_name"] = mkt.regime.map(REG_NAMES)
wide = wide.merge(mkt[["mkt_ret", "mkt_vol", "mkt_vol7", "mkt_vol30", "regime", "regime_name"]], left_on="date", right_index=True, how="left")

fig, ax = plt.subplots(figsize=(12, 3.8))
colors = {0: "#d5f5e3", 1: "#fdebd0", 2: "#f5b7b1"}
for k, c in colors.items():
    ax.fill_between(mkt.index, 0, mkt.mkt_vol7.max() * 1.05, where=mkt.regime == k, color=c, step="mid", label=REG_NAMES[k])
ax.plot(mkt.index, mkt.mkt_vol7, color="#1f2d3d", lw=1)
ax.set_ylim(0, mkt.mkt_vol7.max() * 1.05)
ax.set_title("Режимы рынка (k-means) и волатильность за 7 дней, % годовых"); ax.legend(loc="upper right", ncol=3)
plt.tight_layout(); plt.savefig(FIG / "fig03_regimes.png", dpi=200); plt.show()

# %% [markdown]
# ### 4.5. Проверка H2: корреляции в спокойном и турбулентном режиме
#
# Сравниваю матрицы корреляций доходностей в спокойные и турбулентные дни. Считаю двумя способами:
# - **Пирсон** измеряет линейную связь, но чувствителен к выбросам, а в турбулентный режим их много;
# - **Спирмен** считается по рангам и устойчив к выбросам.
#
# Различие проверяю тремя способами:
# 1. для каждой пары монет **z-тестом Фишера** для двух независимых корреляций;
# 2. для средней корреляции **перестановочным тестом с циклическим сдвигом**: разметку режимов сдвигаю на случайное число дней 2000 раз. Обычная перестановка дней здесь некорректна, потому что режимы длятся неделями и дни внутри них зависимы, а циклический сдвиг сохраняет эту структуру;
# 3. через **долю дисперсии первой главной компоненты** (absorption ratio, Kritzman et al., 2011): чем она выше, тем больше монет движутся как одна.

# %%
from scipy import stats
from sklearn.decomposition import PCA

def mean_offdiag(c):
    v = c.values[np.triu_indices_from(c.values, k=1)]
    return np.nanmean(v)

R = rets.loc[mkt.index].copy()
lab = mkt.regime
corr_tables, h2_rows = {}, []
with timer("анализ", "H2: матрицы корреляций Пирсона и Спирмена по режимам"):
    for method in ["pearson", "spearman"]:
        for k in [0, 2]:
            c = R[lab == k].corr(method=method, min_periods=60)
            corr_tables[(method, k)] = c
        h2_rows.append({"метод": method, "средняя корр. (спокойный)": mean_offdiag(corr_tables[(method, 0)]),
                        "средняя корр. (турбулентный)": mean_offdiag(corr_tables[(method, 2)])})

# z-тест Фишера по парам (Пирсон)
n0, n2 = (lab == 0).sum(), (lab == 2).sum()
pairs = []
c0, c2 = corr_tables[("pearson", 0)], corr_tables[("pearson", 2)]
for i, a_ in enumerate(SYMBOLS):
    for b_ in SYMBOLS[i + 1:]:
        n_a = R.loc[lab == 0, [a_, b_]].dropna().shape[0]
        n_b = R.loc[lab == 2, [a_, b_]].dropna().shape[0]
        z = (np.arctanh(c2.loc[a_, b_]) - np.arctanh(c0.loc[a_, b_])) / np.sqrt(1 / (n_a - 3) + 1 / (n_b - 3))
        pairs.append({"пара": f"{a_}-{b_}", "r спокойный": c0.loc[a_, b_], "r турбулентный": c2.loc[a_, b_],
                      "z": z, "p": 2 * (1 - stats.norm.cdf(abs(z)))})
pairs = pd.DataFrame(pairs)
print(f"Пар, где корреляция в турбулентный режим значимо выше: {((pairs.z > 0) & (pairs.p < 0.05)).sum()} из {len(pairs)}; "
      f"значимо ниже: {((pairs.z < 0) & (pairs.p < 0.05)).sum()}")

# перестановочный тест с циклическим сдвигом
with timer("анализ", "H2: перестановочный тест (2000 циклических сдвигов)"):
    rng = np.random.default_rng(SEED)
    Rv = R.values
    def diff_for(labels):
        m2 = labels == 2; m0 = labels == 0
        c_hi = pd.DataFrame(Rv[m2]).corr(min_periods=60).values
        c_lo = pd.DataFrame(Rv[m0]).corr(min_periods=60).values
        iu = np.triu_indices(c_hi.shape[0], 1)
        return np.nanmean(c_hi[iu]) - np.nanmean(c_lo[iu])
    obs = diff_for(lab.values)
    null = np.array([diff_for(np.roll(lab.values, rng.integers(60, len(lab) - 60))) for _ in range(2000)])
    p_perm = (np.sum(null >= obs) + 1) / (len(null) + 1)
    lab_q_vals = regimes["квантили"].reindex(R.index).values
    obs_q = diff_for(lab_q_vals)
    null_q = np.array([diff_for(np.roll(lab_q_vals, rng.integers(60, len(lab) - 60))) for _ in range(2000)])
    p_perm_q = (np.sum(null_q >= obs_q) + 1) / (len(null_q) + 1)

# absorption ratio
def absorption(X):
    X = X.dropna()
    return PCA(1).fit(StandardScaler().fit_transform(X)).explained_variance_ratio_[0]
full_coins = [s for s in SYMBOLS if R[s].notna().mean() > 0.95]
ar0, ar2 = absorption(R.loc[lab == 0, full_coins]), absorption(R.loc[lab == 2, full_coins])

h2 = pd.DataFrame(h2_rows).set_index("метод")
h2["разница"] = h2.iloc[:, 1] - h2.iloc[:, 0]
display(h2.round(3))
print(f"Перестановочный тест (k-means): наблюдаемая разница {obs:.3f}, p-value = {p_perm:.4f}")
print(f"Перестановочный тест (квантили): наблюдаемая разница {obs_q:.3f}, p-value = {p_perm_q:.4f}")
print(f"Доля дисперсии 1-й главной компоненты ({len(full_coins)} монет с полной историей): спокойный {ar0:.1%}, турбулентный {ar2:.1%}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
for a_, k, title in [(ax[0], 0, "Спокойный режим"), (ax[1], 2, "Турбулентный режим")]:
    c = corr_tables[("pearson", k)].loc[SYMBOLS, SYMBOLS]
    im = a_.imshow(c, vmin=0, vmax=1, cmap="YlOrRd")
    a_.set_xticks(range(len(SYMBOLS))); a_.set_xticklabels(SYMBOLS, rotation=90)
    a_.set_yticks(range(len(SYMBOLS))); a_.set_yticklabels(SYMBOLS)
    a_.set_title(f"{title}: средняя r = {mean_offdiag(c):.2f}"); a_.grid(False)
    for i in range(len(SYMBOLS)):
        for j in range(len(SYMBOLS)):
            a_.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, ax=ax, shrink=0.8)
plt.savefig(FIG / "fig04_corr_regimes.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# Посмотрим и на динамику: скользящая средняя попарная корреляция за 60 дней рядом с волатильностью рынка за те же 60 дней.

# %%
with timer("анализ", "Скользящая средняя попарная корреляция (окно 60 дней)"):
    rc = R.rolling(60, min_periods=40).corr()
    roll_corr = rc.groupby(level=0).apply(lambda m: mean_offdiag(m.droplevel(0)))
    mkt["roll_corr60"] = roll_corr
    mkt["roll_vol60"] = mkt.mkt_ret.rolling(60, min_periods=40).std() * ANN * 100
rho_rc = mkt[["roll_corr60", "roll_vol60"]].corr("spearman").iloc[0, 1]

fig, ax1 = plt.subplots(figsize=(12, 3.8))
ax1.plot(mkt.index, mkt.roll_corr60, color="#1f4e79", label="средняя корреляция (60д)")
ax1.set_ylabel("корреляция", color="#1f4e79")
ax2 = ax1.twinx(); ax2.plot(mkt.index, mkt.roll_vol60, color="#c0392b", alpha=0.7, label="волатильность рынка (60д)")
ax2.set_ylabel("% годовых", color="#c0392b"); ax2.grid(False)
ax1.set_title(f"Корреляция между монетами и волатильность рынка (Спирмен между рядами = {rho_rc:.2f})")
plt.tight_layout(); plt.savefig(FIG / "fig05_rolling_corr.png", dpi=200); plt.show()

# проверка устойчивости: те же расчёты при разметке квантилями
lab_q = regimes["квантили"].reindex(R.index)
rob = {k: mean_offdiag(R[lab_q == k].corr(min_periods=60)) for k in [0, 2]}
print(f"Устойчивость (разметка квантилями): спокойный {rob[0]:.3f}, турбулентный {rob[2]:.3f}")
print(f"Ранговая корреляция скользящей корреляции и скользящей волатильности: {rho_rc:.3f}")

# %% [markdown]
# **Вывод по H2.** Направление эффекта однозначное: в турбулентный режим средняя попарная корреляция выше, чем в спокойный, по Пирсону (0,66 против 0,52) и по Спирмену (0,68 против 0,59). По z-тесту Фишера корреляция значимо выросла у 40 пар монет из 66 и значимо снизилась только у 2. Доля первой главной компоненты выросла с 57% до 74%: в турбулентные дни один общий фактор объясняет три четверти движения рынка.
#
# Скользящая корреляция за 60 дней тоже растёт вместе со скользящей волатильностью, но связь умеренная (ранговая корреляция двух рядов около 0,29). На графике видно, что пики корреляции совпадают с крупными обвалами (март 2020, май 2021, июнь и ноябрь 2022, август 2024).
#
# Однако самый строгий тест, перестановка с циклическим сдвигом режимов, не позволяет отвергнуть случайность на уровне 5%. Объясняю это так: режимы длятся неделями, их немного (по сути, несколько крупных эпизодов за пять лет), и при сдвиге разметки турбулентные периоды часто попадают на другие бурные недели. Эффективный размер выборки здесь гораздо меньше числа дней. Разметка квантилями даёт тот же знак разницы, но меньшую величину.
#
# Итог: **H2 подтверждается частично.** Рост корреляций в турбулентные периоды устойчив по направлению и подтверждается попарными тестами и анализом главных компонент, но с учётом длительности режимов статистическая надёжность вывода умеренная. Для более строгой проверки нужна более длинная история (например, с 2017 года, но тогда меньше монет).
#
# Практический смысл: диверсификация внутри крипторынка перестаёт работать именно тогда, когда она нужнее всего. В спокойные дни альткоины частично живут своей жизнью, а в панику всё падает вместе с биткоином.
#
# Обратите внимание на ограничение, которое важно для защиты: при высокой волатильности корреляция растёт отчасти механически (эффект, описанный Forbes и Rigobon, 2002), потому что общий шок сильнее шумов отдельных монет. Поэтому я не утверждаю, что связь между монетами «меняется по природе», а говорю, что в турбулентные периоды общий рыночный фактор доминирует. Для риск-менеджмента важен именно этот факт, а не его причина.
#
# ### 4.6. Кластеризация монет по поведению
#
# Теперь группирую сами монеты: какие из них ведут себя похоже. Для каждой монеты считаю профиль за период, когда торговались все 12 (с октября 2020 года): годовая волатильность, бета и корреляция с BTC, асимметрия и эксцесс доходностей, максимальная просадка, доля дней с движением больше 10%, корреляция с рынком в турбулентный режим.
#
# Эксцесс беру в логарифме: у DOGE он равен 124, у остальных монет от 3 до 42. Без логарифма один этот признак полностью определял бы результат кластеризации, и k-means просто отделил бы DOGE от всех остальных.
#
# Сравниваю два подхода:
# 1. **K-means** по стандартизированному профилю. Число кластеров выбираю по силуэту.
# 2. **Иерархическая кластеризация** по корреляционному расстоянию `1 − ρ` (средняя связь). Это классический подход для финансовых активов (Mantegna, 1999): похожими считаются монеты, которые движутся вместе, а не те, у которых похожи статистики.

# %%
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform

common = R.loc["2020-10-01":].dropna()
prof_rows = []
for s in SYMBOLS:
    r = common[s]
    price = np.exp(r.cumsum())
    beta = np.cov(r, common["BTC"])[0, 1] / common["BTC"].var()
    prof_rows.append({"symbol": s, "волатильность": r.std() * ANN * 100, "бета к BTC": beta,
                      "корр. с BTC": r.corr(common["BTC"]), "асимметрия": r.skew(), "log эксцесса": np.log(r.kurt()),
                      "макс. просадка": (price / price.cummax() - 1).min() * 100,
                      "доля дней |r|>10%": (r.abs() > 0.1).mean() * 100,
                      "корр. с рынком (турб.)": r[lab.reindex(common.index) == 2].corr(common.mean(axis=1)[lab.reindex(common.index) == 2])})
profile_df = pd.DataFrame(prof_rows).set_index("symbol")
Xp = StandardScaler().fit_transform(profile_df)

with timer("анализ", "Кластеризация монет: k-means (k=2..5, силуэт)"):
    sil = {k: silhouette_score(Xp, KMeans(k, n_init=20, random_state=SEED).fit_predict(Xp)) for k in range(2, 6)}
    k_best = max(sil, key=sil.get)
    profile_df["кластер k-means"] = KMeans(k_best, n_init=20, random_state=SEED).fit_predict(Xp)

with timer("анализ", "Кластеризация монет: иерархическая (1 − ρ, средняя связь)"):
    dist = 1 - common.corr()
    Z = linkage(squareform(dist.values, checks=False), method="average")
    # fcluster возвращает метки в порядке столбцов матрицы, поэтому сопоставляю их по имени монеты
    profile_df["кластер иерарх."] = pd.Series(fcluster(Z, k_best, criterion="maxclust") - 1, index=common.columns).reindex(profile_df.index)

print("Силуэт по числу кластеров:", {k: round(v, 3) for k, v in sil.items()}, "-> выбрано k =", k_best)
print("Согласованность двух разметок (ARI):", round(adjusted_rand_score(profile_df["кластер k-means"], profile_df["кластер иерарх."]), 3))
display(profile_df.round(2).sort_values("волатильность"))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
dendrogram(Z, labels=common.columns.tolist(), ax=ax[0], color_threshold=Z[-(k_best - 1), 2])
ax[0].set_title("Дендрограмма по расстоянию 1 − ρ"); ax[0].set_ylabel("1 − корреляция")
sc = ax[1].scatter(profile_df["корр. с BTC"], profile_df["волатильность"], c=profile_df["кластер k-means"], cmap="Set1", s=90)
for s, row in profile_df.iterrows():
    ax[1].annotate(s, (row["корр. с BTC"], row["волатильность"]), xytext=(4, 4), textcoords="offset points")
ax[1].set_xlabel("корреляция с BTC"); ax[1].set_ylabel("волатильность, % годовых"); ax[1].set_title("Профили монет (цвет: кластер k-means)")
plt.tight_layout(); plt.savefig(FIG / "fig06_clusters.png", dpi=200); plt.show()

# %% [markdown]
# По силуэту лучшее разбиение k-means состоит из четырёх групп, и они хорошо интерпретируются:
# 1. **BTC и ETH**: «ядро» рынка, самая низкая волатильность, бета около 1;
# 2. **BNB, TRX, XRP**: монеты с низкой корреляцией с BTC и положительной асимметрией (редкие резкие взлёты на собственных новостях);
# 3. **ADA, AVAX, DOT, LINK, LTC, SOL**: альткоины с высокой бетой (больше 1) и большими просадками, то есть «усиленный биткоин»;
# 4. **DOGE**: мем-монета, отдельный случай с экстремальным эксцессом.
#
# Иерархическая кластеризация по корреляциям видит рынок по-другому. Почти все монеты попадают в один большой кластер, а отдельно стоят DOGE, TRX и XRP, у которых корреляция с остальными самая низкая (на дендрограмме они присоединяются последними). Поэтому индекс Рэнда между двумя разбиениями невысокий: k-means группирует по форме распределения доходностей, а иерархический метод группирует по синхронности движения. Оба подхода сходятся в главном: есть плотно связанное ядро и несколько монет «со своей историей». Секторная классификация из справочника в кластеризации не участвовала, но группа 3 почти целиком состоит из платформ смарт-контрактов, а это значит, что поведение монеты связано с её типом.
#
# ### 4.7. Проверка H3: какие внешние факторы сопровождают турбулентность
#
# Собираю дневные рыночные факторы и сравниваю их распределения в спокойном и турбулентном режимах. Использую критерий Манна-Уитни, потому что распределения факторов далеки от нормальных. Размер эффекта оцениваю ранговой бисериальной корреляцией (от −1 до 1). Дополнительно считаю корреляцию Спирмена каждого фактора с волатильностью рынка в тот же день и на следующий день: вторая важнее для прогноза.

# %%
md = market_daily.copy()
F = pd.DataFrame(index=md.index)
F["Fear & Greed"] = md.fng
F["Fear & Greed, изменение за 7д"] = md.fng.diff(7)
F["VIX"] = md.vix
F["|доходность S&P 500|, %"] = np.log(md.sp500).diff().abs() * 100
F["доходность Nasdaq, %"] = np.log(md.nasdaq).diff() * 100
F["индекс доллара DXY, изм. %"] = np.log(md.dxy).diff() * 100
F["золото (Yahoo), изм. %"] = np.log(md.gold).diff() * 100
F["USD/RUB (ЦБ), изм. %"] = np.log(md.rub_per_USD).diff() * 100
F["золото (ЦБ), изм. %"] = np.log(md.metal_gold_rub_g).diff() * 100
def dev30(x):
    """Отклонение от среднего за предыдущие 30 дней: убирает долгосрочный тренд."""
    return x - x.rolling(30, min_periods=10).mean().shift(1)
F["всплеск числа новостей"] = dev30(np.log1p(md.news_count))
F["тональность новостей (откл.)"] = dev30(md.news_sent_mean)
F["доля негативных новостей (откл.)"] = dev30(md.news_neg_share)
for t in ["regulation", "hack_scam", "etf_inst", "macro", "exchange", "crash_rally"]:
    F[f"доля темы {t} (откл.)"] = dev30(md[f"news_topic_{t}"] / md.news_count.replace(0, np.nan))
F = F.loc[mkt.index]

h3_rows = []
with timer("анализ", "H3: Манн-Уитни и корреляции 18 факторов"):
    for col in F.columns:
        x0, x2 = F.loc[lab == 0, col].dropna(), F.loc[lab == 2, col].dropna()
        u, p = stats.mannwhitneyu(x2, x0, alternative="two-sided")
        h3_rows.append({"фактор": col, "медиана (спокойный)": x0.median(), "медиана (турбулентный)": x2.median(),
                        "p Манна-Уитни": p, "эффект (ранг. бисер.)": 2 * u / (len(x0) * len(x2)) - 1,
                        "ρ с волат. в тот же день": F[col].corr(mkt.mkt_vol, method="spearman"),
                        "ρ с волат. завтра": F[col].corr(mkt.mkt_vol.shift(-1), method="spearman")})
h3 = pd.DataFrame(h3_rows).set_index("фактор")
h3["значим"] = np.where(h3["p Манна-Уитни"] < 0.05 / len(h3), "да", "нет")   # поправка Бонферрони
h3.sort_values("эффект (ранг. бисер.)", key=abs, ascending=False).round(3)

# %% [markdown]
# Новостные признаки я взял не в абсолютном виде, а как отклонение от среднего за предыдущие 30 дней. Причина в тренде: в 2020 году в корпусе 30–60 новостей в день, а в 2024 году уже 300–500, потому что выросло число изданий в ленте. Турбулентные периоды пришлись в основном на 2020–2022 годы. Если сравнивать абсолютные числа, получится абсурдный вывод «в турбулентные дни новостей меньше», хотя это просто разные годы. Отклонение от недавнего среднего показывает именно всплеск внимания к рынку.
#
# Поправка Бонферрони (делю порог 0,05 на число факторов) нужна потому, что я проверяю 18 факторов сразу, и без неё какой-нибудь из них оказался бы «значимым» случайно.
#
# Отдельно проверяю направление связи между новостями и волатильностью тестом Грейнджера: помогает ли прошлое число новостей предсказать волатильность сверх её собственного прошлого, и наоборот.

# %%
import contextlib, io
from statsmodels.tsa.stattools import grangercausalitytests

gdf = pd.DataFrame({"vol": np.log(mkt.mkt_vol), "news": np.log1p(md.news_count),
                    "neg": md.news_neg_share, "fng": md.fng}).loc[mkt.index].dropna()
gdf = gdf.diff().dropna()       # разности: убираем тренд в числе новостей
g_rows = []
with timer("анализ", "Тесты Грейнджера (лаги 1–3)"):
    for cause, effect in [("news", "vol"), ("vol", "news"), ("neg", "vol"), ("vol", "neg"), ("fng", "vol"), ("vol", "fng")]:
        with contextlib.redirect_stdout(io.StringIO()):   # старые statsmodels печатают каждый тест
            res = grangercausalitytests(gdf[[effect, cause]], maxlag=3)
        g_rows.append({"причина → следствие": f"{cause} → {effect}",
                       **{f"p (лаг {l})": res[l][0]["ssr_ftest"][1] for l in (1, 2, 3)}})
granger = pd.DataFrame(g_rows).set_index("причина → следствие")
granger.round(4)

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
order = ["спокойный", "обычный", "турбулентный"]
tmp = F.assign(regime=mkt.regime_name)
for a_, col in zip(ax, ["Fear & Greed", "VIX", "всплеск числа новостей"]):
    data = [tmp.loc[tmp.regime == r_, col].dropna() for r_ in order]
    a_.boxplot(data, tick_labels=order, showfliers=False)
    a_.set_title(col)
plt.suptitle("Факторы влияния по режимам рынка"); plt.tight_layout()
plt.savefig(FIG / "fig07_factors_regimes.png", dpi=200); plt.show()

# %% [markdown]
# **Вывод по H3.** После поправки Бонферрони значимыми оказались шесть факторов из 18:
# - **VIX** выше в турбулентные дни (медиана 21,9 против 17,2), и это самый сильный эффект. Когда нервничает фондовый рынок, нервничает и крипта;
# - **Fear & Greed** ниже (медиана 29 против 52), а за неделю перед турбулентным днём индекс обычно падает;
# - **тональность новостей** хуже обычной для последнего месяца, **доля негативных новостей** выше;
# - **доля новостей о биржах** выше (ликвидации, проблемы с выводом средств, крах FTX).
#
# Незначимы сам по себе всплеск числа новостей, темы ETF, регулирования и взломов, дневные изменения S&P 500, Nasdaq, индекса доллара и золота. Факторы Банка России (курс рубля и золото в рублях) до поправки на множественные сравнения выглядят значимыми, но после поправки нет. Это логично: рубль в 2020–2024 годах двигался в основном по внутренним причинам, а не вместе с мировым риск-аппетитом.
#
# Сила связей невелика: даже у VIX корреляция Спирмена с волатильностью крипторынка около 0,17. Внешние факторы объясняют лишь небольшую часть турбулентности.
#
# Тесты Грейнджера показывают важную деталь для интерпретации: связь «волатильность → новости» и «волатильность → Fear & Greed» значима на всех лагах (p < 0,001), а обратная связь слабая или пограничная. То есть СМИ и индекс настроения в основном **реагируют** на уже случившееся движение рынка, а не опережают его. Fear & Greed, кстати, частично рассчитывается из самой волатильности, так что это ожидаемо.
#
# **H3 подтверждается частично:** турбулентные периоды действительно связаны с внешними факторами (страх на фондовом рынке, настроение крипторынка, негативный новостной фон), но связь в основном одновременная, а не опережающая, и по силе слабая.
#
# ### 4.8. Проверка H4: прогноз турбулентности на завтра методами машинного обучения
#
# **Постановка задачи.** Это бинарная классификация на панельных данных (монета × день, около 21 тысячи строк). Целевая переменная равна 1, если завтра волатильность Паркинсона у монеты будет выше её собственного 75-го процентиля. Порог считаю только по обучающему периоду, чтобы не подглядывать в будущее.
#
# **Признаки** собраны из всех источников и известны на конец дня *t*:
# - набор A, «только прошлая волатильность»: волатильность монеты сегодня, средние за 7 и 30 дней, их отношение, модуль доходности;
# - набор B, «все факторы»: набор A плюс рынок (волатильность и доходность рынка, скользящая корреляция), объём и сделки, Fear & Greed, VIX, S&P 500, Nasdaq, DXY, золото, рубль, все новостные признаки, упоминания монеты в новостях, день недели, сектор монеты.
#
# Год запуска монеты я в признаки не включаю. Это постоянное свойство монеты, и модель использует его как скрытый идентификатор: «у этой монеты в тестовом году турбулентных дней больше». На новых монетах такой признак ничего бы не дал.
#
# **Разбиение по времени:** обучение 2020–2023, тест с 01.01.2024 по 30.01.2025. Перемешивать строки нельзя: модель увидела бы будущее. Внутри обучающей выборки дополнительно делаю кросс-валидацию `TimeSeriesSplit` на 5 фолдов.
#
# **Модели:** наивная (вероятность турбулентности завтра равна сегодняшней волатильности, то есть «завтра как сегодня»), логистическая регрессия на наборе A, логистическая регрессия, случайный лес и гистограммный градиентный бустинг на наборе B.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, balanced_accuracy_score, roc_curve
from sklearn.inspection import permutation_importance

with timer("подготовка", "ML: генерация признаков панели", len(wide)):
    d = wide.sort_values(["symbol", "date"]).copy()
    g = d.groupby("symbol")
    d["abs_ret"] = d.log_ret.abs()
    d["ret7"] = g.log_ret.transform(lambda x: x.rolling(7, min_periods=5).sum())
    d["vol_ratio"] = d.vol_park7 / d.vol_park30
    d["volume_chg"] = np.log(d.volume_usdt.replace(0, np.nan)) - g.volume_usdt.transform(lambda x: np.log(x.replace(0, np.nan)).rolling(30, min_periods=10).mean())
    d["trades_chg"] = np.log1p(d.trades) - g.trades.transform(lambda x: np.log1p(x).rolling(30, min_periods=10).mean())
    d["coin_news_log"] = np.log1p(d.coin_news_count)
    d["coin_news_sent"] = d.coin_news_sent.fillna(0)
    Fm = F.copy(); Fm.columns = [f"f_{i}" for i in range(F.shape[1])]
    FEATURE_NAMES = dict(zip(Fm.columns, F.columns))
    d = d.merge(Fm, left_on="date", right_index=True, how="left")
    d = d.merge(mkt[["roll_corr60"]], left_on="date", right_index=True, how="left")
    d["vix_chg"] = d.groupby("symbol").vix.transform(lambda x: np.log(x).diff())
    d = pd.get_dummies(d, columns=["sector"], prefix="sec", dtype=int)
    # целевая переменная: волатильность завтра выше 75-го процентиля монеты (порог по обучающему периоду)
    d["vol_next"] = g.vol_park.shift(-1)
    thr = d[d.date < SPLIT].groupby("symbol").vol_park.quantile(0.75)
    d["y"] = (d.vol_next > d.symbol.map(thr)).astype(int)
    d = d[d.vol_next.notna()]

FEAT_A = ["vol_park", "vol_park7", "vol_park30", "vol_ratio", "abs_ret"]
FEAT_B = FEAT_A + ["log_ret", "ret7", "volume_chg", "trades_chg", "coin_news_log", "coin_news_sent",
                   "mkt_vol", "mkt_vol7", "mkt_ret", "roll_corr60", "vix_chg", "weekday", "is_weekend"] \
         + list(Fm.columns) + [c for c in d.columns if c.startswith("sec_")]
d = d.dropna(subset=FEAT_B)
train, test = d[d.date < SPLIT], d[d.date >= SPLIT]
print(f"Обучение: {len(train):,} строк ({train.date.min():%Y-%m-%d} — {train.date.max():%Y-%m-%d}), доля класса 1: {train.y.mean():.2f}")
print(f"Тест:     {len(test):,} строк ({test.date.min():%Y-%m-%d} — {test.date.max():%Y-%m-%d}), доля класса 1: {test.y.mean():.2f}")
print(f"Признаков: A = {len(FEAT_A)}, B = {len(FEAT_B)}")

# %%
MODELS = {
    "Наивная (завтра как сегодня)": (None, FEAT_A),
    "Логистическая регрессия, A": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), FEAT_A),
    "Логистическая регрессия, B": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.3)), FEAT_B),
    "Случайный лес, B": (RandomForestClassifier(n_estimators=400, min_samples_leaf=20, max_features="sqrt",
                                                class_weight="balanced", n_jobs=-1, random_state=SEED), FEAT_B),
    "Градиентный бустинг, B": (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                              l2_regularization=1.0, class_weight="balanced", random_state=SEED), FEAT_B),
}

ml_rows, probas = [], {}
tscv = TimeSeriesSplit(n_splits=5)
train_sorted = train.sort_values("date")
for name, (model, feats) in MODELS.items():
    if model is None:
        t0 = time.perf_counter()
        # «вероятность» = сегодняшняя волатильность монеты относительно её порога
        p_test = (test.vol_park / test.symbol.map(thr)).values
        t_fit, t_pred = 0.0, time.perf_counter() - t0
        cv_auc = np.mean([roc_auc_score(train_sorted.y.iloc[va], train_sorted.vol_park.iloc[va] / train_sorted.symbol.iloc[va].map(thr))
                          for _, va in tscv.split(train_sorted)])
        y_hat = (p_test > 1).astype(int)
    else:
        cv_auc = []
        for tr_i, va_i in tscv.split(train_sorted):
            m_ = model.fit(train_sorted[feats].iloc[tr_i], train_sorted.y.iloc[tr_i])
            cv_auc.append(roc_auc_score(train_sorted.y.iloc[va_i], m_.predict_proba(train_sorted[feats].iloc[va_i])[:, 1]))
        cv_auc = np.mean(cv_auc)
        t0 = time.perf_counter(); model.fit(train[feats], train.y); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); p_test = model.predict_proba(test[feats])[:, 1]; t_pred = time.perf_counter() - t0
        y_hat = (p_test > 0.5).astype(int)
    probas[name] = p_test
    ml_rows.append({"модель": name, "AUC (CV на обучении)": cv_auc, "ROC-AUC (тест)": roc_auc_score(test.y, p_test),
                    "F1": f1_score(test.y, y_hat), "точность (precision)": precision_score(test.y, y_hat),
                    "полнота (recall)": recall_score(test.y, y_hat), "сбаланс. accuracy": balanced_accuracy_score(test.y, y_hat),
                    "обучение, с": t_fit, "прогноз, с": t_pred})
    TIMINGS.append({"этап": "анализ", "метод": f"ML: {name} (обучение + прогноз)", "сек": round(t_fit + t_pred, 4), "строк": len(train) + len(test)})

ml = pd.DataFrame(ml_rows).set_index("модель")
ml.round(3)

# %% [markdown]
# Чтобы понять, не случайна ли разница в AUC между лучшей моделью и наивной, делаю бутстрап по дням: 1000 раз выбираю дни тестового периода с возвращением (все монеты дня берутся вместе, так сохраняется зависимость между монетами) и считаю разницу AUC.

# %%
best = ml.drop(index="Наивная (завтра как сегодня)")["ROC-AUC (тест)"].idxmax()
rng = np.random.default_rng(SEED)
days = test.date.values
uniq = np.unique(days)
idx_by_day = {dd: np.where(days == dd)[0] for dd in uniq}
yv = test.y.values
diffs, diffs_ab = [], []
with timer("анализ", "Бутстрап разницы AUC (1000 повторов)"):
    for _ in range(1000):
        sel = np.concatenate([idx_by_day[dd] for dd in rng.choice(uniq, len(uniq), replace=True)])
        if yv[sel].min() == yv[sel].max():
            continue
        a_best = roc_auc_score(yv[sel], probas[best][sel])
        diffs.append(a_best - roc_auc_score(yv[sel], probas["Наивная (завтра как сегодня)"][sel]))
        diffs_ab.append(a_best - roc_auc_score(yv[sel], probas["Логистическая регрессия, A"][sel]))
ci = np.percentile(diffs, [2.5, 97.5]); ci_ab = np.percentile(diffs_ab, [2.5, 97.5])
print(f"Лучшая модель: {best}")
print(f"Разница AUC с наивной моделью: {np.mean(diffs):.3f}, 95% ДИ [{ci[0]:.3f}; {ci[1]:.3f}]")
print(f"Разница AUC с логистической регрессией только на волатильности (A): {np.mean(diffs_ab):.3f}, 95% ДИ [{ci_ab[0]:.3f}; {ci_ab[1]:.3f}]")

# %%
best_model, best_feats = MODELS[best]
with timer("анализ", f"Важность признаков перестановкой ({best})"):
    pi = permutation_importance(best_model, test[best_feats], test.y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
FEATURE_LABELS = {"vol_park": "волатильность монеты сегодня", "vol_park7": "волатильность монеты, 7д", "vol_park30": "волатильность монеты, 30д",
                  "vol_ratio": "отношение волат. 7д/30д", "abs_ret": "|доходность| монеты", "log_ret": "доходность монеты", "ret7": "доходность за 7д",
                  "volume_chg": "объём к среднему за 30д", "trades_chg": "сделки к среднему за 30д", "coin_news_log": "новости о монете (log)",
                  "coin_news_sent": "тональность новостей о монете", "mkt_vol": "волатильность рынка", "mkt_vol7": "волатильность рынка, 7д",
                  "mkt_ret": "доходность рынка", "roll_corr60": "корреляция монет, 60д", "vix_chg": "изменение VIX", "weekday": "день недели",
                  "is_weekend": "выходной", **FEATURE_NAMES,
                  **{c: "сектор: " + c[4:] for c in best_feats if c.startswith("sec_")}}
imp = pd.DataFrame({"признак": [FEATURE_LABELS.get(f, f) for f in best_feats], "важность (падение AUC)": pi.importances_mean,
                    "ст. откл.": pi.importances_std}).sort_values("важность (падение AUC)", ascending=False)
display(imp.head(15).round(4))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for name, p_ in probas.items():
    fpr, tpr, _ = roc_curve(test.y, p_)
    ax[0].plot(fpr, tpr, label=f"{name}: {roc_auc_score(test.y, p_):.3f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_xlabel("доля ложных тревог"); ax[0].set_ylabel("доля пойманных турбулентных дней")
ax[0].set_title("ROC-кривые на тесте (2024 – янв. 2025)"); ax[0].legend(fontsize=7.5, loc="lower right")
top = imp.head(12).iloc[::-1]
ax[1].barh(top["признак"], top["важность (падение AUC)"], xerr=top["ст. откл."], color="#2e86c1")
ax[1].set_title(f"Важность признаков: {best}")
plt.tight_layout(); plt.savefig(FIG / "fig08_ml.png", dpi=200); plt.show()

# %% [markdown]
# **Вывод по H4.** Наивная модель «завтра как сегодня» уже даёт ROC-AUC около 0,78. Это прямое следствие кластеризации волатильности (H1): если сегодня бурно, то и завтра, скорее всего, бурно.
#
# Все три модели на полном наборе признаков дают AUC около 0,80 и по качеству почти не отличаются друг от друга. Значит, связи в данных в основном линейные, и сложные модели (случайный лес, бустинг) не находят ничего сверх логистической регрессии, а обучаются в сто с лишним раз дольше. Лучшей вышла логистическая регрессия, а по F1 и сбалансированной точности все три модели B лучше наивной.
#
# Насколько это улучшение надёжно, показывает бутстрап по дням:
# - по сравнению с логистической регрессией на одной прошлой волатильности (набор A) добавление факторов даёт +0,04 AUC, и 95%-й интервал целиком выше нуля. Это значимое улучшение;
# - по сравнению с наивной моделью выигрыш около +0,02 AUC, но интервал касается нуля, то есть улучшение на границе значимости.
#
# Самые важные признаки: всплеск объёма торгов относительно среднего за месяц (с большим отрывом), волатильность рынка и самой монеты за неделю, выходной день (после выходных рынок спокойнее). Из внешних факторов заметный, но небольшой вклад дают доля новостей о резких движениях и дневное движение S&P 500.
#
# Итог: **H4 подтверждается частично.** Дополнительные признаки, собранные из разных источников, улучшают прогноз турбулентности по сравнению с моделью только на прошлой волатильности. Однако самый информативный из них (объём торгов) тоже рыночный, а вклад макрофакторов и новостей небольшой. Это согласуется с H3: новости в основном реагируют на рынок, а не опережают его.
#
# ### 4.9. Поиск аномальных дней
#
# Последний метод нужен для обнаружения паттернов без учителя: изолирующий лес (Isolation Forest) ищет дни, которые сильнее всего отличаются от остальных по сочетанию признаков рынка, макрофакторов и новостей. Для сравнения беру простое правило: день аномален, если модуль z-оценки доходности или волатильности рынка больше 3. К найденным дням подтягиваю самый негативный заголовок дня. Так числовые и текстовые данные объясняют друг друга.

# %%
an_cols = ["mkt_ret", "mkt_vol", "vix", "fng", "news_count", "news_neg_share"]
A = mkt[["mkt_ret", "mkt_vol"]].join(md[["vix", "fng", "news_count", "news_neg_share"]]).dropna()
with timer("анализ", "Аномалии: Isolation Forest", len(A)):
    XA = StandardScaler().fit_transform(A[an_cols])
    iso = IsolationForest(n_estimators=500, contamination=0.02, random_state=SEED).fit(XA)
    A["iso_score"] = -iso.score_samples(XA)
    A["iso_flag"] = iso.predict(XA) == -1
with timer("анализ", "Аномалии: правило |z| > 3", len(A)):
    z = (A[["mkt_ret", "mkt_vol"]] - A[["mkt_ret", "mkt_vol"]].mean()) / A[["mkt_ret", "mkt_vol"]].std()
    A["z_flag"] = (z.abs() > 3).any(axis=1)
print(f"Isolation Forest: {A.iso_flag.sum()} дней, правило z: {A.z_flag.sum()} дней, совпали: {(A.iso_flag & A.z_flag).sum()}")

# заголовок дня: самая негативная из новостей о резких движениях рынка (если таких нет, самая негативная вообще)
pool = nw[nw.topic_crash_rally == 1]
title_cr = pool.loc[pool.groupby("date").sentiment.idxmin()].set_index("date").title
title_any = nw.loc[nw.groupby("date").sentiment.idxmin()].set_index("date").title
day_title = title_cr.combine_first(title_any)
top_anom = A.sort_values("iso_score", ascending=False).head(15).copy()
top_anom["заголовок дня"] = day_title.reindex(top_anom.index).str[:100]
pd.set_option("display.max_colwidth", 100)
top_anom[["mkt_ret", "mkt_vol", "vix", "fng", "news_count", "z_flag", "заголовок дня"]].round(3)

# %% [markdown]
# Изолирующий лес и правило z-оценки совпали на 27 днях из 38. Лес дополнительно находит дни с необычным сочетанием признаков, например крайний страх на рынке и высокий VIX при умеренном движении цены (14, 16 и 23 марта 2020 года).
#
# Заголовки найденных дней сразу объясняют, что произошло: пандемийный обвал 12–13 марта 2020 года, обвал мая 2021 года после запрета майнинга и криптоопераций в Китае, коррекция 23 февраля 2021 года после исторического максимума, крах FTX 9–10 ноября 2022 года, мировая распродажа 5 августа 2024 года (ей предшествовал разворот кэрри-трейда в иене) и встряска альткоинов 9 декабря 2024 года после ралли на победе Трампа на выборах. Метод находит реальные события рынка, а не шум, а соединение с текстом позволяет их сразу интерпретировать.
#
# ### 4.10. Внутридневные паттерны (часовые данные Binance)
#
# Последний разрез касается времени суток. Крипторынок работает круглосуточно, но участники живут в разных часовых поясах. Сравниваю средний часовой размах цены по часам и дням недели (за последний год, все 12 монет). Различие между торговыми сессиями проверяю критерием Краскела-Уоллиса.

# %%
with timer("анализ", "Внутридневные паттерны: агрегация 105 тыс. часовых свечей", len(hourly)):
    heat = hourly.pivot_table(index="weekday", columns="hour", values="range_pct", aggfunc="mean")
    sess = hourly.groupby("session", observed=True).range_pct.agg(["mean", "median", "count"])
    kw = stats.kruskal(*[g_.range_pct.dropna() for _, g_ in hourly.groupby("session", observed=True)])
WD = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
fig, ax = plt.subplots(figsize=(12, 3.6))
im = ax.imshow(heat, aspect="auto", cmap="magma_r")
ax.set_yticks(range(7)); ax.set_yticklabels(WD); ax.set_xticks(range(24)); ax.set_xlabel("час (UTC)")
ax.set_title("Средний часовой размах цены, % (12 монет, последние 365 дней)"); ax.grid(False)
fig.colorbar(im, ax=ax); plt.tight_layout(); plt.savefig(FIG / "fig09_intraday.png", dpi=200); plt.show()
print(f"Краскел-Уоллис по сессиям: H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")
print("Самые нервные часы (UTC):", heat.mean().sort_values(ascending=False).head(4).round(3).to_dict())
print("Средний размах по дням недели:", dict(zip(WD, heat.mean(axis=1).round(3))))
sess.round(3)

# %% [markdown]
# Внутридневной паттерн очень чёткий. Самые нервные часы приходятся на 13–16 UTC, когда открываются американские биржи и выходит статистика США. Самые спокойные приходятся на ночь по Азии и особенно на выходные. Разница между сессиями статистически значима. Практический вывод: крипторынок только формально работает круглосуточно, а реальная активность привязана к расписанию традиционных финансовых рынков. Это ещё один аргумент за связь крипторынка с внешними факторами (H3).
