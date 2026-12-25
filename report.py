import os, base64
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

GITHUB_LINK = "https://github.com/ivanchertkov07-tech/lab3"
STUDENT_NAME = "Фамилия Имя Отчество"
STUDENT_GROUP = "Группа"
SEED = 67
BOOT_SPECIES = "setosa"

os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(SEED)
A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
rng.shuffle(C)
pd.DataFrame({"A": A}).to_csv("figures/sample_A.csv", index=False)
pd.DataFrame({"B": B}).to_csv("figures/sample_B.csv", index=False)
pd.DataFrame({"C": C}).to_csv("figures/sample_C.csv", index=False)

iris = load_iris(as_frame=True)
df = iris.data.copy()
df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
df["species"] = [iris.target_names[i] for i in iris.target]

def stats_row(name, data):
    d = np.asarray(data)
    q25, q75 = np.quantile(d, 0.25), np.quantile(d, 0.75)
    return dict(name=name, n=len(d), min=d.min(), max=d.max(),
                mean=d.mean(), median=np.median(d), std=d.std(ddof=1),
                q25=q25, q75=q75, R=d.max()-d.min(), IQR=q75-q25)

summary = pd.DataFrame(
    [stats_row(n, d) for n, d in [("A", A), ("B", B), ("C", C)]] +
    [stats_row(c, df[c].values) for c in ["sepal_length", "sepal_width", "petal_length", "petal_width"]]
)
summary.to_csv("figures/summary.csv", index=False)

petal_by_sp = df.groupby("species")["petal_length"].agg(["count", "mean", "median", "std"]).sort_index()
petal_by_sp.to_csv("figures/petal_by_species.csv")
species_list = list(petal_by_sp.index)
iqr_by_sp = {s: np.quantile(df.loc[df["species"] == s, "petal_length"], 0.75)
             - np.quantile(df.loc[df["species"] == s, "petal_length"], 0.25) for s in species_list}
A_sorted = np.sort(A)

bins = np.linspace(np.concatenate([A, B, C]).min(), np.concatenate([A, B, C]).max(), 21)
step = bins[1] - bins[0]

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, (name, data) in zip(axes, [("A", A), ("B", B), ("C", C)]):
    ax.hist(data, bins=bins, edgecolor="black", color="steelblue")
    ax.axvline(data.mean(), color="red", linestyle="--", linewidth=1.5, label="среднее")
    ax.axvline(np.median(data), color="green", linestyle=":", linewidth=1.5, label="медиана")
    ax.set_title(name); ax.set_xlabel("значение"); ax.set_ylabel("число наблюдений")
    ax.legend(fontsize=9)
plt.tight_layout(); plt.savefig("figures/hist_abc.png", dpi=120, bbox_inches="tight"); plt.close()

figp = make_subplots(rows=1, cols=3, subplot_titles=["A", "B", "C"])
for i, (name, data) in enumerate([("A", A), ("B", B), ("C", C)], start=1):
    figp.add_trace(go.Histogram(x=data, xbins=dict(start=bins[0], end=bins[-1], size=step), marker_color="steelblue"), row=1, col=i)
    figp.add_vline(x=data.mean(), line_dash="dash", line_color="red", row=1, col=i)
    figp.add_vline(x=np.median(data), line_dash="dot", line_color="green", row=1, col=i)
    figp.update_xaxes(title_text="значение", row=1, col=i)
    figp.update_yaxes(title_text="число наблюдений" if i == 1 else "", row=1, col=i)
figp.update_layout(title="Гистограммы A, B, C", showlegend=False, height=450)
figp.write_html("figures/hist_abc.html", include_plotlyjs=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, nb in zip(axes, [5, 15, 40]):
    edges = np.linspace(C.min(), C.max(), nb + 1)
    ax.hist(C, bins=edges, edgecolor="black", color="steelblue")
    ax.set_title(f"{nb} интервалов"); ax.set_xlabel("значение"); ax.set_ylabel("число наблюдений")
plt.tight_layout(); plt.savefig("figures/hist_c_bins.png", dpi=120, bbox_inches="tight"); plt.close()

counts = df["species"].value_counts().sort_index()
shares = counts / counts.sum()
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(counts.index, counts.values, color="steelblue", edgecolor="black")
for b, c, s in zip(bars, counts.values, shares.values):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{c} ({s:.1%})", ha="center")
ax.set_xlabel("вид"); ax.set_ylabel("число растений")
ax.set_title("Количество растений по видам"); ax.set_ylim(0, counts.max()*1.15)
plt.tight_layout(); plt.savefig("figures/bar_species.png", dpi=120, bbox_inches="tight"); plt.close()

box_data = [df.loc[df["species"] == s, "petal_length"].values for s in species_list]
fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot(box_data)
ax.set_xticks(range(1, len(species_list) + 1)); ax.set_xticklabels(species_list)
ax.set_ylabel("длина лепестка, см"); ax.set_title("Длина лепестка по видам")
plt.tight_layout(); plt.savefig("figures/box_petal.png", dpi=120, bbox_inches="tight"); plt.close()

figp = px.box(df, x="species", y="petal_length", color="species", title="Длина лепестка по видам")
figp.update_layout(xaxis_title="вид", yaxis_title="длина лепестка, см")
figp.write_html("figures/box_petal.html", include_plotlyjs=True)

colors = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}
fig, ax = plt.subplots(figsize=(7, 5))
for s in species_list:
    sub = df[df["species"] == s]
    ax.scatter(sub["petal_length"], sub["petal_width"], label=s, alpha=0.7, color=colors[s])
ax.set_xlabel("длина лепестка, см"); ax.set_ylabel("ширина лепестка, см")
ax.set_title("Длина vs ширина лепестка"); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("figures/scatter_petal.png", dpi=120, bbox_inches="tight"); plt.close()

figp = px.scatter(df, x="petal_length", y="petal_width", color="species", title="Длина vs ширина лепестка")
figp.update_layout(xaxis_title="длина лепестка, см", yaxis_title="ширина лепестка, см")
figp.write_html("figures/scatter_petal.html", include_plotlyjs=True)

features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
corr = df[features].corr(method="pearson")
corr.to_csv("figures/correlations.csv")

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(features, rotation=45, ha="right"); ax.set_yticklabels(features)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=10)
plt.colorbar(im, ax=ax, label="Пирсон r")
ax.set_title("Корреляционная матрица")
plt.tight_layout(); plt.savefig("figures/corr_heatmap.png", dpi=120, bbox_inches="tight"); plt.close()

figp = go.Figure(data=go.Heatmap(z=corr.values, x=features, y=features, zmin=-1, zmax=1, colorscale="RdBu", text=np.round(corr.values, 2), texttemplate="%{text}"))
figp.update_layout(title="Корреляционная матрица (Пирсон)")
figp.write_html("figures/corr_heatmap.html", include_plotlyjs=True)

mask = ~np.eye(4, dtype=bool)
corr_off = corr.where(mask)
best_pair = corr_off.abs().stack().idxmax()
best_r = corr.loc[best_pair[0], best_pair[1]]

def ecdf(data):
    x = np.sort(data)
    return x, np.arange(1, len(x) + 1) / len(x)

fig, ax = plt.subplots(figsize=(8, 5))
for name, data in [("A", A), ("B", B), ("C", C)]:
    x, y = ecdf(data); ax.step(x, y, where="post", label=name)
    ax.axvline(np.median(data), linestyle=":", alpha=0.6)
ax.set_xlabel("значение"); ax.set_ylabel("накопленная доля")
ax.set_title("Эмпирическая функция распределения A, B, C")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("figures/ecdf_abc.png", dpi=120, bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
for s in species_list:
    data = df.loc[df["species"] == s, "petal_length"].values
    x, y = ecdf(data)
    ax.step(x, y, where="post", label=s, color=colors[s])
    ax.axvline(np.median(data), linestyle=":", color=colors[s], alpha=0.7)
ax.set_xlabel("длина лепестка, см"); ax.set_ylabel("накопленная доля (внутри вида)")
ax.set_title("Эмпирическая функция распределения petal_length по видам")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("figures/ecdf_iris.png", dpi=120, bbox_inches="tight"); plt.close()

shares_le4 = {s: (df.loc[df["species"] == s, "petal_length"] <= 4).mean() for s in species_list}

boot_vals = df.loc[df["species"] == BOOT_SPECIES, "petal_length"].values
n_boot = len(boot_vals)
rng_b = np.random.default_rng(SEED)
boot_means = np.empty(1000); boot_medians = np.empty(1000)
for i in range(1000):
    smp = rng_b.choice(boot_vals, size=n_boot, replace=True)
    boot_means[i] = smp.mean(); boot_medians[i] = np.median(smp)
pd.DataFrame({"mean": boot_means, "median": boot_medians}).to_csv("figures/bootstrap.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(boot_means, bins=30, edgecolor="black", color="steelblue")
axes[0].axvline(boot_vals.mean(), color="red", linestyle="--", linewidth=2, label="исходное")
axes[0].set_title("Бутстреп-средние"); axes[0].set_xlabel("значение"); axes[0].set_ylabel("частота"); axes[0].legend()
axes[1].hist(boot_medians, bins=30, edgecolor="black", color="steelblue")
axes[1].axvline(np.median(boot_vals), color="red", linestyle="--", linewidth=2, label="исходное")
axes[1].set_title("Бутстреп-медианы"); axes[1].set_xlabel("значение"); axes[1].set_ylabel("частота"); axes[1].legend()
plt.tight_layout(); plt.savefig("figures/bootstrap.png", dpi=120, bbox_inches="tight"); plt.close()

def b64(p):
    with open(p, "rb") as f: return base64.b64encode(f.read()).decode()

def tbl(d, fmt=".2f"):
    out = d.copy()
    for c in out.columns:
        if out[c].dtype == "float64":
            out[c] = out[c].map(lambda x: f"{x:{fmt}}")
    return out.to_html(index=False, border=1)

def corr_table(c):
    h = "<table><tr><th></th>" + "".join(f"<th>{col}</th>" for col in c.columns) + "</tr>"
    for i, row in c.iterrows():
        h += f"<tr><th>{i}</th>" + "".join(f"<td>{v:.2f}</td>" for v in row.values) + "</tr>"
    return h + "</table>"

summary_disp = summary[["name","n","min","max","mean","median","std","q25","q75","R","IQR"]].copy()
summary_disp.columns = ["выборка","n","min","max","среднее","медиана","std","Q0.25","Q0.75","R","IQR"]
petal_disp = petal_by_sp.reset_index()
petal_disp.columns = ["вид","n","среднее","медиана","std"]
max_std = summary.iloc[:3].loc[summary.iloc[:3]["std"].idxmax()]
max_iqr = summary.iloc[3:].loc[summary.iloc[3:]["IQR"].idxmax()]
setosa_med = petal_by_sp.loc["setosa", "median"]
versi_med = petal_by_sp.loc["versicolor", "median"]
virg_med = petal_by_sp.loc["virginica", "median"]
sw_max_corr = max(abs(corr.loc["sepal_width"].drop("sepal_width")))

html = f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<title>Лабораторная работа 3</title>
<style>
body {{ font-family: Arial, sans-serif; font-size: 12pt; max-width: 900px; margin: 20px auto; padding: 0 20px; line-height: 1.6; color: #222; }}
h1 {{ font-size: 24px; }}
h2 {{ font-size: 18px; margin-top: 30px; border-bottom: 1px solid #ccc; padding-bottom: 5px; }}
h3 {{ font-size: 15px; margin-top: 20px; }}
table {{ border-collapse: collapse; margin: 10px 0; font-size: 13px; }}
table {{ font-size: 10pt; }}
@page {{ size: A4; margin: 18mm; }}
img, table {{ break-inside: avoid; }}
h2, h3 {{ break-after: avoid; }}
th, td {{ border: 1px solid #888; padding: 4px 8px; text-align: right; }}
th {{ background: #eee; }} td:first-child, th:first-child {{ text-align: left; }}
img {{ max-width: 100%; height: auto; display: block; margin: 10px auto; }}
code {{ font-family: Consolas, monospace; background: #f0f0f0; padding: 1px 4px; }}
p {{ text-align: justify; }}
</style></head><body>
<h1>Лабораторная работа 3</h1>
<h2 style="border:none;">Основы статистики и визуализации данных</h2>
<p>Студент: {STUDENT_NAME}<br>Группа: {STUDENT_GROUP}<br>Преподаватель: Ершов А.Р.</p>
<p>Исходный код: <a href="{GITHUB_LINK}">{GITHUB_LINK}</a></p>

<h2>1. Подготовка данных</h2>
<p>Синтетические данные сгенерированы через <code>numpy.random</code> с начальным состоянием генератора 67:</p>
<ul>
<li>A — 1000 значений N(0, 1);</li>
<li>B — 1000 значений U(-3, 3);</li>
<li>C — 500 значений N(-2, 0.5) плюс 500 значений N(2, 0.5), объединены и перемешаны.</li>
</ul>
<p>Выборки сохранены в <code>sample_A.csv</code>, <code>sample_B.csv</code>, <code>sample_C.csv</code>.</p>
<p>Iris загружен через <code>load_iris(as_frame=True)</code>. Столбцы переименованы, добавлен <code>species</code> с названиями видов вместо кодов 0/1/2.</p>
<p><b>Строка — одно растение, столбцы — измерения в см:</b></p>
<ul>
<li><code>sepal_length</code> — длина чашелистика, см;</li>
<li><code>sepal_width</code> — ширина чашелистика, см;</li>
<li><code>petal_length</code> — длина лепестка, см;</li>
<li><code>petal_width</code> — ширина лепестка, см;</li>
<li><code>species</code> — вид ириса (setosa, versicolor, virginica).</li>
</ul>
<p><b>Первые 5 строк:</b></p>{tbl(df.head(), ".2f")}
<p>Размер: {df.shape[0]}×{df.shape[1]}. Типы: <code>float64</code> у четырёх измерений, <code>object</code> у species. Пропусков по столбцам: {", ".join(f"{col} — {n}" for col, n in df.isna().sum().items())}. По видам: {", ".join(f"{k} — {v}" for k, v in counts.items())}.</p>

<h2>2. Базовые характеристики</h2>
<p>Сводная таблица:</p>{tbl(summary_disp, ".2f")}
<p><b>petal_length по видам:</b></p>{tbl(petal_disp, ".2f")}
<p><b>Вариационный ряд A:</b><br>
первые 5: {", ".join(f"{v:.3f}" for v in A_sorted[:5])}<br>
последние 5: {", ".join(f"{v:.3f}" for v in A_sorted[-5:])}</p>
<p>Наибольшее std — у выборки <b>{max_std['name']}</b> ({max_std['std']:.3f}). Наибольший IQR среди признаков Iris — у <b>{max_iqr['name']}</b> ({max_iqr['IQR']:.3f}).</p>

<h2>3. Графики</h2>
<h3>3.1. Гистограммы A, B, C</h3>
<img src="data:image/png;base64,{b64('figures/hist_abc.png')}">
<p>Интерактивная версия: <code>figures/hist_abc.html</code>. 20 равных интервалов на общем диапазоне. Красная пунктирная — среднее, зелёная — медиана. По Y — число наблюдений. A — колоколообразная, среднее ≈ медиане ≈ 0. B — плоская. C — двугорбая (пики около -2 и +2), среднее ≈ 0 между ними.</p>

<h3>3.2. Настройка гистограммы C (5, 15, 40 интервалов)</h3>
<img src="data:image/png;base64,{b64('figures/hist_c_bins.png')}">
<p>На 5 интервалах два скопления уже различимы, но грубо. На 15 — оба пика видны чётко. На 40 — пики «размываются», появляются случайные зубцы. Двугорбость сохраняется при любом числе интервалов.</p>

<h3>3.3. Столбчатая диаграмма видов</h3>
<img src="data:image/png;base64,{b64('figures/bar_species.png')}">
<p>По 50 растений каждого вида (33.3%), подписи с количеством и долей над столбцами. Отличие от гистограммы категориального признака: на bar chart показаны количества по категориям. Для категорий гистограмму обычно не строят, потому что нет числового расстояния между категориями.</p>

<h3>3.4. Ящик с усами для petal_length</h3>
<img src="data:image/png;base64,{b64('figures/box_petal.png')}">
<p>Интерактивная версия: <code>figures/box_petal.html</code>. Правило усов: до самого дальнего наблюдения в пределах Q1 − 1.5·IQR и Q3 + 1.5·IQR; выходящие за пределы точки — выбросы.</p>
<p>Центральные линии ящиков совпадают с медианами из таблицы: setosa — {setosa_med:.2f}, versicolor — {versi_med:.2f}, virginica — {virg_med:.2f}. Высоты ящиков пропорциональны IQR: setosa — {iqr_by_sp['setosa']:.2f}, versicolor — {iqr_by_sp['versicolor']:.2f}, virginica — {iqr_by_sp['virginica']:.2f}.</p>

<h3>3.5. Scatter petal_length vs petal_width</h3>
<img src="data:image/png;base64,{b64('figures/scatter_petal.png')}">
<p>Интерактивная версия: <code>figures/scatter_petal.html</code>. setosa хорошо отделяется — компактное облако внизу слева (длина 1–2, ширина 0–0.5). versicolor и virginica частично перекрываются в районе длины 4.5–5.5 и ширины 1.5–1.8, но virginica в целом правее и выше.</p>

<h3>3.6. Корреляционная матрица</h3>
<p>Интерактивная тепловая карта: <code>figures/corr_heatmap.html</code>. Корреляции Пирсона только между 4 числовыми признаками, вид и номер строки в расчёт не входят.</p>
<img src="data:image/png;base64,{b64('figures/corr_heatmap.png')}">
{corr_table(corr)}

<h3>3.7. Пара с максимальным |r|</h3>
<p>Наибольший |r| у пары <b>{best_pair[0]}</b> и <b>{best_pair[1]}</b>: r = {best_r:.2f}. Диаграмма рассеяния этой пары — рисунок из пункта 3.5. Видимая связь — сильная положительная, почти линейная: чем длиннее лепесток, тем он шире.</p>

<h3>3.8. Эмпирическая функция распределения</h3>
<p><b>(a) A, B, C:</b></p>
<img src="data:image/png;base64,{b64('figures/ecdf_abc.png')}">
<p>A — плавная S-образная. B — почти прямая от -3 до 3. C — две ступеньки: подъём около -2, плато, второй около +2.</p>
<p><b>(b) petal_length по видам:</b></p>
<img src="data:image/png;base64,{b64('figures/ecdf_iris.png')}">
<p>Каждая кривая рассчитана относительно своего вида.</p>
<p><b>(c) Доля растений с petal_length ≤ 4 см:</b></p>
<table><tr><th>вид</th><th>по графику</th><th>подсчёт</th></tr>
<tr><td>setosa</td><td>1.00</td><td>{shares_le4['setosa']:.2f}</td></tr>
<tr><td>versicolor</td><td>≈ 0.5</td><td>{shares_le4['versicolor']:.2f}</td></tr>
<tr><td>virginica</td><td>0.00</td><td>{shares_le4['virginica']:.2f}</td></tr></table>
<p><b>(d)</b> Медианы отмечены вертикальными пунктирными линиями на рисунке. Уровень 0.5 по оси Y соответствует медиане. У setosa медиана ≈ {setosa_med:.2f}, versicolor ≈ {versi_med:.2f}, virginica ≈ {virg_med:.2f}. Из-за ступенек уровень 0.5 может попадать на «полку» между значениями — это нормально.</p>
<p><b>(e)</b> setosa содержит самые маленькие значения (резкий подъём около 1–2). virginica — самые большие (подъём около 5–6). versicolor — между ними (4–5). Кривые почти не пересекаются — виды хорошо разделяются по длине лепестка.</p>

<h2>4. Наблюдения и гипотезы</h2>
<p><b>О синтетике:</b></p>
<ol>
<li>Выборка C двугорбая, среднее не показательно: на гистограмме два пика (≈ -2 и ≈ +2), а среднее ≈ 0 лежит в «провале». Подтверждение: рисунок hist_abc.png, std(C) = {C.std(ddof=1):.2f} — наибольшее среди A, B, C.</li>
<li>Выборка B плоская: std(B) ≈ {B.std(ddof=1):.2f} ≈ 6/√12. Подтверждение: гистограмма B и значение std в таблице.</li>
</ol>
<p><b>Об Iris:</b></p>
<ol>
<li>Виды хорошо различаются по petal_length: setosa маленькая (медиана {setosa_med:.2f}), virginica большая ({virg_med:.2f}), versicolor между ({versi_med:.2f}). Видно на boxplot и ECDF. Относится ко всей выборке.</li>
<li>petal_length и petal_width сильно связаны (r = {best_r:.2f}). На scatter — вытянутое вдоль диагонали облако. По всей выборке.</li>
<li>sepal_width слабо связан с остальными (|r| ≤ {sw_max_corr:.2f}) — видно по корреляционной матрице.</li>
</ol>
<p><b>Гипотезы:</b></p>
<ol>
<li><b>Виды Iris различаются по petal_length заметно сильнее, чем по sepal_width.</b> Навело: на boxplot petal_length ящики трёх видов почти не перекрываются; IQR(petal_length) = {summary.iloc[5]['IQR']:.2f} (самый большой), IQR(sepal_width) = {summary.iloc[4]['IQR']:.2f} (самый маленький). Дальше бы построил boxplot sepal_width по видам и сравнил средние по группам.</li>
<li><b>Связь petal_length и petal_width внутри setosa может отличаться от связи по объединённым данным.</b> Навело: на scatter setosa — компактное облако с маленьким диапазоном, а r = {best_r:.2f} в основном за счёт различий между видами. Дальше бы посчитал корреляцию отдельно по каждому виду и построил scatter только для setosa.</li>
</ol>
<p>Корреляция не доказывает причинно-следственную связь. То, что petal_length и petal_width коррелируют, не значит, что одно «влияет» на другое.</p>

<h2>5. Устойчивость среднего и медианы</h2>
<p>Взят вид {BOOT_SPECIES}, признак petal_length, n = {n_boot}. Среднее исходной выборки ≈ {boot_vals.mean():.3f}, медиана ≈ {np.median(boot_vals):.3f}. Сформировано 1000 бутстреп-выборок (выбор с возвращением, размер {n_boot}), seed = {SEED}.</p>
<img src="data:image/png;base64,{b64('figures/bootstrap.png')}">
<table>
<tr><th></th><th>исходное</th><th>std по бутстрепу</th></tr>
<tr><td>среднее</td><td>{boot_vals.mean():.3f}</td><td>{boot_means.std(ddof=1):.3f}</td></tr>
<tr><td>медиана</td><td>{np.median(boot_vals):.3f}</td><td>{boot_medians.std(ddof=1):.3f}</td></tr>
</table>
<p>{'Медиана на бутстреп-выборках меняется чуть сильнее среднего.' if boot_medians.std(ddof=1) > boot_means.std(ddof=1) else 'Среднее на бутстреп-выборках меняется чуть сильнее медианы.'}
Разница небольшая: значения petal_length у {BOOT_SPECIES} плотно кучкуются около {np.median(boot_vals):.2f}, поэтому обе характеристики устойчивы. Обычно медиана считается более устойчивой к выбросам, но здесь выбросов почти нет, и разница не видна.</p>

</body></html>"""

with open("report.html", "w", encoding="utf-8") as f:
    f.write(html)

try:
    from weasyprint import HTML as WH
    WH(string=html).write_pdf("report.pdf")
    print("report.pdf создан")
except Exception:
    print("report.html создан. Открой в браузере -> Ctrl+P -> Save as PDF")
