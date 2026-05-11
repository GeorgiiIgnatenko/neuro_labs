"""
ЛР №2 v2 — Улучшенная линейная регрессия.
Добавлены: zipcode (target encoding), год/месяц продажи из date.
Только линейные модели.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ===========================================================================
# Загрузка и расширенная подготовка данных
# ===========================================================================
df = pd.read_csv("kc_house_data.csv")

# --- Признаки из даты ---
df["year_sold"] = df["date"].str[:4].astype(int)
df["month_sold"] = df["date"].str[4:6].astype(int)

# --- От года постройки к возрасту на момент продажи ---
df["house_age"] = df["year_sold"] - df["yr_built"]

# --- Был ли ремонт ---
df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)

TARGET = "price"
DROP_COLS = ["id", "date", "yr_built", "yr_renovated"]  # yr_* заменены на house_age и was_renovated

# ===========================================================================
# Target encoding для zipcode (без утечки — считаем только на train)
# ===========================================================================
X_all = df.drop(columns=DROP_COLS + [TARGET])
y_all = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42
)

# Сглаженный target encoding: zipcode -> средняя цена в train
# Для zipcode с малым количеством домов используем глобальное среднее
global_mean = y_train.mean()
zip_stats = y_train.groupby(X_train["zipcode"]).agg(["mean", "count"])
zip_stats["smoothed"] = (zip_stats["mean"] * zip_stats["count"] + global_mean * 10) / (zip_stats["count"] + 10)

zip_mean_map = zip_stats["smoothed"].to_dict()

for data in [X_train, X_test]:
    data["zipcode_enc"] = data["zipcode"].map(zip_mean_map).fillna(global_mean)

X_train = X_train.drop(columns=["zipcode"])
X_test = X_test.drop(columns=["zipcode"])

feature_cols = list(X_train.columns)

print(f"Датасет: {df.shape[0]} строк")
print(f"Train: {len(X_train)}  Test: {len(X_test)}")
print(f"Признаки ({len(feature_cols)}): {feature_cols}")
print(f"  Целевая: mean=${y_train.mean():,.0f}  median=${y_train.median():,.0f}  "
      f"std=${y_train.std():,.0f}  min=${y_train.min():,.0f}  max=${y_train.max():,.0f}\n")

# ===========================================================================
# Служебные функции
# ===========================================================================
def evaluate(name, X_tr, X_te, y_tr, y_te, model=None):
    if model is None:
        model = LinearRegression()
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    return {
        "Этап": name,
        "R²": round(r2_score(y_te, y_pred), 4),
        "MAE": round(mean_absolute_error(y_te, y_pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_te, y_pred)), 2),
        "MAPE, %": round(np.mean(np.abs((y_te - y_pred) / y_te)) * 100, 2),
    }

def p(r):
    print(f"  R²={r['R²']:.4f}  |  MAE=${r['MAE']:,.0f}  |  "
          f"RMSE=${r['RMSE']:,.0f}  |  MAPE={r['MAPE, %']:.2f}%")

results = []

# ===========================================================================
# ЭТАП 0 — Сырые данные с новыми признаками
# ===========================================================================
print("=" * 70)
print("ЭТАП 0 — Сырые данные (расширенный набор признаков)")

X_tr_0 = X_train[feature_cols].fillna(0)
X_te_0 = X_test[feature_cols].fillna(0)

r0 = evaluate("0. Сырые данные (v2)", X_tr_0, X_te_0, y_train, y_test)
results.append(r0)
p(r0)

# ===========================================================================
# ЭТАП 1 — Обработка пропусков
# ===========================================================================
print("-" * 70)
print("ЭТАП 1 — Обработка пропусков")

X_tr_1 = X_train[feature_cols].copy()
X_te_1 = X_test[feature_cols].copy()

for c in X_tr_1.columns:
    med = X_tr_1[c].median()
    X_tr_1[c] = X_tr_1[c].fillna(med)
    X_te_1[c] = X_te_1[c].fillna(med)

r1 = evaluate("1. + fillna (медиана)", X_tr_1, X_te_1, y_train, y_test)
results.append(r1)
p(r1)

# ===========================================================================
# ЭТАП 2 — Стандартизация
# ===========================================================================
print("-" * 70)
print("ЭТАП 2 — StandardScaler")

scaler2 = StandardScaler()
X_tr_2 = pd.DataFrame(scaler2.fit_transform(X_tr_1), columns=X_tr_1.columns)
X_te_2 = pd.DataFrame(scaler2.transform(X_te_1), columns=X_te_1.columns)

r2 = evaluate("2. + StandardScaler", X_tr_2, X_te_2, y_train, y_test)
results.append(r2)
p(r2)

# ===========================================================================
# ЭТАП 3 — Удаление ценовых выбросов
# ===========================================================================
print("-" * 70)
print("ЭТАП 3 — Удаление ценовых выбросов (1–99 перцентили)")

lo, hi = y_train.quantile(0.01), y_train.quantile(0.99)
mask = (y_train >= lo) & (y_train <= hi)
print(f"  Цена: ${lo:,.0f} – ${hi:,.0f}")
print(f"  Удалено: {(~mask).sum()} из {len(y_train)} ({(~mask).sum()/len(y_train)*100:.1f}%)")

y_tr_3 = y_train[mask].copy()
X_tr_3_raw = X_tr_1.loc[mask].copy()

scaler3 = StandardScaler()
X_tr_3 = pd.DataFrame(scaler3.fit_transform(X_tr_3_raw), columns=X_tr_3_raw.columns)
X_te_3 = pd.DataFrame(scaler3.transform(X_te_1), columns=X_te_1.columns)

r3 = evaluate("3. + удаление выбросов", X_tr_3, X_te_3, y_tr_3, y_test)
results.append(r3)
p(r3)

# ===========================================================================
# ЭТАП 4 — Полиномиальные взаимодействия
# ===========================================================================
print("-" * 70)
print("ЭТАП 4 — Полиномиальные взаимодействия (топ-5 признаков)")

corr = X_tr_3_raw.corrwith(y_tr_3).abs().sort_values(ascending=False)
top5 = corr.head(5).index.tolist()
print(f"  Топ-5: {top5}")

X_tr_4 = X_tr_3.copy()
X_te_4 = X_te_3.copy()
added = 0
for c1 in top5:
    for c2 in top5:
        if c1 <= c2:
            name = f"{c1}×{c2}"
            X_tr_4[name] = X_tr_4[c1] * X_tr_4[c2]
            X_te_4[name] = X_te_4[c1] * X_te_4[c2]
            added += 1
print(f"  Добавлено: {added} (всего: {X_tr_4.shape[1]})")

r4 = evaluate("4. + полином. признаки", X_tr_4, X_te_4, y_tr_3, y_test)
results.append(r4)
p(r4)

# ===========================================================================
# ЭТАП 5 — Ridge
# ===========================================================================
print("-" * 70)
print("ЭТАП 5 — Ridge (L2-регуляризация)")

ridge = RidgeCV(alphas=np.logspace(-2, 4, 20), cv=5)
ridge.fit(X_tr_4, y_tr_3)
y_pred_5 = ridge.predict(X_te_4)

r5 = {
    "Этап": "5. Ridge (L2)",
    "R²": round(r2_score(y_test, y_pred_5), 4),
    "MAE": round(mean_absolute_error(y_test, y_pred_5), 2),
    "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred_5)), 2),
    "MAPE, %": round(np.mean(np.abs((y_test - y_pred_5) / y_test)) * 100, 2),
}
results.append(r5)
print(f"  α = {ridge.alpha_:.2f}")
p(r5)

# ===========================================================================
# ЭТАП 6 — Анализ ошибок: какие дома предсказываются хуже всего
# ===========================================================================
print("-" * 70)
print("ЭТАП 6 — Анализ остатков модели (Residual Analysis)")

y_pred_final = ridge.predict(X_te_4)
residuals = y_test.values - y_pred_final

# Группируем тестовые дома по реальной цене в 5 бакетов
buckets = pd.qcut(y_test, q=5, labels=["Very Low", "Low", "Medium", "High", "Very High"])
resid_df = pd.DataFrame({"bucket": buckets, "residual": residuals})
print("\n  Средняя ошибка по ценовым бакетам (тест):")
for b in ["Very Low", "Low", "Medium", "High", "Very High"]:
    sub = resid_df[resid_df["bucket"] == b]["residual"]
    print(f"    {b:<12}: mean err = ${sub.mean():>+,.0f}  |  MAE = ${sub.abs().mean():,.0f}")

# Топ-5 самых влиятельных признаков (коэффициенты Ridge)
coefs = pd.Series(ridge.coef_, index=X_tr_4.columns)
print(f"\n  Топ-10 признаков по |coef|:")
for name, val in coefs.abs().sort_values(ascending=False).head(10).items():
    direction = "+" if coefs[name] > 0 else "-"
    print(f"    {direction} {name:<30} |coef| = {val:.0f}")

# ===========================================================================
# Итоговая таблица
# ===========================================================================
print("\n" + "=" * 70)
print("ИТОГОВАЯ ТАБЛИЦА МЕТРИК (v2)")
print("=" * 70)
print(f"{'Этап':<42} {'R²':>8} {'MAE':>12} {'RMSE':>12} {'MAPE,%':>8}")
print("-" * 70)
for r in results:
    print(f"{r['Этап']:<42} {r['R²']:>8.4f} ${r['MAE']:>10,.0f} "
          f"${r['RMSE']:>10,.0f} {r['MAPE, %']:>7.2f}%")
print("=" * 70)

pd.DataFrame(results).to_csv("metrics_v2.csv", index=False)
