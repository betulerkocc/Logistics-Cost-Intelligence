import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

df_final = pd.read_csv('shipping_data_cleaned.csv')
target_column = 'Freight Cost (USD)'

X = df_final.drop(columns=[target_column])
y_log = np.log1p(df_final[target_column])

# NaN / Inf
X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())
X.columns = X.columns.str.replace(r'[^\w\s]', '_', regex=True)

# 2. Çakışan/aynı isimdeki sütunların sonuna benzersiz numara ekle (_1, _2 vb.)
cols = pd.Series(X.columns)
for idx, name in cols[cols.duplicated()].items():
    cols[idx] = f"{name}_{idx}"
X.columns = cols

# Train-Test
X_train, X_test, y_train_log, y_test_log = train_test_split(X, y_log, test_size=0.2, random_state=42)
y_test_real = np.expm1(y_test_log)

# GERÇEK VERİ BİLİMİ YARIŞI (RF vs LightGBM vs XGBoost)
models = {
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1),
    "LightGBM": LGBMRegressor(n_estimators=300, learning_rate=0.03, max_depth=8, random_state=42, verbose=-1),
    "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=6, random_state=42, n_jobs=-1)
}

print("\nsonuclar\n")

best_score = -1
best_model_name = ""
best_model_obj = None

for name, model in models.items():
    model.fit(X_train, y_train_log)
    preds_log = model.predict(X_test)
    preds_real = np.expm1(preds_log)
    
    r2 = r2_score(y_test_real, preds_real) * 100
    mae = mean_absolute_error(y_test_real, preds_real)
    mape = mean_absolute_percentage_error(y_test_real, preds_real) * 100
    
    print(f"=== {name} ===")
    print(f"R² Skoru (Başarı) : %{r2:.2f}")
    print(f"Ortalama Hata     : {mae:.2f} USD")
    print(f"Yüzde Hata (MAPE) : %{mape:.2f}")
    
    # 1000 USD Üzeri Analiz
    analiz_df = pd.DataFrame({'Gercek': y_test_real, 'Tahmin': preds_real})
    buyukler = analiz_df[analiz_df['Gercek'] >= 1000]
    if not buyukler.empty:
        b_mape = mean_absolute_percentage_error(buyukler['Gercek'], buyukler['Tahmin']) * 100
        print(f"  └─► Büyük İşlerdeki (%1000 USD+) Yüzde Hata: %{b_mape:.2f}\n" + "-"*40)
        
    if r2 > best_score:
        best_score = r2
        best_model_name = name
        best_model_obj = model

# Şampiyon Modeli Diske Kaydetme
joblib.dump(best_model_obj, 'best_logistics_model.pkl')
print(f"\nen iyi sonuc veren model: {best_model_name} (%{best_score:.2f} R²)")
print("Şampiyon model 'best_logistics_model.pkl' olarak kaydedildi!")