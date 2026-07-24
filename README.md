# 🚚 Supply Chain Freight Cost Intelligence (Navlun Maliyeti Tahmin Modeli)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/ML-LightGBM%20%7C%20XGBoost-orange)
![Data Processing](https://img.shields.io/badge/Data-Pandas%20%7C%20Scikit--Learn-green)

Bu proje, küresel tedarik zincirlerindeki sevkiyat verilerini (**SCMS Delivery History**) kullanarak navlun maliyetlerini (**Freight Cost USD**) öngören end-to-end (uçtan uca) bir makine öğrenmesi pipeline'ıdır.

---

## 🎯 Projenin Öne Çıkan Mühendislik Analizi

Endüstriyel veri setlerinde en sık yapılan hata, fiyata bağlı değişkenlerin (leakage) modele verilerek yapay %95+ $R^2$ skorları üretilmesidir. Bu projede **tamamen sızıntısız (zero-leakage)** bir veri mimarisi kurgulanmıştır.

> **Neden $R^2$ %64.66 Seviyesinde?**
> Veri setinde navlun maliyetini doğrudan belirleyen **Rota / Mesafe (Kilometre)** ve **Hacim ($m^3$)** değişkenleri bulunmamaktadır. Model, sadece ağarlık, birim miktar ve teslimat süreleri üzerinden ulaşılabilecek en yüksek dürüst tavan skoru yakalamıştır.

### 📊 Model Performans Metrikleri

Fiyat spektrumunun devasa genişliği ($14 USD$ ile $32.728 USD$ arası) sebebiyle değerlendirme hem genel hem de bütçe odaklı (segment bazlı) yapılmıştır:

| Model Mimarisi | Genel $R^2$ Skoru | Genel MAPE (Yüzde Hata) | Büyük İşler (1000 USD+) MAPE |
| :--- | :---: | :---: | :---: |
| **LightGBM Regressor (Şampiyon)** 🏆 | **%64.66** | **%69.96** | **%38.88** |
| **HistGradientBoosting** | %65.29 | %68.41 | %39.35 |
| **Random Forest** | %64.45 | %72.49 | %40.07 |

*Not: Yüzde hatanın (MAPE) küçük boyutlu mikro kargolarda matematiksel olarak fırlaması sebebiyle, operasyonel maliyetin %80'ini oluşturan **1000 USD üzeri büyük sevkiyatlarda sapma %38.88'e kadar gerilemiştir.***

---

## 💡 Uygulanan Kritik Mühendislik Adımları

1. **Sızıntısız Feature Engineering:** 
   * `Value_Per_Weight` (Ağırlık Başına Değer) ve `Value_Per_Item` özellikleri türetildi.
   * Fiyat bazlı sızıntıyı önlemek adına `Is_Heavy_Shipment` etiketi tamamen ağırlık eşikleriyle ($1000 kg+$) tanımlandı.
2. **Logaritmik Target Transformation (`log1p / expm1`):** 
   * Uç değerlerin (outliers) maliyet tahminini ve türev hesaplamalarını bozmasını engellemek için hedef değişken logaritmik uzaya çekildi.
3. **Kategori Sıklaştırma (Cardinality Reduction):** 
   * Seyrek tekrar eden ülkeler `Country_Grouped` altında toplanarak One-Hot Encoding sonrası gürültü oluşumu engellendi.
4. **Matris Güvenliği (Inf / NaN Handling):** 
   * Bölme işlemlerinden doğan sonsuzluk ($Inf$) hataları medyan impütasyon güvenlik ağıyla tamir edildi.

---

## 📁 Proje Dizin Yapısı

```text
├── main.py                     # Veri temizleme, ETL ve Feature Engineering pipeline
├── train_model.py              # Model yarışması, cross-validation ve logaritmik eğitim
├── shipping_data_cleaned.csv   # İşlenmiş ve temizlenmiş matris verisi
├── best_logistics_model.pkl    # Eğitilmiş şampiyon LightGBM modeli
└── README.md                   # Proje dokümantasyonu
```

## 🚀 Kurulum ve Çalıştırma

**1. Gereksinimleri Yükleyin**

pip install pandas numpy scikit-learn lightgbm xgboost joblib

**2. Veriyi İşleyin (ETL & Feature Pipeline)**

python main.py

**3. Modelleri Yarıştırın ve Şampiyonu Kaydedin**

python train_model.py

