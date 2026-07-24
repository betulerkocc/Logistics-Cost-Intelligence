import pandas as pd
import numpy as np 

# 1. VERİYİ YÜKLEME
df = pd.read_csv('SCMS_Delivery_History_Dataset.csv')

print("=== VERİ YÜKLENDİ ===")
print(f"Satır sayısı: {df.shape[0]}, Sütun sayısı: {df.shape[1]}")

# 2. GEREKSİZ ID SÜTUNLARINI VE TARİHLERİ TEMİZLEME
dropped_columns = ['PQ #', 'PO / SO #', 'ASN/DN #']
df_clean = df.drop(columns=dropped_columns)

# Tarih dönüşümleri ve yeni özellik türetme
df_clean['Scheduled Delivery Date'] = pd.to_datetime(df_clean['Scheduled Delivery Date'], errors='coerce')
df_clean['Delivered to Client Date'] = pd.to_datetime(df_clean['Delivered to Client Date'], errors='coerce')

df_clean['Delivery_Year'] = df_clean['Scheduled Delivery Date'].dt.year
df_clean['Delivery_Month'] = df_clean['Scheduled Delivery Date'].dt.month
df_clean['Delivery_Day'] = df_clean['Scheduled Delivery Date'].dt.day
df_clean['Delivery_DayOfWeek'] = df_clean['Scheduled Delivery Date'].dt.dayofweek
df_clean['Delivery_Delay_Days'] = (df_clean['Delivered to Client Date'] - df_clean['Scheduled Delivery Date']).dt.days

# Eski tarih metinlerini temizleme
date_columns_to_drop = [
    'Scheduled Delivery Date', 'Delivered to Client Date', 
    'PQ First Sent to Client Date', 'PO Sent to Vendor Date', 'Delivery Recorded Date'
]
df_clean = df_clean.drop(columns=date_columns_to_drop)

# 3. SAYISAL DÖNÜŞÜMLER VE EKSİK VERİ TEMİZLİĞİ
df_clean['Freight Cost (USD)'] = pd.to_numeric(df_clean['Freight Cost (USD)'], errors='coerce')
df_clean['Weight (Kilograms)'] = pd.to_numeric(df_clean['Weight (Kilograms)'], errors='coerce')

# Hedef değişkende boşluk varsa sil, girdilerde medyan ile doldur
df_clean = df_clean.dropna(subset=['Freight Cost (USD)'])
df_clean['Weight (Kilograms)'] = df_clean['Weight (Kilograms)'].fillna(df_clean['Weight (Kilograms)'].median())
df_clean['Delivery_Delay_Days'] = df_clean['Delivery_Delay_Days'].fillna(0)

# 4. GELİŞMİŞ LOJİSTİK ÖZELLİK MÜHENDİSLİĞİ (Sızıntısız)
df_clean['Logistics_Load'] = df_clean['Weight (Kilograms)'] * df_clean['Line Item Quantity']
df_clean['Value_Per_Weight'] = df_clean['Line Item Value'] / (df_clean['Weight (Kilograms)'] + 1)
df_clean['Value_Per_Item'] = df_clean['Line Item Value'] / (df_clean['Line Item Quantity'] + 1)
df_clean['Is_Heavy_Shipment'] = (df_clean['Weight (Kilograms)'] >= 1000).astype(int)

# Seyrek ülkeleri 'Other' altında toplayarak gürültüyü engelliyoruz
if 'Country' in df_clean.columns:
    top_countries = df_clean['Country'].value_counts().nlargest(10).index
    df_clean['Country_Grouped'] = df_clean['Country'].apply(lambda x: x if x in top_countries else 'Other')
    df_clean = df_clean.drop(columns=['Country'])

# 5. İSTATİSTİKSEL OUTLIER TEMİZLİĞİ
Q1 = df_clean['Freight Cost (USD)'].quantile(0.25)
Q3 = df_clean['Freight Cost (USD)'].quantile(0.75)
IQR = Q3 - Q1

alt_sinir = Q1 - 1.5 * IQR
ust_sinir = Q3 + 1.5 * IQR

# Kuruşluk verileri ve aşırı sapmaları filtreleme
if alt_sinir < 10:
    alt_sinir = 10 

df_clean = df_clean[(df_clean['Freight Cost (USD)'] >= alt_sinir) & (df_clean['Freight Cost (USD)'] <= ust_sinir)]

print(f"📊 Uygulanan Sınırlar -> Alt Sınır: {alt_sinir:.2f} USD | Üst Sınır: {ust_sinir:.2f} USD")

# 6. ONE-HOT ENCODING VE KAYDETME
df_final = pd.get_dummies(df_clean, drop_first=True)
df_final.to_csv('shipping_data_cleaned.csv', index=False)

print("\n--- MODEL ÖNCESİ MATRİS BOYUTU ---")
print(f"Satır Sayısı: {df_final.shape[0]}, Sütun Sayısı: {df_final.shape[1]}")
print("✅ 'shipping_data_cleaned.csv' KUSURSUZ ŞEKİLDE KAYDEDİLDİ!")