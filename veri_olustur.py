"""
Amaç:
    - Müşteri ayrılma tahmini ödevi için sentetik (yapay) müşteri veri seti oluşturma

Not:
    - musteri_verisi.csv dosyası bu kod ile oluşturuldu, ödevi çalıştırmak için tekrar çalıştırmaya gerek yok

Kurulumlar:
pip install pandas numpy
"""

# 1. gerekli kütüphanelerin içeriye aktarılması
import numpy as np
import pandas as pd

# 2. müşteri bilgilerinin rastgele oluşturulması
rng = np.random.default_rng(42)
n = 600 # müşteri sayısı

df = pd.DataFrame({
    "yas": rng.integers(18, 70, n),
    "gelir": rng.normal(45000, 15000, n).clip(17000, 120000).round(-2),
    "abonelik_suresi": rng.integers(1, 61, n), # ay
    "destek_talebi_sayisi": rng.poisson(1.8, n),
    "sehir": rng.choice(["İstanbul", "Ankara", "İzmir", "Konya"], n),
    "uyelik_tipi": rng.choice(["Temel", "Standart", "Premium"], n, p=[0.45, 0.35, 0.20])
})

# 3. hedef değişkenin oluşturulması
# varsayım: destek talebi arttıkça risk artar, abonelik süresi uzadıkça risk azalır
uyelik_etkisi = df["uyelik_tipi"].map({"Temel": 0.9, "Standart": 0.0, "Premium": -0.9})

skor = (
    -1.0
    + 0.8 * df["destek_talebi_sayisi"]
    - 0.07 * df["abonelik_suresi"]
    - 0.00002 * (df["gelir"] - 45000)
    + uyelik_etkisi
)

ayrilma_olasiligi = 1 / (1 + np.exp(-skor)) # sigmoid
df["churn"] = (rng.random(n) < ayrilma_olasiligi).astype(int)

# 4. bazı değerlerin eksik hale getirilmesi
df.loc[rng.random(n) < 0.05, "gelir"] = np.nan
df.loc[rng.random(n) < 0.03, "yas"] = np.nan
df.loc[rng.random(n) < 0.02, "uyelik_tipi"] = np.nan

# 5. veri setinin kaydedilmesi
df.to_csv("musteri_verisi.csv", index=False, encoding="utf-8-sig")
print(df.head())
