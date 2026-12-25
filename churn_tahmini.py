"""
Müşteri Ayrılma Tahmini ile Temel Makine Öğrenmesi Akışı

Amaç:
    - Müşteri veri setini kullanarak müşterinin ayrılıp ayrılmayacağını tahmin etme (ikili sınıflandırma)
    - Logistic regression, KNN ve karar ağacı modellerini validasyon verisi üzerinde karşılaştırma
    - Seçilen modeli test verisi üzerinde değerlendirme

Veri seti:
    - musteri_verisi.csv: 600 müşteriden oluşan sentetik veri seti
    - features: yaş, gelir, abonelik süresi (ay), destek talebi sayısı, şehir, üyelik tipi
    - hedef değişken: churn
        - 0: müşteri kalır
        - 1: müşteri ayrılır

Plan/program:
    1. Gerekli kütüphanelerin içeriye aktarılması
    2. Veri setinin yüklenmesi ve incelenmesi
    3. Eksik değer kontrolü ve doldurma
    4. Yeni özniteliklerin üretilmesi
    5. Kategorik değişkenlerin one-hot encoding ile dönüştürülmesi
    6. Verinin train, validasyon ve test kümelerine ayrılması
    7. Sayısal özelliklerin ölçeklendirilmesi
    8. Modellerin tanımlanması ve eğitilmesi
    9. Modellerin validasyon verisi ile karşılaştırılması
    10. Seçilen modelin test verisi ile değerlendirilmesi
    11. Sonuçların yorumlanması

Kullanılan kütüphaneler: pandas, scikit-learn

Kurulumlar:
pip install -r requirements.txt

Çalıştırma:
python churn_tahmini.py
"""

# 1. Gerekli kütüphanelerin içeriye aktarılması
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 2. Veri setinin yüklenmesi ve incelenmesi
df = pd.read_csv("musteri_verisi.csv")

print(df.head())
print(f"Satır ve sütun sayısı: {df.shape}")
print(f"Hedef değişken dağılımı: \n{df['churn'].value_counts()}")
print(f"Hedef değişken oranları: \n{df['churn'].value_counts(normalize=True)}")

# 3. Eksik değer kontrolü ve doldurma
print(f"Eksik değer sayıları: \n{df.isnull().sum()}")

sayisal_sutunlar = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi"]
kategorik_sutunlar = ["sehir", "uyelik_tipi"]

# sayısal sütunları medyan ile doldur
for sutun in sayisal_sutunlar:
    df[sutun] = df[sutun].fillna(df[sutun].median())

# kategorik sütunları en sık tekrar eden değer ile doldur
for sutun in kategorik_sutunlar:
    df[sutun] = df[sutun].fillna(df[sutun].mode()[0])

print(f"Doldurma sonrası toplam eksik değer: {df.isnull().sum().sum()}")

# 4. Yeni özniteliklerin üretilmesi
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["yeni_musteri_mi"] = (df["abonelik_suresi"] <= 12).astype(int) # ilk 1 yıl

# yeni özniteliklere göre ayrılma oranları
print(df.groupby("destek_talebi_var_mi")["churn"].mean())
print(df.groupby("yeni_musteri_mi")["churn"].mean())

# 5. Kategorik değişkenlerin one-hot encoding ile dönüştürülmesi
X = df.drop(columns=["churn"])
y = df["churn"]

X = pd.get_dummies(X, columns=kategorik_sutunlar, drop_first=True, dtype=int)

print(f"Kategorik dönüşüm sonrası özellikler: \n{X.head()}")

# 6. Verinin train, validasyon ve test kümelerine ayrılması
# train = %60, validasyon = %20, test = %20
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)

print(f"X_train: {X_train.shape}")
print(f"X_val: {X_val.shape}")
print(f"X_test: {X_test.shape}")

# 7. Sayısal özelliklerin ölçeklendirilmesi
scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

# ölçekleyiciyi yalnızca eğitim verisi üzerinde öğretiyoruz
X_train_scaled[sayisal_sutunlar] = scaler.fit_transform(X_train[sayisal_sutunlar])

# validasyon ve test verilerinde yalnızca transform uygula
X_val_scaled[sayisal_sutunlar] = scaler.transform(X_val[sayisal_sutunlar])
X_test_scaled[sayisal_sutunlar] = scaler.transform(X_test[sayisal_sutunlar])

# 8. Modellerin tanımlanması ve eğitilmesi
modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42) # bonus
}

for model in modeller.values():
    model.fit(X_train_scaled, y_train)

# 9. Modellerin validasyon verisi ile karşılaştırılması
# sınıflar dengesiz olduğu için modeli accuracy yerine f1-score değerine göre seçiyoruz
val_f1_skorlari = {}

for model_adi, model in modeller.items():
    y_val_pred = model.predict(X_val_scaled)

    val_f1_skorlari[model_adi] = f1_score(y_val, y_val_pred)

    print(f"{model_adi} validasyon sonuçları")
    print(f"accuracy: {accuracy_score(y_val, y_val_pred):.3f}")
    print(f"precision: {precision_score(y_val, y_val_pred):.3f}")
    print(f"recall: {recall_score(y_val, y_val_pred):.3f}")
    print(f"f1-score: {val_f1_skorlari[model_adi]:.3f}")

en_iyi_model_adi = max(val_f1_skorlari, key=val_f1_skorlari.get)
print(f"Seçilen model: {en_iyi_model_adi}")

"""
Logistic Regression validasyon sonuçları
accuracy: 0.842
precision: 0.778
recall: 0.618
f1-score: 0.689
KNN validasyon sonuçları
accuracy: 0.750
precision: 0.591
recall: 0.382
f1-score: 0.464
Decision Tree validasyon sonuçları
accuracy: 0.775
precision: 0.706
recall: 0.353
f1-score: 0.471
Seçilen model: Logistic Regression
"""

# 10. Seçilen modelin test verisi ile değerlendirilmesi
en_iyi_model = modeller[en_iyi_model_adi]
y_test_pred = en_iyi_model.predict(X_test_scaled)

conf_matrix = confusion_matrix(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)

print(f"{en_iyi_model_adi} test sonuçları")
print(f"confusion matrix: \n{conf_matrix}")
print(f"accuracy: {accuracy_score(y_test, y_test_pred):.3f}")
print(f"precision: {precision_score(y_test, y_test_pred):.3f}")
print(f"recall: {test_recall:.3f}")
print(f"f1-score: {f1_score(y_test, y_test_pred):.3f}")

"""
confusion matrix: 
[[79  7]
 [20 14]]
accuracy: 0.775
precision: 0.667
recall: 0.412
f1-score: 0.509
"""

# 11. Sonuçların yorumlanması
print("Yorum:")
print(f"Validasyon f1-score değerine göre en iyi model: {en_iyi_model_adi}")

if en_iyi_model_adi == "Logistic Regression":
    print("Destek talebi arttıkça ayrılma riski artıyor, abonelik süresi uzadıkça azalıyor.")
    print("Bu ilişkiler tek yönlü olduğu için doğrusal bir model veriye iyi uyum sağladı.")
elif en_iyi_model_adi == "KNN":
    print("Benzer özelliklere sahip müşteriler benzer davrandığı için komşuluk temelli model iyi çalıştı.")
else:
    print("Ayrılma davranışı eşik değerlerine dayalı kurallarla iyi ayrıldığı için karar ağacı iyi çalıştı.")

print(f"Model testte ayrılan müşterilerin %{test_recall * 100:.0f} kadarını yakalayabildi.")
print("Veri seti sentetik olduğu için sonuçlar gerçek müşterilere genellenemez.")
