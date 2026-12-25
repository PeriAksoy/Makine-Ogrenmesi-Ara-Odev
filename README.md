# Müşteri Ayrılma (Churn) Tahmini

Türkiye Yapay Zeka Akademisi - Makine Öğrenmesi Ara Ödevi

## Amaç

Müşteri bilgilerinden, müşterinin ayrılıp ayrılmayacağını (`churn`: 0 = kalır, 1 = ayrılır) tahmin eden temel bir sınıflandırma akışı kurmak.

## Çalıştırma

```bash
pip install -r requirements.txt
python churn_tahmini.py
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `churn_tahmini.py` | Akışın tamamı |
| `musteri_verisi.csv` | 600 satırlık sentetik veri seti |
| `veri_olustur.py` | Veri setini üreten kod (tekrar çalıştırmak gerekmez) |
| `requirements.txt` | Gerekli kütüphaneler |

## Akış

1. Veri okunur; ilk satırlar, boyut, hedef dağılımı ve eksik değerler incelenir.
2. Eksik sayısal değerler medyan, kategorik değerler en sık değer ile doldurulur.
3. İki öznitelik üretilir: `destek_talebi_var_mi` ve `yeni_musteri_mi` (abonelik 12 ay veya daha kısa).
4. Kategorik sütunlara One-Hot Encoding uygulanır.
5. Veri `stratify` ile %60 train, %20 validation, %20 test olarak bölünür. Sayısal sütunlar, yalnızca train verisine göre öğrenilen `StandardScaler` ile ölçeklenir.
6. Üç model eğitilir ve validation F1 skoruna göre biri seçilir.
7. Seçilen model test verisinde bir kez değerlendirilir.

## Sonuçlar

Validation:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.842 | 0.778 | 0.618 | **0.689** |
| Decision Tree (bonus) | 0.775 | 0.706 | 0.353 | 0.471 |
| KNN (k=7) | 0.750 | 0.591 | 0.382 | 0.464 |

Test (Logistic Regression): accuracy 0.775, precision 0.667, recall 0.412, F1 0.509

## Yorum

- Müşterilerin yaklaşık %72'si kaldığı için accuracy tek başına yanıltıcıdır; model seçiminde F1 kullanıldı.
- Logistic Regression en iyi sonucu verdi. Destek talebi arttıkça risk artıyor, abonelik süresi uzadıkça azalıyor; bu tek yönlü ilişkiler doğrusal bir modele uygun.
- Model testte ayrılan 34 müşterinin 14'ünü yakaladı. Recall düşük; karar eşiğini düşürmek veya `class_weight="balanced"` kullanmak denenebilir.
- Test F1'i validation'dan düşük. Her iki kümede de yalnızca 34 ayrılan müşteri olduğu için skorlar birkaç tahminle belirgin biçimde değişebilir.
- Veri sentetiktir ve etiketler lojistik bir formülle üretilmiştir. Bu durum Logistic Regression'a avantaj sağlar; sonuçlar gerçek müşterilere genellenemez.
