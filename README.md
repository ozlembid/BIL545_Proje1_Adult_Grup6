# Gelir Tahmini ve Adillik (UCI Adult)

> BIL545 · Veri Madenciliğinde İleri Konular · 2026–2027 Güz · Üsküdar Üniversitesi

## Proje ekibi

| Öğrenci | Öğrenci no | Proje 1 sorumluluğu |
|---|---|---|
| Dustin Baglow | 254327902 |  Bölüm 1 – Veri, ön işleme ve veri sızıntısı |
| Özlem Bideci  | 264329017 |  Bölüm 2 – Sınıflandırma ve dürüst model değerlendirme |
| Faruk Ramazan Aktağ | 254327024 | Bölüm 3 – Veri küpü ve birliktelik analizi |

**Grup adı:** Gelir tahmini ve adillik 
**Grup tipi:** 3 kişi 
**İletişim sorumlusu:**  Özlem Bideci — ozlem.bideci@st.uskudar.edu.tr  
**Konu:** 9.2 · Gelir tahmini ve adillik

## Projenin amacı

1994 ABD nüfus anketindeki demografik ve iş bilgilerinden bir kişinin yıllık gelirinin 50.000 doları aşıp aşmadığını sızıntısız bir değerlendirmeyle tahmin etmek; veri kalitesi ve ön işleme kararlarının (kodlanmış eksikler, kategorik kodlama, sızıntı) başarıma etkisini ölçmek; gelir örüntülerini veri küpü ve birliktelik kurallarıyla açıklamak. Ayrıca modelin dayandığı öznitelikleri (cinsiyet, ırk ve bunların vekilleri) adillik açısından taşıdıkları riskler bakımından belgelemek. Amaç geliri tahmin etmektir; hiçbir özniteliğin gelire nedensel etkisi ölçülmez.

## Veri kümesi ve değerlendirme protokolü

| Özellik | Değer |
|---|---|
| Veri kümesi | UCI Adult (Census Income) – `adult.data` ve `adult.test` |
| Kaynak | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult) (Becker ve Kohavi, 1996; 1994 Current Population Survey) |
| Lisans ve DOI | CC BY 4.0 · [10.24432/C5XW20](https://doi.org/10.24432/C5XW20) |
| Boyut | 48.842 kayıt × 15 sütun (14 öznitelik + hedef) |
| Hedef | `income = >50K`: 11.687 kayıt (%23,93) |
| Geliştirme verisi | `adult.data`: 32.561 kayıt; 24 tam kopya çıkarıldıktan sonra 32.537 kayıt; pozitif oranı %24,08 |
| Kilitli test | `adult.test`: 16.281 kayıt; pozitif oranı %23,62; yalnız sonda bir kez kullanıldı |
| Girdi sayısı | 12; `fnlwgt` (örnekleme ağırlığı, kimlik benzeri) ve `education` (`education_num` ile bire bir) model girdisinden çıkarıldı. |
| Eksik değerler | `"?"` ile kodlanmış (`workclass` %5,7, `occupation` %5,8, `native_country` %1,8) → NaN; kategoriklerde `"Eksik"` kategorisi |
| Değerlendirme | Ucuz deneylerde 5 kat × 5 tekrar, model karşılaştırmasında 5 kat × 3 tekrar katmanlı CV; birincil ölçüt ROC-AUC, ikincil PR-AUC; tohum 42 |

Veri depoda yoktur. Defter dosyaları doğrudan UCI'den okur; erişilemezse aynı satırları aynı sırayla içeren [GitHub yansısına](https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv) geçer (ilk 32.561 satır `adult.data`).

## Proje 1 — Nihai Colab notebook'u

Üç bölüm tek bir çalıştırılabilir ve çıktı içeren notebook'ta birleştirilmiştir:

- [BIL545_Proje1_GelirAdillik.ipynb](proje1/BIL545_Proje1_GelirAdillik.ipynb)
- [Google Colab'da aç](https://colab.research.google.com/github/ozlembid/BIL545_Proje1_Adult_Grup6/blob/main/proje1/BIL545_Proje1_GelirAdillik.ipynb)
  
### Bölüm 1 — Veri, ön işleme ve veri sızıntısı

- Veri künyesi, keşifsel veri analizi, ölçüm ölçekleri, yinelenen kayıtlar ve şüpheli öznitelikler (`fnlwgt`, `capital_gain/loss`, `relationship`).
- `"?"` ile kodlanmış eksikler, eksiklik desenleri ve mekanizmaları (MCAR/MAR/MNAR), `add_indicator` etkisi.
- Yüksek kardinaliteli `native_country` için bire-bir, nadir kategori gruplamalı bire-bir, kat dışı Target Encoding ve hatalı Target Encoding.
- Üç senaryoda sızıntı deneyi, baseline ve WEKA ZeroR/J48 kontrolü.

| Deney (lojistik regresyon) | Geliştirme CV ROC-AUC |
|---|---:|
| En sık değerle doldurma | 0,905 ± 0,004 |
| En sık değer + eksiklik göstergesi | 0,907 ± 0,004 |
| `"Eksik"` kategorisi | 0,907 ± 0,004 |
| Standart bire-bir (`native_country`) | 0,907 ± 0,004 |
| Nadir kategorili bire-bir (`min_frequency=50`) | 0,907 ± 0,004 |
| Kat dışı Target Encoding | 0,907 ± 0,004 |
| Hatalı Target Encoding (bütün veride) | 0,907 ± 0,004 |
| Hatalı Target Encoding, kimlik benzeri `fnlwgt` kategorisi | **0,987 ± 0,001** |

**Sızıntı deneyi** (aynı model; adım önce bütün veride, sonra Pipeline/kat içinde):

| Senaryo | Hatalı | Doğru | Fark |
|---|---:|---:|---:|
| Doldurma + ölçekleme + bire-bir (lojistik) | 0,907 | 0,907 | ≈ 0 |
| Target Encoding (lojistik) | 0,987 | 0,905 | +0,082 |
| Rastgele aşırı örnekleme (budanmamış ağaç) | 0,921 | 0,768 | +0,153 |

Standart ön işlemede farkın sıfır çıkması hatalı yöntemi geçerli kılmaz; hedefe dokunan adımlarda (kodlama, örnekleme) skor belirgin biçimde şişer. `capital_gain/loss` hedefin bileşenleridir; çıkarıldıklarında ROC-AUC 0,907'den 0,887'ye düşer. Baseline (en sık sınıf) ROC-AUC 0,500, doğruluk 0,759'dur.

### Bölüm 2 — Sınıflandırma ve dürüst model değerlendirme

Altı yöntem ortak geliştirme katlarında (5 kat × 3 tekrar) değerlendirilmiştir; nihai seçim ortalama ROC-AUC'ye dayanır. Standart sapma kat skorlarının örneklem standart sapmasıdır, güven aralığı değildir.

| Model | CV ROC-AUC | CV PR-AUC |
|---|---:|---:|
| DummyClassifier (baseline) | 0,500 ± 0,000 | 0,241 ± 0,000 |
| Lojistik regresyon | 0,907 ± 0,004 | 0,767 ± 0,010 |
| Karar ağacı (derinlik 8) | 0,906 ± 0,003 | 0,762 ± 0,007 |
| k-NN (k = 25) | 0,899 ± 0,004 | 0,740 ± 0,010 |
| Rastgele orman | 0,919 ± 0,003 | 0,806 ± 0,007 |
| **Histogram gradyan artırma** | **0,928 ± 0,003** | **0,829 ± 0,006** |

**Kilitli test sonuçları** (seçilen model, 1.000 bootstrap, 0,5 karar eşiği):

| Ölçüt | Geliştirme CV | Kilitli test |
|---|---:|---:|
| ROC-AUC | 0,928 ± 0,003 | 0,927 ± 0,002 |
| PR-AUC | 0,829 ± 0,006 | 0,825 ± 0,005 |
| Dengeli doğruluk | 0,798 ± 0,004 | 0,797 ± 0,004 |
| F1 (>50K) | 0,712 ± 0,006 | 0,709 ± 0,006 |

- **Dietterich 5×2cv** (ROC-AUC farkı, HistGB − rastgele orman): +0,0083 ± 0,0010; t = 5,79, p = 0,002. Alpaydın'ın birleşik F-testi: p = 0,0003.
- **McNemar** (kilitli test, eşik 0,5): b = 344, c = 226, χ² = 24,0, p < 0,0001; doğruluk 0,874'e karşı 0,866. Test ROC-AUC farkını değil, eşikteki hata farkını ölçer. Fark anlamlı ama pratikte küçüktür.
- **GridSearch** (karar ağacı, 24 kombinasyon, 3 tekrar): `best_score_` 0,9066 ± 0,0008; iç içe CV 0,9072 ± 0,0043. Gözlenen fark (−0,0006) gürültü düzeyindedir. Bu bulgu, iyimserlik yanlılığının genel olarak bulunmadığını göstermez; her tekrarda farklı bir kombinasyon seçilmiştir.
- **Karar ağacı yorumu:** kök `marital_status = Married-civ-spouse`; ilk iki düzeyde eğitim (`education_num > 12,5`) ve sermaye kazancı (`capital_gain > 5.095,5` / `> 7.073,5`).

### Bölüm 3 — Veri küpü ve birliktelik analizi

- Eğitim (hiyerarşi: `education` → eğitim grubu), yaş, cinsiyet ve medeni durum boyutlarıyla veri küpü; roll-up, drill-down ve slice işlemleri.
- Simpson paradoksu taraması (5 karşılaştırma × 6 katman boyutu).
- Seçenek B kapsamında ayrıklaştırma, Apriori, güven, lift, Kulczynski ve dengesizlik oranı (IR).
- Permütasyon önemleriyle karşılaştırma ve WEKA/Python Apriori karşılaştırması.

| Medeni durum | Erkek >50K oranı | Kadın >50K oranı |
|---|---:|---:|
| Eşiyle evli | %44,6 | %45,5 |
| Hiç evlenmemiş | %5,5 | %3,5 |
| Boşanmış/ayrı/dul | %15,5 | %5,8 |
| **Toplam** | **%30,6** | **%11,0** |

Toplamdaki 19,6 puanlık fark, eşiyle evliler katmanında kadınlar lehine tersine döner; öteki iki katmanda fark erkekler lehine ama çok daha küçüktür (2,0 ve 9,7 puan). Bütün katmanlarda tersine dönüş olmadığından tam bir Simpson paradoksu değil, kısmi bir bileşim etkisidir: erkeklerin %61'i, kadınların %16'sı yüksek gelirli "evli" katmanındadır.

Minimum destek 0,01 ve en fazla 4 öğe ile hedefi `gelir=>50K` olan 1.422 kural elde edilmiştir. Sonuç sabitken lift = güven / P(>50K) olduğundan güven ve lift aynı sıralamayı verir.

| Örnek kural (→ gelir=>50K) | Destek | Güven | Lift | Kulczynski |
|---|---:|---:|---:|---:|
| {medeni = Married-civ-spouse} | 0,206 | %44,7 | 1,86 | 0,650 |
| {çalışma sınıfı = Self-emp-inc} | 0,019 | %55,7 | 2,31 | 0,318 |
| {sermaye kaybı = var} | 0,024 | %50,9 | 2,11 | 0,304 |

Nadir öncüller (destek < %5) yüksek lift'e rağmen düşük Kulczynski alır. Permütasyon önemiyle sıra korelasyonu lift için +0,57, Kulczynski için −0,25'tir: Kulczynski yaygın öğeleri (ör. `irk = White`) öne çıkarır. Permütasyon öneminde ilk beş öznitelik: `marital_status`, `capital_gain`, `age`, `education_num`, `occupation`. Bu sıralama bir nedensellik kanıtı değildir.

## Çalıştırma ve yeniden üretilebilirlik

1. Nihai notebook'u Google Colab'da açın.
2. Defter veriyi kendisi indirir. İndiremezse UCI sayfasından `adult.data` ve `adult.test` dosyalarını indirip Colab'ın **Dosyalar** paneline yükleyin; hücre önce yerel dosyalara bakar.
3. **Çalışma zamanı → Tümünü çalıştır** seçeneğini kullanın. Paket (mlxtend) ve veri indirmeleri internet erişimi gerektirir. Defter ücretsiz Colab'da yaklaşık 7–8 dakikada çalışır.
4. WEKA kontrolleri (1.7 ve 3.4): defter `adult_gelistirme.arff` ve `adult_ayriklastirilmis.arff` dosyalarını üretir; WEKA 3.8 Explorer'da kullanılan ayarlar ve WEKA çıktıları notebook'un ilgili hücrelerindedir.
5. Çalıştırma sırasında oluşan `p1_temiz_veri.csv`, `p1_hat.joblib`, `p1_kunye.json` ve ARFF dosyalarını depoya yüklemeyin. Dış kaynaklı, güvenilmeyen joblib dosyalarını kullanmayın.

**Doğrulanan ortam:** Kayıtlı çıktılar Google Colab'da üretilmiştir: Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, Matplotlib 3.10.0, statsmodels 0.15.0 ve mlxtend 0.23.4; WEKA kontrolleri WEKA 3.8 ile yapılmıştır. Notebook'taki 25 kod hücresi baştan sona sırayla ve hatasız çalışmıştır; veri doğrudan UCI'den okunmuştur.

## GitHub deposu

Proje [ozlembid/BIL545_Proje1_Adult_Grup6](https://github.com/ozlembid/BIL545_Proje1_Adult_Grup6) deposunda yürütülmüştür. Nihai teslim için yukarıda bağlantısı verilen tek bütünleşik notebook esas alınır; ham veri ve notebook'un ürettiği dosyalar depoda yer almaz.

## Google Drive ve Video
https://drive.google.com/drive/folders/1Vyc1--OSomTwmxWEQzHGG1NVaY-0TBYL?usp=sharing

## Sınırlılıklar

Veri 1994 yılına ait tek bir anketten gelir; kilitli test aynı yıldandır ve zaman içinde genelleme hakkında bilgi vermez. Çıkarım filtresi (yaş > 16, çalışma saati > 0) nedeniyle veri çalışan yetişkinleri temsil eder; beyaz olmayan gruplar ve ABD dışında doğanlar küçük örneklemlerdir. `capital_gain/loss` hedefin bileşenleridir; "geliri bilinmeyen kişiyi öngörme" senaryosunda başarım daha düşük olur. Model `sex`, `race` ve cinsiyetin vekili olan `relationship` sütununu kullanır; gruplar arası hata oranları (adillik) bu projede ölçülmemiştir. Karar eşiği 0,5 sabittir; eşik ve kalibrasyon optimizasyonu yapılmamıştır. Birliktelik eşikleri keşifseldir ve permütasyon önemleri nedensel etki göstermez.

## Kaynaklar ve yapay zekâ kullanımı

- [UCI Adult veri kümesi ve lisans bilgisi](https://doi.org/10.24432/C5XW20). Becker, B. ve Kohavi, R. (1996).
- Kohavi, R. (1996). *Scaling Up the Accuracy of Naive-Bayes Classifiers: A Decision-Tree Hybrid*. KDD-96.
- [Kaufman vd. (2012), Leakage in Data Mining](https://doi.org/10.1145/2382577.2382579).
- [Dietterich (1998), Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms](https://doi.org/10.1162/089976698300017197).
- Alpaydın, E. (1999). Combined 5×2 cv F Test for Comparing Supervised Classification Learning Algorithms. *Neural Computation*, 11(8).
- [Wu, Chen ve Han (2010), Re-examination of Interestingness Measures in Pattern Mining](https://doi.org/10.1007/s10618-009-0161-2).
- Han, Kamber ve Pei (2012). *Data Mining: Concepts and Techniques*, 3. baskı.
- [Scikit-learn](https://scikit-learn.org/), [mlxtend](https://rasbt.github.io/mlxtend/) ve [WEKA](https://waikato.github.io/weka-wiki/) dokümantasyonu.

Notebook'un ilk taslağı (kod, yorum metinleri, okuma notları, varsayım defteri) ve bu README Claude (Anthropic) ile hazırlanmıştır; WEKA kontrolleri grup tarafından yapılmış, her üye kendi bölümünün kodunu, çıktılarını ve yorumlarını gözden geçirmiştir. Üyelerin bölüm sorumlulukları ile katkı ve yapay zekâ kullanım beyanları notebook'ta yer almaktadır.
