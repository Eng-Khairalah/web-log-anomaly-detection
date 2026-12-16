# M11.2 Kök Neden Analizi — `core-http-v1` Modelinin Sınırlamaları

**Proje:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
**Tarih:** 2026-12-16
**Kapsam:** Kişi 1 — gerçek CSIC 2010 (`core-http-v1`, sürüm `1.0.0`)
**Kullanılan veri:** Yalnızca M10 doğrulama bölümleri (9.009 normal + 10.095 anomali = 19.104
kayıt; geliştirme verisi). Resmi dokunulmamış test bölümü **incelenmedi ve skorlanmadı**;
tek tek test örnekleri üzerinde özellik mühendisliği yapılmadı.
**Makine-okunur kanıt:** `reports/optimization/root_cause_analysis_data.json`
**Yeniden üretim:** `python scripts/m11_root_cause_analysis.py`

> Not: Bu dokümandaki "Gözlem" ifadeleri doğrudan veri/çıktı ölçümüdür; "Hipotez" ifadeleri
> M11.3–M11.5 deneyleriyle sınanacak açıklamalardır ve sonuç olarak sunulmaz.

---

## 1. Baseline modelin doğrulama performansı

Artefakt: `models/isolation_forest.joblib` (SHA-256
`e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29`), eşik
`0.5384403345598547`, karar kuralı `anomaly_score > threshold` (kesin büyüktür).

| Ölçüt | Değer |
|---|---:|
| N | 19.104 |
| TP / TN / FP / FN | 2.770 / 8.781 / 228 / 7.325 |
| Kesinlik | 0.9239 |
| Duyarlılık | 0.2744 |
| F1 | 0.4231 |
| Doğruluk | 0.6046 |
| FPR | 0.0253 |
| Özgüllük | 0.9747 |
| Dengeli doğruluk | 0.6245 |
| ROC-AUC | 0.7537 |
| PR-AUC | 0.7836 |

**Gözlem:** Model yüksek kesinlik ve düşük FPR üretmekte, ancak anomali kayıtlarının
%72,6'sını kaçırmaktadır (7.325 yanlış negatif).

## 2. HTTP metodu kırılımı — yanlış negatiflerin dağılımı

| Metot | Normal | Anomali | TP | FP | FN | TN | Duyarlılık | FPR | Tüm FN içindeki pay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GET | 7.473 | 6.110 | 2.770 | 228 | 3.340 | 7.245 | 0.4534 | 0.0305 | %45,6 |
| POST | 1.536 | 3.826 | 0 | 0 | 3.826 | 1.536 | 0.0000 | 0.0000 | %52,2 |
| PUT | 0 | 159 | 0 | 0 | 159 | 0 | 0.0000 | tanımsız (normal yok) | %2,2 |
| **Toplam** | **9.009** | **10.095** | **2.770** | **228** | **7.325** | **8.781** | **0.2744** | **0.0253** | **%100** |

**Gözlemler:**

- Yanlış negatiflerin **%54,4'ü POST/PUT** kayıtlarıdır; model bu iki metotta doğrulama
  setinde **tek bir anomali bile tespit etmemiştir** (0/3.826 POST, 0/159 PUT).
- POST'ta hiç yanlış pozitif de yoktur: normal POST skorları (medyan 0.4925, q95 0.5384)
  anomali POST skorlarıyla (medyan 0.4917, q95 0.5384) pratikte aynı dağılımdadır.
- PUT anomali skorları (ortalama 0.4508, medyan 0.4523, q95 0.5070) eşiğin tamamen
  altındadır; hiç PUT normal kaydı olmadığı için FPR ölçülemez.
- GET'te sinyal vardır (ROC-AUC 0.8720, PR-AUC 0.8626) ancak eşik altında duyarlılık
  %45,3'te kalmaktadır.

## 3. Skor dağılımları ve eşik duyarlılığı

| Dağılım | Ortalama | Medyan | q05 | q95 | Maksimum |
|---|---:|---:|---:|---:|---:|
| Normal (n=9.009) | 0.4665 | 0.4731 | 0.3899 | 0.5384 | 0.7011 |
| Anomali (n=10.095) | 0.5302 | 0.4979 | 0.4446 | 0.7452 | 0.8229 |

- Normal ve anomali skor dağılımları geniş bir bölgede örtüşür. Yanlış negatiflerin
  yarısı eşiğin en fazla **0,0468** altındadır (medyan fark); %95'i 0,0939 altındadır.
  Yani kaçırılan kayıtların önemli kısmı eşiğe yakındır, ancak eşiği düşürmek yanlış
  pozitifleri de artırır.
- Yanlış pozitiflerin medyanı eşiğin 0,0186 üzerindedir (228 kayıt).

Eşik bütçesi duyarlılığı (yalnızca doğrulama; F1 en büyükleme, FPR <= bütçe):

| Hedef FPR bütçesi | Eşik | Gerçekleşen FPR | Kesinlik | Duyarlılık | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| %1 | 0.5673 | 0.0100 | 0.9618 | 0.2247 | 0.3642 | 2.268 | 90 | 7.827 |
| %3 | 0.5384 | 0.0253 | 0.9239 | 0.2744 | 0.4231 | 2.770 | 228 | 7.325 |
| %5 | 0.5384 | 0.0253 | 0.9239 | 0.2744 | 0.4231 | 2.770 | 228 | 7.325 |
| %10 | 0.5128 | 0.0999 | 0.8045 | 0.3669 | 0.5040 | 3.704 | 900 | 6.391 |
| %20 | 0.4926 | 0.1950 | 0.7606 | 0.5528 | 0.6403 | 5.581 | 1.757 | 4.514 |

**Gözlem:** FPR bütçesi %5'ten %10'a çıkarıldığında duyarlılık yalnızca +0,0925 artar;
%20 bütçede bile duyarlılık 0,5528'dir. Tek başına eşik ayarı, POST/PUT'un sıfır tespitini
ve özellik temsilinin sınırını çözemez.

## 4. Neden POST ve PUT tespit edilemiyor? (veri yapısı kanıtları)

### 4.1 URL örtüşmesi

| Metot | Normal eğitimde benzersiz URL | Doğrulama anomali benzersiz URL | Ortak URL | Normal eğitimde görülen URL'e sahip anomali kayıt |
|---|---:|---:|---:|---:|
| GET | 3.879 | 4.053 | 0 | 0 / 6.110 |
| POST | 8 | 8 | 8 | **3.826 / 3.826 (%100)** |
| PUT | 0 | 8 | 0 | 0 / 159 (normal PUT yok) |

**Gözlem:** Doğrulamadaki tüm POST anomalileri, eğitim normal POST kayıtlarıyla birebir aynı
8 URL yolunu (`/tienda1/publico/anadir.jsp`, `/autenticar.jsp`, `/registro.jsp`, ...)
kullanır. V1 profilinin gördüğü tek bilgi `method` + `url` olduğundan, bu kayıtlar için
normal POST ile anomali POST'un URL özellikleri pratikte aynıdır (URL uzunluğu ortalaması
normal 30,81 / anomali 28,67; sorgu uzunluğu, parametre sayısı ve özel karakter sayısı her
ikisinde de 0). PUT anomalileri de aynı 8 sayfa yolunu kullanır ve eğitimde hiç normal PUT
yoktur.

### 4.2 İstek gövdesi (v1 modelinde hiç kullanılmıyor)

| Grup | Kayıt | Gövdesi dolu | Gövde uzunluğu ort. | `%` karakteri ort. | Çözülmüş özel karakter ort. | Çözülmüş özel karakter oranı | Entropi ort. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal eğitim GET | 20.527 | %0 | 0,0 | 0,00 | 0,00 | 0,0000 | 0,00 |
| Normal eğitim POST | 6.464 | %100 | 91,8 | 1,19 | 0,02 | 0,0001 | 4,05 |
| Doğrulama anomali GET | 6.110 | %0 | 0,0 | 0,00 | 0,00 | 0,0000 | 0,00 |
| Doğrulama anomali POST | 3.826 | %100 | 123,8 | 5,04 | 1,15 | 0,0163 | 4,36 |
| Doğrulama anomali PUT | 159 | %100 | 86,1 | 1,18 | 0,01 | 0,0001 | 3,94 |

**Gözlemler:**

- POST/PUT anomalilerinin tamamı saldırı yükünü istek gövdesinde taşır; gövde uzunluğu,
  yüzde-kodlama yoğunluğu ve çözülmüş özel karakter oranı normal POST'a göre belirgin
  farklıdır (POST'ta özel karakter oranı ~160 kat, `%` sayısı ~4,2 kat).
- GET anomalileri ise yükü URL sorgusunda taşır: ortalama URL uzunluğu 108,6 vs normal 47,9;
  sorgu uzunluğu 78,6 vs 17,7; özel karakter ortalaması 0,80 vs 0,002; maksimum parametre
  değeri uzunluğu 18,8 vs 2,5.
- PUT anomalilerinin gövde istatistikleri yapısal olarak normal POST'a yakındır; ayrıca
  eğitimde hiç normal PUT olmadığından PUT için ayrı bir normal profili öğrenilemez. Bu
  nedenle PUT'un büyük kısmının yalnızca gövde istatistikleriyle de sınırlı ölçüde
  ayrıştırılabileceği öngörülmektedir (hipotez; M11.6'da sınanacak).

### 4.3 Ön işleme davranışı

- One-hot kodlayıcı yalnızca `GET` ve `POST` kategorilerini öğrenmiştir
  (`{"GET": 0, "POST": 1}`). `PUT` çıkarımda `[0.0, 0.0]` vektörüne eşlenir
  (`handle_unknown="ignore"`); yani model PUT'u öğrenilmiş bir metot olarak görmez.
- V1 sayısal özelliklerinde eğitim verisinde eksik değer yoktur; medyan doldurma
  tetiklenmez. Üretimde sayısal ölçekleme yoktur (M10'da etkisizliği doğrulanmıştır).
- V1 profili `body` alanını hiç okumaz; ön işleme eksikliği değil, **temsil eksikliği**
  vardır.

## 5. Özellik istatistikleri, varyans ve redundans (v1)

- 14 sayısal özelliğin tamamı sıfır varyanslı değildir; ancak dağılımlar aşırı çarpıktır
  (`special_char_count` ortalaması 0,0041, std 0,0729; `encoded_char_ratio` ortalaması
  0,0014, std 0,0046). Bu, normal trafikte nadir görülen yapısal sinyallerin ağaç
  bölmelerinde yeterince temsil edilememesine yol açabilir (hipotez).
- Eğitim normalinde 14 özellik arasında **13 çift** |korelasyon| >= 0,90'dır:
  - `url_length` ↔ `query_length`: 0,9981
  - `query_length` ↔ `query_param_count`: 0,9892
  - `url_length` ↔ `query_param_count`: 0,9888
  - `query_length` ↔ `digit_count`: 0,9804
  - `url_length` ↔ `digit_count`: 0,9770
  - diğer 8 çift 0,90–0,96 aralığındadır.
- **Gözlem:** V1 özellikleri uzunluk/parametre sayısı/digit/benzersiz karakter eksenlerinde
  birbirini tekrar eder; karakter entropisi, karakter sınıfı çeşitliliği, çift kodlama,
  parametre değeri uzunluk dağılımı, uzantı yapısı, `../` benzeri yapısal göstergeler yoktur.
  Bu, ağaçların rastgele özellik seçiminde aynı bilgiyi tekrar seçmesine ve yeni ayrım
  sinyallerinin modele girmemesine neden olabilir.

## 6. Kopyalar, sınıf dengesizliği ve bölümleme

| Bölüm | Kayıt | Benzersiz parmak izi | İlk kayıttan sonraki kopya | Kopya payı |
|---|---:|---:|---:|---:|
| M10 eğitim normal | 26.991 | 7.714 | 19.277 | %71,4 |
| M10 doğrulama normal | 9.009 | 1.930 | 7.079 | %78,6 |
| M10 doğrulama anomali | 10.095 | 7.099 | 2.996 | %29,7 |

- Isolation Forest eğitimi **yalnızca normal** kayıtlarla yapılır (tasarım gereği); M10
  eğitiminde 0 anomali vardır. Doğrulama seti her iki sınıfı içerir.
- Normal trafikte yüksek kopya oranı, rastgele bölme yapılırsa aynı isteğin eğitim ve
  değerlendirme arasında paylaşılmasına ve iyimser skorlara yol açar. M11 protokolü bu
  nedenle kanonik parmak izi gruplarıyla ayrık bölümler kurar
  (`reports/optimization/M11_EVALUATION_PROTOCOL.md`).
- Aynı şekilde anomalilerin %29,7'si tekrar kayıttır; doğrulama/iç değerlendirme ayrımı da
  grup bazlıdır.

## 7. Hiperparametre ve eşik duyarlılığı

M10 doğrulama aramasında 36 aday değerlendirilmiştir:

| Aralık | PR-AUC | F1 (kalibre eşik) | FPR |
|---|---:|---:|---:|
| Minimum | 0.7336 | 0.3482 | 0.0176 |
| Maksimum | 0.7836 | 0.4369 | 0.04995 |

Seçilen aday: `n_estimators=100, max_samples=0.75, max_features=0.5, contamination=auto`
(aday #6). **Gözlem:** 36 adayın tümü aynı v1 temsili ve aynı global eşik politikasıyla
değerlendirilmiştir; PR-AUC/F1 aralığı görece dardır ve hiçbir aday POST/PUT sorununu
çözemez (çünkü özellik uzayı bu bilgiyi içermez). Hiperparametre araması tek başına ana
darboğaz değildir; yine de M11'de daha geniş ve aşamalı bir arama, `bootstrap` ve yeni
profillerle birlikte tekrarlanacaktır.

## 8. Kök nedenlerin sıralaması

| # | Kök neden | Kanıt türü | Açıklama |
|---|---|---|---|
| 1 | POST/PUT saldırı yükünün yalnızca gövdede olması; v1'in gövde görmemesi | **Gözlem** | POST URL'lerinin %100'ü normal eğitimde mevcut; POST/PUT skorları eşik altında; tüm POST/PUT anomalileri gövde taşıyor |
| 2 | Eğitimde hiç normal PUT olmaması ve bilinmeyen metodun sıfır one-hot vektörüne düşmesi | **Gözlem** | 0 normal PUT eğitim/doğrulama; `put_onehot_output=[0.0, 0.0]`; 159/159 PUT kaçırılıyor |
| 3 | URL özelliklerinin kaba ve yüksek korelasyonlu olması; kodlama/entropi/parametre yapısı sinyallerinin eksikliği | **Gözlem + Hipotez** | 13 yüksek korelasyonlu çift; GET'te %45,3 duyarlılık; yeni URL istatistiklerinin GET sıralamasını iyileştireceği hipotezi |
| 4 | Global eşiğin sınıf dağılımı örtüşmesi altında tek bir FPR/F1 dengesine sıkışması | **Gözlem** | Normal/anomali skor örtüşmesi; %5 bütçede duyarlılık %27,4; %10'da %36,7; metot bazlı kalibrasyon hipotezi |
| 5 | Normal trafikte %71,4 kopya; rastgele bölmede sızıntı riski | **Gözlem** | M10 eğitim 26.991 kayıt / 7.714 benzersiz parmak izi; M11 grup bazlı protokol zorunlu |
| 6 | Hiperparametre seçiminin dar aralığı | **Gözlem** | 36 adayda PR-AUC 0,7336–0,7836; ana sorun temsil/veri yapısı |
| 7 | CSIC 2010'da durum kodu, IP, zaman, hız, yanıt bilgisi ve saldırı kategorisi etiketi olmaması | **Gözlem** | Bu alanlar veri setinde yok; uydurulmaz; `behavioral-v1` yalnızca sentetik simülasyondadır |

## 9. M11 için test edilecek hipotezler

1. **H1 (erişim logu uyumlu):** `core-http-v2` yalnızca `method` + normalize URL kullanarak
   GET / genel erişim logu tespitini `core-http-v1`'e göre aynı FPR bütçesinde iyileştirebilir;
   ancak POST/PUT'un gövde-yalnız saldırılarını çözemez.
2. **H2 (gövde farkındalığı):** `body` alanı mevcut olduğunda `extended-http-v1` (URL + gövde
   yapısal özellikleri) POST tespitini belirgin artırır; PUT için normal PUT eğitimi
   olmadığından iyileşme sınırlı kalabilir ve ayrıca raporlanmalıdır.
3. **H3 (metot bazlı eşik):** Yalnızca yeterli normal + anomali doğrulama kaydı bulunan
   GET/POST için doğrulama verisinden kalibre edilen metot bazlı eşikler, global eşiğe göre
   FPR bütçesi içinde duyarlılığı artırabilir; PUT ve bilinmeyen metotlar global eşiğe düşer.
4. **H4 (değerlendirme protokolü):** Kanonik parmak izi gruplarıyla ayrılmış yeni iç
   değerlendirme bölümü, eski resmi testteki olası kopya iyimserliğinden bağımsız daha
   gerçekçi bir tahmin verir; resmi test yalnızca betimsel kıyaslamadır.

Bu hipotezler M11.3–M11.6 deneyleriyle ölçülecek; hedeflenen sayısal eşiklere ulaşılamazsa
gerçek sonuçlar ve nedenleri raporlanacaktır.
