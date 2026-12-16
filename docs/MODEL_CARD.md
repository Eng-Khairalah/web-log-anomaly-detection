# Model Kartı (Model Card) — HTTP Anomali Tespiti Modelleri

**Proje:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
**Ders:** Yazılım Güvenliği — Dönem Projesi
**Sorumlu:** Kişi 1 (Veri ve Makine Öğrenmesi)
**Son güncelleme:** 2026-12-16 (M8 — gerçek eğitim ve değerlendirme sonuçlarıyla)
**İlgili belgeler:** `docs/INTEGRATION_CONTRACT.md`, `docs/DATASET.md`, `reports/person1_report.md`

Bu model kartı iki ayrı modeli belgeler. **Bu iki modelin veri kaynağı, eğitim amacı ve metrikleri
birbirinden bağımsızdır; sonuçları asla tek bir performans skorunda birleştirilmez.**

| | Birincil model (çekirdek) | Tamamlayıcı model (davranışsal) |
|---|---|---|
| Artefakt | `models/isolation_forest.joblib` | `models/isolation_forest_behavioral.joblib` |
| Metadata | `models/model_metadata.json` | `models/model_metadata_behavioral.json` |
| Profil | `core-http-v1` | `behavioral-v1` |
| Model sürümü | `1.0.0` | `1.0.0-behavioral` |
| Özellik şeması | `1.0` | `1.0` |
| Eğitim verisi | **Gerçek** CSIC 2010 normal eğitim kayıtları (26.991) | **Yalnızca sentetik** yerel simülasyon normal kayıtları (1.500) |
| Kullanım | Standart erişim loglarından çıkarılabilen birincil tespit | İsteğe bağlı, davranışsal/zamansal dizin tarama sinyalleri |
| Arayüz | `src.predictor.Predictor` | `src.predictor.BehavioralPredictor` |

---

## 1. Birincil Model — `core-http-v1` (`1.0.0`)

### 1.1 Amaç ve kullanım kapsamı

- **Amaç:** HTTP erişim kayıtlarında (`method`, `url`) normal trafikten sapan istekleri, yalnızca
  normal trafikle eğitilmiş denetimsiz bir Isolation Forest modeliyle skorlamak ve doğrulama
  setinde kalibre edilmiş sabit bir eşikle işaretlemek.
- **Uygun kullanım:** Apache/Nginx erişim logları veya `request-schema-v1` biçimine dönüştürülmüş
  HTTP istek kayıtları üzerinde ikincil bir uyarı/triage sinyali; ders projesi kapsamında
  kontrollü ve çevrimdışı değerlendirme.
- **Uygun olmayan kullanım:** Tek başına otomatik engelleme (WAF yerine geçmez), gövde/oturum
  gerektiren saldırıların tek tespit katmanı olarak kullanılması, olasılık/kalibre edilmiş risk
  skoru olarak yorumlanması, farklı trafik dağılımlarında yeniden kalibrasyon yapılmadan
  kullanılması.

### 1.2 Girdiler ve ön işleme

- **Zorunlu alanlar:** `method` (HTTP metodu) ve `url` (ham, yüzde-kodlu istek hedefi).
  Absolute-form URL'ler özellik çıkarımında origin-form'a indirgenir.
- **Kullanılmayan alanlar:** `status_code`, `timestamp`, `client_ip`, `request_length`, `body`,
  `user_agent`, `request_rate`, `failed_request_ratio` sözleşme gereği kabul edilir/doğrulanır
  ancak bu modelde **özellik değildir**. CSIC 2010'da bulunmayan alanlar eğitimde uydurulmaz.
- **15 özellik (sıralı):** `method` (kategorik) + 14 sayısal URL istatistiği:
  `url_length`, `path_length`, `query_length`, `path_segment_count`,
  `max_path_segment_length`, `query_param_count`, `max_param_value_length`,
  `encoded_char_count`, `encoded_char_ratio`, `special_char_count`, `special_char_ratio`,
  `digit_count`, `digit_ratio`, `unique_char_count`.
- **Ön işleme:** `OneHotEncoder(handle_unknown="ignore")` + `SimpleImputer(strategy="median")`;
  sayısal ölçeklendirme yok. Ön işleme yalnızca eğitim verisinde fit edilir ve artefakttaki
  `Pipeline(preprocessor, IsolationForest)` içinde saklanır. `StandardScaler` deneyinde skorların
  birebir aynı kaldığı (maksimum mutlak fark 0,0) doğrulanmıştır.

### 1.3 Eğitim, seçim ve eşik kalibrasyonu

- **Veri:** HTTP Dataset CSIC 2010 (Torrano-Giménez ve ark., 2010); resmi Wayback arşivlerinden
  indirilen üç dosya SHA-256 ile doğrulanmıştır. Toplam 97.065 kayıt (72.000 normal, 25.065
  anomali), 34.593 benzersiz model parmak izi, ham birebir kopya 0, geçersiz kayıt 0.
- **Bölümleme (seed 42, grup bazlı):** Eğitim 26.991 normal; doğrulama 9.009 normal + 10.095
  anomali (19.104); dokunulmamış test 36.000 normal + 14.970 anomali (50.970). Test bölümleri
  eğitim, hiperparametre seçimi ve eşik kalibrasyonunda **kullanılmamıştır**.
- **Aday ızgarası:** 36 aday (`n_estimators` 100/200/300 × `max_samples` auto/0.5/0.75/1.0 ×
  `max_features` 0.5/0.75/1.0); seçim ölçütü doğrulama PR-AUC (eşitlikte ROC-AUC).
- **Seçilen aday (6 numaralı aday):** `n_estimators=100`, `max_samples=0.75`,
  `max_features=0.5`, `contamination="auto"`, `bootstrap=false`, `random_state=42`.
- **Eşik politikası:** `maximize_validation_f1_subject_to_fpr_budget` (hedef FPR ≤ 0,05; 3.282
  aday eşik değerlendirildi). Seçilen eşik **0,5384403345598547**'dir. Karar kuralı:
  `is_anomaly = anomaly_score > threshold` (kesin büyüktür).
- **Skor tanımı:** `anomaly_score = -IsolationForest.score_samples(X)`; **büyük değer daha
  anormaldir**; skor bir olasılık değildir. `contamination` yalnızca `offset_`/eşik anlamını
  taşır; skorları değiştirmediği (maksimum fark 0,0) doğrulanmıştır.

### 1.4 Değerlendirme sonuçları (gerçek CSIC 2010 verisi)

Pozitif sınıf = anomali. Kesinlik = TP/(TP+FP), duyarlılık = TP/(TP+FN), FPR = FP/(TN+FP).

| Veri bölümü | N | TP | TN | FP | FN | Kesinlik | Duyarlılık | F1 | FPR | Özgüllük | Doğruluk | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Doğrulama (9.009 normal / 10.095 anomali) | 19.104 | 2.770 | 8.781 | 228 | 7.325 | 0,9239 | 0,2744 | 0,4231 | 0,0253 | 0,9747 | 0,6046 | 0,7537 | 0,7836 |
| **Dokunulmamış test** (36.000 normal / 14.970 anomali) | 50.970 | 3.988 | 34.904 | 1.096 | 10.982 | 0,7844 | 0,2664 | 0,3977 | 0,0304 | 0,9696 | 0,7630 | 0,7722 | 0,6202 |

- Test seti anomali oranı 0,2937'dir; PR-AUC için bu oran taban çizgisidir.
- Eğitim sırasında kullanılan özellik/ön işleme hattı ile çıkarım hattının aynı olduğu
  doğrulanmıştır: doğrulama bölümü `Predictor` API'siyle yeniden skorlandığında tüm tamsayı
  sayaçlar eşleşmiş, maksimum mutlak kayan nokta farkı **0,0** olmuştur.

**HTTP metoduna göre test kırılımı:**

| Metot | Normal / anomali | TP | FP | Duyarlılık | FPR | Kesinlik | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GET | 28.000 / 8.978 | 3.988 | 1.096 | 0,4442 | 0,0391 | 0,7844 | 0,5672 | 0,8681 | 0,7235 |
| POST | 8.000 / 5.754 | 0 | 0 | 0,0000 | 0,0000 | tanımsız | tanımsız | 0,5121 | 0,4203 |
| PUT | 0 / 238 | 0 | 0 | 0,0000 | tanımsız | tanımsız | tanımsız | tanımsız | tanımsız |

Tüm doğru tespitler GET isteklerinden gelmektedir. CSIC 2010'daki POST/PUT anormal
kayıtlarının saldırı yükleri istek gövdesinde taşınır; `core-http-v1` gövdeyi görmediği için bu
kayıtları URL istatistikleriyle ayırt edemez. Bu durum modelin bilinçli tasarımının sonucu olan
belgelenmiş bir sınırlamadır.

**Duyarlılık analizleri (yalnızca normal test kayıtlarından kesişim dışlanır; anomalilerin
tamamı korunur):**

| Analiz | Çıkarılan normal | Kalan N | TN | FP | FPR | Kesinlik | Duyarlılık | F1 | Doğruluk | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Resmi test (tümü) | 0 | 50.970 | 34.904 | 1.096 | 0,0304 | 0,7844 | 0,2664 | 0,3977 | 0,7630 | 0,7722 | 0,6202 |
| Eğitim kesişimi dışlanmış | 19.560 | 31.410 | 15.403 | 1.037 | 0,0631 | 0,7936 | 0,2664 | 0,3989 | 0,6174 | 0,6736 | 0,6880 |
| Eğitim + doğrulama-normal kesişimi dışlanmış | 26.704 | 24.266 | 8.270 | 1.026 | 0,1104 | 0,7954 | 0,2664 | 0,3991 | 0,5052 | 0,5777 | 0,7384 |

### 1.5 Artefakt ve bütünlük

- `models/isolation_forest.joblib`: 3.242.373 bayt, `joblib.dump(..., compress=3)` ile atomik
  yazım; SHA-256 `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29`.
- Paket: `pipeline` (fit edilmiş `Pipeline(preprocessor, IsolationForest)`), `artifact_version`,
  `model_version`, `profile`, `feature_schema_version`, `feature_columns`,
  `categorical_features`, `numeric_features`, `preprocessor_output_features`,
  `hyperparameters`, `threshold`, `threshold_calibration`, `threshold_direction`,
  `score_definition`, `random_seed`, `training_rows`, `trained_at_utc`, `dataset_checksums`.
- `Predictor` yüklemede artefakt kimliği/şema/metadata tutarlılığını doğrular; eksik veya bozuk
  dosyada `ModelArtifactError` yükseltir.
- **Güvenlik uyarısı:** Joblib/pickle tabanlıdır; yalnızca güvenilir yerel artefaktlar
  yüklenmelidir. Dışarıdan alınan dosyalar asla yüklenmemeli, SHA-256 değeri doğrulanmalıdır.

### 1.6 Sınırlamalar

1. Model yalnızca metot ve normalize URL'den türetilen özellikleri görür; durum kodu, zaman, IP,
   istek hızı, yanıt bilgisi ve gövde CSIC 2010'da yoktur ve kullanılmaz.
2. POST/PUT gövdesinde taşınan saldırılar (testte 0/5.754 POST, 0/238 PUT tespiti) kaçırılır.
3. Eğitim normal verisi ile resmi `normalTrafficTest.txt` arasında doğal istek tekrarları vardır;
   resmi test bozulmadan bırakılmıştır ve dışlama duyarlılık analizi FPR'ın yükseldiğini gösterir.
4. Eşik doğrulama setinde FPR ≤ 0,05 kısıtıyla kalibre edilmiştir; üretim trafiğinde dağılım
   kayması durumunda FPR/TPR farklı olabilir. Bu eşik uyarı/triage amaçlıdır.
5. `anomaly_score` bir olasılık değildir; yalnızca göreli anormallik sıralaması ve sabit eşik
   kararı için kullanılır.
6. CSIC 2010'da kayıt bazlı saldırı kategorisi etiketi yoktur; kategorilere göre (SQLi, XSS,
   dizin tarama) kırılım yalnızca açıkça sentetik simülasyon için verilebilir.

---

## 2. Tamamlayıcı Davranışsal Model — `behavioral-v1` (`1.0.0-behavioral`)

> **Önemli:** Bu bölümdeki tüm veriler, eğitim ve metrikler **yalnızca sentetik yerel
> simülasyona** aittir (`src/behavioral_data.py`, seed 42). Gerçek CSIC 2010 verisi
> kullanılmamıştır ve bu sonuçlar gerçek veri metrikleriyle karşılaştırılmaz veya
> birleştirilmez.

### 2.1 Amaç ve kapsam

- **Amaç:** Dizin tarama gibi zamansal/IP-davranışsal saldırıları ayırt etmeye yardımcı olmak
  üzere çekirdek URL özelliklerine `status_code`, `request_rate` (son 60 saniyelik pencerede
  istemci başına istek sayısı) ve `failed_request_ratio` (aynı pencerede durum kodu ≥ 400
  oranı) ekleyen tamamlayıcı bir Isolation Forest modeli sunmak.
- **Uygun kullanım:** Kişi 2'nin akış bileşeni bu alanları sağlayabildiğinde isteğe bağlı ikincil
  sinyal; sentetik senaryo gösterimi ve entegrasyon testi.
- **Uygun olmayan kullanım:** Gerçek trafikte saha doğrulanmış tespit iddiası, tek başına
  engelleme kararı, sentetik metriklerin CSIC gerçek sonuçları yerine sunulması.
- `status_code`, `request_rate`, `failed_request_ratio` sağlanmazsa değerler `None` → NaN →
  eğitim medyanı ile doldurulur; bu durumda davranışsal hassasiyet azalır.

### 2.2 Eğitim ve kalibrasyon

- **Profil:** `behavioral-v1`; `method` + 14 URL özelliği + `status_code`, `request_rate`,
  `failed_request_ratio` (toplam 18 sütun). Ön işleme `core-http-v1` ile aynıdır
  (`OneHotEncoder(handle_unknown="ignore")` + `SimpleImputer(median)`, ölçekleme yok).
- **Sentetik fixture'lar:** `behavioral_train.jsonl` 1.500 normal; `behavioral_val.jsonl` 1.350
  kayıt (450 normal + 300 SQLi + 300 XSS + 300 dizin tarama); `scenario_eval.jsonl` 1.250 kayıt
  (500 normal + 250 SQLi + 250 XSS + 250 dizin tarama; SHA-256
  `7da38c23a6375ddd1d3c0d29c5eae1fec1cbf1514087a0275eadb3696502c29d`).
- **Seçim:** 36 aday üzerinden doğrulama PR-AUC (eşitlikte ROC-AUC); seçilen 21 numaralı aday:
  `n_estimators=200`, `max_samples=1.0`, `max_features=0.5`, `contamination="auto"`,
  `bootstrap=false`, `random_state=42`.
- **Eşik:** `maximize_validation_f1_subject_to_fpr_budget` (hedef FPR ≤ 0,05, 901 aday eşik);
  seçilen eşik **0,5796683565499241**. Karar kuralı ve skor yönü birincil modelle aynıdır.
- **Artefakt:** `models/isolation_forest_behavioral.joblib`, 4.652.573 bayt, SHA-256
  `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882`.

### 2.3 Sentetik doğrulama ve senaryo sonuçları

**Sentetik doğrulama (`behavioral_val.jsonl`, 450 normal / 900 anomali, N = 1.350):**
TP 729, TN 428, FP 22, FN 171; kesinlik 0,9707, duyarlılık 0,8100, F1 0,8831, doğruluk 0,8570,
FPR 0,0489, özgüllük 0,9511, dengeli doğruluk 0,8806, ROC-AUC 0,9623, PR-AUC 0,9806.

**Sentetik senaryo değerlendirmesi (`scenario_eval.jsonl`, N = 1.250):**
TP 600, TN 469, FP 31, FN 150; kesinlik 0,9509, duyarlılık 0,8000, F1 0,8689, doğruluk 0,8552,
FPR 0,0620, özgüllük 0,9380, dengeli doğruluk 0,8690, ROC-AUC 0,9549, PR-AUC 0,9708.

| Kategori (sentetik) | N | İşaretlenen | Tespit oranı | Skor ort. | Skor medyanı | Normal'e karşı kesinlik | Normal'e karşı F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal (FPR) | 500 | 31 | 0,0620 | 0,5170 | 0,5128 | — | — |
| SQL enjeksiyonu | 250 | 203 | 0,8120 | 0,6056 | 0,6078 | 0,8675 | 0,8388 |
| XSS | 250 | 147 | 0,5880 | 0,5876 | 0,5934 | 0,8258 | 0,6869 |
| Dizin tarama | 250 | 250 | 1,0000 | 0,6507 | 0,6530 | 0,8897 | 0,9416 |

### 2.4 Sınırlamalar

1. Model yalnızca kural tabanlı deterministik sentetik simülasyon dağılımını öğrenir; gerçek
   trafikte saha doğrulaması yapılmamıştır ve gerçek dünyadaki tüm davranışsal saldırıları
   temsil ettiği iddia edilemez.
2. Dizin tarama tespiti `request_rate` ve `failed_request_ratio` alanlarına dayanır; bu alanlar
   sağlanmadığında eğitim medyanıyla doldurulur ve hassasiyet azalır. Bu alanları Kişi 2'nin
   akış toplulaştırıcısı üretmelidir (`docs/INTEGRATION_CONTRACT.md` §1.3).
3. `anomaly_score` olasılık değildir; eşik sentetik doğrulama setinde FPR ≤ 0,05 kısıtıyla
   kalibre edilmiştir.
4. Hiçbir metrik CSIC 2010 gerçek veri sonuçlarıyla birleştirilmez.

---

## 3. Ortak Güvenlik, Gizlilik ve Kullanım Notları

- **Gizlilik:** Ham IP adresleri, kullanıcı aracıları, çerezler ve istek gövdeleri model
  özelliği değildir. Hata mesajlarına ve üretilen tahmin sonuçlarına yazılmaz. Uyarı kayıtlarında
  bağlam alanları yalnızca operasyonel günlükleme amacıyla kullanılmalı, erişim yetkisi ve
  saklama süresi sınırlandırılmalıdır.
- **Yanlış pozitif/negatif etkisi:** Sabit eşik nedeniyle yanlış pozitifler güvenlik ekibi için
  inceleme yükü, yanlış negatifler ise kaçırılmış saldırı riski oluşturur. Yanlış pozitiflerin
  bir kısmı GET isteklerindeki olağandışı URL yapılarından kaynaklanır; insan incelemesi
  önerilir.
- **Sürümleme:** Artefaktlar `profile`, `model_version`, `feature_schema_version`, eşik ve
  özellik sırasını taşır. Şema değişikliği yeni sözleşme sürümü ve yeni eğitim gerektirir.
- **Yeniden üretilebilirlik:** Tüm sonuçlar sabit tohum (42) ve sabitlenmiş kütüphane
  sürümleriyle (`requirements.txt`: Python 3.13.5, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
  scikit-learn 1.10.0, joblib 1.6.0, matplotlib 3.11.2) üretilmiştir. Komutlar: `README.md`.
- **Doğrulama belgeleri:** `reports/metrics/*.json` / `.csv`, `reports/figures/*.png`,
  `reports/person1_report.md` / `.docx`, `docs/REQUIREMENTS_TRACEABILITY.md`.

## 4. Kaynakça

- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *Proceedings of the 8th IEEE
  International Conference on Data Mining (ICDM)*, 413–422. doi:10.1109/ICDM.2008.17
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2012). Isolation-Based Anomaly Detection. *ACM
  Transactions on Knowledge Discovery from Data*, 6(1), Article 3. doi:10.1145/2133360.2133363
- Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly Detection: A Survey. *ACM Computing
  Surveys*, 41(3), Article 15. doi:10.1145/1541880.1541882
- Torrano-Giménez, C., Pérez-Villegas, A., & Álvarez Marañón, G. (2010). *HTTP Dataset CSIC
  2010*. Information Security Institute, Spanish National Research Council (CSIC).
  http://www.iec.csic.es/dataset/
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine
  Learning Research*, 12, 2825–2830.
