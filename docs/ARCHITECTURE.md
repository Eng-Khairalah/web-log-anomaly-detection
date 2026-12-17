# Sistem Mimarisi

**Proje:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection
**Son güncelleme:** 2026-12-16 (M11 — aday profiller, deneysel aday artefaktlar ve sızıntı kontrollü optimizasyon protokolü eklendi; varsayılan akış değişmedi)

> **M11 notu:** Varsayılan eğitim/tahmin akışı `core-http-v1` / `Predictor` olarak aynıdır.
> M11, M10 geliştirme verisinden türetilen ayrı gruplanmış bölümlerde (`m11-dev-grouped-v1`)
> iki aday profil (`core-http-v2`, `extended-http-v1`, şema `1.1`) ve ayrı deneysel araçlar ekler;
> varsayılan `Predictor()` ve M10 artefaktları değiştirilmemiştir. Ayrıntılar §3.3 ve §4.

## 1. Genel Bakış

Sistem iki ana akıştan oluşur ve her iki akış **aynı özellik çıkarma ve ön işleme kodunu** kullanır:

1. **Eğitim akışı (Kişi 1):** CSIC 2010 ham istekleri → ayrıştırma/doğrulama/temizleme → çekirdek
   özellik çıkarma → ön işleme (yalnızca eğitim setinde fit) → Isolation Forest eğitimi →
   doğrulama setinde hiperparametre seçimi ve eşik kalibrasyonu → Joblib + JSON artefaktları.
2. **Tahmin akışı (Kişi 2 entegrasyonu):** Apache/Nginx erişim logu veya simüle akış → Kişi 2'nin
   `log_reader` / `log_parser` / `log_simulator` modülleri → sözleşmeye uygun istek sözlükleri →
   `Predictor.predict` / `predict_batch` → `anomaly_score`, `threshold`, `is_anomaly`, `label` →
   Kişi 2'nin `stream_detector` / `alert_manager` modülleri → konsol / `alerts.log`.

```
                   ┌──────────────────────────────────────────────────────────────┐
                   │                   ORTAK ÇEKİRDEK (Kişi 1)                      │
                   │  src/feature_extractor.py  +  src/preprocessor.py             │
                   │  (aynı özellik şeması, aynı sıralama, aynı dönüşümler)        │
                   └───────────────▲──────────────────────────▲──────────────────┘
                                   │                          │
      EĞİTİM AKIŞI (Kişi 1)        │                          │      TAHMİN AKIŞI (Kişi 2)
 ┌─────────────────────────────┐   │                          │   ┌──────────────────────────────┐
 │ CSIC 2010 (resmi dağıtım)   │   │                          │   │ Apache/Nginx access log       │
 │ normalTrafficTraining.txt   │   │                          │   │ veya simüle HTTP log akışı    │
 │ normalTrafficTest.txt       │   │                          │   │ (log_reader / log_parser /    │
 │ anomalousTrafficTest.txt    │   │                          │   │  log_simulator — Kişi 2)      │
 └──────────────┬──────────────┘   │                          │   └──────────────┬───────────────┘
                ▼                  │                          │                  ▼
 ┌─────────────────────────────┐   │                          │   ┌──────────────────────────────┐
 │ dataset_loader.py           │   │                          │   │ request-schema-v1 sözlükleri  │
 │ parse • doğrula • temizle   │   │                          │   │ (method, url, [status_code,   │
 │ fingerprint • bölümleme     │   │                          │   │  request_rate, failed_ratio,  │
 └──────────────┬──────────────┘   │                          │   │  client_ip, timestamp, ...])  │
                ▼                  │                          │   └──────────────┬───────────────┘
 ┌─────────────────────────────┐   │                          │                  ▼
 │ train_model.py              │───┘                          └──────────► predictor.py
 │ Isolation Forest + eşik     │                                          model artefaktını bir kez
 │ kalibrasyonu + Joblib       │                                          yükler, doğrular, skorlar
 └──────────────┬──────────────┘                                                   │
                ▼                                                                  ▼
 ┌─────────────────────────────┐                                   ┌──────────────────────────────┐
 │ models/                     │                                   │ prediction-result-v1         │
 │  isolation_forest.joblib    │◄──────────────────────────────────│ anomaly_score, threshold,    │
 │  model_metadata.json        │        (joblib.load)              │ is_anomaly, label, version   │
 └──────────────┬──────────────┘                                   └──────────────────────────────┘
                ▼
 ┌─────────────────────────────┐        ┌──────────────────────────────────────────────────────┐
 │ evaluate.py                 │──────► │ reports/metrics/*.json|csv  +  reports/figures/*.png │
 │ held-out test + senaryo     │        └──────────────────────────────────────────────────────┘
 └─────────────────────────────┘
```

## 2. Modül Sorumlulukları

| Modül | Sorumlu | Görev |
|---|---|---|
| `src/dataset_loader.py` | Kişi 1 | CSIC 2010 ham metin dosyalarını ayrıştırma (GET/POST/PUT, başlıklar, gövde, bozuk başlıklar), Latin-1 decode, doğrulama, fingerprint ve denetim (audit) üretimi, deterministik eğitim/doğrulama/test bölümlemesi. |
| `src/url_normalization.py` | Kişi 1 | Absolute-form istek hedeflerini origin-form'a indirgeme, yüzde-kodlama çözümü ve ortak URL yardımcıları (eğitim ve çıkarımda aynı davranış). |
| `src/feature_extractor.py` | Kişi 1 | Sözleşme kayıtlarından `core-http-v1`, `core-http-v2`, `extended-http-v1` ve `behavioral-v1` özellik çerçevelerini deterministik ve sabit sırada üretme. |
| `src/preprocessor.py` | Kişi 1 | `ColumnTransformer` tabanlı ön işleme hattı (OneHotEncoder + SimpleImputer); profil başına fit/transform. |
| `src/train_model.py` | Kişi 1 | Bölümleme, hiperparametre ızgarası, eşik kalibrasyonu, birincil ve davranışsal model eğitimi, artefakt + metadata yazımı. |
| `src/predictor.py` | Kişi 1 | `Predictor` (varsayılan `core-http-v1`), `BehavioralPredictor` (tamamlayıcı sentetik) ve M11 aday sınıfları `CoreHttpV2Predictor` / `ExtendedHttpPredictor`; `select_predictor(profile=...)`, girdi doğrulama, artefakt yükleme/doğrulama, tekil/toplu tahmin. |
| `src/evaluate.py` | Kişi 1 | Dokunulmamış test setinde metrikler, ROC/PR eğrileri, karışıklık matrisi, görseller; sentetik senaryo değerlendirmesi (ayrı raporlanır). |
| `src/m11_protocol.py` | Kişi 1 | M11 gruplanmış geliştirme bölümleri (`m11-dev-grouped-v1`): yalnızca M10 geliştirme verisinden kanonik parmak izi gruplu train/val/eval bölümleri, kesişim denetimi ve protokol JSON'u; resmi test seçimde kullanılmaz. |
| `src/m11_optimization.py` | Kişi 1 | M11 yardımcıları: metot bazlı eşik kalibrasyonu/uygulaması, F1/FPR kısıtlı eşik hesabı, bootstrap güven aralıkları, ablasyon varyantları. |
| `src/m11_experiment.py` | Kişi 1 | M11 aday deney motoru: yalnızca doğrulamada ızgara arama, ablasyon, eşik şeması seçimi, aday artefakt kaydı, tahminci eşlik kontrolü. |
| `src/m11_plots.py` | Kişi 1 | M11 Türkçe grafikleri (9 PNG; `reports/figures/optimization/`). |
| `scripts/m11_optimization_experiment.py` | Kişi 1 | M11 uçtan uca deney betiği (25 çıktı + manifest; resmi testi yalnızca dondurma sonrası betimsel skorlar). |
| `src/behavioral_data.py` | Kişi 1 | Deterministik sentetik davranışsal eğitim/doğrulama/senaryo fixture üreticisi (SQLi, XSS, dizin tarama, normal); Kişi 2'nin `log_simulator.py`'sinden bağımsızdır. |
| `src/log_reader.py`, `src/log_parser.py`, `src/log_simulator.py`, `src/stream_detector.py`, `src/alert_manager.py` | **Kişi 2** | Log okuma/ayrıştırma, akış simülasyonu, gerçek zamanlı tespit, uyarı yönetimi. |
| `main.py`, `app.py` | **Kişi 2** | Komut satırı giriş noktası ve isteğe bağlı Streamlit paneli. |
| `scripts/acquire_dataset.py` | Kişi 1 | Resmi CSIC 2010 arşivlerini indirme, SHA-256 doğrulama, `data/raw/` altına çıkarma, köken kaydı. |
| `scripts/build_report_docx.py` | Kişi 1 | `reports/person1_report.md` → Times New Roman 12 pt, 1,5 satır aralıklı DOCX. |

## 3. Veri ve Özellik Profilleri

### 3.1 Neden iki profil?

CSIC 2010 ham istek dosyaları yalnızca şu bilgileri içerir: istek satırı (`method`, absolute URI,
`HTTP/1.1`), HTTP başlıkları ve POST/PUT gövdesi. **Durum kodu, zaman damgası, istemci IP adresi,
oturum/istek hızı ve yanıt bilgisi yoktur.** Standart Apache/Nginx erişim logları ise istek
satırı, durum kodu, yanıt boyutu, zaman, IP ve User-Agent içerir; ancak **istek gövdesi ve tam
başlık seti yoktur**.

Bu nedenle:

- **`core-http-v1` (birincil model, `models/isolation_forest.joblib`):** Yalnızca `method` ve
  `url`'den türetilen 15 özellik. CSIC 2010'dan ve standart erişim loglarından **birebir aynı**
  biçimde çıkarılabilir. Gerçek veri değerlendirmesi bu model üzerinde yapılır. POST gövdesinde
  taşınan yükler bu profilde görünmez; bu bir sınırlama olarak raporlanır.
- **`behavioral-v1` (tamamlayıcı model, `models/isolation_forest_behavioral.joblib`):** Çekirdek
  özelliklere `status_code`, `request_rate` ve `failed_request_ratio` ekler. Yalnızca
  `src/behavioral_data.py` ile üretilen etiketli sentetik yerel veriyle eğitilir ve değerlendirilir.
  Dizin tarama gibi davranışsal/zamansal saldırılar için ayrı, açıkça işaretlenmiş bir yoldur;
  CSIC gerçek veri sonuçlarıyla asla birleştirilmez. `status_code`/`request_rate`/
  `failed_request_ratio` içermeyen kayıtlarda eksik değerler eğitim medyanıyla doldurulur.
- **`core-http-v2` (M11 deneysel aday, şema `1.1`, `models/isolation_forest_core_v2.joblib`):**
  `core-http-v1` + 3 URL özelliği (`query_encoded_ratio`, `query_special_char_ratio`,
  `url_letter_ratio`). Erişim logu uyumludur; varsayılan değildir ve terfi için önerilmez.
- **`extended-http-v1` (M11 deneysel aday, şema `1.1`, `models/isolation_forest_extended.joblib`):**
  `core-http-v2` + 2 sorgu + 4 yapısal/istatistiksel gövde özelliği. `body` açıkça sağlanmalıdır
  (eksik/`null` `InvalidRequestError`, `""` geçerli); standart erişim loglarında kullanılamaz.
  Varsayılan değildir; yalnızca açık `select_predictor(profile="extended-http-v1")` /
  `ExtendedHttpPredictor()` ile yüklenir.

Bir profile ait ön işleme hattı, farklı profil özellikleriyle eğitilmiş bir modele asla
uygulanmaz; her artefakt profilini, özellik şeması sürümünü ve sıralı özellik listesini taşır.

### 3.2 Veri bölümleme ve sızıntı önleme

- **Eğitim:** `normalTrafficTraining.txt` kayıtlarının ~%80'i. Bölümleme, aynı
  `(method, url, body)` parmak izine sahip kayıtlar aynı tarafta kalacak şekilde (grup bazlı,
  deterministik SHA-256 kova ataması, seed sabit) yapılır.
- **Doğrulama (normal):** `normalTrafficTraining.txt` kayıtlarının ~%20'si (eğitimle parmak izi
  kesişimi yoktur).
- **Doğrulama (anomali):** `anomalousTrafficTest.txt` kayıtlarının deterministik %40'ı. Hiperparametre
  seçimi ve eşik kalibrasyonu yalnızca doğrulama kullanılarak yapılır.
- **Dokunulmamış test seti:** `normalTrafficTest.txt`'in tamamı (36.000 normal) +
  `anomalousTrafficTest.txt`'in kalan %60'ı. Model seçimi ve eşik kalibrasyonu sırasında hiç
  kullanılmaz; yalnızca `evaluate.py` son değerlendirmesinde açılır.
- **Çapraz bölüm kopyaları:** Ham birebir kopyalar (0) ve model girdisi parmak izi
  `(method, url, body)` kesişimleri denetimde raporlanır. Eğitim ↔ test-normal kesişimi resmi
  test setini bozmamak için silinmez; ancak kesişimi dışlayan bir duyarlılık analizi de raporlanır.
  Anomali kayıtları asla sessizce atılmaz.
- Ön işleme yalnızca eğitim verisinde fit edilir. Etiketler (`label`) model girdisi olarak
  kullanılmaz.

### 3.3 M11 sızıntı kontrollü optimizasyon protokolü (ayrı, deneysel)

- **Amaç:** M10 `core-http-v1` modelini değiştirmeden POST/PUT tespit zayıflığını iyileştirecek
  adayları değerlendirmek; varsayılanı terfi ettirmemek.
- **Veri kaynağı:** Yalnızca M10 geliştirme aşamasında görülmüş kayıtlar:
  `normalTrafficTraining` (36.000 normal; M10 eğitim+doğrulama) ve M10 `validation_anomalous`
  (10.095 anomali). Resmi test bölümleri (`normalTrafficTest` 36.000 +
  `anomalousTrafficTest` kalan %60 14.970) **bölümleme, seçim veya kalibrasyonda kullanılmaz**;
  yalnızca adaylar dondurulduktan sonra betimsel kıyaslama için skorlanır.
- **Alt bölümler (`m11-dev-grouped-v1`, seed 42, `src/m11_protocol.py`,
  `reports/optimization/m11_protocol.json`):**
  `train_normal` 20.036; `val_normal` 8.004; `val_anomalous` 5.168; `eval_normal` 7.960;
  `eval_anomalous` 4.927. Kanonik parmak izi `sha256(method + kanonik origin-form URL + body)`
  (yüzde-kodlama hex büyük/küçük harf ve parametre sırası normalize edilir). Tüm ikili bölüm
  çiftlerinde kanonik grup kesişimi 0, tam parmak izi kesişimi 0; resmi test kayıt kimlikleriyle
  kesişim 0. Kaba yapısal şablon tekrarları CSIC doğası gereği sürer ve tanısal olarak raporlanır.
- **Seçim ve kalibrasyon:** Hiperparametre ızgarası (profil başına 48 aday), özellik ablasyonu
  (11 varyant) ve eşik kalibrasyonu (F1'i FPR ≤ 0,05 altında büyükleme; metot bazlı eşik yalnızca
  doğrulamada ≥100 normal ve ≥50 anomali desteği olan GET/POST için) yalnızca doğrulama
  bölümlerinde yapılır. Ön işleme yalnızca ilgili `train_normal` üzerinde fit edilir.
- **Değerlendirme:** `eval_normal` + `eval_anomalous` (12.887) seçim sonrası ilk temiz iç ölçümdür;
  M10 temel satırı bu bölümde kontamine referanstır, temiz referans `baseline_m11_refit`'tir.
  Resmi test satırları `is_independent_confirmation=false` olarak betimseldir. Aday eşikleri
  doğrulama FPR bütçesini gruplanmış iç değerlendirmeye taşıyamamıştır (bkz.
  `reports/optimization/M11_OPTIMIZATION_REPORT.md`).
- **Sızıntı önleme kuralları:** M11 kodu resmi testi yalnızca dondurma sonrası betimsel
  skorlama betiğinde okur; aday seçimi, ablasyon, eşik ve hiperparametre kararları resmi test
  metriklerinden etkilenmez. M10 protokolü, M10 artefaktları ve M10 metrik dosyaları korunur.

## 4. Artefakt Yapısı

```
models/
├── isolation_forest.joblib              # Varsayılan birincil model paketi (core-http-v1, 1.0.0)
├── model_metadata.json                  # İnsan-okunur metadata + gerçek değerlendirme sonuçları
├── isolation_forest_behavioral.joblib   # Tamamlayıcı sentetik davranışsal model paketi
├── model_metadata_behavioral.json       # Davranışsal model metadata'sı
├── isolation_forest_core_v2.joblib      # M11 deneysel aday (core-http-v2, 2.0.0-candidate)
├── model_metadata_core_v2.json          # Aday metadata'sı (şema 1.1, metot eşikleri)
├── isolation_forest_extended.joblib     # M11 deneysel aday (extended-http-v1, 1.0.0-extended-candidate)
└── model_metadata_extended.json         # Aday metadata'sı (şema 1.1, gövde gerektirir)
```

Joblib paketi (`dict`) şu anahtarları taşır: `artifact_version`, `model_version`, `profile`,
`feature_schema_version`, `feature_columns`, `categorical_features`, `numeric_features`,
`preprocessor_output_features`, `pipeline` (`sklearn.pipeline.Pipeline`: `preprocessor` →
`model`), `hyperparameters`, `threshold`, `threshold_calibration`, `threshold_direction`
(`"greater_than"`), `score_definition`, `random_seed`, `training_rows`, `trained_at_utc` ve
`dataset_checksums` (davranışsal modelde sentetik kaynak bilgisi). M11 aday paketlerinde ek
olarak `threshold_scheme` (`"method_aware"` / `"global"`) ve `method_thresholds` bulunur;
mekanik serileştirme dışında M10 paket yapısı değişmemiştir. Metadata JSON ayrıca veri seti
kaynağı/checksum'ları, hiperparametreler, doğrulama ve test metrikleri, kütüphane sürümleri,
artefakt SHA-256'sı ve bilinen sınırlamaları içerir. M11 aday metadata'ları ayrıca
`candidate_status`, `candidate_notice` ve `protocol` alanlarını taşır.

Doğrulanmış artefakt özeti:

| Artefakt | Profil / sürüm | Eşik | Boyut | SHA-256 |
|---|---|---|---:|---|
| `models/isolation_forest.joblib` | **Varsayılan** `core-http-v1` / `1.0.0` | 0,5384403345598547 (global) | 3.242.373 bayt | `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29` |
| `models/isolation_forest_behavioral.joblib` | Tamamlayıcı sentetik `behavioral-v1` / `1.0.0-behavioral` | 0,5796683565499241 (global) | 4.652.573 bayt | `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882` |
| `models/isolation_forest_core_v2.joblib` | Aday `core-http-v2` / `2.0.0-candidate` | `method_aware`: global 0,5187536120804185; GET 0,5299868401533097; POST 0,4873825916308537 | 2.250.405 bayt | `9c9b0ce15bf4fa76fc41651f4f8f2116e39f547d9b99ddcb80ada42331454809` |
| `models/isolation_forest_extended.joblib` | Aday `extended-http-v1` / `1.0.0-extended-candidate` | `method_aware`: global 0,5074613315569155; GET 0,5063294797404153; POST 0,5074613315569155 | 2.912.438 bayt | `bf205b5b10f8e4eb0efeecfe896c85e972c620ec1c115298949f95a090e33d1f` |

Aday artefaktları varsayılan değildir; metadata'larında `candidate_notice`, `threshold_scheme`
ve `method_thresholds` alanları bulunur. `select_predictor()` bilinmeyen profilde hata verir.
M10 birincil ve davranışsal artefakt SHA-256'ları M11 çalıştırması sonunda değişmemiştir.

## 5. Test Stratejisi

- **Birim testleri (Kişi 1):** `tests/test_dataset_loader.py` (12), `test_feature_extractor.py`
  (36), `test_preprocessor.py` (7), `test_model.py` (18), `test_behavioral_model.py` (7),
  `test_evaluate.py` (8), `test_m11_predictors.py` (7), `test_m11_optimization.py` (12) —
  toplam **107 test**. Kontrollü küçük fixture'lar kullanır; büyük veri seti indirmeye veya ağ
  erişimine ihtiyaç duymaz. M11 testleri depoya işlenmiş aday artefaktların SHA-256'sını, şema
  sürümünü, metot eşiklerini, gövde zorunluluğunu ve varsayılan `Predictor` değişmezliğini
  doğrular.
- **Entegrasyon testleri (Kişi 2):** `tests/test_log_parser.py`, `tests/test_integration.py`
  (Kişi 2'nin sorumluluğunda; `Predictor` sözleşmesi üzerinden çalışır; kontrol listesi
  `docs/HANDOFF_PERSON2.md` §8).
- **CI:** `.github/workflows/ci.yml` — Python 3.13, bağımlılık kurulumu, `ruff check`,
  `ruff format --check`, `pytest -v`. Veri seti indirmez. M11 dahil son çalıştırmalar başarılıdır;
  `71c2bf7` için çalıştırma
  [49900335682](https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49900335682).

## 6. Mimari Kararlar (özet)

1. Birincil model yalnızca `method` + `url` özellikleriyle eğitilir; gövde/durum kodu/rate gibi
   CSIC'de bulunmayan alanlar uydurulmaz.
2. Aynı özellik çıkarıcı hem eğitimde hem tahminde kullanılır; URL absolute-form'dan
   origin-form'a normalize edilerek eğitim-çıkarım kayması önlenir.
3. Isolation Forest ağaç tabanlı olduğundan sayısal ölçeklendirme yapılmaz; ölçeklemenin etkisiz
   olduğu deneysel olarak doğrulanır.
4. Eşik doğrulama setinde kalibre edilir ve artefaktta açıkça saklanır; `contamination` yalnızca
   eşik anlamına geldiği için yapısal hiperparametrelerden ayrı değerlendirilir.
5. Tamamlayıcı davranışsal model sentetiktir ve raporlamada gerçek CSIC sonuçlarından ayrı tutulur.
6. M11 adayları varsayılan değildir: seçim yalnızca `m11-dev-grouped-v1` doğrulamasında yapılır;
   resmi test yalnızca dondurma sonrası betimseldir. `extended-http-v1` gövde zorunluluğu ve
   FPR aktarım sorunu nedeniyle deneysel aday kalır; `core-http-v2` terfi için önerilmez.
   `behavioral-v1` sentetik metrikleri hiçbir gerçek veri metriğiyle birleştirilmez.
7. Ayrıntılı gerekçeler: `docs/DATASET.md`, `docs/MODEL_CARD.md`, `reports/person1_report.md`,
   `reports/optimization/M11_OPTIMIZATION_REPORT.md`.
