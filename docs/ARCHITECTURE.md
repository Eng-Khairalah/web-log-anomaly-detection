# Sistem Mimarisi

**Proje:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection
**Son güncelleme:** 2026-12-16 (M8 — uygulama ve doğrulama sonuçlarıyla güncellendi; mimari kararlar M1'den beri kararlıdır)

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
| `src/feature_extractor.py` | Kişi 1 | Sözleşme kayıtlarından `core-http-v1` ve `behavioral-v1` özellik çerçevelerini deterministik ve sabit sırada üretme. |
| `src/preprocessor.py` | Kişi 1 | `ColumnTransformer` tabanlı ön işleme hattı (OneHotEncoder + SimpleImputer); profil başına fit/transform. |
| `src/train_model.py` | Kişi 1 | Bölümleme, hiperparametre ızgarası, eşik kalibrasyonu, birincil ve davranışsal model eğitimi, artefakt + metadata yazımı. |
| `src/predictor.py` | Kişi 1 | `Predictor` (birincil model) ve `BehavioralPredictor` (tamamlayıcı sentetik model): girdi doğrulama, artefakt yükleme/doğrulama, tekil/toplu tahmin. |
| `src/evaluate.py` | Kişi 1 | Dokunulmamış test setinde metrikler, ROC/PR eğrileri, karışıklık matrisi, görseller; sentetik senaryo değerlendirmesi (ayrı raporlanır). |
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

## 4. Artefakt Yapısı

```
models/
├── isolation_forest.joblib              # Birincil model paketi (Pipeline + eşik + şema + sürüm)
├── model_metadata.json                  # İnsan-okunur metadata + gerçek değerlendirme sonuçları
├── isolation_forest_behavioral.joblib   # Tamamlayıcı sentetik davranışsal model paketi
└── model_metadata_behavioral.json       # Davranışsal model metadata'sı
```

Joblib paketi (`dict`) şu anahtarları taşır: `artifact_version`, `model_version`, `profile`,
`feature_schema_version`, `feature_columns`, `categorical_features`, `numeric_features`,
`preprocessor_output_features`, `pipeline` (`sklearn.pipeline.Pipeline`: `preprocessor` →
`model`), `hyperparameters`, `threshold`, `threshold_calibration`, `threshold_direction`
(`"greater_than"`), `score_definition`, `random_seed`, `training_rows`, `trained_at_utc` ve
`dataset_checksums` (davranışsal modelde sentetik kaynak bilgisi). Metadata JSON ayrıca veri
seti kaynağı/checksum'ları, hiperparametreler, doğrulama ve test metrikleri, kütüphane
sürümleri, artefakt SHA-256'sı ve bilinen sınırlamaları içerir.

Doğrulanmış artefakt özeti:

| Artefakt | Profil / sürüm | Eşik | Boyut | SHA-256 |
|---|---|---|---:|---|
| `models/isolation_forest.joblib` | `core-http-v1` / `1.0.0` | 0,5384403345598547 | 3.242.373 bayt | `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29` |
| `models/isolation_forest_behavioral.joblib` | `behavioral-v1` / `1.0.0-behavioral` | 0,5796683565499241 | 4.652.573 bayt | `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882` |

## 5. Test Stratejisi

- **Birim testleri (Kişi 1):** `tests/test_dataset_loader.py` (12), `test_feature_extractor.py`
  (30), `test_preprocessor.py` (7), `test_model.py` (18), `test_behavioral_model.py` (7),
  `test_evaluate.py` (8) — toplam **82 test**. Kontrollü küçük fixture'lar kullanır; büyük veri
  seti indirmeye veya ağ erişimine ihtiyaç duymaz.
- **Entegrasyon testleri (Kişi 2):** `tests/test_log_parser.py`, `tests/test_integration.py`
  (Kişi 2'nin sorumluluğunda; `Predictor` sözleşmesi üzerinden çalışır; kontrol listesi
  `docs/HANDOFF_PERSON2.md` §8).
- **CI:** `.github/workflows/ci.yml` — Python 3.13, bağımlılık kurulumu, `ruff check`,
  `ruff format --check`, `pytest -v`. Veri seti indirmez. İlk çalıştırma `206d20f` commit'inde
  başarıyla tamamlanmıştır (çalıştırma 49845274057).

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
6. Ayrıntılı gerekçeler: `docs/DATASET.md`, `docs/MODEL_CARD.md`, `reports/person1_report.md`.
