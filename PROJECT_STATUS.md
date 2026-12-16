# PROJECT_STATUS

**Son güncelleme:** 2026-12-16 (M3 tamamlandı, M4 başlıyor)
**Aktif dal:** `feature/ml-pipeline`
**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)

## Proje Hedefi

CSIC 2010 HTTP Dataset üzerinde Isolation Forest ile uygulama katmanı anomali tespiti geliştirmek;
normal/anormal istekleri sınıflandıran, eşik tabanlı skor üreten, Kişi 2'nin log analizi ve akış
tespit sistemine entegre olabilen, test edilmiş ve akademik olarak raporlanmış bir makine öğrenmesi
katmanı sunmak.

## Güncel Kilometre Taşı

**M4 — Isolation Forest eğitimi, hiperparametre araması, eşik kalibrasyonu** (başlangıç)

## Tamamlanan Kilometre Taşları

- [x] **M0 — Ortam ve depo kurulumu**
  - Python 3.13.5 (Anaconda tabanı) ile `.venv` oluşturuldu; bağımlılıklar kuruldu ve
    `requirements.txt` içinde sabitlendi (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0,
    joblib 1.6.0, matplotlib 3.11.2, pytest 9.2.0, ruff 0.17.7, python-docx 1.2.0).
  - GitHub deposu `Eng-Khairalah/web-log-anomaly-detection` (private) oluşturuldu ve doğrulandı.
  - `main` dalında ortak başlangıç; `feature/ml-pipeline` ve `feature/log-detection` dalları
    `main`'den oluşturulup uzak depoya gönderildi.
- [x] **M1 — Mimari ve ortak entegrasyon sözleşmesi**
  - `docs/ARCHITECTURE.md`, `docs/INTEGRATION_CONTRACT.md` (request-schema-v1 /
    prediction-result-v1), `docs/REQUIREMENTS_TRACEABILITY.md`, `AGENTS.md`, `README.md`
    başlangıç sürümleri `main` dalına işlendi.
  - CSIC 2010 resmi arşivleri Internet Archive üzerinden indirildi, SHA-256 kaydedildi ve GitHub
    aynasıyla (satır sonu normalizasyonu sonrası) birebir eşleştiği doğrulandı.
- [x] **M2 — Veri seti temini, ayrıştırma, doğrulama ve bölümleme**
  - `scripts/acquire_dataset.py`: resmi Wayback RAR arşivlerinden (yedek: sabit commit'li GitHub
    aynası) indirme, SHA-256 doğrulama, `data/raw/PROVENANCE.json` üretimi. Üç dosya da resmi
    Wayback RAR arşivlerinden CRLF biçiminde indirildi ve doğrulandı.
  - `src/url_normalization.py` + `src/dataset_loader.py`: Latin-1 ayrıştırma, absolute-form →
    origin-form URL normalizasyonu, başlık/gövde çıkarımı, `Content-Length` doğrulaması,
    parmak izleri, denetim ve deterministik grup bazlı bölümleme.
  - Gerçek veri denetimi (`reports/metrics/dataset_audit.json`): 97.065 kayıt (72.000 normal,
    25.065 anormal; GET 71.088 / POST 25.580 / PUT 397), 0 geçersiz kayıt, 0 `Content-Length`
    uyuşmazlığı, 34.593 benzersiz model parmak izi, ham kopya 0.
  - Bölümleme (`reports/metrics/split_statistics.json`, seed 42): eğitim 26.991,
    doğrulama-normal 9.009, doğrulama-anormal 10.095, test-normal 36.000, test-anormal 14.970;
    eğitim ↔ doğrulama-normal parmak izi kesişimi 0.
  - `docs/DATASET.md` (Türkçe) ve `tests/test_dataset_loader.py` (12 test) eklendi; testler geçti.
- [x] **M3 — Özellik çıkarma ve ön işleme hattı**
  - `src/feature_extractor.py`: `core-http-v1` (method + 14 sayısal URL özelliği) ve
    `behavioral-v1` (+ `status_code`, `request_rate`, `failed_request_ratio`) profilleri;
    `request-schema-v1` doğrulaması (`InvalidRequestError`, Türkçe mesajlar, kayıt indeksi);
    eğitim (DataFrame) ve çıkarım (sözlük listesi) için ortak `extract_feature_frame` yolu.
  - `src/preprocessor.py`: `OneHotEncoder(handle_unknown="ignore")` + `SimpleImputer(median)`
    içeren `ColumnTransformer`; üretimde ölçekleme yok, `scale_numeric=True` yalnızca
    doğrulama deneyi için.
  - `tests/test_feature_extractor.py` ve `tests/test_preprocessor.py` (toplam 37 test) geçti.

## Bekleyen Kilometre Taşları

- [ ] M4 — Isolation Forest eğitimi, hiperparametre araması, eşik kalibrasyonu
- [ ] M5 — Model kaydı ve tahmin API'si
- [ ] M6 — Nihai değerlendirme, senaryo değerlendirmesi, grafikler
- [ ] M7 — Testler, lint, CI
- [ ] M8 — Akademik rapor (Bölüm 2, 3, 4, 8) ve Türkçe README
- [ ] M9 — Kişi 2 devir dokümanı
- [ ] M10 — Nihai doğrulama, PR ve teslim özeti

## Son Doğrulanan Testler

- M2: `python -m pytest tests/test_dataset_loader.py -q` → 12 passed.
- M3: `python -m pytest tests/test_feature_extractor.py tests/test_preprocessor.py -q` → 37 passed.
- M0 doğrulaması: `.venv` içinde kütüphane importları ve scikit-learn 1.10 Isolation Forest skor
  semantiği (`-score_samples`, `offset_`, `contamination` etkisizliği) çalıştırılarak doğrulandı.

## Son Doğrulanan Commit

- `main`: M1 başlangıç commit'i `60a3c73`; `feature/ml-pipeline`: M2 commit'i (bkz. `git log -1`).

## Depo URL

- https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)
- Dallar: `main`, `feature/ml-pipeline`, `feature/log-detection`

## Engelleyiciler (Blockers)

- Yok. CSIC 2010 verisi resmi kaynağın Internet Archive kopyasından temin edildi ve doğrulandı.

## Sonraki Somut Uygulama Adımları

1. `src/train_model.py` ile hiperparametre araması + eşik kalibrasyonu + artefakt kaydı.
2. `src/predictor.py`, `src/behavioral_data.py`, `src/evaluate.py`, testler, grafikler, rapor.

## Önemli Mimari Kararlar

1. Birincil model (`core-http-v1`) yalnızca `method` ve `url` tabanlı 15 özellik kullanır; CSIC
   2010'da ve standart erişim loglarında ortak olarak bulunan tek bilgi budur. Durum kodu, IP,
   zaman, gövde, istek hızı CSIC'de yoktur; uydurulmaz.
2. Tamamlayıcı `behavioral-v1` modeli (`status_code`, `request_rate`, `failed_request_ratio` ekler)
   yalnızca sentetik yerel simülasyon verisiyle eğitilir ve ayrı raporlanır.
3. Anomali skoru = `-IsolationForest.score_samples(X)`; büyük değer = daha anormal; karar
   `anomaly_score > threshold`.
4. Doğrulama seti: eğitim normal verisinin grup bazlı ~%20'si + anomali test dosyasının
   deterministik %40'ı. Dokunulmamış test: `normalTrafficTest.txt` tamamı + anomali dosyasının
   kalan %60'ı.
5. Ön işleme: `OneHotEncoder(handle_unknown="ignore")` + `SimpleImputer(strategy="median")`;
   ağaç tabanlı modelde ölçekleme yapılmaz.
6. Artefaktlar: `models/isolation_forest.joblib` (Pipeline + eşik + şema + sürüm) ve
   `models/model_metadata.json` (SHA-256, hiperparametreler, metrikler, sınırlamalar).

## Bilinen Riskler

- POST gövdesindeki yükler birincil profilde görünmez (CSIC anomali kayıtlarının 9.977'si
  POST/PUT gövdesi taşır); gerçek veri recall değeri bu sınırlamayı yansıtacaktır.
- Eğitim ↔ resmi test-normal arasında 626 benzersiz model-girdisi parmak izi (26.704 kayıt)
  örtüşmesi vardır; resmi test bozulmadan bırakılır, ayrıca kesişimi dışlayan duyarlılık analizi
  raporlanır.
- Sentetik davranışsal model yalnızca simülasyon dağılımında geçerlidir; gerçek trafikte
  doğrulanmamıştır.
- Model artefaktı boyutu Joblib sıkıştırmasına bağlıdır; 100 MB üstü olursa Git'e eklenmez,
  yeniden üretim komutuyla dağıtılır.

## Kişi 2 Entegrasyon Bağımlılıkları

- `docs/INTEGRATION_CONTRACT.md` (request-schema-v1) → Kişi 2 `log_parser.py` / `stream_detector.py`
  girdilerini bu şemaya göre üretmeli.
- `src.predictor.Predictor` → `request-schema-v1` sözlüğü alır, `prediction-result-v1` döndürür.
- `src.predictor.BehavioralPredictor` → isteğe bağlı; dizin tarama davranışı için
  `status_code`, `request_rate`, `failed_request_ratio` alanlarını bekler.
- Kişi 2'nin `feature/log-detection` dalına ve dosyalarına (`log_reader.py`, `log_parser.py`,
  `log_simulator.py`, `stream_detector.py`, `alert_manager.py`, `main.py`, `app.py`,
  `test_log_parser.py`, `test_integration.py`, `sample_access.log`, `alerts.log`) Kişi 1 müdahale
  etmez.
