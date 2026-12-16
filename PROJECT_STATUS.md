# PROJECT_STATUS

**Son güncelleme:** 2026-12-16 (M6 tamamlandı, M7 başlıyor)
**Aktif dal:** `feature/ml-pipeline`
**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)

## Proje Hedefi

CSIC 2010 HTTP Dataset üzerinde Isolation Forest ile uygulama katmanı anomali tespiti geliştirmek;
normal/anormal istekleri sınıflandıran, eşik tabanlı skor üreten, Kişi 2'nin log analizi ve akış
tespit sistemine entegre olabilen, test edilmiş ve akademik olarak raporlanmış bir makine öğrenmesi
katmanı sunmak.

## Güncel Kilometre Taşı

**M7 — Testler, lint, CI** (başlangıç)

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
- [x] **M4 — Isolation Forest eğitimi, hiperparametre araması, eşik kalibrasyonu**
  - `src/train_model.py`: yalnızca eğitim normal verisiyle (26.991 kayıt) fit; 36 adaylı
    doğrulama ızgarası (`n_estimators` 100/200/300 × `max_samples` auto/0.5/0.75/1.0 ×
    `max_features` 0.5/0.75/1.0), seçim ölçütü doğrulama PR-AUC (eşitlikte ROC-AUC); hiçbir
    test kaydı kullanılmadı.
  - Seçilen model: `n_estimators=100, max_samples=0.75, max_features=0.5, contamination=auto`.
  - Eşik politikası `maximize_validation_f1_subject_to_fpr_budget` (hedef FPR <= 0.05,
    doğrulama normal 9.009 / anormal 10.095, aday eşikler yalnızca doğrulama skorları).
    Kalibre eşik **0.538440**; doğrulama FPR 0.0253 (228/9.009), TP 2.770, FP 228, FN 7.325;
    precision 0.9239, recall 0.2744, F1 0.4231, accuracy 0.6046, ROC-AUC 0.7537, PR-AUC 0.7836.
  - Ölçekleme deneyi: aynı model `StandardScaler` ile fit edildiğinde doğrulama skorları
    birebir aynı (max abs fark 0.0); üretimde sayısal ölçekleme yok. `contamination`
    duyarlılığı: skorlar değişmiyor (max fark 0.0), yalnızca sklearn yerleşik `offset_`
    değişiyor (auto 0.5000, 0.01 0.5770, 0.05 0.5373, 0.10 0.5092).
  - Eğitim süresi: 119,1 sn (komut: `python -m src.train_model --include-behavioral` toplam
    188,98 sn).
- [x] **M5 — Model kaydı ve tahmin API'si**
  - `models/isolation_forest.joblib` (3.242.373 bayt, SHA-256
    `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29`) ve
    `models/model_metadata.json`: fitted `Pipeline(preprocessor, IsolationForest)`, eşik,
    profil, şema, sürüm, hiperparametreler, doğrulama metrikleri, bilinen sınırlamalar.
  - `src/predictor.py`: `Predictor` / `BehavioralPredictor`; artefakt SHA-256 doğrulaması,
    metadata/artefakt tutarlılık kontrolleri (`ModelArtifactError`), Türkçe doğrulama hataları
    (`InvalidRequestError`), `predict` / `predict_batch` (atomik toplu doğrulama, sıra koruma),
    `prediction-result-v1` çıktısı; Joblib gidiş-dönüşü ve SHA-256 kurcalama testleri.
  - `src/behavioral_data.py` + `data/fixtures/*.jsonl`: deterministik sentetik yerel
    simülasyon (normal eğitim 1.500; doğrulama 450 normal + 300 SQLi + 300 XSS + 300 dizin
    tarama; senaryo değerlendirme 500 normal + 250 × 3 saldırı kategorisi).
  - Tamamlayıcı `models/isolation_forest_behavioral.joblib` (4.652.573 bayt, SHA-256
    `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882`) ve
    `models/model_metadata_behavioral.json`; `behavioral-v1`, yalnızca sentetik veri.
    Seçilen hiperparametreler `n_estimators=200, max_samples=1.0, max_features=0.5`;
    eşik 0.579668 (doğrulama FPR 0.0489); doğrulama precision 0.9707, recall 0.8100,
    F1 0.8831, ROC-AUC 0.9623, PR-AUC 0.9806. Gerçek CSIC metrikleriyle karıştırılmaz.
  - `tests/test_model.py` (18 test) ve `tests/test_behavioral_model.py` (7 test) geçti.
- [x] **M6 — Nihai değerlendirme, senaryo değerlendirmesi, grafikler**
  - `src/evaluate.py`: dondurulmuş artefaktlar `Predictor` / `BehavioralPredictor` üzerinden yüklenir;
    `--raw-dir --models-dir --fixtures-dir --metrics-dir --figures-dir --skip-behavioral --skip-figures`
    CLI'ı; doğrulama seti API ile yeniden skorlanır (parity kontrolü: tüm tamsayılar eşleşti,
    maksimum mutlak kayan nokta farkı **0.0**); test bölümleri eşik/hiperparametre seçiminde kullanılmaz
    (metadata `test_partitions_used_during_training == false` kontrolü).
  - **Gerçek CSIC 2010 dokunulmamış test değerlendirmesi** (`heldout_test_results.json` /
    `heldout_test_summary.csv` / `heldout_test_by_method.csv`, `core-http-v1`, sabit eşik 0.538440):
    50.970 kayıt (36.000 normal + 14.970 anomali); TP 3.988, TN 34.904, FP 1.096, FN 10.982;
    precision 0.7844, recall 0.2664, F1 0.3977, accuracy 0.7630, FPR 0.0304, specificity 0.9696,
    balanced accuracy 0.6180, ROC-AUC 0.7722, PR-AUC 0.6202.
  - HTTP metoduna göre test: GET (28.000 normal / 8.978 anomali) TP 3.988, FP 1.096, recall 0.4442,
    FPR 0.0391, precision 0.7844, F1 0.5672, ROC-AUC 0.8681, PR-AUC 0.7235; POST (8.000 / 5.754)
    TP 0, FP 0, recall 0.0000, FPR 0.0000, ROC-AUC 0.5121, PR-AUC 0.4203 (precision/F1 tanımsız);
    PUT (0 / 238) TP 0, FN 238, recall 0.0000, FPR/ROC-AUC/PR-AUC tanımsız.
  - Duyarlılık analizleri (yalnızca normal test kayıtlarından kesişim dışlanır, tüm anomaliler kalır):
    eğitim kesişimi dışlanınca 19.560 normal çıkarıldı (kalan 16.440; n=31.410): TN 15.403, FP 1.037,
    FPR 0.0631, precision 0.7936, recall 0.2664, F1 0.3989, accuracy 0.6174, ROC-AUC 0.6736,
    PR-AUC 0.6880. Eğitim + doğrulama-normal kesişimi dışlanınca 26.704 normal çıkarıldı (kalan 9.296;
    n=24.266): TN 8.270, FP 1.026, FPR 0.1104, precision 0.7954, recall 0.2664, F1 0.3991,
    accuracy 0.5052, ROC-AUC 0.5777, PR-AUC 0.7384.
  - **Sentetik senaryo değerlendirmesi** (`scenario_eval_results.json` / `scenario_eval_summary.csv` /
    `scenario_eval_by_category.csv`; `behavioral-v1`, eşik 0.579668; gerçek CSIC'den ayrı):
    `scenario_eval.jsonl` 1.250 kayıt (500 normal, 250 SQLi, 250 XSS, 250 dizin tarama); TP 600,
    TN 469, FP 31, FN 150; precision 0.9509, recall 0.8000, F1 0.8689, accuracy 0.8552, FPR 0.0620,
    specificity 0.9380, balanced accuracy 0.8690, ROC-AUC 0.9549, PR-AUC 0.9708. Kategori tespit
    oranları: normal (FPR) 0.0620 (31/500), SQL enjeksiyonu 0.8120 (203/250), XSS 0.5880 (147/250),
    dizin tarama 1.0000 (250/250).
  - `tests/test_evaluate.py` (8 test) ile birlikte toplam **82 test** geçti; `ruff check` ve
    `ruff format --check src tests scripts` temiz.
  - `python -m src.evaluate` gerçek çalıştırma: 36,66 sn değerlendirme (duvar süresi 44,94 sn);
    `reports/metrics/evaluation_manifest.json` tüm dosyaları ve model özetlerini listeler.
  - Türkçe grafikler (`reports/figures/`, 9 PNG): `core_test_confusion_matrix.png`,
    `core_test_roc_curve.png`, `core_test_precision_recall_curve.png`,
    `core_test_score_distribution.png`, `core_test_method_breakdown.png`,
    `validation_score_threshold.png`, `validation_hyperparameter_search.png`,
    `behavioral_scenario_confusion_matrix.png`, `behavioral_scenario_category_rates.png`.

## Bekleyen Kilometre Taşları

- [ ] M7 — Testler, lint, CI
- [ ] M8 — Akademik rapor (Bölüm 2, 3, 4, 8) ve Türkçe README
- [ ] M9 — Kişi 2 devir dokümanı
- [ ] M10 — Nihai doğrulama, PR ve teslim özeti

## Son Doğrulanan Testler

- M2: `python -m pytest tests/test_dataset_loader.py -q` → 12 passed.
- M3: `python -m pytest tests/test_feature_extractor.py tests/test_preprocessor.py -q` → 37 passed.
- M4/M5: `python -m pytest -q` → 82 passed; `ruff check .` ve `ruff format --check .` temiz.
- Gerçek eğitim: `python -m src.train_model --include-behavioral` → çıkış kodu 0 (188,98 sn).
- M6: `python -m src.evaluate` → çıkış kodu 0 (duvar süresi 44,94 sn; gerçek test + sentetik senaryo
  + 9 grafik); `python -m pytest tests/test_evaluate.py -q` → 8 passed; tam paket → 82 passed;
  `ruff check .` ve `ruff format --check src tests scripts` temiz.
- M0 doğrulaması: `.venv` içinde kütüphane importları ve scikit-learn 1.10 Isolation Forest skor
  semantiği (`-score_samples`, `offset_`, `contamination` etkisizliği) çalıştırılarak doğrulandı.

## Son Doğrulanan Commit

- `main`: M1 başlangıç commit'i `60a3c73`; `feature/ml-pipeline`: M2 `2573616`, M3 `7156162`,
  M4/M5 `7f6e4bd`, M6 değerlendirme commit'i (bkz. `git log -1`).

## Depo URL

- https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)
- Dallar: `main`, `feature/ml-pipeline`, `feature/log-detection`

## Engelleyiciler (Blockers)

- Yok. CSIC 2010 verisi resmi kaynağın Internet Archive kopyasından temin edildi ve doğrulandı.

## Sonraki Somut Uygulama Adımları

1. GitHub Actions CI (`.github/workflows/ci.yml`) ekle ve ilk CI çalıştırmasını doğrula.
2. Türkçe akademik rapor (`reports/person1_report.md` + `.docx`), README, MODEL_CARD,
   HANDOFF_PERSON2 ve izlenebilirlik dokümanlarını gerçek sonuçlarla tamamla.
3. M10: nihai doğrulama, `feature/ml-pipeline` → `main` PR'ı (birleştirme olmadan) ve teslim özeti.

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
