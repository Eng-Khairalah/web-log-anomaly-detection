# PROJECT_STATUS

**Son güncelleme:** 2026-12-17 (M11 tamamlandı — M11.1–M11.7; varsayılan model ve M10 artefaktları değişmedi)
**Önceki tamamlanan:** M10 — nihai doğrulama, PR #1 ve teslim özeti
**Aktif dal:** `feature/ml-pipeline`
**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)
**Açık PR:** https://github.com/Eng-Khairalah/web-log-anomaly-detection/pull/1
(`feature/ml-pipeline` → `main`; açık, birleştirilmedi — depo sahibi incelemesi bekleniyor)

## Proje Hedefi

CSIC 2010 HTTP Dataset üzerinde Isolation Forest ile uygulama katmanı anomali tespiti geliştirmek;
normal/anormal istekleri sınıflandıran, eşik tabanlı skor üreten, Kişi 2'nin log analizi ve akış
tespit sistemine entegre olabilen, test edilmiş ve akademik olarak raporlanmış bir makine öğrenmesi
katmanı sunmak.

## Güncel Kilometre Taşı

**M11 — Model performans optimizasyonu (tamamlandı)**
- M10 `core-http-v1` / `1.0.0` varsayılanı, `behavioral-v1` sentetik modeli, `request-schema-v1`,
  `prediction-result-v1`, M10 artefaktları ve M10 metrik dosyaları **değiştirilmedi**.
- Sızıntı kontrollü `m11-dev-grouped-v1` protokolü yalnızca M10 geliştirme verisinden türetildi
  (kanonik/tam kesişim 0; resmi test kesişimi 0); resmi test yalnızca dondurma sonrası betimsel
  kıyaslamada kullanıldı.
- İki deneysel aday profili eklendi: `core-http-v2` (`2.0.0-candidate`, şema `1.1`, erişim
  logu uyumlu) ve `extended-http-v1` (`1.0.0-extended-candidate`, şema `1.1`, açık `body`
  zorunlu). Adaylar `select_predictor(profile=...)`, `CoreHttpV2Predictor`,
  `ExtendedHttpPredictor` ile açıkça yüklenir.
- Sonuçlar: `extended-http-v1` iç gruplanmış değerlendirmede (N=12.887) P 0,7507 / R 0,5561 /
  F1 0,6389 / FPR 0,1143 / ROC-AUC 0,7022; betimsel resmi testte (N=50.970) P 0,7457 / R 0,5703 /
  F1 0,6463 / FPR 0,0809 / ROC-AUC 0,8258. `core-http-v2` POST sorununu çözmedi (iç F1 0,4485).
  Beş araştırma hedefi yalnızca seçim için kullanılan doğrulamada 5/5, doğrulama dışında 0/5'tir.
- Karar: varsayılan değişmez; `core-http-v2` terfi için önerilmez; `extended-http-v1` gövde
  sağlanabilen ortamlar için deneysel aday olarak korunur.
- Yerel doğrulama: `python -m pytest -q` → **107 passed**; `ruff check .` ve
  `ruff format --check .` temiz; M11 deney betiği çıkış kodu 0 (606,65 sn; 25 çıktı manifest ile
  doğrulandı); `reports/person1_report.docx` 32 tablo / 18 görsel ile doğrulandı.
- GitHub Actions CI son çalıştırmaları yeşil; ayrıntı ve bağlantılar M11.7 bölümündedir.
- `feature/ml-pipeline` dalı `origin/feature/ml-pipeline` ile eşitlendi; PR #1 açık,
  birleştirilmedi (otomatik birleştirme yok).

## Tamamlanan Kilometre Taşları

- [x] **M0 — Ortam ve depo kurulumu**
  - Python 3.13.5 (Anaconda tabanı) ile `.venv` oluşturuldu; bağımlılıklar kuruldu ve
    `requirements.txt` içinde sabitlendi (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
    scikit-learn 1.10.0, joblib 1.6.0, matplotlib 3.11.2, pytest 9.2.0, ruff 0.17.7,
    python-docx 1.2.0, lxml 6.2.1).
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
    içeren `ColumnTransformer`; üretimde ölçekleme yok, `scale_numeric=True` yalnızca doğrulama
    deneyi için.
  - `tests/test_feature_extractor.py` (30 test) ve `tests/test_preprocessor.py` (7 test) geçti.
- [x] **M4 — Isolation Forest eğitimi, hiperparametre araması, eşik kalibrasyonu**
  - `src/train_model.py`: yalnızca eğitim normal verisiyle (26.991 kayıt) fit; 36 adaylı
    doğrulama ızgarası (`n_estimators` 100/200/300 × `max_samples` auto/0.5/0.75/1.0 ×
    `max_features` 0.5/0.75/1.0), seçim ölçütü doğrulama PR-AUC (eşitlikte ROC-AUC); hiçbir
    test kaydı kullanılmadı.
  - Seçilen model: `n_estimators=100, max_samples=0.75, max_features=0.5, contamination=auto`
    (6 numaralı aday).
  - Eşik politikası `maximize_validation_f1_subject_to_fpr_budget` (hedef FPR <= 0.05,
    doğrulama normal 9.009 / anormal 10.095, 3.282 aday eşik yalnızca doğrulama skorları).
    Kalibre eşik **0.5384403345598547**; doğrulama FPR 0.0253 (228/9.009), TP 2.770, FP 228,
    FN 7.325; precision 0.9239, recall 0.2744, F1 0.4231, accuracy 0.6046, ROC-AUC 0.7537,
    PR-AUC 0.7836. 36 adayın doğrulama PR-AUC aralığı 0.7336–0.7836, F1 aralığı
    0.3482–0.4369, FPR aralığı 0.0176–0.04995.
  - Ölçekleme deneyi: aynı model `StandardScaler` ile fit edildiğinde doğrulama skorları
    birebir aynı (max abs fark 0.0); üretimde sayısal ölçekleme yok. `contamination`
    duyarlılığı: skorlar değişmiyor (max fark 0.0), yalnızca sklearn yerleşik `offset_`
    değişiyor (auto 0.5000, 0.01 0.5770, 0.05 0.5373, 0.10 0.5092).
  - Eğitim süresi: çekirdek model 119,13 sn (yükleme 8,32; bölümleme 1,19; özellik çıkarma
    2,47; arama 96,45); `python -m src.train_model --include-behavioral` toplam duvar süresi
    188,98 sn.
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
    eşik 0.5796683565499241 (doğrulama FPR 0.0489); doğrulama precision 0.9707, recall 0.8100,
    F1 0.8831, accuracy 0.8570, ROC-AUC 0.9623, PR-AUC 0.9806. Gerçek CSIC metrikleriyle
    karıştırılmaz.
  - `tests/test_model.py` (18 test) ve `tests/test_behavioral_model.py` (7 test) geçti.
- [x] **M6 — Nihai değerlendirme, senaryo değerlendirmesi, grafikler**
  - `src/evaluate.py`: dondurulmuş artefaktlar `Predictor` / `BehavioralPredictor` üzerinden
    yüklenir; `--raw-dir --models-dir --fixtures-dir --metrics-dir --figures-dir
    --skip-behavioral --skip-figures` CLI'ı; doğrulama seti API ile yeniden skorlanır
    (parity kontrolü: tüm tamsayılar eşleşti, maksimum mutlak kayan nokta farkı **0.0**);
    test bölümleri eşik/hiperparametre seçiminde kullanılmaz (metadata
    `test_partitions_used_during_training == false` ve heldout JSON
    `held_out_during_training_and_selection == true` kontrolleri).
  - **Gerçek CSIC 2010 dokunulmamış test değerlendirmesi**
    (`reports/metrics/heldout_test_results.json`, `heldout_test_summary.csv`,
    `heldout_test_by_method.csv`, `heldout_precision_recall_curve.csv`,
    `heldout_roc_curve.csv`; `core-http-v1`, sabit eşik 0.5384403345598547): 50.970 kayıt (36.000 normal + 14.970
    anomali); TP 3.988, TN 34.904, FP 1.096, FN 10.982; precision 0.7844, recall 0.2664,
    F1 0.3977, accuracy 0.7630, FPR 0.0304, specificity 0.9696, balanced accuracy 0.6180,
    ROC-AUC 0.7722, PR-AUC 0.6202.
  - HTTP metoduna göre test: GET (28.000 normal / 8.978 anomali) TP 3.988, FP 1.096, recall
    0.4442, FPR 0.0391, precision 0.7844, F1 0.5672, ROC-AUC 0.8681, PR-AUC 0.7235; POST
    (8.000 / 5.754) TP 0, FP 0, recall 0.0000, FPR 0.0000, ROC-AUC 0.5121, PR-AUC 0.4203
    (precision/F1 tanımsız); PUT (0 / 238) TP 0, FN 238, recall 0.0000, FPR/ROC-AUC/PR-AUC
    tanımsız.
  - Duyarlılık analizleri (yalnızca normal test kayıtlarından kesişim dışlanır, tüm anomaliler
    kalır): eğitim kesişimi dışlanınca 19.560 normal çıkarıldı (kalan 16.440; n=31.410):
    TN 15.403, FP 1.037, FPR 0.0631, precision 0.7936, recall 0.2664, F1 0.3989, accuracy
    0.6174, ROC-AUC 0.6736, PR-AUC 0.6880. Eğitim + doğrulama-normal kesişimi dışlanınca
    26.704 normal çıkarıldı (kalan 9.296; n=24.266): TN 8.270, FP 1.026, FPR 0.1104,
    precision 0.7954, recall 0.2664, F1 0.3991, accuracy 0.5052, ROC-AUC 0.5777, PR-AUC 0.7384.
  - **Sentetik senaryo değerlendirmesi** (`reports/metrics/scenario_eval_results.json`,
    `scenario_eval_summary.csv`, `scenario_eval_by_category.csv`; `behavioral-v1`, eşik
    0.5796683565499241; gerçek CSIC'den ayrı): `scenario_eval.jsonl` 1.250 kayıt (500 normal,
    250 SQLi, 250 XSS, 250 dizin tarama); TP 600, TN 469, FP 31, FN 150; precision 0.9509,
    recall 0.8000, F1 0.8689, accuracy 0.8552, FPR 0.0620, specificity 0.9380, balanced
    accuracy 0.8690, ROC-AUC 0.9549, PR-AUC 0.9708. Kategori tespit oranları: normal (FPR)
    0.0620 (31/500), SQL enjeksiyonu 0.8120 (203/250; normal'e karşı precision 0.8675,
    F1 0.8388), XSS 0.5880 (147/250; precision 0.8258, F1 0.6869), dizin tarama 1.0000
    (250/250; precision 0.8897, F1 0.9416).
  - `tests/test_evaluate.py` (8 test) ile birlikte toplam **82 test** geçti; `ruff check` ve
    `ruff format --check .` temiz.
  - `python -m src.evaluate` gerçek çalıştırma: manifest kalemleri toplamı **36,60 sn**
    (veri yükleme + çekirdek değerlendirme 22,01; senaryo değerlendirmesi 1,35; grafik üretimi
    13,09; metrik yazımı 0,15), komut duvar süresi **44,94 sn**;
    `reports/metrics/evaluation_manifest.json` tüm dosyaları ve model özetlerini listeler.
  - Türkçe grafikler (`reports/figures/`, 9 PNG): `core_test_confusion_matrix.png`,
    `core_test_roc_curve.png`, `core_test_precision_recall_curve.png`,
    `core_test_score_distribution.png`, `core_test_method_breakdown.png`,
    `validation_score_threshold.png`, `validation_hyperparameter_search.png`,
    `behavioral_scenario_confusion_matrix.png`, `behavioral_scenario_category_rates.png`.
- [x] **M7 — Testler, lint, CI**
  - `.github/workflows/ci.yml`: `main`, `feature/ml-pipeline`, `feature/log-detection`
    dallarına push ve `main` hedefli pull_request tetikleyicileri; `contents: read` izni;
    Ubuntu üzerinde Python 3.13, pip önbelleği, `pip install --upgrade pip`,
    `pip install -r requirements.txt`, `ruff check .`, `ruff format --check .`,
    `python -m pytest -v`; veri seti indirmez.
  - İlk CI çalıştırması `206d20f` commit'inde başarıyla tamamlandı (çalıştırma 49845274057;
    yalnızca GitHub action sürümleri için Node 20 kullanımdan kaldırma uyarıları, hata yok).
  - Yerel doğrulama: 82 test geçti, `ruff check .` ve `ruff format --check .` temiz.
- [x] **M8 — Akademik rapor (Bölüm 2, 3, 4, 8) ve Türkçe README**
  - `reports/person1_report.md`: yalnızca Kişi 1 bölümleri (Bölüm 2, 3, 4, 8); tüm sayılar
    `reports/metrics/` JSON/CSV ve gerçek çalıştırmalarla doğrulandı; §8.1 süre ifadesi
    manifest kalemleri toplamı 36,60 sn ve duvar süresi 44,94 sn olarak düzeltildi.
  - `reports/person1_report.docx`: `python scripts/build_report_docx.py` ile üretildi
    (578.052 bayt; Times New Roman 12 pt gövde, 1,5 satır aralığı, A4; 17 tablo, 9 gömülü
    görsel, 26 liste öğesi; başlık/alt başlık stilleri Times New Roman).
  - `docs/MODEL_CARD.md` (Türkçe): iki model için amaç/kapsam, özellikler, veri, eğitim ve
    eşik kalibrasyonu, gerçek test ve sentetik senaryo sonuçları (ayrı), artefakt bütünlüğü,
    sınırlamalar, gizlilik/güvenlik notları, kaynakça.
  - `README.md` (Türkçe): kurulum (Windows/Linux), veri temini, fixture üretimi, eğitim,
    değerlendirme, rapor üretimi, doğrulanmış tahmin API'si örnek çıktıları, gerçek ve sentetik
    sonuç tabloları (ayrı), test/lint/CI komutları, sınırlamalar, kaynakça.
  - `docs/REQUIREMENTS_TRACEABILITY.md`: gerçek çıktı adları (`heldout_test_results.json`,
    `scenario_eval_results.json`, `scenario_eval_by_category.csv`), T/K2 durumları ve kanıt
    özeti güncellendi.
  - `docs/ARCHITECTURE.md` ve `docs/INTEGRATION_CONTRACT.md`: uygulama sonrası durum, gerçek
    artefakt özetleri ve gerçek örnek çıktı ile güncellendi (şema v1 değişmedi).
- [x] **M9 — Kişi 2 devir dokümanı**
  - `docs/HANDOFF_PERSON2.md` (Türkçe): dosya sahipliği, hızlı başlangıç, `request-schema-v1`
    alanları, 60 saniyelik pencere toplulaştırma beklentisi (`request_rate`,
    `failed_request_ratio`), `prediction-result-v1` çıktısı, hata türleri, artefakt/sürüm/eşik/
    SHA-256 tablosu, gerçek ve sentetik metriklerin ayrı sunumu, önerilen entegrasyon akışı,
    sentetik fixture ile okuma testi, 10 maddelik entegrasyon testi kontrol listesi,
    sınırlamalar ve sözleşme değişikliği süreci.
  - README'deki API örnekleri `Predictor` / `BehavioralPredictor` ile canlı çalıştırılarak
    doğrulandı (`/tienda1/index.jsp` → 0.5091855141404881 normal; SQLi örneği →
    0.6925356162286064 anomali; davranışsal dizin tarama örneği → 0.6530139725164988 anomali;
    eksik alanlı örnek → 0.5064120384788201 normal).
- [x] **M10 — Nihai doğrulama, PR ve teslim özeti**
  - Yerel son doğrulama (`pytest -v` → 82 passed; `ruff check .`;
    `ruff format --check .` → 27 dosya biçimli; `build_report_docx.py` çıktısı doğrulandı).
  - `feature/ml-pipeline` dalı `origin/feature/ml-pipeline` ile eşitlendi; PR #1 açıldı
    (https://github.com/Eng-Khairalah/web-log-anomaly-detection/pull/1), birleştirme
    yapılmadı.
  - CI yeşil: `206d20f` (49845274057), `fe55f54` (49848385293), `6b17ed2` (49849955887).
- [x] **M11 — Model performans optimizasyonu**
  - Sızıntı kontrollü `m11-dev-grouped-v1` protokolü, iki deneysel aday profili
    (`core-http-v2`, `extended-http-v1`; şema `1.1`), 48 adaylık ızgara × 3 profil, 11 varyantlı
    ablasyon, eşik duyarlılığı, iç gruplanmış değerlendirme + bootstrap, betimsel resmi test,
    gecikme ölçümü ve 9 Türkçe grafik üretildi. Varsayılan `core-http-v1` / `1.0.0` ve M10
    artefaktları değiştirilmedi. Ayrıntı: `## M11` aşağıda.

## M11 — Model Performans Optimizasyonu (tamamlandı)

> **Korunan temel:** Varsayılan `Predictor()` → `models/isolation_forest.joblib` (`core-http-v1`,
> `1.0.0`, eşik `0.5384403345598547`); `BehavioralPredictor()` → sentetik `behavioral-v1`
> (`1.0.0-behavioral`, eşik `0.5796683565499241`). M10 artefaktları, `request-schema-v1`,
> `prediction-result-v1` ve M10 metrik dosyaları değişmedi; adaylar varsayılan yapılmadı.

### M11.1 — Baseline koruma ve ortam incelemesi (tamamlandı)
- `AGENTS.md`, `PROJECT_STATUS.md`, proje PDF/çalışma planı, `docs/ARCHITECTURE.md`,
  `docs/INTEGRATION_CONTRACT.md`, `docs/HANDOFF_PERSON2.md`, `docs/MODEL_CARD.md` incelendi.
- Git durumu: `feature/ml-pipeline` = `origin/feature/ml-pipeline` = `edede09`; `main` ve
  `feature/log-detection` = `60a3c73` (Kişi 2 henüz geliştirmeye başlamamış). PR #1 açık,
  birleştirilebilir durumda; M11 çalışması yalnızca `feature/ml-pipeline` dalında yapılır.
- Başlangıç kalite kontrolleri: mevcut 82 pytest testi geçmiş, ruff lint/format temiz
  (M11 değişiklikleri öncesinde doğrulandı).
- M10 baseline anlık görüntüsü `reports/optimization/baseline_snapshot.json` ve
  `baseline_snapshot.md` olarak kaydedildi: özgün commit `edede09`, `core-http-v1` artefakt
  SHA-256 `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29`, eşik
  `0.5384403345598547`, özellik şeması `1.0`, bağımlılıklar ve M10 resmi test metrikleri.
  Büyük artefaktlar/geçmiş dosyalar kopyalanmadı, SHA-256 ile referanslandı; hiçbir M10 dosyası
  değiştirilmedi.
- M11 sızıntı kontrollü iç protokol `src/m11_protocol.py` ve
  `reports/optimization/m11_protocol.json` / `M11_EVALUATION_PROTOCOL.md` içinde tanımlandı:
  `m11-dev-grouped-v1`, seed 42, kanonik istek parmak izi gruplarıyla ayrık bölümler
  (`train_normal` 20.036; `val_normal` 8.004; `val_anomalous` 5.168; `eval_normal` 7.960;
  `eval_anomalous` 4.927), resmi testle `record_id` kesişimi 0; resmi test yalnızca dondurma
  sonrası betimsel kıyaslama.
- Doğrulama: yeni modül/script ruff check + format temiz; protokol JSON üretildi.

### M11.2 — Kök neden analizi (tamamlandı)
- `scripts/m11_root_cause_analysis.py` yalnızca M10 doğrulama bölümlerini (9.009 normal +
  10.095 anomali) skorladı; resmi test incelenmedi.
- Çıktılar: `reports/optimization/root_cause_analysis_data.json` ve
  `reports/optimization/root_cause_analysis.md` (7 kök neden, kanıt türü etiketli, 9 bölüm).
- Ölçülen bulgular: doğrulamada kesinlik 0.9239, duyarlılık 0.2744, F1 0.4231, FPR 0.0253;
  yanlış negatiflerin %52,2'si POST, %45,6'sı GET, %2,2'si PUT; POST 0/3.826, PUT 0/159 tespit;
  doğrulamadaki POST anomalilerinin %100'ü eğitimde görülen 8 URL'yi kullanıyor; gövde
  istatistikleri (POST anomali özel karakter oranı 0.0163 vs normal 0.0001; `%` ortalaması
  5,04 vs 1,19) gövde temsilinin önemini gösteriyor; M10 eğitim normalinin %71,4'ü parmak izi
  tekrarı; v1'de 13 yüksek korelasyonlu özellik çifti.
- Doğrulama: script ruff check + format temiz; JSON/markdown üretildi.

### M11.3 — Yeni özellik profilleri ve aday artefaktlar (tamamlandı)
- `src/feature_extractor.py`: eski profiller (`core-http-v1`, `behavioral-v1`, şema `1.0`) ve
  M10 artefaktları korunarak iki deneysel aday profili şema `1.1` ile eklendi:
  - `core-http-v2`: `method` + 17 sayısal (18 sütun). `core-http-v1`'e `query_encoded_ratio`,
    `query_special_char_ratio`, `url_letter_ratio` ekler; standart erişim loglarıyla uyumludur.
  - `extended-http-v1`: `method` + 23 sayısal (24 sütun). `core-http-v2`'ye `query_entropy`,
    `query_param_value_length_mean`, `body_encoded_ratio`, `body_special_char_ratio`,
    `body_non_alnum_ratio_ns`, `body_length` ekler. Gövde özellikleri yalnızca yapısal/
    istatistikseldir; anahtar kelime/imza kuralı yoktur. İsteklerde `body` açıkça verilmelidir;
    eksik/`null` `InvalidRequestError`, boş metin `""` geçerlidir.
- `src/predictor.py`: `CoreHttpV2Predictor` (`2.0.0-candidate`), `ExtendedHttpPredictor`
  (`1.0.0-extended-candidate`), `PREDICTOR_CLASSES` ve `select_predictor(profile=...)` eklendi;
  desteklenen profiller `core-http-v1`, `core-http-v2`, `extended-http-v1`, `behavioral-v1`.
  Varsayılan `Predictor()` değişmedi.
- Metot bazlı eşik desteği: yalnızca doğrulamada ≥100 normal ve ≥50 anomali desteği olan
  `GET`/`POST` için ayrı eşik kalibre edilebilir; `PUT`/bilinmeyen metotlar global eşiğe düşer.
  Karar kuralı her zaman kesin `anomaly_score > threshold`; sonuçta etkin eşik döndürülür.
- Aday artefaktlar: `models/isolation_forest_core_v2.joblib` (2.250.405 bayt, SHA-256
  `9c9b0ce15bf4fa76fc41651f4f8f2116e39f547d9b99ddcb80ada42331454809`) +
  `models/model_metadata_core_v2.json` (15.344 bayt, SHA-256
  `64ec4b87214ee63ba4a3c1557f130c6c60649864a5edc3ebaf5831e997f8e309`);
  `models/isolation_forest_extended.joblib` (2.912.438 bayt, SHA-256
  `bf205b5b10f8e4eb0efeecfe896c85e972c620ec1c115298949f95a090e33d1f`) +
  `models/model_metadata_extended.json` (15.780 bayt, SHA-256
  `27b663999d9104af724f003c69f253e90ef464dae584650f0bc1449d1fc15397`).
- Testler: `tests/test_feature_extractor.py` 36 test (6 yeni); `tests/test_m11_predictors.py`
  7 yeni test (depoya işlenmiş aday artefakt SHA-256/şema/metot eşikleri, gövde zorunluluğu,
  varsayılan tahminci değişmezliği); `ruff check` / `ruff format --check` temiz.

### M11.4 — Deney motoru, iç değerlendirme ve görseller (tamamlandı)
- Kod: `src/m11_protocol.py`, `src/m11_optimization.py`, `src/m11_experiment.py`,
  `src/m11_plots.py`, `scripts/m11_optimization_experiment.py`; deney kodu commit'i `4113e22`.
  `python scripts/m11_optimization_experiment.py` → çıkış kodu 0; toplam **606,65 sn**; **25
  çıktı** `reports/optimization/experiment_manifest.json` içinde LF satır sonuyla ve SHA-256
  ile doğrulandı (JSON LF düzeltmesi `a473847`); M10 artefakt SHA-256'ları çalıştırma sonunda
  aynı kaldı.
- Protokol `m11-dev-grouped-v1` (seed 42): yalnızca M10 geliştirme verisinden `train_normal`
  20.036 / `val_normal` 8.004 / `val_anomalous` 5.168 / `eval_normal` 7.960 /
  `eval_anomalous` 4.927; tüm çiftlerde kanonik grup ve tam parmak izi kesişimi 0; resmi test
  kayıt kesişimi 0. Resmi test yalnızca dondurma sonrası betimsel skorlandı.
- Izgara: profil başına 48 aday, toplam 144 fit; seçim yalnızca doğrulama PR-AUC (eşitlikte
  ROC-AUC). Seçilen adaylar: `core-http-v1` refit #11 (`n=100, max_samples=0.75, max_features=0.5`),
  `core-http-v2` #9 (`100/0.75/0.3`), `extended-http-v1` #10 (`100/0.75/0.4`); hepsinde
  `contamination="auto"`, `bootstrap=false`, seed 42. Eşikler yalnızca doğrulamada F1'i
  FPR ≤ 0,05 altında büyükleyecek biçimde kalibre edildi; adaylarda doğrulama F1'i kesin
  yükselten ve FPR bütçesini aşmayan GET/POST metot eşikleri seçildi.
- Doğrulama (seçim iyimserliği): `core-http-v1` refit PR-AUC 0,7563 / ROC-AUC 0,8236 / F1 0,4892 /
  FPR 0,0500; `core-http-v2` 0,7687 / 0,8211 / 0,5010 / 0,0374; `extended-http-v1` 0,8404 /
  0,8865 / 0,7179 / 0,0476 (P 0,8908, R 0,6012).
- **İç gruplanmış değerlendirme (N=12.887: 7.960 normal + 4.927 anomali; seçim sonrası ilk temiz
  ölçüm):**
  - `extended-http-v1` (method-aware): TP 2.740, TN 7.050, FP 910, FN 2.187; P 0,7507, R 0,5561,
    F1 0,6389, FPR 0,1143, ROC-AUC 0,7022, PR-AUC 0,7174.
  - `core-http-v2` (method-aware): TP 1.665, TN 7.127, FP 833, FN 3.262; P 0,6665, R 0,3379,
    F1 0,4485, FPR 0,1046, ROC-AUC 0,5521, PR-AUC 0,5875 (global eşik F1 0,4706 / FPR 0,0510;
    method-aware POST eşiği iç POST FPR'ını %35,18'e taşır).
  - M11 refit `core-http-v1` (global): TP 1.700, TN 7.019, FP 941, FN 3.227; P 0,6437, R 0,3450,
    F1 0,4493, FPR 0,1182, ROC-AUC 0,6334, PR-AUC 0,6212. M10 temel satırı bu bölümde
    kontamine olduğundan yalnızca tarihsel referanstır (F1 0,4250 / FPR 0,0271).
  - `extended-http-v1` temiz refit'e göre F1 +0,1897, R +0,2111, P +0,1070, FPR −0,0039,
    ROC-AUC +0,0689, PR-AUC +0,0962; FN 3.227 → 2.187 (−1.040, %32,2 azalma).
  - Bootstrap (1.000 tekrar, seed 42, %95 GA): `extended` F1 [0,6275; 0,6499], R [0,5419;
    0,5697], P [0,7381; 0,7626], FPR [0,1077; 0,1212], ROC-AUC [0,6921; 0,7120], PR-AUC
    [0,7077; 0,7273]. Kontamine M10 referansına göre ΔF1 +0,2139 [0,2015; 0,2276], ΔR +0,2744
    [0,2616; 0,2868], ΔP −0,1147 [−0,1293; −0,0994], ΔFPR +0,0872 [0,0808; 0,0932], ΔPR-AUC
    +0,0553 [0,0464; 0,0636], ΔROC-AUC 0,0000 [−0,0098; 0,0102] (ROC farkı sıfırı içerir).
- Metot kırılımı (iç, etkin eşik): `extended` GET R 0,6002 / FPR 0,0466 / P 0,8467 / F1 0,7025 /
  ROC-AUC 0,7492; POST R 0,5237 / FPR 0,4097 / P 0,6381 / F1 0,5753 / ROC-AUC 0,6083; PUT
  0/101 (normal PUT 0, FPR ölçülemez). `core-http-v2` POST R 0,0723 / FPR 0,3518; PUT 0/101.
  Refit POST R 0,0723 / FPR 0,3518; GET R 0,5585 / FPR 0,0647.
- **Betimsel resmi test (N=50.970: 36.000 normal + 14.970 anomali; dondurma sonrası,
  `is_independent_confirmation=false`):** `extended-http-v1` TP 8.537, TN 33.088, FP 2.912,
  FN 6.433; P 0,7457, R 0,5703, F1 0,6463, FPR 0,0809, doğruluk 0,8167, dengeli doğruluk
  0,7447, ROC-AUC 0,8258, PR-AUC 0,7255 (POST R 0,5643 / FPR 0,1828; GET R 0,5884 / FPR 0,0518;
  PUT 7/238). M10 temel F1 0,3977 / FPR 0,0304 birebir yeniden üretildi; `core-http-v2` etkin
  F1 0,4532 / FPR 0,0702; M11 refit F1 0,4438 / FPR 0,0857.
- Eşik duyarlılığı (yalnızca doğrulamada global eşik): `extended` %5 FPR bütçesi iç FPR 0,1137
  (etkin metot eşikleriyle 0,1143), betimsel resmi test FPR 0,0809; %3 bütçesiyle iç FPR 0,0319,
  F1 0,6052; refit %5'te iç FPR 0,1182, %3'te 0,0310; `core-http-v2` %5'te 0,0510, %10'da
  0,5319. Eşikler gruplanmış değerlendirmeye doğrudan taşınmamıştır.
- Ablasyon (doğrulama, 11 varyant, ortak referans hiperparametreleri `n=100/max_samples=0.75/
  max_features=0.4`): gövdesiz `core_url5_no_body` F1 0,3944; `core_plus_body4` F1 0,6429;
  `extended` F1 0,7135 (PR-AUC 0,8404); 4 gövde özelliği en büyük katkıyı sağlar.
  `query_param_value_length_mean` çıkarıldığında PR-AUC 0,8450'ye yükselirken F1 0,6760'a düşer.
- Hedef değerlendirmesi (`extended-http-v1`): hedefler P ≥ 0,80, R ≥ 0,60, F1 ≥ 0,65,
  ROC-AUC ≥ 0,85, FPR ≤ 0,05; doğrulamada 5/5 (seçim iyimserliği), iç değerlendirmede 0/5,
  betimsel resmi testte 0/5.
- Gecikme/boyut (200 tekil + 1.000 toplu, 10 tekrar medyan; tek makine): M10 tekil GET 31,799 ms /
  POST 30,935 ms / 1.000 toplu 122,682 ms (0,1227 ms/kayıt); `core-http-v2` 31,362 / 31,155 /
  250,875 ms (0,2509 ms/kayıt); `extended` 47,600 / 46,116 / 286,586 ms (0,2866 ms/kayıt).
- Görseller: `reports/figures/optimization/` altında 9 Türkçe PNG; başlık çakışması düzeltmesi
  `964a545`; `threshold_sensitivity.png` kırpılma düzeltmesi (`src/m11_plots.py` dinamik y-limiti,
  `b6f3371`; yeniden üretilen PNG 192.529 bayt, manifest SHA-256
  `9f6f780f5ef786803cbedf385a39422b029dd2869def8b20a2720df3223f4b00`).
- Çıktılar: `candidate_selection.json`, `hyperparameter_search.csv`, `feature_ablation.csv`,
  `threshold_sensitivity.csv/.json`, `internal_eval_results.json` / `internal_eval_summary.csv`,
  `official_test_descriptive_results.json` / `official_test_descriptive_summary.csv`,
  `method_detection.csv`, `latency_benchmark.json/.csv`, `experiment_manifest.json`.
- Testler: `tests/test_m11_optimization.py` 12 yeni test; toplam paket 107 test.

### M11.5 — M11 optimizasyon raporu (tamamlandı)
- `reports/optimization/M11_OPTIMIZATION_REPORT.md` (10 bölüm, 513 satır) tüm sayıları
  JSON/CSV çıktılarından ve `experiment_manifest.json`'dan alarak yazıldı; protokol, kök neden,
  aday profilleri, ablasyon, hiperparametre ızgarası, eşik duyarlılığı, iç değerlendirme,
  bootstrap, metot kırılımı, betimsel resmi test, hedefler, gecikme, karar, sınırlamalar ve
  yeniden üretim komutlarını içerir. `core_url5_no_body` kesinlik yuvarlaması `0,9080` →
  `0,9079` olarak düzeltildi (`71c2bf7`). M10 raporu/artefaktları değiştirilmedi.

### M11.6 — Kişi 1 raporu ve DOCX güncellemesi (tamamlandı)
- `reports/person1_report.md` 1.383 satıra çıkarıldı; M10 bölümleri korunarak yeni alt bölümler
  eklendi: §3.7 (profiller/şema/protokol; Tablo 3.5–3.7), §4.8 (M11 deneyleri; Tablo 4.5–4.6,
  Şekil 4.3), §8.9 (iç gruplanmış değerlendirme + bootstrap; Tablo 8.9–8.10, Şekil 8.8–8.9),
  §8.10 (metot/eşik duyarlılığı/FN azalması; Tablo 8.11–8.12, Şekil 8.10–8.12), §8.11 (betimsel
  resmi test + hedefler; Tablo 8.13–8.15, Şekil 8.13), §8.12 (ablasyon/gecikme/sınırlamalar;
  Tablo 8.16–8.17, Şekil 8.14–8.15), §8.13 (yeniden üretilebilirlik/çıktılar/karar; Tablo 8.18).
  §8.7 test sayısı 107'ye güncellendi; 18 şekil referansının tamamı çözülüyor.
- `reports/person1_report.docx` `python scripts/build_report_docx.py` ile yeniden üretildi:
  1.607.384 bayt, 32 tablo (241 satır), 18 gömülü görsel, 38 başlık, A4 210×297 mm, 2,5 cm kenar,
  Times New Roman 12 pt, 1,5 satır aralığı; yeni başlıklar doğrulandı (commit `0bd745f`).

### M11.7 — Paylaşılan dokümanlar, testler, CI ve PR (tamamlandı)
- Paylaşılan dokümanlar M11 gerçekleriyle güncellendi: `README.md`, `docs/MODEL_CARD.md`
  (§3 aday modeller), `docs/ARCHITECTURE.md` (§3.3 protokol, aday artefaktlar, testler),
  `docs/INTEGRATION_CONTRACT.md` (sözleşme v1 geriye uyumlu; şema `1.1` adaylar, gövde kuralı,
  §4.5 metot eşikleri), `docs/HANDOFF_PERSON2.md` (§6.4 adaylar, opsiyonel kontrol listesi),
  `docs/REQUIREMENTS_TRACEABILITY.md` (M11 ek matrisi, 107 test, DOCX 32/18).
- Yerel doğrulama: `python -m pytest -q` → **107 passed**; `python -m pytest -v` → doğrulandı;
  `ruff check .` → temiz; `ruff format --check .` → 36 dosya biçimli.
- Doğrulanan CI çalıştırmaları (GitHub Actions, Python 3.13):
  - `71c2bf7` → [49900335682](https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49900335682) (CI, başarılı) ve [49900351981](https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49900351981) (PR, başarılı)
  - Önceki M11 commit'leri `cd65d4f`, `208f11f`, `b6f3371`, `0bd745f` de yeşil doğrulandı.
- Son paylaşılan doküman commit'i `origin/feature/ml-pipeline` dalına gönderildi; PR #1 açık,
  hedef `main`, birleştirilmedi. PR gövdesi M11 kapsamı ve sayılarıyla güncellendi.

## Bekleyen Kilometre Taşları (Kişi 1 kapsamı dışı)

- [ ] PR #1'in incelenmesi ve `main`'e birleştirilmesi (depo sahibi onayı; Kişi 1 otomatik
      birleştirme yapmaz).
- [ ] Kişi 2 (`feature/log-detection`): log okuma/ayrıştırma, log simülasyonu, akış tespiti,
      uyarı yönetimi, CLI/Streamlit, entegrasyon testleri ve raporun 1, 5, 6, 7, 9. bölümleri
      (`docs/HANDOFF_PERSON2.md`).

## Son Doğrulanan Testler

- M2: `python -m pytest tests/test_dataset_loader.py -q` → 12 passed.
- M3: `python -m pytest tests/test_feature_extractor.py tests/test_preprocessor.py -q` → 37 passed.
- M4/M5: `python -m pytest -q` → 82 passed; `ruff check .` ve `ruff format --check .` temiz.
- Gerçek eğitim: `python -m src.train_model --include-behavioral` → çıkış kodu 0 (188,98 sn).
- M6: `python -m src.evaluate` → çıkış kodu 0 (duvar süresi 44,94 sn; manifest kalemleri toplamı
  36,60 sn; gerçek test + sentetik senaryo + 9 grafik); `python -m pytest tests/test_evaluate.py
  -q` → 8 passed; tam paket → 82 passed; `ruff check .` ve `ruff format --check .` temiz.
- M7: GitHub Actions CI `206d20f` için başarılı (49845274057).
- M8: `python scripts/build_report_docx.py` → `reports/person1_report.docx` (578.052 bayt;
  17 tablo / 142 satır, 9 görsel, Times New Roman 12 pt, 1,5 satır aralığı, A4); DOCX
  python-docx ile açılıp paragraf/tablo/gömülü görsel sayıları doğrulandı; rapor sayıları
  JSON/CSV ile çapraz kontrol edildi; `python -m pytest -q` → 82 passed; lint/format temiz.
- M9: README API örnekleri canlı çalıştırıldı; `pytest -q` → 82 passed; `ruff check .`,
  `ruff format --check .` → 27 dosya biçimli.
- M10: `python -m pytest -q` → 82 passed; `ruff check .` → All checks passed;
  `ruff format --check .` → 27 files already formatted; `git status` temiz; CI `fe55f54`
  (49848385293) ve `6b17ed2` (49849955887) başarılı.
- M11: `python scripts/m11_optimization_experiment.py` → çıkış kodu 0 (606,65 sn; 25 çıktı);
  `pytest -q` → 107 passed (son doğrulama: `pytest -v` → 107 passed);
  `ruff check .` → All checks passed; `ruff format --check .` → 36 dosya biçimli;
  `python scripts/build_report_docx.py` → 1.607.384 bayt / 32 tablo / 18 görsel; M10 birincil ve
  davranışsal artefakt SHA-256'ları değişmedi. CI `71c2bf7` → 49900335682 ve 49900351981
  başarılı; paylaşılan doküman commit'i için CI doğrulaması M11.7 bölümündedir.
- M0 doğrulaması: `.venv` içinde kütüphane importları ve scikit-learn 1.10 Isolation Forest skor
  semantiği (`-score_samples`, `offset_`, `contamination` etkisizliği) çalıştırılarak doğrulandı.

## Son Doğrulanan Commit

- `main`: M1 başlangıç commit'i `60a3c73` (bu dal tarafından değiştirilmedi).
- `feature/ml-pipeline` (`origin/feature/ml-pipeline`):
  - `2573616` feat: add CSIC 2010 acquisition, loader, audit and deterministic splits
  - `7156162` feat: add shared feature extraction and preprocessing pipeline
  - `7f6e4bd` feat: train Isolation Forest models with predictor API and behavioral fixtures
  - `8bf2d77` feat: add held-out evaluation, scenario analysis and Turkish figures
  - `5ca72d0` style: format integration contract code block with ruff
  - `206d20f` ci: add GitHub Actions workflow for lint, formatting and tests
  - `fe55f54` docs: add Person 1 academic report and DOCX builder
  - `5988679` docs: complete Turkish README and add model card
  - `d053e4e` docs: add Person 2 handoff and integration guide
  - `6b17ed2` docs: update traceability, architecture and integration contract status
  - Bu durum commit'i: `docs: record final verification, PR and status` (bkz. `git log -1`)

## Depo URL

- https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)
- Dallar: `main`, `feature/ml-pipeline`, `feature/log-detection`
- PR: https://github.com/Eng-Khairalah/web-log-anomaly-detection/pull/1

## Engelleyiciler (Blockers)

- Yok. CSIC 2010 verisi resmi kaynağın Internet Archive kopyasından temin edildi ve doğrulandı.
- Kişi 2'nin GitHub kullanıcı adı yalnızca collaborator daveti için gereklidir; PR'ın açılması
  ve dalın teslimi için engel değildir (davet depo sahibinin işlemidir).

## Sonraki Somut Uygulama Adımları

1. Depo sahibi PR #1'i inceler ve onaylarsa `main`'e birleştirir (otomatik birleştirme yok).
2. Kişi 2, `docs/HANDOFF_PERSON2.md` ve `docs/INTEGRATION_CONTRACT.md` doğrultusunda
   `feature/log-detection` dalında log okuma/ayrıştırma, simülasyon, akış tespiti, uyarı
   yönetimi, CLI/panel ve entegrasyon testlerini geliştirir.
3. Kişi 2 Bölüm 1, 5, 6, 7 ve 9'u yazıp nihai raporu birleştirir; Kişi 1 bölümlerindeki
   sayılar `reports/metrics/` ve `reports/figures/` ile tutarlı tutulur; sentetik davranışsal
   sonuçlar gerçek CSIC 2010 sonuçlarıyla birleştirilmez.

## Önemli Mimari Kararlar

1. Birincil model (`core-http-v1`) yalnızca `method` ve `url` tabanlı 15 özellik kullanır; CSIC
   2010'da ve standart erişim loglarında ortak olarak bulunan tek bilgi budur. Durum kodu, IP,
   zaman, gövde, istek hızı CSIC'de yoktur; uydurulmaz.
2. Tamamlayıcı `behavioral-v1` modeli (`status_code`, `request_rate`, `failed_request_ratio` ekler)
   yalnızca sentetik yerel simülasyon verisiyle eğitilir ve ayrı raporlanır.
3. Anomali skoru = `-IsolationForest.score_samples(X)`; büyük değer = daha anormal; karar
   `anomaly_score > threshold` (kesin büyüktür).
4. Doğrulama seti: eğitim normal verisinin grup bazlı ~%20'si + anomali test dosyasının
   deterministik %40'ı. Dokunulmamış test: `normalTrafficTest.txt` tamamı + anomali dosyasının
   kalan %60'ı. Seçim/kalibrasyon yalnızca doğrulama setindedir.
5. Ön işleme: `OneHotEncoder(handle_unknown="ignore")` + `SimpleImputer(median)`; ağaç tabanlı
   modelde ölçekleme yapılmaz (etkisizliği deneysel doğrulandı).
6. Artefaktlar: `models/isolation_forest.joblib` / `models/isolation_forest_behavioral.joblib`
   (Pipeline + eşik + şema + sürüm + SHA-256 doğrulaması) ve insan-okunur metadata JSON'ları.
7. Tüm sonuçlar gerçek çalıştırmalardan ve `reports/metrics/` altındaki dosyalardan gelir;
   rapor/dokümanlarda uydurma veri, metrik veya atıf yoktur.

## Bilinen Riskler

- POST/PUT gövdesindeki yükler birincil profilde görünmez (CSIC anomali kayıtlarının 9.977'si
  POST/PUT kaydıdır; testte POST 0/5.754, PUT 0/238 tespiti); gerçek veri recall değeri bu
  sınırlamayı yansıtır.
- Eğitim ↔ resmi test-normal arasında 501 benzersiz parmak izi / 19.560 normal kayıt, doğrulama
  normali ↔ test-normal arasında 125 parmak izi / 7.144 normal kayıt örtüşmesi vardır; resmi test
  bozulmadan bırakılmıştır, kesişimi dışlayan duyarlılık analizleri FPR'ın 0,0304 → 0,0631 →
  0,1104'e yükseldiğini gösterir.
- Sentetik davranışsal model yalnızca simülasyon dağılımında geçerlidir; gerçek trafikte
  doğrulanmamıştır ve `request_rate`/`failed_request_ratio` sağlanmadığında hassasiyeti düşer.
- CSIC 2010'da kayıt bazlı saldırı kategorisi etiketi yoktur; SQLi/XSS/dizin tarama kırılımı
  yalnızca sentetik fixture'a aittir.
- Artefaktlar toplam ~7,9 MB'dır (sıkıştırma düzeyine bağlıdır); ileride 100 MB üstüne çıkarsa
  Git'e eklenmez, yeniden üretim komutuyla dağıtılır.

## Kişi 2 Entegrasyon Bağımlılıkları

- `docs/INTEGRATION_CONTRACT.md` (request-schema-v1) → Kişi 2 `log_parser.py` /
  `stream_detector.py` girdilerini bu şemaya göre üretmeli.
- `src.predictor.Predictor` → `request-schema-v1` sözlüğü alır, `prediction-result-v1` döndürür.
- `src.predictor.BehavioralPredictor` → isteğe bağlı; dizin tarama davranışı için
  `status_code`, `request_rate`, `failed_request_ratio` alanlarını bekler.
- Ayrıntılı kullanım, hata türleri, pencere toplulaştırma beklentisi ve entegrasyon testi
  kontrol listesi: `docs/HANDOFF_PERSON2.md`.
- Kişi 2'nin `feature/log-detection` dalına ve dosyalarına (`log_reader.py`, `log_parser.py`,
  `log_simulator.py`, `stream_detector.py`, `alert_manager.py`, `main.py`, `app.py`,
  `test_log_parser.py`, `test_integration.py`, `sample_access.log`, `alerts.log`) Kişi 1
  müdahale etmez.
