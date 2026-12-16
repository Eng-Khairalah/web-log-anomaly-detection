# PROJECT_STATUS

**Son güncelleme:** 2026-12-16 (M11 devam ediyor — M11.1–M11.2 tamamlandı)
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

**M10 — Nihai doğrulama, PR ve teslim özeti (tamamlandı)**
- Yerel son doğrulama: `python -m pytest -q` → **82 passed**; `ruff check .` ve
  `ruff format --check .` temiz; `reports/person1_report.docx` biçim ve içerik doğrulaması
  yapıldı.
- `feature/ml-pipeline` dalı uzak depoya gönderildi; PR #1 `main` hedefine açıldı, birleştirme
  yapılmadı (otomatik birleştirme yok).
- GitHub Actions CI iş akışı doğrulanmış çalıştırmalarla yeşil:
  - `206d20f` → çalıştırma [49845274057](https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49845274057) (başarılı)
  - `fe55f54` → çalıştırma [49848385293](https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49848385293) (başarılı)
  - `6b17ed2` → çalıştırma [49849955887](https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49849955887) (başarılı)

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

## M11 — Model Performans Optimizasyonu (devam ediyor)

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

### M11.3 — Yeni özellik profilleri ve aday artefaktlar (sıradaki)
- Planlanan: `core-http-v2` (erişim-logu uyumlu genişletilmiş URL yapısal özellikleri) ve
  `extended-http-v1` (yalnızca açıkça sağlanan gövde ile çalışan URL + gövde yapısal
  özellikleri); eski profiller/artefaktlar değiştirilmeden korunur; gövde eksikliğinde
  `extended-http-v1` açıkça hata verir.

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
