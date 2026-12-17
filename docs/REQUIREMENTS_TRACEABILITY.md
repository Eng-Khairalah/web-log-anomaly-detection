# Gereksinim İzlenebilirlik Matrisi (Requirements Traceability Matrix)

**Sürüm:** 2026-12-17 (M11 — optimizasyon adayları, deneyler ve rapor tamamlandı; varsayılan model değişmedi; Kişi 2 entegrasyonu bekliyor)
**Sorumlu:** Kişi 1 (Veri ve Makine Öğrenmesi) — `feature/ml-pipeline`
**Kaynak belgeler:**
- **PDF:** `2026_Donem_Projesi.pdf` — "Yazılım Güvenliği Dönem Projesi" (ödev içeriği, 8 aşama, ödev kriterleri)
- **DOCX:** `Yazilim_Guvenligi_Proje_Calisma_Plani.docx` — çalışma planı, görev dağılımı, branch düzeni, rapor bölümleri

Durum kodları: **T** = tamamlandı ve doğrulandı, **D** = devam ediyor, **P** = planlandı (henüz
uygulanmadı), **K2** = Kişi 2 sorumluluğunda (Kişi 1 tarafından uygulanmaz; arayüz sağlanır).
`T / K2` gibi birleşik durumlar, gereksinimin Kişi 1 kısmının tamamlandığını ve Kişi 2
tarafındaki tüketici/entegrasyon kısmının beklediğini gösterir.

**Doğrulanmış kanıt özeti (Kişi 1):** `python -m src.train_model --include-behavioral` çıkış
kodu 0 (188,98 sn); `python -m src.evaluate` çıkış kodu 0 (44,94 sn duvar süresi; manifest
kalemleri toplamı 36,60 sn); `python scripts/m11_optimization_experiment.py` çıkış kodu 0
(606,65 sn; 25 çıktı manifest ile doğrulandı); `python -m pytest -v` → **107 test geçti**;
`ruff check .` ve `ruff format --check .` temiz; GitHub Actions CI başarılı
(`71c2bf7` → https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49900335682).
Gerçek CSIC 2010 dokunulmamış test (varsayılan `core-http-v1`): 50.970 kayıt, kesinlik 0,7844,
duyarlılık 0,2664, F1 0,3977, FPR 0,0304, ROC-AUC 0,7722, PR-AUC 0,6202
(`reports/metrics/heldout_test_results.json`). Sentetik davranışsal senaryo (CSIC'den ayrı):
1.250 kayıt, kesinlik 0,9509, duyarlılık 0,8000, F1 0,8689, FPR 0,0620, ROC-AUC 0,9549
(`reports/metrics/scenario_eval_results.json`). M11 deneysel aday `extended-http-v1` iç
gruplanmış değerlendirmede F1 0,6389 / FPR 0,1143, betimsel resmi testte F1 0,6463 / FPR 0,0809;
araştırma hedefleri yalnızca doğrulamada 5/5, doğrulama dışında 0/5'tir
(`reports/optimization/M11_OPTIMIZATION_REPORT.md`). Varsayılan `Predictor` ve M10 artefaktları
değişmemiştir.

## 1. Ödev PDF'i — 8 Aşama

| ID | Gereksinim (kaynak) | Sorumlu | Uygulama Dosyaları | Testler / Doğrulama | Kilometre Taşı | Rapor / Doküman | Durum |
|---|---|---|---|---|---|---|---|
| R1.1 | Anomali tespitinin uygulama katmanı (HTTP) anlamı, anormal davranışların modellenmesi (PDF Aşama 1) | Kişi 1 | `docs/MODEL_CARD.md`, `reports/person1_report.md` (Bölüm 2) | Doküman incelemesi, gerçek kaynakça | M8 | Bölüm 2 | T |
| R1.2 | Isolation Forest: rastgele bölmeler, izolasyon ağaçları, ortalama yol uzunluğu (PDF Aşama 1) | Kişi 1 | `src/train_model.py`, `reports/person1_report.md` (Bölüm 2, 4) | `tests/test_model.py` (skor yönü, eğitim); gerçek eğitim çalıştırması | M4, M8 | Bölüm 2, 4 | T |
| R1.3 | Anomali skoru ve eşik değeri (thresholding) (PDF Aşama 1) | Kişi 1 | `src/train_model.py` (`calibrate_threshold`), `src/predictor.py` | `tests/test_model.py` (eşik sınırı), `tests/test_evaluate.py`; sabit eşik 0,538440 | M4, M5, M6 | Bölüm 2, 4, 8 | T |
| R2.1 | CSIC 2010 HTTP Dataset temini; normal ve anormal isteklerin incelenmesi (PDF Aşama 2; DOCX 2.1.B) | Kişi 1 | `scripts/acquire_dataset.py`, `src/dataset_loader.py`, `src/url_normalization.py`, `data/README.md`, `docs/DATASET.md` | `tests/test_dataset_loader.py` (12 test), SHA-256 doğrulama; 97.065 kayıt, 0 ham kopya, 0 geçersiz kayıt | M2 | Bölüm 3 | T |
| R2.2 | Özellik çıkarımı: istek/URL uzunluğu, özel karakter sayısı, HTTP metodu; mevcutsa durum kodu, istek hızı (PDF Aşama 2; DOCX 2.1.C) | Kişi 1 | `src/feature_extractor.py` (`core-http-v1`, `core-http-v2`, `extended-http-v1`, `behavioral-v1`) | `tests/test_feature_extractor.py` (36 test) | M3, M11 | Bölüm 3 | T |
| R2.3 | Ön işleme: kategorik verilerin sayısallaştırılması, uygun ölçeklendirme (PDF Aşama 2; DOCX 2.1.C) | Kişi 1 | `src/preprocessor.py` | `tests/test_preprocessor.py` (7 test), ölçekleme deneyi (skor farkı 0,0) | M3 | Bölüm 3 | T |
| R3.1 | Log simülasyonu / veri akışı toplama; Apache/Nginx loglarını okuyup pandas DataFrame'e dönüştürme (PDF Aşama 3; DOCX 2.2.A-B) | K2 | `src/log_reader.py`, `src/log_parser.py`, `src/log_simulator.py`, `sample_access.log` | `tests/test_log_parser.py` (Kişi 2) | — | Bölüm 5, 6 | K2 |
| R3.2 | Log ayrıştırıcının modele girdi formatını üretmesi için ortak sözleşme (PDF Aşama 3) | Kişi 1 (ortak) | `docs/INTEGRATION_CONTRACT.md`, `src/predictor.py`, `src/feature_extractor.py` | Sözleşme testleri (`tests/test_model.py`), Kişi 2 entegrasyon testi (`tests/test_integration.py`) | M1, M5, M9 | Bölüm 4; `docs/HANDOFF_PERSON2.md` | T (Kişi 1) / K2 |
| R4.1 | Özellik matrisinin model eğitimine hazır hale getirilmesi, temizlik, normalizasyon (PDF Aşama 4; DOCX 2.1.C) | Kişi 1 | `src/dataset_loader.py`, `src/preprocessor.py`, `src/train_model.py` | `tests/test_preprocessor.py`, `tests/test_dataset_loader.py`; eğitim-doğrulama örtüşmesi 0 parmak izi | M2, M3, M4 | Bölüm 3, 4 | T |
| R5.1 | `contamination` ve `n_estimators` gibi hiperparametrelerin belirlenmesi (PDF Aşama 5; DOCX 2.1.D) | Kişi 1 | `src/train_model.py` (`run_hyperparameter_search`) | `tests/test_model.py`; 36 aday, doğrulama PR-AUC seçimi; `reports/metrics/validation_results.json` | M4 | Bölüm 4 | T |
| R5.2 | Normal ağırlıklı veriyle Isolation Forest eğitimi ve test verisinde anomali skorları (PDF Aşama 5) | Kişi 1 | `src/train_model.py`, `src/predictor.py`, `src/evaluate.py` | `tests/test_model.py`, `tests/test_evaluate.py`; `reports/metrics/heldout_test_results.json` ve `.csv` | M4, M6 | Bölüm 4, 8 | T |
| R6.1 | Yeni HTTP isteklerinin gerçek zamanlı/akış tabanlı değerlendirilmesi (PDF Aşama 6; DOCX 2.2.C) | K2 (+ Kişi 1 API) | `src/stream_detector.py` (K2); `src/predictor.py` (Kişi 1) | `tests/test_integration.py` (K2); `tests/test_model.py` (Kişi 1 API) | M5 (API), M9 (devir) | Bölüm 6; `docs/HANDOFF_PERSON2.md` | T (API) / K2 |
| R6.2 | Eşiği aşan şüpheli istekler için konsol/log dosyasına uyarı (PDF Aşama 6; DOCX 2.2.D) | K2 | `src/alert_manager.py`, `main.py`, `alerts.log` | `tests/test_integration.py` (K2) | — | Bölüm 6 | K2 |
| R7.1 | SQL Injection senaryosu ile test (PDF Aşama 7-A; DOCX 2.2.E) | Kişi 1 (senaryo değerlendirmesi) + K2 (sistem testi) | `src/behavioral_data.py`, `src/evaluate.py`, `data/fixtures/` | `tests/test_evaluate.py`, `tests/test_behavioral_model.py`; `reports/metrics/scenario_eval_results.json`, `scenario_eval_by_category.csv` (sentetik; SQLi tespiti 203/250) | M6 | Bölüm 8; Bölüm 7 (K2) | T (Kişi 1 sentetik) / K2 |
| R7.2 | Dizin Tarama (Directory Brute-Forcing / Dirb) senaryosu (PDF Aşama 7-B; DOCX 2.2.E) | Kişi 1 (davranışsal profil) + K2 (akış testi) | `src/feature_extractor.py` (`behavioral-v1`), `src/behavioral_data.py`, `src/evaluate.py` | `tests/test_behavioral_model.py`, `tests/test_evaluate.py`; sentetik dizin tarama tespiti 250/250, normal FPR 0,0620 | M3, M6 | Bölüm 8; Bölüm 7 (K2) | T (Kişi 1 sentetik) / K2 |
| R7.3 | Cross-Site Scripting (XSS) senaryosu (PDF Aşama 7-C; DOCX 2.2.E) | Kişi 1 (senaryo değerlendirmesi) + K2 (sistem testi) | `src/behavioral_data.py`, `src/evaluate.py`, `data/fixtures/` | `tests/test_evaluate.py`; `reports/metrics/scenario_eval_results.json` (sentetik; XSS tespiti 147/250) | M6 | Bölüm 8; Bölüm 7 (K2) | T (Kişi 1 sentetik) / K2 |
| R7.4 | Kontrollü/offline saldırı testleri; yetkisiz sistemlere istek gönderilmemesi (PDF Aşama 7; DOCX 2.2.E) | Ortak | `src/behavioral_data.py` (yalnızca yerel/sentetik fixture), `data/fixtures/` | Testler ağ erişimi kullanmaz; sentetik üretici deterministik (seed 42) | M6 | Bölüm 8; Bölüm 7 (K2) | T (Kişi 1 yerel) / K2 |
| R8.1 | Precision, Recall, F1-Score, False Positive Rate ve Confusion Matrix hesaplanması (PDF Aşama 8; DOCX 2.1.E) | Kişi 1 | `src/evaluate.py` | `tests/test_evaluate.py` (8 test); `reports/metrics/heldout_test_results.json` ve `heldout_test_summary.csv` | M6 | Bölüm 8 | T |
| R8.2 | Saldırı senaryolarının (SQLi, Dizin Tarama, XSS) başarılı tespit edilip edilmediğinin raporlanması (PDF Aşama 8) | Kişi 1 + K2 | `src/evaluate.py` (senaryo bölümü), `src/behavioral_data.py`; K2 `tests/test_integration.py` | `reports/metrics/scenario_eval_results.json`, `scenario_eval_summary.csv`, `scenario_eval_by_category.csv` (CSIC'den ayrı sentetik) | M6 | Bölüm 8 (Kişi 1 verisi), Bölüm 7 (K2) | T (Kişi 1 sentetik) / K2 |
| R8.3 | Performans grafiklerinin üretilmesi (PDF Aşama 8; DOCX 2.1.E) | Kişi 1 | `src/evaluate.py`, `src/train_model.py`, `reports/figures/` (9 PNG) | Grafik dosyalarının varlığı ve `reports/metrics/evaluation_manifest.json` ile tutarlılığı | M6 | Bölüm 8 | T |

### M11 — Model performans optimizasyonu (ek, gerçek CSIC 2010)

| ID | Gereksinim | Uygulama / Kanıt | Doğrulama | Durum |
|---|---|---|---|---|
| M11-1 | Baseline'ı korumak; M10 artefakt/metrik/API varsayılanlarını değiştirmemek | `reports/optimization/baseline_snapshot.json`, `baseline_snapshot.md`; M10 SHA-256'ları; varsayılan `Predictor()` | M10 artefakt SHA-256'ları M11 sonunda değişmedi; `tests/test_m11_predictors.py` | T |
| M11-2 | Sızıntı kontrollü geliştirme protokolü ve kök neden analizi | `src/m11_protocol.py`, `reports/optimization/M11_EVALUATION_PROTOCOL.md`, `m11_protocol.json`, `root_cause_analysis.md` | `m11-dev-grouped-v1`: kanonik/tam kesişim 0, resmi test kesişimi 0; yalnızca M10 geliştirme verisi | T |
| M11-3 | Yeni özellik profilleri ve açık aday tahmincileri | `src/feature_extractor.py` (`core-http-v2`, `extended-http-v1`, şema `1.1`), `src/predictor.py` (`CoreHttpV2Predictor`, `ExtendedHttpPredictor`, `select_predictor`) | `tests/test_feature_extractor.py` (36), `tests/test_m11_predictors.py` (7); gövde eksik/`null` reddi; varsayılan değişmedi | T |
| M11-4 | Doğrulama-only hiperparametre/özellik/eşik deneyleri ve aday artefaktlar | `src/m11_optimization.py`, `src/m11_experiment.py`, `scripts/m11_optimization_experiment.py`; `hyperparameter_search.csv`, `feature_ablation.csv`, `threshold_sensitivity.csv/.json`, `candidate_selection.json`; 4 aday artefakt/metadata | 144 ızgara fiti, 11 ablasyon varyantı; seçim/kalibrasyon yalnızca doğrulamada; 13.172 kayıtta parity 0,0 / %100 karar uyumu | T |
| M11-5 | İç gruplanmış değerlendirme, bootstrap, metot/eşik duyarlılığı, gecikme ve betimsel resmi test | `internal_eval_results.json`, `official_test_descriptive_results.json`, `method_detection.csv`, `latency_benchmark.json/.csv`; `src/m11_plots.py` 9 PNG | `tests/test_m11_optimization.py` (12); bootstrap 1.000 tekrar; resmi test `is_independent_confirmation=false` | T |
| M11-6 | Türkçe M11 raporu, Kişi 1 raporu/DOCX, paylaşılan dokümanlar ve CI | `reports/optimization/M11_OPTIMIZATION_REPORT.md`; `reports/person1_report.md/.docx` §3.7, §4.8, §8.9–§8.13; README/model card/architecture/contract/handoff/status | DOCX 32 tablo / 18 görsel; `pytest -v` 107 passed; ruff temiz; CI `71c2bf7` başarılı | T |

## 2. Ödev PDF'i — Değerlendirme Kriterleri

| ID | Kriter (puan) | Karşılayan Unsurlar | Doğrulama | Durum |
|---|---|---|---|---|
| K1 | Doğrulama ve Çalışma (70): kodun hatasız çalışması, logları işleyebilmesi, saldırı senaryolarını yakalaması | Kişi 1: `src/` modülleri, `scripts/`, `models/`, gerçek CSIC değerlendirmesi, sentetik senaryo, M11 aday deneyleri; Kişi 2: log okuma/ayrıştırma, akış tespiti, uyarılar | `pytest -v` (107 geçti), `train_model`/`evaluate`/`m11_optimization_experiment` çıkış kodu 0; Kişi 2 `test_integration.py` bekliyor | D (Kişi 1 tamam; K2 entegrasyon bekliyor) |
| K2 | Modülerlik ve Yeniden Kullanılabilirlik (10): veri okuma, öznitelik çıkarma, model, tahmin bileşenleri | `docs/ARCHITECTURE.md`, ayrık modüller, ortak `feature_extractor`/`preprocessor`, `Predictor` API'si, `select_predictor` adayları | Kod incelemesi, birim testleri, sözleşme testleri | T (Kişi 1) / K2 (sistem) |
| K3 | Kod Kalitesi ve Okunabilirlik (10): temiz kod, dokümantasyon | Type hints, docstring'ler, `ruff` yapılandırması, `README.md`, `docs/` | `ruff check .`, `ruff format --check .` temiz; CI yeşil | T |
| K4 | Proje Raporu (10): analizlerin ve metriklerin ayrıntılı sunumu | `reports/person1_report.md`, `reports/person1_report.docx` (Bölüm 2, 3, 4, 8; M11 §3.7, §4.8, §8.9–§8.13), `reports/optimization/M11_OPTIMIZATION_REPORT.md` | DOCX içerik/biçim doğrulaması (Times New Roman 12 pt, 1,5 satır aralığı, 32 tablo, 18 görsel) | T (Kişi 1 bölümleri) / D (nihai birleştirme K2) |

## 3. Çalışma Planı DOCX — Kişi 1 Görevleri ve Teslimatları

| ID | DOCX Gereksinimi | Karşılayan Dosyalar / Çıktılar | Doğrulama | Durum |
|---|---|---|---|---|
| P1-A | Teorik araştırma: anomali tespiti yöntemleri, Isolation Forest mantığı, anomali skoru ve eşik açıklaması | `reports/person1_report.md` Bölüm 2, `docs/MODEL_CARD.md` | Gerçek kaynakça (Liu ve ark. 2008/2012; Chandola ve ark. 2009; Torrano-Giménez ve ark. 2010; Pedregosa ve ark. 2011) | T |
| P1-B | Veri seti hazırlama: CSIC 2010 temini, normal/anormal inceleme, eksik/hatalı/tutarsız veri tespiti, eğitim/doğrulama/test hazırlığı | `scripts/acquire_dataset.py`, `src/dataset_loader.py`, `docs/DATASET.md`, `reports/metrics/dataset_audit.json`, `reports/metrics/split_statistics.json` | `tests/test_dataset_loader.py` (12 test), SHA-256 doğrulaması | T |
| P1-C | Özellik çıkarma ve ön işleme: uzunluk, özel karakter, parametre sayısı, metot, mevcutsa durum kodu/istek sıklığı/başarısız istek oranı; kategorik kodlama, ölçekleme, ortak yapı | `src/feature_extractor.py`, `src/preprocessor.py` | `tests/test_feature_extractor.py` (30), `tests/test_preprocessor.py` (7), ölçekleme deneyi | T |
| P1-D | Isolation Forest geliştirme: normal ağırlıklı eğitim, `contamination`/`n_estimators` değerlendirmesi, skor ve eşik, Joblib kaydı, tahmin fonksiyonu | `src/train_model.py`, `src/predictor.py`, `models/isolation_forest.joblib`, `models/model_metadata.json` (ek olarak davranışsal model ve metadata'sı) | `tests/test_model.py` (18), `tests/test_behavioral_model.py` (7), `reports/metrics/validation_results.json`, gerçek eğitim çalıştırması | T |
| P1-E | Model performans değerlendirmesi: Precision, Recall, F1, FPR, Confusion Matrix, saldırı türü tespit oranları, grafikler, model testleri | `src/evaluate.py`, `reports/metrics/*`, `reports/figures/*` (9 PNG), `reports/optimization/*` + `reports/figures/optimization/*` (9 PNG), `tests/test_model.py`, `tests/test_evaluate.py`, `tests/test_m11_optimization.py` | `python -m src.evaluate` ve `python scripts/m11_optimization_experiment.py` gerçek çalıştırmaları; `heldout_test_results.json`, `scenario_eval_results.json`, `internal_eval_results.json`, `official_test_descriptive_results.json` | T |
| P1-T | Teslim edilecek çıktılar: `dataset_loader.py`, `feature_extractor.py`, `preprocessor.py`, `train_model.py`, `predictor.py`, `evaluate.py`, `isolation_forest.joblib`, `test_model.py`, grafikler, ilgili rapor bölümleri | Tümü `feature/ml-pipeline` dalında işlenmiş ve uzak depoya gönderilmiştir; destekleyici `behavioral_data.py`, `url_normalization.py`, M11 modülleri/aday artefaktları ve dokümanlar dahil | M10/M11 kabul kriterleri; nihai PR `feature/ml-pipeline` → `main` | T (PR inceleme/birleştirme sahibi onayında) |
| P1-R | Rapor bölümleri: Bölüm 2, 3, 4, 8 (Türkçe, akademik) | `reports/person1_report.md`, `reports/person1_report.docx`, `scripts/build_report_docx.py`, `reports/optimization/M11_OPTIMIZATION_REPORT.md` | DOCX biçim kontrolü (Times New Roman 12 pt, 1,5 satır aralığı, A4, 32 tablo, 18 görsel; M11 bölümleri dahil) | T |

## 4. DOCX — Ortak, Branch ve GitHub Kuralları

| ID | Gereksinim | Uygulama | Doğrulama | Durum |
|---|---|---|---|---|
| G1 | GitHub deposu ve ortak veri formatı/mimari | `main` üzerinde başlangıç commit'i; `docs/ARCHITECTURE.md`, `docs/INTEGRATION_CONTRACT.md` | `gh repo view`, `git branch -r` | T (M0-M1) |
| G2 | Branch düzeni: `main`, `feature/ml-pipeline` (Kişi 1), `feature/log-detection` (Kişi 2) | Uzak depoda üç dal | `git ls-remote --heads origin` | T (M0) |
| G3 | Her kişi kendi dalında çalışır; çalışmayan kod `main`'e aktarılmaz; PR ile birleştirme | `AGENTS.md`, atomik commit geçmişi, final PR `feature/ml-pipeline` → `main` | `git log --oneline main..feature/ml-pipeline`; PR açık, birleştirme yapılmadı | D (PR inceleme aşamasında) |
| G4 | Ortak dosya değişikliklerinin önceden bildirilmesi | `AGENTS.md` §3; ortak dosya düzenlemelerinden önce `origin/main` kontrolü | Süreç kuralı, `git fetch origin` kontrolleri | T (M0) |
| G5 | README, kurulum dokümantasyonu, final raporu | `README.md` (Türkçe, güncel), `docs/HANDOFF_PERSON2.md`, `docs/MODEL_CARD.md`, `reports/person1_report.*`; nihai rapor birleştirmesi ortak | Doküman incelemesi, gerçek komut/çıktı doğrulaması | T (Kişi 1) / D (nihai birleştirme K2) |
| G6 | Kullanılan teknolojiler: Python, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, Pytest, Git/GitHub; Streamlit isteğe bağlı (Kişi 2) | `requirements.txt`, `.github/workflows/ci.yml` | CI ve yerel testler (107 test, ruff temiz) | T (Kişi 1) / K2 (Streamlit isteğe bağlı) |

## 5. Kişi 2'nin Kullanacağı Arayüzler (bu depoda Kişi 1 tarafından sağlanır)

| Arayüz | Sağlayan | Tüketici (Kişi 2) | Doküman |
|---|---|---|---|
| `request-schema-v1` istek sözlüğü | `docs/INTEGRATION_CONTRACT.md` | `log_parser.py`, `log_simulator.py`, `stream_detector.py` | Bölüm 1 |
| `Predictor.predict` / `predict_batch` | `src/predictor.py` | `stream_detector.py`, `main.py` | `docs/HANDOFF_PERSON2.md` |
| `BehavioralPredictor.predict` (isteğe bağlı, sentetik) | `src/predictor.py` | `stream_detector.py` (dizin tarama davranışı için) | `docs/HANDOFF_PERSON2.md` |
| `CoreHttpV2Predictor` / `ExtendedHttpPredictor` + `select_predictor` (M11 deneysel, varsayılan değil) | `src/predictor.py` | Açık yapılandırma/insan kararıyla `stream_detector.py`, `main.py` | `docs/INTEGRATION_CONTRACT.md` §3.2, `docs/MODEL_CARD.md` §3 |
| `prediction-result-v1` çıktı sözlüğü | `src/predictor.py` | `alert_manager.py`, `main.py`, `app.py` | `docs/INTEGRATION_CONTRACT.md` |
| Model artefaktları | `models/` | `predictor.py`, Kişi 2 entegrasyonu | `docs/MODEL_CARD.md` |
| Kontrollü senaryo fixture'ları | `data/fixtures/` | Kişi 2 testleri (isteğe bağlı) | Bölüm 3 (`docs/DATASET.md`), `docs/HANDOFF_PERSON2.md` §7.1 |

## 6. Kapsam Dışı / Kişi 1 Tarafından Uygulanmayanlar

- `src/log_reader.py`, `src/log_parser.py`, `src/log_simulator.py`, `src/stream_detector.py`,
  `src/alert_manager.py`, `main.py`, `app.py`, `tests/test_log_parser.py`, `tests/test_integration.py`,
  `sample_access.log`, `alerts.log` → Kişi 2 sorumluluğu; bu dalda Kişi 1 tarafından oluşturulmaz.
- Rapor Bölüm 5, 6, 7, 9 (ve ortak Bölüm 1) → Kişi 2 / ortak sorumluluk.
- Nihai iki kişilik sistem entegrasyonu ve Streamlit paneli (isteğe bağlı) → Kişi 2.
