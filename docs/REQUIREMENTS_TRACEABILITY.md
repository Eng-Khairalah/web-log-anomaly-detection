# Gereksinim İzlenebilirlik Matrisi (Requirements Traceability Matrix)

**Sürüm:** 2026-12-16 (M1 sonu — uygulama öncesi planlama durumu)
**Kaynak belgeler:**
- **PDF:** `2026_Donem_Projesi.pdf` — "Yazılım Güvenliği Dönem Projesi" (ödev içeriği, 8 aşama, ödev kriterleri)
- **DOCX:** `Yazilim_Guvenligi_Proje_Calisma_Plani.docx` — çalışma planı, görev dağılımı, branch düzeni, rapor bölümleri

Durum kodları: **T** = tamamlandı ve doğrulandı, **D** = devam ediyor, **P** = planlandı (henüz
uygulanmadı), **K2** = Kişi 2 sorumluluğunda (Person 1 tarafından uygulanmaz; arayüz sağlanır).

## 1. Ödev PDF'i — 8 Aşama

| ID | Gereksinim (kaynak) | Sorumlu | Uygulama Dosyaları | Testler / Doğrulama | Kilometre Taşı | Rapor / Doküman | Durum |
|---|---|---|---|---|---|---|---|
| R1.1 | Anomali tespitinin uygulama katmanı (HTTP) anlamı, anormal davranışların modellenmesi (PDF Aşama 1) | Kişi 1 | `docs/MODEL_CARD.md`, `reports/person1_report.md` | Doküman incelemesi | M8 | Bölüm 2 | P |
| R1.2 | Isolation Forest: rastgele bölmeler, izolasyon ağaçları, ortalama yol uzunluğu (PDF Aşama 1) | Kişi 1 | `src/train_model.py`, `reports/person1_report.md` | `tests/test_model.py` (skor yönü, eğitim) | M4, M8 | Bölüm 2, 4 | P |
| R1.3 | Anomali skoru ve eşik değeri (thresholding) (PDF Aşama 1) | Kişi 1 | `src/train_model.py` (`calibrate_threshold`), `src/predictor.py` | `tests/test_model.py` (eşik sınırı), `tests/test_evaluate.py` | M4, M5 | Bölüm 2, 4 | P |
| R2.1 | CSIC 2010 HTTP Dataset temini; normal ve anormal isteklerin incelenmesi (PDF Aşama 2; DOCX 2.1.B) | Kişi 1 | `scripts/acquire_dataset.py`, `src/dataset_loader.py`, `data/README.md`, `docs/DATASET.md` | `tests/test_dataset_loader.py`, SHA-256 doğrulama | M2 | Bölüm 3 | P |
| R2.2 | Özellik çıkarımı: istek/URL uzunluğu, özel karakter sayısı, HTTP metodu; mevcutsa durum kodu, istek hızı (PDF Aşama 2; DOCX 2.1.C) | Kişi 1 | `src/feature_extractor.py` (`core-http-v1`, `behavioral-v1`) | `tests/test_feature_extractor.py` | M3 | Bölüm 3 | P |
| R2.3 | Ön işleme: kategorik verilerin sayısallaştırılması, uygun ölçeklendirme (PDF Aşama 2; DOCX 2.1.C) | Kişi 1 | `src/preprocessor.py` | `tests/test_preprocessor.py`, ölçekleme kontrolü | M3 | Bölüm 3 | P |
| R3.1 | Log simülasyonu / veri akışı toplama; Apache/Nginx loglarını okuyup pandas DataFrame'e dönüştürme (PDF Aşama 3; DOCX 2.2.A-B) | K2 | `src/log_reader.py`, `src/log_parser.py`, `src/log_simulator.py`, `sample_access.log` | `tests/test_log_parser.py` (Kişi 2) | — | Bölüm 5, 6 | K2 |
| R3.2 | Log ayrıştırıcının modele girdi formatını üretmesi için ortak sözleşme (PDF Aşama 3) | Kişi 1 (ortak) | `docs/INTEGRATION_CONTRACT.md`, `src/predictor.py` | Sözleşme testleri (`tests/test_model.py`), Kişi 2 entegrasyon testi | M1, M5 | Bölüm 4; HANDOFF_PERSON2 | P |
| R4.1 | Özellik matrisinin model eğitimine hazır hale getirilmesi, temizlik, normalizasyon (PDF Aşama 4; DOCX 2.1.C) | Kişi 1 | `src/dataset_loader.py`, `src/preprocessor.py`, `src/train_model.py` | `tests/test_preprocessor.py`, `tests/test_dataset_loader.py` | M2, M3 | Bölüm 3 | P |
| R5.1 | `contamination` ve `n_estimators` gibi hiperparametrelerin belirlenmesi (PDF Aşama 5; DOCX 2.1.D) | Kişi 1 | `src/train_model.py` (`run_hyperparameter_search`) | `tests/test_model.py`, `reports/metrics/validation_results.json` | M4 | Bölüm 4 | P |
| R5.2 | Normal ağırlıklı veriyle Isolation Forest eğitimi ve test verisinde anomali skorları (PDF Aşama 5) | Kişi 1 | `src/train_model.py`, `src/predictor.py`, `src/evaluate.py` | `tests/test_model.py`, `reports/metrics/test_metrics.json` | M4, M6 | Bölüm 4, 8 | P |
| R6.1 | Yeni HTTP isteklerinin gerçek zamanlı/akış tabanlı değerlendirilmesi (PDF Aşama 6; DOCX 2.2.C) | K2 (+ Kişi 1 API) | `src/stream_detector.py` (K2); `src/predictor.py` (Kişi 1) | `tests/test_integration.py` (K2); `tests/test_model.py` (Kişi 1) | M5 (API) | Bölüm 6; HANDOFF_PERSON2 | P / K2 |
| R6.2 | Eşiği aşan şüpheli istekler için konsol/log dosyasına uyarı (PDF Aşama 6; DOCX 2.2.D) | K2 | `src/alert_manager.py`, `main.py`, `alerts.log` | `tests/test_integration.py` (K2) | — | Bölüm 6 | K2 |
| R7.1 | SQL Injection senaryosu ile test (PDF Aşama 7-A; DOCX 2.2.E) | Kişi 1 (senaryo değerlendirmesi) + K2 (sistem testi) | `src/behavioral_data.py`, `src/evaluate.py`, `data/fixtures/` | `tests/test_evaluate.py`, `tests/test_behavioral_model.py`, `reports/metrics/scenario_metrics.csv` | M6 | Bölüm 3, 8; Bölüm 7 (K2) | P |
| R7.2 | Dizin Tarama (Directory Brute-Forcing / Dirb) senaryosu (PDF Aşama 7-B; DOCX 2.2.E) | Kişi 1 (davranışsal profil) + K2 (akış testi) | `src/feature_extractor.py` (`behavioral-v1`), `src/behavioral_data.py`, `src/evaluate.py` | `tests/test_behavioral_model.py`, `reports/metrics/scenario_metrics.csv` | M3, M6 | Bölüm 8; Bölüm 7 (K2) | P |
| R7.3 | Cross-Site Scripting (XSS) senaryosu (PDF Aşama 7-C; DOCX 2.2.E) | Kişi 1 (senaryo değerlendirmesi) + K2 (sistem testi) | `src/behavioral_data.py`, `src/evaluate.py`, `data/fixtures/` | `tests/test_evaluate.py`, `reports/metrics/scenario_metrics.csv` | M6 | Bölüm 8; Bölüm 7 (K2) | P |
| R7.4 | Kontrollü/offline saldırı testleri; yetkisiz sistemlere istek gönderilmemesi (PDF Aşama 7; DOCX 2.2.E) | Ortak | `src/behavioral_data.py` (yalnızca yerel/sentetik fixture), `data/fixtures/` | Testler ağ erişimi kullanmaz | M6 | Bölüm 8 | P |
| R8.1 | Precision, Recall, F1-Score, False Positive Rate ve Confusion Matrix hesaplanması (PDF Aşama 8; DOCX 2.1.E) | Kişi 1 | `src/evaluate.py` | `tests/test_evaluate.py`, `reports/metrics/test_metrics.json` | M6 | Bölüm 8 | P |
| R8.2 | Saldırı senaryolarının (SQLi, Dizin Tarama, XSS) başarılı tespit edilip edilmediğinin raporlanması (PDF Aşama 8) | Kişi 1 + K2 | `src/evaluate.py` (senaryo bölümü), `src/behavioral_data.py`; K2 `test_integration.py` | `reports/metrics/scenario_metrics.json` | M6 | Bölüm 8 (Kişi 1 verisi), Bölüm 7 (K2) | P |
| R8.3 | Performans grafiklerinin üretilmesi (PDF Aşama 8; DOCX 2.1.E) | Kişi 1 | `src/evaluate.py`, `src/train_model.py`, `reports/figures/` | Grafik dosyalarının varlığı ve gerçek metriklerle tutarlılığı | M6 | Bölüm 8 | P |

## 2. Ödev PDF'i — Değerlendirme Kriterleri

| ID | Kriter (puan) | Karşılayan Unsurlar | Doğrulama | Durum |
|---|---|---|---|---|
| K1 | Doğrulama ve Çalışma (70): kodun hatasız çalışması, logları işleyebilmesi, saldırı senaryolarını yakalaması | Tüm `src/` modülleri, `scripts/`, `models/`, Kişi 2 entegrasyonu | `pytest -v`, gerçek CSIC değerlendirmesi, senaryo değerlendirmesi, Kişi 2 entegrasyon testleri | D |
| K2 | Modülerlik ve Yeniden Kullanılabilirlik (10): veri okuma, öznitelik çıkarma, model, tahmin bileşenleri | `docs/ARCHITECTURE.md`, ayrık modüller, ortak `feature_extractor`/`preprocessor` | Kod incelemesi, birim testleri | D |
| K3 | Kod Kalitesi ve Okunabilirlik (10): temiz kod, dokümantasyon | Type hints, docstring'ler, `ruff` yapılandırması, `README.md` | `ruff check .`, `ruff format --check .` | D |
| K4 | Proje Raporu (10): analizlerin ve metriklerin ayrıntılı sunumu | `reports/person1_report.md`, `reports/person1_report.docx` | DOCX içerik doğrulaması | P |

## 3. Çalışma Planı DOCX — Kişi 1 Görevleri ve Teslimatları

| ID | DOCX Gereksinimi | Karşılayan Dosyalar / Çıktılar | Doğrulama | Durum |
|---|---|---|---|---|
| P1-A | Teorik araştırma: anomali tespiti yöntemleri, Isolation Forest mantığı, anomali skoru ve eşik açıklaması | `reports/person1_report.md` Bölüm 2, `docs/MODEL_CARD.md` | Gerçek kaynakça (Liu ve ark. 2008/2012; Chandola ve ark. 2009) | P |
| P1-B | Veri seti hazırlama: CSIC 2010 temini, normal/anormal inceleme, eksik/hatalı/tutarsız veri tespiti, eğitim/doğrulama/test hazırlığı | `scripts/acquire_dataset.py`, `src/dataset_loader.py`, `docs/DATASET.md`, `reports/metrics/dataset_audit.json`, `reports/metrics/split_statistics.json` | `tests/test_dataset_loader.py` | P |
| P1-C | Özellik çıkarma ve ön işleme: uzunluk, özel karakter, parametre sayısı, metot, mevcutsa durum kodu/istek sıklığı/basarısız istek oranı; kategorik kodlama, ölçekleme, ortak yapı | `src/feature_extractor.py`, `src/preprocessor.py` | `tests/test_feature_extractor.py`, `tests/test_preprocessor.py` | P |
| P1-D | Isolation Forest geliştirme: normal ağırlıklı eğitim, `contamination`/`n_estimators` değerlendirmesi, skor ve eşik, Joblib kaydı, tahmin fonksiyonu | `src/train_model.py`, `src/predictor.py`, `models/isolation_forest.joblib`, `models/model_metadata.json` | `tests/test_model.py`, `reports/metrics/validation_results.json` | P |
| P1-E | Model performans değerlendirmesi: Precision, Recall, F1, FPR, Confusion Matrix, saldırı türü tespit oranları, grafikler, model testleri | `src/evaluate.py`, `reports/metrics/*`, `reports/figures/*`, `tests/test_model.py`, `tests/test_evaluate.py` | Gerçek test çalıştırması | P |
| P1-T | Teslim edilecek çıktılar: `dataset_loader.py`, `feature_extractor.py`, `preprocessor.py`, `train_model.py`, `predictor.py`, `evaluate.py`, `isolation_forest.joblib`, `test_model.py`, grafikler, ilgili rapor bölümleri | Tümü `feature/ml-pipeline` dalında | M10 kabul kriterleri | P |
| P1-R | Rapor bölümleri: Bölüm 2, 3, 4, 8 (Türkçe, akademik) | `reports/person1_report.md`, `reports/person1_report.docx` | DOCX biçim kontrolü (Times New Roman 12 pt, 1,5 satır aralığı) | P |

## 4. DOCX — Ortak, Branch ve GitHub Kuralları

| ID | Gereksinim | Uygulama | Doğrulama | Durum |
|---|---|---|---|---|
| G1 | GitHub deposu ve ortak veri formatı/mimari | `main` üzerinde başlangıç commit'i; `docs/ARCHITECTURE.md`, `docs/INTEGRATION_CONTRACT.md` | `gh repo view`, `git branch -r` | T (M0-M1) |
| G2 | Branch düzeni: `main`, `feature/ml-pipeline` (Kişi 1), `feature/log-detection` (Kişi 2) | Uzak depoda üç dal | `git ls-remote --heads origin` | T (M0) |
| G3 | Her kişi kendi dalında çalışır; çalışmayan kod `main`'e aktarılmaz; PR ile birleştirme | `AGENTS.md`, commit geçmişi, final PR | `git log --oneline main..feature/ml-pipeline` | D |
| G4 | Ortak dosya değişikliklerinin önceden bildirilmesi | `AGENTS.md` §3 | Süreç kuralı | T (M0) |
| G5 | README, kurulum dokümantasyonu, final raporu | `README.md`, `docs/HANDOFF_PERSON2.md`, `reports/person1_report.*`; final rapor birleştirmesi ortak | Doküman incelemesi | P |
| G6 | Kullanılan teknolojiler: Python, Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, Pytest, Git/GitHub; Streamlit isteğe bağlı (Kişi 2) | `requirements.txt`, `.github/workflows/ci.yml` | CI ve yerel testler | D |

## 5. Kişi 2'nin Kullanacağı Arayüzler (bu depoda Kişi 1 tarafından sağlanır)

| Arayüz | Sağlayan | Tüketici (Kişi 2) | Doküman |
|---|---|---|---|
| `request-schema-v1` istek sözlüğü | `docs/INTEGRATION_CONTRACT.md` | `log_parser.py`, `log_simulator.py`, `stream_detector.py` | Bölüm 1 |
| `Predictor.predict` / `predict_batch` | `src/predictor.py` | `stream_detector.py`, `main.py` | `docs/HANDOFF_PERSON2.md` |
| `BehavioralPredictor.predict` (isteğe bağlı, sentetik) | `src/predictor.py` | `stream_detector.py` (dizin tarama davranışı için) | `docs/HANDOFF_PERSON2.md` |
| `prediction-result-v1` çıktı sözlüğü | `src/predictor.py` | `alert_manager.py`, `main.py`, `app.py` | `docs/INTEGRATION_CONTRACT.md` |
| Model artefaktları | `models/` | `predictor.py`, Kişi 2 entegrasyonu | `docs/MODEL_CARD.md` |
| Kontrollü senaryo fixture'ları | `data/fixtures/` | Kişi 2 testleri (isteğe bağlı) | Bölüm 3 (`docs/DATASET.md`) |

## 6. Kapsam Dışı / Kişi 1 Tarafından Uygulanmayanlar

- `src/log_reader.py`, `src/log_parser.py`, `src/log_simulator.py`, `src/stream_detector.py`,
  `src/alert_manager.py`, `main.py`, `app.py`, `tests/test_log_parser.py`, `tests/test_integration.py`,
  `sample_access.log`, `alerts.log` → Kişi 2 sorumluluğu; bu depoda Kişi 1 tarafından oluşturulmaz.
- Rapor Bölüm 5, 6, 7, 9 (ve ortak Bölüm 1) → Kişi 2 / ortak sorumluluk.
- Nihai iki kişilik sistem entegrasyonu ve Streamlit paneli (isteğe bağlı) → Kişi 2.
