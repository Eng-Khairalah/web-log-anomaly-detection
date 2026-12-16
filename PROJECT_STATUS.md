# PROJECT_STATUS

**Son güncelleme:** 2026-12-16 (M1 tamamlandı, M2 başlıyor)
**Aktif dal:** `feature/ml-pipeline`
**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)

## Proje Hedefi

CSIC 2010 HTTP Dataset üzerinde Isolation Forest ile uygulama katmanı anomali tespiti geliştirmek;
normal/anormal istekleri sınıflandıran, eşik tabanlı skor üreten, Kişi 2'nin log analizi ve akış
tespit sistemine entegre olabilen, test edilmiş ve akademik olarak raporlanmış bir makine öğrenmesi
katmanı sunmak.

## Güncel Kilometre Taşı

**M2 — Veri seti temini, ayrıştırma, doğrulama ve bölümleme** (başlangıç)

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
    aynasıyla (satır sonu normalizasyonu sonrası) birebir eşleştiği doğrulandı (bkz. M2).

## Bekleyen Kilometre Taşları

- [ ] M2 — Veri seti temini, ayrıştırma, doğrulama, temizleme, denetim, bölümleme
- [ ] M3 — Özellik çıkarma ve ön işleme hattı
- [ ] M4 — Isolation Forest eğitimi, hiperparametre araması, eşik kalibrasyonu
- [ ] M5 — Model kaydı ve tahmin API'si
- [ ] M6 — Nihai değerlendirme, senaryo değerlendirmesi, grafikler
- [ ] M7 — Testler, lint, CI
- [ ] M8 — Akademik rapor (Bölüm 2, 3, 4, 8) ve Türkçe README
- [ ] M9 — Kişi 2 devir dokümanı
- [ ] M10 — Nihai doğrulama, PR ve teslim özeti

## Son Doğrulanan Testler

- Henüz test paketi yok (M7'de eklenecek). M0 doğrulaması: `.venv` içinde kütüphane importları ve
  scikit-learn 1.10 Isolation Forest skor semantiği (`-score_samples`, `offset_`, `contamination`
  etkisizliği) çalıştırılarak doğrulandı.

## Son Doğrulanan Commit

- `main`: M1 başlangıç commit'i (bkz. `git log -1 main`).

## Depo URL

- https://github.com/Eng-Khairalah/web-log-anomaly-detection (private)
- Dallar: `main`, `feature/ml-pipeline`, `feature/log-detection`

## Engelleyiciler (Blockers)

- Yok. CSIC 2010 verisi resmi kaynağın Internet Archive kopyasından temin edildi ve doğrulandı.

## Sonraki Somut Uygulama Adımları

1. `scripts/acquire_dataset.py` yaz; veriyi `data/raw/` altına indir, SHA-256 doğrula, köken kaydı
   (`data/raw/PROVENANCE.json`) üret.
2. `src/dataset_loader.py` geliştir (ayrıştırma, doğrulama, temizleme, fingerprint, audit,
   deterministik bölümleme).
3. `src/feature_extractor.py` (`core-http-v1`, `behavioral-v1`) ve `src/preprocessor.py`.
4. `src/train_model.py` ile hiperparametre araması + eşik kalibrasyonu + artefakt kaydı.
5. `src/predictor.py`, `src/behavioral_data.py`, `src/evaluate.py`, testler, grafikler, rapor.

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
