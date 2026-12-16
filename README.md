# Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti

**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection (özel / private)
**Ders:** Yazılım Güvenliği — Dönem Projesi
**Sürüm:** 1.0.0 (Kişi 1 / Veri ve Makine Öğrenmesi teslimatları tamamlandı)
**Durum:** Ayrıntılı ilerleme, doğrulanmış komutlar ve CI kaydı için `PROJECT_STATUS.md`.

Bu proje, web uygulamalarının HTTP erişim loglarını toplu (batch) veya akış biçiminde analiz
ederek Isolation Forest algoritmasıyla anomali tespiti yapan modüler bir güvenlik sistemi
geliştirmeyi amaçlar. Kişi 1 (Veri ve Makine Öğrenmesi), **gerçek CSIC 2010 HTTP Dataset** ile
eğitilen ve standart erişim loglarından çıkarılabilen `core-http-v1` birincil modelini, isteğe
bağlı **yalnızca sentetik** `behavioral-v1` tamamlayıcı modelini, tahmin API'sini, değerlendirme
ve görselleri, raporu ve Kişi 2 devir dokümanlarını üretmiştir. Log okuma/ayrıştırma, akış
tespiti, uyarı yönetimi, CLI/panel ve entegrasyon testleri Kişi 2'nin (`feature/log-detection`)
sorumluluğundadır.

> **Önemli ayrım:** `core-http-v1` metrikleri **gerçek CSIC 2010** verisine aittir.
> `behavioral-v1` modeli ve metrikleri **yalnızca deterministik sentetik yerel simülasyona**
> aittir. Bu iki sonuç kümesi karşılaştırılmaz ve tek bir performans skorunda birleştirilmez.

## Hızlı Bağlantılar

- Mimari: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Entegrasyon sözleşmesi (`request-schema-v1` / `prediction-result-v1`):
  [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md)
- Kişi 2 devir dokümanı: [`docs/HANDOFF_PERSON2.md`](docs/HANDOFF_PERSON2.md)
- Veri seti dokümantasyonu: [`docs/DATASET.md`](docs/DATASET.md)
- Model kartı: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
- Gereksinim izlenebilirlik matrisi:
  [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md)
- Akademik rapor (Kişi 1 bölümleri 2, 3, 4, 8): `reports/person1_report.md` ve
  `reports/person1_report.docx`
- Çalışma kuralları: [`AGENTS.md`](AGENTS.md) — güncel durum: [`PROJECT_STATUS.md`](PROJECT_STATUS.md)

## Dallar ve Ekip

| Dal | Sorumlu | Kapsam |
|---|---|---|
| `main` | Ortak | İncelenmiş, kararlı ortak başlangıç; birleştirme PR ile yapılır |
| `feature/ml-pipeline` | Kişi 1 — Veri ve Makine Öğrenmesi | Veri temini/temizliği, özellik çıkarımı, ön işleme, Isolation Forest eğitimi, kalibrasyon, tahmin API'si, değerlendirme, görseller, rapor |
| `feature/log-detection` | Kişi 2 — Yazılım ve Güvenlik Sistemi | Log okuma/ayrıştırma, log simülasyonu, akış tespiti, uyarı yönetimi, CLI/Streamlit, entegrasyon testleri |

Kişi 1, Kişi 2'ye ayrılmış üretim dosyalarını (`src/log_reader.py`, `src/log_parser.py`,
`src/log_simulator.py`, `src/stream_detector.py`, `src/alert_manager.py`, `main.py`, `app.py`,
`tests/test_log_parser.py`, `tests/test_integration.py`, `sample_access.log`, `alerts.log`)
oluşturmaz/değiştirmez.

## Mimari Özeti

İki akış **aynı özellik çıkarma ve ön işleme kodunu** (`src/feature_extractor.py`,
`src/preprocessor.py`) kullanır:

1. **Eğitim akışı (Kişi 1):** CSIC 2010 ham istekleri → ayrıştırma/doğrulama/temizleme
   (`src/dataset_loader.py`) → 15 çekirdek özellik → ön işleme (yalnızca eğitim setinde fit) →
   Isolation Forest eğitimi → doğrulama setinde hiperparametre seçimi ve eşik kalibrasyonu →
   Joblib artefaktı + JSON metadata.
2. **Tahmin akışı (Kişi 2 entegrasyonu):** Apache/Nginx erişim logu veya simüle akış → Kişi 2
   modülleri → `request-schema-v1` sözlükleri → `Predictor.predict` / `predict_batch` →
   `anomaly_score`, `threshold`, `is_anomaly`, `label`, `model_version`, `profile` → Kişi 2'nin
   akış tespiti ve uyarı yönetimi.

**Özellik profilleri:**

- `core-http-v1` (birincil, model sürümü `1.0.0`): yalnızca `method` (kategorik) + 14 sayısal URL
  istatistiği (uzunluklar, yol parçası/parametre sayıları, yüzde-kodlu karakter oranı, özel
  karakter/digit oranı, benzersiz karakter sayısı). Durum kodu, zaman, IP, gövde, hız
  kullanılmaz; CSIC 2010'da bulunmayan alanlar uydurulmaz.
- `behavioral-v1` (tamamlayıcı, `1.0.0-behavioral`): çekirdek özelliklere `status_code`,
  `request_rate` (son 60 saniyede istemci başına istek sayısı) ve `failed_request_ratio` (aynı
  pencerede durum kodu ≥ 400 oranı) ekler. Yalnızca sentetik veriyle eğitilir.

**Skor ve karar:** `anomaly_score = -IsolationForest.score_samples(X)`; büyük değer daha
anormaldir (skor bir olasılık **değildir**). Karar kuralı `is_anomaly = anomaly_score >
threshold` (kesin büyüktür). Eşik yalnızca doğrulama setinde kalibre edilir; test bölümleri
eğitim, seçim ve kalibrasyonda kullanılmaz. Ayrıntılı sözleşme:
[`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md).

## Kurulum

Gereksinimler: **Python 3.13** (doğrulanan sürüm 3.13.5) ve Git. Bağımlılıklar
`requirements.txt` içinde sabitlenmiştir (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
scikit-learn 1.10.0, joblib 1.6.0, matplotlib 3.11.2, pytest 9.2.0, ruff 0.17.7,
python-docx 1.2.0, lxml 6.2.1).

Windows PowerShell (proje kökünde):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Veri Seti ve Fixture'lar

### Gerçek CSIC 2010 verisi (git'e eklenmez)

Resmi HTTP Dataset CSIC 2010 dosyaları (`normalTrafficTraining.txt`,
`normalTrafficTest.txt`, `anomalousTrafficTest.txt`) Internet Archive üzerindeki resmi Wayback
arşivlerinden indirilir, SHA-256 ile doğrulanır ve `data/raw/` altına çıkarılır (bu dizin
`.gitignore` kapsamındadır; ham veri depoya eklenmez):

```powershell
python scripts/acquire_dataset.py
python -m src.dataset_loader --raw-dir data/raw
```

İlk komut `--source auto` ile önce resmi Wayback RAR arşivini dener (yedek: sabit commit'li
GitHub aynası) ve `data/raw/PROVENANCE.json` üretir. İkinci komut isteğe bağlıdır; denetim ve
bölümleme istatistiklerini `reports/metrics/dataset_audit.json` ve
`reports/metrics/split_statistics.json` altında yeniden üretir. Ayrıntılar ve doğrulanmış
sayılar: [`docs/DATASET.md`](docs/DATASET.md).

### Sentetik davranışsal fixture'lar (depoda hazır)

`data/fixtures/behavioral_train.jsonl`, `behavioral_val.jsonl` ve `scenario_eval.jsonl`
deterministik olarak üretilmiş ve depoya eklenmiştir (ağ erişimi kullanılmaz). Yeniden
üretmek için:

```powershell
python -m src.behavioral_data --output-dir data/fixtures --seed 42
```

Bu fixture'lar yalnızca `behavioral-v1` modeli içindir; CSIC 2010 verisi değildir.

## Eğitim ve Değerlendirme

Proje kökünde, sanal ortam etkinken:

```powershell
# Birincil (gerçek CSIC) + tamamlayıcı (sentetik) model eğitimi; ~189 sn (paralel işçilik dahil)
python -m src.train_model --include-behavioral

# Dokunulmamış test değerlendirmesi + sentetik senaryo + 9 Türkçe grafik; ~45 sn
python -m src.evaluate

# Kişi 1 raporunun DOCX sürümünü yeniden üret (Times New Roman 12 pt, 1,5 satır aralığı)
python scripts/build_report_docx.py
```

`train_model` yalnızca eğitim normal verisiyle fit eder, 36 adaylı ızgarayı doğrulama PR-AUC
(eşitlikte ROC-AUC) ile karşılaştırır ve eşiği doğrulama F1'ini FPR ≤ 0,05 kısıtı altında
büyükleyecek biçimde kalibre eder. `--skip-checks` ölçekleme/contamination doğrulama
deneylerini atlar; `--skip-behavioral` yalnızca birincil modeli üretir. `evaluate.py` ayrıca
`--skip-behavioral` ve `--skip-figures` seçeneklerini destekler. Giriş/çıktı dizinleri
`--raw-dir`, `--models-dir`, `--fixtures-dir`, `--metrics-dir` ve `--figures-dir` ile
değiştirilebilir.

Üretilen artefaktlar:

| Dosya | Boyut | SHA-256 |
|---|---:|---|
| `models/isolation_forest.joblib` | 3.242.373 bayt | `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29` |
| `models/isolation_forest_behavioral.joblib` | 4.652.573 bayt | `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882` |

**Güvenlik:** Joblib/pickle tabanlıdır; yalnızca bu depodaki güvenilir yerel artefaktlar
yüklenmelidir. Dışarıdan gelen dosyalar asla yüklenmemelidir.

## Tahmin API'si Kullanımı

```python
from src.predictor import BehavioralPredictor, Predictor

predictor = Predictor()  # models/isolation_forest.joblib (core-http-v1, 1.0.0)
result = predictor.predict(
    {
        "method": "GET",
        "url": "/tienda1/publico/anadir.jsp?cantidad=%27%3B+DROP+TABLE+usuarios",
    }
)
# Gerçek çıktı (bu depodaki 1.0.0 artefaktıyla):
# {'anomaly_score': 0.6925356162286064,
#  'threshold': 0.5384403345598547,
#  'is_anomaly': True, 'label': 'anomaly',
#  'model_version': '1.0.0', 'profile': 'core-http-v1'}

# İsteğe bağlı bağlam alanları doğrulanır ancak birincil modelde özellik değildir:
normal = predictor.predict(
    {
        "method": "GET",
        "url": "/tienda1/index.jsp",
        "status_code": 200,
        "client_ip": "10.0.0.5",
        "timestamp": "2026-12-16T10:15:30+03:00",
    }
)
# anomaly_score 0.5091855141404881 < 0.5384403345598547 -> is_anomaly False ("normal")

# Toplu tahmin: tüm kayıtlar önce doğrulanır (atomik), sıra korunur
batch = predictor.predict_batch(
    [
        {"method": "GET", "url": "/tienda1/index.jsp"},
        {"method": "POST", "url": "/tienda1/publico/autenticar.jsp"},
    ]
)

# Tamamlayıcı, YALNIZCA SENTETİK davranışsal model (isteğe bağlı):
behavioral = BehavioralPredictor()  # models/isolation_forest_behavioral.joblib
scan = behavioral.predict(
    {
        "method": "GET",
        "url": "/admin/login",
        "status_code": 404,
        "client_ip": "10.0.0.9",
        "request_rate": 85.0,
        "failed_request_ratio": 0.94,
    }
)
# anomaly_score 0.6530139725164988 > 0.5796683565499241 -> is_anomaly True
```

`schema` kuralları: `method` ve `url` zorunludur; geçersiz kayıtta kayıt indeksli Türkçe mesajla
`InvalidRequestError` (`ValueError` alt sınıfı) yükseltilir; bozuk/uyumsuz artefaktta
`ModelArtifactError` oluşur; `predict_batch([])` → `[]` döndürür. Eksik/bozuk ayrıntılı alan
davranışı için [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md) ve Kişi 2
entegrasyon adımları için [`docs/HANDOFF_PERSON2.md`](docs/HANDOFF_PERSON2.md) okunmalıdır.

## Doğrulanmış Sonuçlar

Tüm sayılar `reports/metrics/` altındaki JSON/CSV dosyalarından ve gerçek çalıştırmalardan
alınmıştır; üretilmiş/uydurulmuş değer yoktur.

### Gerçek CSIC 2010 — birincil model `core-http-v1` (eşik 0,538440)

| Bölüm | N | TP | TN | FP | FN | Kesinlik | Duyarlılık | F1 | FPR | Özgüllük | Doğruluk | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Doğrulama | 19.104 | 2.770 | 8.781 | 228 | 7.325 | 0,9239 | 0,2744 | 0,4231 | 0,0253 | 0,9747 | 0,6046 | 0,7537 | 0,7836 |
| **Dokunulmamış test** | 50.970 | 3.988 | 34.904 | 1.096 | 10.982 | 0,7844 | 0,2664 | 0,3977 | 0,0304 | 0,9696 | 0,7630 | 0,7722 | 0,6202 |

- Test bölümü: 36.000 normal + 14.970 anomali; anomali oranı 0,2937.
- Doğrulama bölümü: 9.009 normal + 10.095 anomali. Eğitim: 26.991 normal (yalnızca normal).
- Doğrulama seti tahmin API'siyle yeniden skorlandı: tüm tamsayı sayaçlar eşleşti, maksimum
  mutlak kayan nokta farkı **0,0**.
- **Metoda göre test:** GET (28.000 normal / 8.978 anomali) TP 3.988, FP 1.096, duyarlılık
  0,4442, FPR 0,0391, kesinlik 0,7844, F1 0,5672, ROC-AUC 0,8681, PR-AUC 0,7235; POST
  (8.000 / 5.754) TP 0, FP 0, ROC-AUC 0,5121, PR-AUC 0,4203; PUT (0 / 238) TP 0, FN 238.
  POST/PUT gövdesindeki yükler birincil profilde görünmez; bu bilinçli tasarımın sonucudur.
- **Duyarlılık analizleri:** Eğitimle örtüşen 19.560 normal test kaydı dışlandığında
  (N=31.410) FPR 0,0631, kesinlik 0,7936, F1 0,3989, ROC-AUC 0,6736, PR-AUC 0,6880; eğitim +
  doğrulama-normal örtüşmesi dışlandığında (26.704 kayıt çıkarıldı, N=24.266) FPR 0,1104,
  kesinlik 0,7954, F1 0,3991, ROC-AUC 0,5777, PR-AUC 0,7384. Anomali kayıtları hiçbir
  analizde çıkarılmamıştır.

### Sentetik yerel simülasyon — tamamlayıcı model `behavioral-v1` (CSIC'den AYRI)

> Aşağıdaki tüm değerler `src/behavioral_data.py` tarafından üretilen sentetik fixture'lara
> aittir (tohum 42; ağ erişimi yok). Gerçek CSIC 2010 verisiyle karşılaştırılmaz.

- Seçilen aday: `n_estimators=200, max_samples=1.0, max_features=0.5`; sabit eşik 0,579668.
- **Sentetik doğrulama** (`behavioral_val.jsonl`, 450 normal + 900 anomali, N=1.350):
  TP 729, TN 428, FP 22, FN 171; kesinlik 0,9707, duyarlılık 0,8100, F1 0,8831, doğruluk
  0,8570, FPR 0,0489, özgüllük 0,9511, ROC-AUC 0,9623, PR-AUC 0,9806.
- **Sentetik senaryo değerlendirmesi** (`scenario_eval.jsonl`, 500 normal + 250 SQLi +
  250 XSS + 250 dizin tarama, N=1.250): TP 600, TN 469, FP 31, FN 150; kesinlik 0,9509,
  duyarlılık 0,8000, F1 0,8689, doğruluk 0,8552, FPR 0,0620, özgüllük 0,9380, ROC-AUC 0,9549,
  PR-AUC 0,9708.
- Kategori tespit oranları: SQL enjeksiyonu 0,8120 (203/250, normal'e karşı kesinlik 0,8675,
  F1 0,8388), XSS 0,5880 (147/250, kesinlik 0,8258, F1 0,6869), dizin tarama 1,0000 (250/250,
  kesinlik 0,8897, F1 0,9416), normal yanlış pozitif oranı 0,0620 (31/500).

### Doğrulanan çalıştırma ve testler

- `python -m src.train_model --include-behavioral` → çıkış kodu 0; duvar süresi 188,98 sn
  (çekirdek eğitim 119,13 sn, davranışsal eğitim 58,78 sn).
- `python -m src.evaluate` → çıkış kodu 0; duvar süresi 44,94 sn; manifest kalemlerinin toplamı
  36,60 sn (yükleme + çekirdek değerlendirme 22,01 sn, senaryo 1,35 sn, grafikler 13,09 sn,
  metrik yazımı 0,15 sn).
- `python -m pytest -v` → **82 test geçti** (12 veri yükleyici, 30 özellik çıkarıcı,
  7 ön işleme, 18 model, 7 davranışsal model, 8 değerlendirme).
- `ruff check .` ve `ruff format --check .` temizdir.
- GitHub Actions CI (`.github/workflows/ci.yml`; Python 3.13, bağımlılık kurulumu,
  `ruff check .`, `ruff format --check .`, `pytest -v`; veri seti indirmez) `feature/ml-pipeline`
  dalına gönderimlerde çalışır.

## Test, Lint ve Rapor

```powershell
python -m pytest -v
ruff check .
ruff format --check .
python scripts/build_report_docx.py
```

Testler küçük, kontrollü fixture'lar kullanır; büyük veri setini indirmeye veya ağ erişimine
ihtiyaç duymaz. `scripts/build_report_docx.py`, `reports/person1_report.md` dosyasını Türkçe
akademik biçimde (Times New Roman 12 pt gövde, 1,5 satır aralığı, A4, 17 tablo ve 9 gerçek
grafik) `reports/person1_report.docx` olarak üretir.

Kişi 1 raporu yalnızca kendi bölümlerini kapsar: **Bölüm 2** (anomali tespiti ve Isolation Forest
teorisi), **Bölüm 3** (CSIC 2010 veri seti, özellik çıkarımı, ön işleme), **Bölüm 4** (model
eğitimi, hiperparametre seçimi, eşik kalibrasyonu, kayıt ve API) ve **Bölüm 8** (gerçek test ve
sentetik senaryo sonuçları, duyarlılık analizi, grafikler). Bölüm 1, 5, 6, 7 ve 9 Kişi 2 ve ortak
sorumluluktadır.

## Önemli Sınırlamalar

1. `core-http-v1` yalnızca metot ve URL istatistiklerini görür; POST/PUT gövdesinde taşınan
   saldırılar kaçırılır (testte POST anomali tespiti 0/5.754, PUT 0/238).
2. Eğitim ile resmi test-normal arasında doğal istek tekrarları vardır; resmi test bozulmadan
   bırakılmıştır, kesişimi dışlayan duyarlılık analizlerinde FPR yükselir (0,0631 ve 0,1104).
3. CSIC 2010'da kayıt bazlı saldırı kategorisi etiketi yoktur; kategori kırılımı yalnızca
   açıkça sentetik senaryo için verilmiştir.
4. `behavioral-v1` yalnızca sentetik yerel simülasyonla eğitilmiştir; gerçek trafikte saha
   doğrulaması yoktur ve `request_rate`/`failed_request_ratio` alanları sağlanmazsa hassasiyeti
   düşer.
5. `anomaly_score` bir olasılık değildir; eşik uyarı/triage amaçlıdır ve üretim dağılımı
   değişirse yeniden kalibrasyon gerekir.

Ayrıntılı model kartı: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Kişi 2'nin entegrasyon
adımları ve test kontrol listesi: [`docs/HANDOFF_PERSON2.md`](docs/HANDOFF_PERSON2.md).

## Kaynakça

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
