# Kişi 2 Devir ve Entegrasyon Dokümanı (HANDOFF_PERSON2)

**Proje:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
**Ders:** Yazılım Güvenliği — Dönem Projesi
**Hazırlayan:** Kişi 1 — Veri ve Makine Öğrenmesi (`feature/ml-pipeline`)
**Hedef:** Kişi 2 — Yazılım ve Güvenlik Sistemi (`feature/log-detection`)
**Son güncelleme:** 2026-12-17 (M11 — deneysel adaylar ve `select_predictor`; varsayılan akış değişmedi)
**İlgili belgeler:** `docs/INTEGRATION_CONTRACT.md`, `docs/MODEL_CARD.md`, `docs/ARCHITECTURE.md`,
`reports/optimization/M11_OPTIMIZATION_REPORT.md`, `PROJECT_STATUS.md`

Bu doküman, Kişi 1'in teslim ettiği model artefaktlarının, tahmin API'sinin ve veri
sözleşmesinin Kişi 2 tarafından nasıl kullanılacağını, nelere dikkat edilmesi gerektiğini ve
entegrasyon testi kontrol listesini açıklar. **Yetkili teknik sözleşme
`docs/INTEGRATION_CONTRACT.md` (`request-schema-v1` / `prediction-result-v1`) dosyasıdır**; bu
doküman onun uygulama odaklı özetidir. Çelişki durumunda sözleşme esas alınır. M11 adayları
(`core-http-v2`, `extended-http-v1`) **varsayılan değildir**; varsayılan `Predictor()` hâlâ
`core-http-v1` / `1.0.0` modelini kullanır.

---

## 1. Teslim Edilenler ve Dosya Sahipliği

### Kişi 1'in teslim ettiği kullanıma hazır bileşenler

| Bileşen | Yol | Açıklama |
|---|---|---|
| Birincil model artefaktı | `models/isolation_forest.joblib` | `core-http-v1`, sürüm `1.0.0`, gerçek CSIC 2010 ile eğitildi |
| Birincil metadata | `models/model_metadata.json` | SHA-256, eşik, özellikler, hiperparametreler, doğrulama metrikleri |
| Tamamlayıcı model artefaktı | `models/isolation_forest_behavioral.joblib` | `behavioral-v1`, sürüm `1.0.0-behavioral`, yalnızca sentetik |
| Tamamlayıcı metadata | `models/model_metadata_behavioral.json` | Sentetik köken kaydı ve eşik dahil |
| M11 aday artefaktı (erişim logu uyumlu) | `models/isolation_forest_core_v2.joblib` | `core-http-v2`, sürüm `2.0.0-candidate`, deneysel; varsayılan değil |
| M11 aday metadata'sı | `models/model_metadata_core_v2.json` | Şema `1.1`, metot bazlı eşikler, aday uyarısı |
| M11 aday artefaktı (gövde gerekir) | `models/isolation_forest_extended.joblib` | `extended-http-v1`, sürüm `1.0.0-extended-candidate`, deneysel; `body` zorunlu |
| M11 aday metadata'sı | `models/model_metadata_extended.json` | Şema `1.1`, metot bazlı eşikler, gövde koşulu |
| Tahmin API'si | `src/predictor.py` | `Predictor`, `BehavioralPredictor`, `CoreHttpV2Predictor`, `ExtendedHttpPredictor`, `select_predictor`, `InvalidRequestError`, `ModelArtifactError` |
| Özellik/ön işleme ortak kodu | `src/feature_extractor.py`, `src/preprocessor.py` | Eğitim ve çıkarımda aynı yol; Kişi 2 doğrudan değiştirmemeli |
| Sentetik fixture'lar (isteğe bağlı) | `data/fixtures/*.jsonl` | Yalnızca sentetik; entegrasyon testlerinde read-only kullanılabilir |
| Değerlendirme çıktıları | `reports/metrics/`, `reports/figures/` | Gerçek test ve sentetik senaryo sonuçları ayrı dosyalarda |
| M11 optimizasyon kanıtları | `reports/optimization/`, `reports/figures/optimization/` | Sızıntı kontrollü iç deneyler, aday metrikleri ve 9 grafik |
| Akademik rapor (Bölüm 2, 3, 4, 8) | `reports/person1_report.md`, `.docx` | Kişi 1 bölümleri; birleştirme Kişi 2 ile ortak yapılır |
| Sözleşme ve model kartı | `docs/INTEGRATION_CONTRACT.md`, `docs/MODEL_CARD.md` | Girdi/çıktı şeması, aday profiller, sınırlamalar, güvenlik notları |

### Kişi 1'in dokunmadığı, Kişi 2'ye ait dosyalar

`src/log_reader.py`, `src/log_parser.py`, `src/log_simulator.py`, `src/stream_detector.py`,
`src/alert_manager.py`, `main.py`, `app.py`, `tests/test_log_parser.py`,
`tests/test_integration.py`, `sample_access.log`, `alerts.log` ve raporun 1, 5, 6, 7, 9.
bölümleri Kişi 2'nin sorumluluğundadır. Kişi 2'nin `feature/log-detection` dalına Kişi 1
müdahale etmez; Kişi 2 de `feature/ml-pipeline` dalındaki model/özellik dosyalarını değiştirmez.

---

## 2. Hızlı Başlangıç

Proje kökünde, sanal ortam etkin ve `requirements.txt` kurulu olmalıdır. Artefaktlar depoda
hazırdır; yeniden eğitim gerekmez.

```python
from src.predictor import BehavioralPredictor, Predictor

predictor = Predictor()  # varsayılan model dizini: models/

sonuc = predictor.predict(
    {
        "method": "GET",
        "url": "/tienda1/publico/anadir.jsp?cantidad=%27%3B+DROP+TABLE+usuarios",
    }
)
print(sonuc)
# {'anomaly_score': 0.6925356162286064,
#  'threshold': 0.5384403345598547,
#  'is_anomaly': True,
#  'label': 'anomaly',
#  'model_version': '1.0.0',
#  'profile': 'core-http-v1'}

normal = predictor.predict({"method": "GET", "url": "/tienda1/index.jsp"})
print(normal["anomaly_score"], normal["is_anomaly"], normal["label"])
# 0.5091855141404881 False normal
```

- `Predictor(model_dir=...)` yalnızca güvenilir yerel model dizinleri için kullanılmalıdır.
- Tahmin nesnesi bir kez yüklenmeli, akış boyunca yeniden kullanılmalıdır (`joblib.load`
  pahalıdır ve dosya her çağrıda okunmamalıdır).
- Birincil model normal trafikte düşük, şüpheli URL yapılarında yüksek skor üretir; ancak
  skor bir olasılık değildir ve eşik uyarı/triage amaçlıdır.

---

## 3. Girdi Sözleşmesi (`request-schema-v1`) — Kişi 2'nin Üretmesi Gerekenler

Her istek kaydı bir Python `Mapping` (örn. `dict`) olmalıdır. Bilinmeyen ek alanlar (örn.
`label`, `category`, `sample_id`) yok sayılır ve model özelliği olarak kullanılmaz.

| Alan | Zorunlu | Tip / kural | Kişi 2 için not |
|---|---|---|---|
| `method` | **Evet** | `str`, RFC 7230 token, büyük harfe çevrilir | Erişim logundaki HTTP metodu (`GET`, `POST`, ...). Eğitimde olmayan geçerli metotlar (`PUT` gibi) hata vermez, sıfır vektörle kodlanır. |
| `url` | **Evet** | `str`, boş olamaz, CR/LF/NUL içeremez | Ham (yüzde-kodlu) istek hedefi. Tercih edilen origin-form: `/yol?parametre=deger`. Absolute-form (`http://host:port/yol?...`) kabul edilir; şema/host/port çıkarımda atılır. Günlükteki `"GET /yol?a=1 HTTP/1.1"` satırından hedef kısmı alınır. |
| `status_code` | Hayır | `int` 100–599 veya rakam dizesi | Erişim loglarından alınabilir. Birincil model kullanmaz; davranışsal model kullanır. Bilinmiyorsa `None` bırakılmalı, uydurulmamalıdır. |
| `client_ip` | Hayır | Geçerli IPv4/IPv6 metni | Yalnızca pencere toplulaştırması ve uyarı bağlamı içindir; **model özelliği değildir**, hata mesajlarına yazılmaz. |
| `timestamp` | Hayır | ISO-8601 (saat dilimli) metin veya Unix saniye sayısı | Pencereleme ve uyarı bağlamı için; model özelliği değildir. Öneri: `2026-12-16T10:15:30+03:00`. |
| `request_rate` | Hayır | Sonlu sayı ≥ 0 | Aynı `client_ip` için **son 60 saniyelik kayan pencerede** gözlenen istek sayısı. Yalnızca davranışsal model kullanır. |
| `failed_request_ratio` | Hayır | Sonlu sayı ∈ [0, 1] | Aynı `client_ip` penceresindeki isteklerden durum kodu ≥ 400 olanların oranı. `status_code` bilinmiyorsa `None` bırakılmalıdır. Yalnızca davranışsal model kullanır. |
| `body`, `user_agent`, `request_length` | Hayır | Sözleşmedeki tipler | Kabul edilir/doğrulanır; v1 profillerinde **özellik değildir**. Ham gövde/UA loglara veya hata mesajlarına yazılmamalıdır. |

### 3.1 Kişi 2'nin akış toplulaştırması için beklentiler

Davranışsal modelin dizin tarama hassasiyeti iki pencere alanına dayanır. `stream_detector.py`
(veya eşdeğer akış bileşeni) her `client_ip` için kayan bir pencere (öneri: 60 saniye) tutmalı
ve her tahmin çağrısından önce kayda eklemelidir:

- `request_rate`: aynı istemcinin son 60 saniyelik penceredeki istek sayısı (istek / 60 sn).
- `failed_request_ratio`: aynı pencerede `status_code >= 400` olan isteklerin oranı.

Kurallar:

1. Zaman damgası ayrıştırılamıyorsa veya pencere için yeterli bilgi yoksa alanları `None`
   bırakın; yapay/rastgele değer üretmeyin. `BehavioralPredictor` eksik değerleri eğitim
   medyanıyla doldurur, ancak bu durumda davranışsal hassasiyet azalır.
2. Tekil istek modunda (ör. yalnızca tek bir satırı test ederken) bu alanları hiç eklemeyebilir
   veya `None` bırakabilirsiniz; birincil `Predictor` bu alanlara hiç ihtiyaç duymaz.
3. Pencere hesaplaması yalnızca çalışma zamanı akış bileşeninde yapılır; eğitim verisine (CSIC
   2010) sonradan IP/hız eklenmez veya uydurulmaz.
4. Farklı istemcilerin pencereleri birbirine karıştırılmamalıdır (`client_ip` anahtarı).

---

## 4. Çıktı Sözleşmesi (`prediction-result-v1`) ve Karar Kuralı

`Predictor.predict(request)` tek bir sözlük, `Predictor.predict_batch(requests)` aynı sırada
sözlük listesi döndürür (`predict_batch([])` → `[]`).

| Alan | Tip | Anlam |
|---|---|---|
| `anomaly_score` | `float` | `-IsolationForest.score_samples(X)`; büyük değer = daha anormal; **olasılık değildir**. |
| `threshold` | `float` | Artefaktta saklanan, doğrulama setinde kalibre edilmiş sabit eşik. |
| `is_anomaly` | `bool` | `anomaly_score > threshold` (kesin büyüktür; eşitlik normal sayılır). |
| `label` | `str` | `"anomaly"` veya `"normal"`. |
| `model_version` | `str` | Birincil: `"1.0.0"`; davranışsal: `"1.0.0-behavioral"`. |
| `profile` | `str` | `"core-http-v1"` veya `"behavioral-v1"`. |

`alert_manager` / `stream_detector` tarafında `is_anomaly` ve `label` doğrudan kullanılabilir.
Uyarı kaydı için önerilen bağlam alanları: `timestamp`, `client_ip`, `method`, `url`,
`status_code`, `anomaly_score`, `threshold`, `label`, `profile`, `model_version`. Uyarı
üretimi, biçimlendirme ve `alerts.log` yazımı Kişi 2'nin sorumluluğundadır; ham IP ve istek
gövdeleri yalnızca yetkili operasyonel günlükte tutulmalı, rapora ham haliyle yazılmamalıdır.

---

## 5. Hata Türleri ve Doğrulama Davranışı

| Durum | İstisna | Davranış |
|---|---|---|
| Eksik/geçersiz `method` veya `url`, geçersiz `status_code`, geçersiz `client_ip`, negatif `request_rate`/`request_length`, `[0,1]` dışı `failed_request_ratio`, yanlış tip | `InvalidRequestError` (`ValueError` alt sınıfı) | Türkçe mesaj; toplu çağrıda kaydın indeksini içerir; hata mesajına hassas içerik (gövde, ham IP, çerez) yazılmaz. |
| Eksik/bozuk artefakt, metadata uyuşmazlığı, SHA-256 tutarsızlığı, yanlış profil/şema, güvenilmeyen dosya | `ModelArtifactError` | Örnek: `python -c "from src.predictor import Predictor; Predictor()"` sonrası dosya bozulursa yükleme açık hata verir. |

Örnek doğrulama hatası:

```python
from src.predictor import InvalidRequestError, Predictor

predictor = Predictor()
try:
    predictor.predict({"method": "GET"})  # 'url' eksik
except InvalidRequestError as exc:
    print(exc)  # 'url' alanı zorunludur ve metin olmalıdır.
```

- `predict_batch` **atomiktir**: tüm kayıtlar önce doğrulanır, sonra tek seferde skorlanır ve
  girdi sırası korunur. Geçersiz bir kayıt varsa hiçbir kısmi sonuç döndürülmez.
- **Güvenilirlik:** artefaktlar `joblib` (pickle tabanlı) formatındadır. Yalnızca bu depodaki
  güvenilir yerel artefaktları yükleyin; kullanıcıdan/dışarıdan gelen dosyaları yüklemeyin.
  Her yüklemede metadata'daki SHA-256 doğrulanır.

---

## 6. Artefaktlar, Sürümler ve Doğrulanmış Metrikler

| | Birincil (`core-http-v1`) | Tamamlayıcı (`behavioral-v1`) |
|---|---|---|
| Artefakt | `models/isolation_forest.joblib` | `models/isolation_forest_behavioral.joblib` |
| Boyut | 3.242.373 bayt | 4.652.573 bayt |
| SHA-256 | `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29` | `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882` |
| Profil / model sürümü | `core-http-v1` / `1.0.0` | `behavioral-v1` / `1.0.0-behavioral` |
| Özellik şeması | `1.0` (15 özellik: `method` + 14 URL) | `1.0` (18 özellik: çekirdek + `status_code`, `request_rate`, `failed_request_ratio`) |
| Eğitim verisi | **Gerçek** CSIC 2010 (26.991 normal) | **Yalnızca sentetik** yerel simülasyon (1.500 normal) |
| Sabit eşik | 0,5384403345598547 | 0,5796683565499241 |
| Python sınıfı | `Predictor` | `BehavioralPredictor` |

### 6.1 Birincil model — gerçek CSIC 2010 dokunulmamış test sonuçları

N = 50.970 (36.000 normal + 14.970 anomali): TP 3.988, TN 34.904, FP 1.096, FN 10.982; kesinlik
0,7844, duyarlılık 0,2664, F1 0,3977, doğruluk 0,7630, FPR 0,0304, özgüllük 0,9696, dengeli
doğruluk 0,6180, ROC-AUC 0,7722, PR-AUC 0,6202. Ayrıntılı metot kırılımı (GET dışındaki POST/PUT
gövdeleri göremediği için POST/PUT tespiti 0'dır) ve duyarlılık analizleri
`docs/MODEL_CARD.md` §1.4 ve `reports/metrics/heldout_test_results.json` içindedir.

### 6.2 Tamamlayıcı davranışsal model — yalnızca sentetik sonuçlar

> **Bu sonuçlar gerçek CSIC 2010 verisi değildir; birincil model metrikleriyle
> karşılaştırılmaz ve tek bir skorda birleştirilmez.**

Sentetik doğrulama (N = 1.350): kesinlik 0,9707, duyarlılık 0,8100, F1 0,8831, FPR 0,0489,
ROC-AUC 0,9623, PR-AUC 0,9806. Sentetik senaryo değerlendirmesi (N = 1.250, 500 normal + 250
SQLi + 250 XSS + 250 dizin tarama): kesinlik 0,9509, duyarlılık 0,8000, F1 0,8689, FPR 0,0620,
ROC-AUC 0,9549; kategori tespit oranları SQLi 0,8120, XSS 0,5880, dizin tarama 1,0000, normal
FPR 0,0620.

### 6.3 Entegrasyonda iki modelin kullanımı

- Birincil karar için her zaman `Predictor` kullanılabilir; ek alan gerektirmez.
- `BehavioralPredictor` isteğe bağlı ikinci bir sinyaldir. Akış bileşeni `status_code`,
  `request_rate`, `failed_request_ratio` hesaplayabiliyorsa çağrılabilir. Dizin tarama tespiti
  bu alanlara duyarlıdır.
- İki modelin çıktısını tek bir birleşik skora toplamayın veya eşiklerini birbirine karıştırmayın;
  uyarıda `profile` alanıyla hangi modelin kararı olduğunu açıkça belirtin. Raporda gerçek
  CSIC metrikleri ile sentetik davranışsal metrikler ayrı tablolarda sunulmalıdır.

### 6.4 M11 deneysel adayları (opsiyonel, varsayılan değil)

M11 kapsamında iki aday profil değerlendirilmiştir. **Hiçbiri varsayılan yapılmamıştır;**
`Predictor()` hâlâ `core-http-v1` / `1.0.0` ve `0.5384403345598547` eşiğiyle çalışır. Adaylar
yalnızca `select_predictor(profile=...)`, `CoreHttpV2Predictor()` veya `ExtendedHttpPredictor()`
ile açıkça yüklenir.

| | `core-http-v2` | `extended-http-v1` |
|---|---|---|
| Artefakt | `models/isolation_forest_core_v2.joblib` | `models/isolation_forest_extended.joblib` |
| Sürüm / şema | `2.0.0-candidate` / `1.1` | `1.0.0-extended-candidate` / `1.1` |
| Erişim logu uyumu | Evet (gövde kullanmaz) | Hayır — `body` açıkça gerekir |
| Sınıf | `CoreHttpV2Predictor` | `ExtendedHttpPredictor` |
| Karar | Terfi için önerilmez | Yalnızca gövde sağlanabilen ortamlar için deneysel aday |

- **İç gruplanmış değerlendirme (N=12.887; yalnızca M10 geliştirme verisinden türetilen
  `m11-dev-grouped-v1`; seçim dışı ilk temiz ölçüm):** `extended-http-v1` P 0,7507 / R 0,5561 /
  F1 0,6389 / FPR 0,1143 / ROC-AUC 0,7022; `core-http-v2` P 0,6665 / R 0,3379 / F1 0,4485 /
  FPR 0,1046 / ROC-AUC 0,5521; temiz refit `core-http-v1` F1 0,4493 / FPR 0,1182. M10 temel
  satırı bu iç bölümde kontamine olduğundan yalnızca tarihsel referanstır.
- **Betimsel resmi test (N=50.970; dondurma sonrası, bağımsız doğrulama değil):**
  `extended-http-v1` P 0,7457 / R 0,5703 / F1 0,6463 / FPR 0,0809 / ROC-AUC 0,8258; POST
  duyarlılığı 0,5643, POST FPR 0,1828, PUT 7/238. M10 temel F1 0,3977'dir.
- **Araştırma hedefleri:** `extended-http-v1` beş hedefi yalnızca seçim için kullanılan
  doğrulamada sağlar (5/5; seçim iyimserliği); iç değerlendirmede ve betimsel resmi testte 0/5.
  Doğrulamada %5 FPR bütçesiyle kalibre edilen eşik iç değerlendirmede %11,43, resmi testte
  %8,09 FPR üretmiştir. %3 bütçesiyle iç FPR %3,19 ve F1 0,6052 olur.
- **Gövde kuralı:** `extended-http-v1` isteklerinde `body` açıkça verilmelidir; eksik/`null`
  `InvalidRequestError`, boş `""` geçerlidir. Ham gövde saklanmaz; yalnızca yapısal/istatistiksel
  özellikler türetilir. Standart Apache/Nginx loglarında gövde yoksa bu aday kullanılamaz.
- **Entegrasyon önerisi:** Varsayılan `Predictor` ile devam edin. Adayları yalnızca açık bir
  yapılandırma/insan kararıyla ve `profile`/`model_version` alanlarını uyarıya ekleyerek kullanın;
  aday metriklerini varsayılan M10 metrikleriyle veya sentetik `behavioral-v1` ile karıştırmayın.
  Ayrıntılı kanıt: `reports/optimization/M11_OPTIMIZATION_REPORT.md`.

---

## 7. Önerilen Entegrasyon Akışı (Kişi 2)

1. **Log okuma/ayrıştırma:** `log_reader.py` / `log_parser.py` Apache/Nginx erişim logunu
   okur; her satırdan `method`, `url` (origin-form veya absolute-form), varsa `status_code`,
   `timestamp`, `client_ip` üretir. Gövde/UA varsa sözleşmedeki tiplerde eklenir ama model
   özelliği olmadığı unutulmamalıdır.
2. **Pencere toplulaştırması:** `stream_detector.py` her istemci için 60 saniyelik kayan pencere
   tutar; `request_rate` ve `failed_request_ratio` hesaplayıp kayda ekler (`None` bırakmak
   serbesttir, uydurmak yasaktır).
3. **Tahmin:** `Predictor.predict` (ve gerekirse `BehavioralPredictor.predict`) çağrılır.
   Toplu işlemede `predict_batch` kullanılabilir; sıra korunur ve doğrulama atomiktir.
4. **Uyarı yönetimi:** `alert_manager.py` `is_anomaly == True` kayıtlarını zaman damgası,
   istemci bağlamı, `anomaly_score`, `threshold`, `label`, `profile` alanlarıyla konsola ve
   `alerts.log` dosyasına yazar. Uyarı biçimi ve dosya döndürme Kişi 2'ye aittir.
5. **CLI / panel:** `main.py` ve isteğe bağlı `app.py` bu bileşenleri kullanıcı dostu Türkçe
   çıktılarla sarmalar.

Örnek uçtan uca veri akışı (Kişi 2 kodu için yönlendirici, bu depoda uygulanmaz):

```text
sample_access.log → log_parser → request dict
    → stream_detector (pencere: request_rate, failed_request_ratio)
    → Predictor.predict(request)  [birincil, zorunlu]
    → (isteğe bağlı) BehavioralPredictor.predict(request)  [sentetik, yardımcı]
    → alert_manager → konsol + alerts.log
```

### 7.1 Sentetik fixture'larla okuma testi (isteğe bağlı)

`data/fixtures/scenario_eval.jsonl` (1.250 satır, SHA-256
`7da38c23a6375ddd1d3c0d29c5eae1fec1cbf1514087a0275eadb3696502c29d`) `method`, `url`,
`status_code`, `request_rate`, `failed_request_ratio`, `label`, `category`, `sample_id`
alanlarını içerir. `label`, `category`, `sample_id` sözleşme gereği tahmin sırasında yok
sayılır; dosya yalnızca **sentetik** entegrasyon/gösterim testi içindir, CSIC 2010 değildir ve
ağ erişimi gerektirmez. Okuma amaçlı kullanın; dosyayı değiştirmeyin.

---

## 8. Entegrasyon Testi Kontrol Listesi (Kişi 2)

Aşağıdaki kontroller `tests/test_integration.py` ve `tests/test_log_parser.py` içinde
kapsanmalıdır (testler ağ erişimi kullanmamalıdır):

- [ ] `Predictor()` varsayılan `models/` dizininden artefaktı yükler; `profile ==
      "core-http-v1"`, `model_version == "1.0.0"`, `threshold == 0.5384403345598547`.
- [ ] Normal örnek (`GET /tienda1/index.jsp`) `is_anomaly == False` / `label == "normal"`
      döndürür.
- [ ] Bilinen şüpheli URL örneği (`GET /tienda1/publico/anadir.jsp?cantidad=%27%3B+DROP+TABLE+usuarios`)
      `is_anomaly == True` / `label == "anomaly"` döndürür.
- [ ] `predict_batch` sırayı korur; `predict_batch([]) == []`; geçersiz kayıt içeren toplu
      çağrı `InvalidRequestError` yükseltir ve kayıt indeksini mesajda belirtir.
- [ ] Geçersiz girdiler (`url` eksik, geçersiz `status_code`, geçersiz `client_ip`, `[0,1]`
      dışı `failed_request_ratio`) Türkçe mesajla `InvalidRequestError` üretir; hata mesajında
      gövde/ham IP gibi hassas içerik bulunmaz.
- [ ] Bozuk veya değiştirilmiş kopya artefakt (geçici dizinde) `ModelArtifactError` üretir;
      depodaki gerçek artefakt dosyaları değiştirilmez.
- [ ] `BehavioralPredictor()` yüklenir (`profile == "behavioral-v1"`,
      `model_version == "1.0.0-behavioral"`, `threshold == 0.5796683565499241`); eksik
      `request_rate`/`failed_request_ratio` ile de çalışır (medyan doldurma).
- [ ] `log_parser` çıktısı zorunlu `method` ve `url` alanlarını doğru üretir; absolute-form URL
      ve yüzde-kodlu hedef bozulmadan kalır.
- [ ] `stream_detector` aynı istemci için 60 saniyelik pencerede `request_rate` ve
      `failed_request_ratio` değerlerini doğru hesaplar; farklı istemcileri karıştırmaz; pencere
      dışına çıkan istekleri düşürür; bilinmeyen durum kodunda oranı `None` bırakır.
- [ ] Uçtan uca akış (`sample_access.log` → parser → detector → Predictor → alert_manager)
      hatasız tamamlanır; `alerts.log` yalnızca anomali kararları için beklenen alanları içerir
      ve normalize edilmiş/kişisel veri açısından güvenli biçimdedir.

**M11 adayları için opsiyonel ek kontroller (varsayılan akışı değiştirmez):**

- [ ] `select_predictor(profile="core-http-v1")` varsayılan `Predictor` ile aynı sürüm/eşiği
      döndürür; `Predictor()` davranışı değişmemiştir.
- [ ] Aday kullanılacaksa `select_predictor(profile="core-http-v2")` /
      `select_predictor(profile="extended-http-v1")` doğru `profile`, `model_version` ve etkin
      `threshold` değerlerini döndürür.
- [ ] `extended-http-v1` için `body` eksik/`null` → `InvalidRequestError`; `body=""` kabul
      edilir; `body` sağlanamayan log satırlarında aday kullanılmaz.
- [ ] Aday kararları uyarıda `profile`/`model_version` ile ayırt edilir; varsayılan ve sentetik
      metriklerle tek birleşik skorda karıştırılmaz.

---

## 9. Bilinen Sınırlamalar ve İletişim Noktaları

- **Birincil model yalnızca metot + URL görür:** POST/PUT gövdesindeki saldırılar kaçırılır
  (CSIC testinde POST 0/5.754, PUT 0/238). Bu, sözleşmenin ve eğitim verisinin doğal sonucudur;
  entegrasyonda gövde/UA tabanlı ek kural motoru gerekirse Kişi 2'nin tasarım kararıdır ve ayrı
  bir katman olarak belgelenmelidir.
- **Eşik uyarı/triage amaçlıdır:** Üretim dağılımı değişirse yeniden kalibrasyon gerekir.
  `anomaly_score` olasılık değildir.
- **Davranışsal model sentetiktir:** Gerçek trafikte doğrulanmamıştır. Dizin tarama tespiti
  `request_rate` ve `failed_request_ratio` sağlandığında anlamlıdır; bu alanlar yoksa medyan
  doldurma yapılır ve hassasiyet düşer.
- **CSIC 2010'da kategori etiketi yoktur:** SQLi/XSS/dizin tarama kırılımı yalnızca sentetik
  senaryo içindir; raporda bu ayrım korunmalıdır.
- **M11 adayları deneyseldir:** `core-http-v2` POST sorununu çözmez; `extended-http-v1` gövde
  gerektirir ve eşik aktarımı zayıftır (doğrulama %5 FPR bütçesi → iç %11,43 / betimsel resmi
  test %8,09). Adaylar varsayılan değildir; terfi için insan incelemesi ve daha sıkı eşik
  bütçesiyle yeniden değerlendirme gerekir. Hiçbir bölümde normal PUT kaydı yoktur; PUT FPR
  ölçülemez. M11 resmi test sayıları betimseldir, bağımsız doğrulama değildir.
- **Sözleşme değişikliği:** `request-schema-v1` / `prediction-result-v1` üzerinde geriye
  uyumsuz değişiklik gerekirse (alan kaldırma/yeniden adlandırma, skor yönü, özellik sırası)
  Kişi 1 ile görüşülmeli ve yeni sözleşme sürümü açılmalıdır. Geriye uyumlu isteğe bağlı alan
  eklemek model özelliklerini değiştirmiyorsa v1 içinde kalabilir; M11 adayları bu nedenle
  geriye uyumlu opt-in profiller olarak eklenmiştir.
- **Rapor bölümleri:** Kişi 1 Bölüm 2, 3, 4, 8'i `reports/person1_report.*` olarak teslim
  etti. Kişi 2 Bölüm 1, 5, 6, 7, 9'u tamamlayıp nihai raporu birleştirir; birleştirmede Kişi
  1'in bölümlerindeki sayıları `reports/metrics/` ve `reports/figures/` ile tutarlı tutmalıdır.
  Güncel ilerleme ve CI kaydı: `PROJECT_STATUS.md`.
