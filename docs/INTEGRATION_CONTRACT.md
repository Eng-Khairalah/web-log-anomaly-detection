# Entegrasyon Sözleşmesi (Integration Contract) — v1

**Sözleşme sürümü:** `request-schema-v1`
**Özellik şeması sürümü:** `1.0`
**Birincil model sürümü:** `1.0.0` (profil: `core-http-v1`)
**Tamamlayıcı davranışsal model sürümü:** `1.0.0-behavioral` (profil: `behavioral-v1`)
**Durum:** v1 — Person 2 entegrasyonu için kararlı sözleşme (M1'de tanımlandı; M8'de gerçek
artefaktlarla doğrulandı, şema değişikliği yok)
**Son güncelleme:** 2026-12-16

Bu belge, Kişi 1'in (Veri ve Makine Öğrenmesi) ürettiği tahmin arayüzü ile Kişi 2'nin (Yazılım ve
Güvenlik Sistemi) log okuma / akış tespit / uyarı modülleri arasındaki **veri sözleşmesini** tanımlar.
Amaç, iki tarafın birbirinin iç implementasyonuna bağımlı olmadan bağımsız geliştirme yapabilmesidir.

> Bu sözleşme, gerçek CSIC 2010 veri setinin ve standart Apache/Nginx erişim loglarının gerçekten
> sağladığı alanlara dayanır. CSIC 2010'da **durum kodu, zaman damgası, istemci IP adresi, istek
> gövdesi ve istek hızı yoktur**; bu alanlar eğitimde uydurulmaz. Standart erişim loglarında da
> istek gövdesi ve tam başlık seti yoktur. Bu nedenle birincil model yalnızca `method` ve `url`
> alanlarından türetilen çekirdek özellikleri kullanır.

---

## 1. Girdi Şeması — HTTP İsteği Kaydı (`request-schema-v1`)

Her istek kaydı, JSON nesnesine eşlenebilen bir Python `Mapping`'tir (örn. `dict`).
Anahtarlar küçük harf snake_case'tir. Fazladan bilinmeyen anahtarlar (örn. değerlendirme
etiketleri `label`, `category`, `scenario_id`) **yok sayılır** ve hiçbir zaman model özelliği
olarak kullanılmaz.

| Alan | Zorunlu | Tip | Varsayılan / eksik davranışı | `core-http-v1` | `behavioral-v1` | Açıklama |
|---|---|---|---|---|---|---|
| `method` | **Evet** | `str` | Yok — eksik/boş/geçersizse `InvalidRequestError` | Kategorik özellik | Kategorik özellik | HTTP metodu (`GET`, `POST`, `PUT`, `DELETE`, ...). Küçük/büyük harf duyarsız; büyük harfe çevrilir. RFC 7230 token karakterlerine uymalıdır. Eğitimde görülmeyen metotlar (`PUT` gibi) `OneHotEncoder(handle_unknown="ignore")` ile sıfır vektör olarak kodlanır, hata vermez. |
| `url` | **Evet** | `str` | Yok — eksik/boş/geçersizse `InvalidRequestError` | 14 sayısal özellik | 14 sayısal özellik | İstek hedefi (request target). Tercih edilen biçim origin-form: `/yol?parametre=deger`. Absolute-form (`http://host:port/yol?...`) kabul edilir; özellik çıkarımında şema + host + port atılır, yalnızca `path` ve `query` kullanılır. Ham (yüzde-kodlu) URL verilmelidir; önceden decode edilmesi gerekmez. CR/LF/NUL içeremez. |
| `timestamp` | Hayır | `str` (ISO-8601, saat dilimli) veya `int`/`float` (Unix saniye) | `None` | Kullanılmaz | Kullanılmaz | Yalnızca uyarı/log bağlamı ve Kişi 2'nin pencereleme hesabı içindir. Önerilen biçim: `2026-12-16T10:15:30+03:00`. `None` kabul edilir. |
| `client_ip` | Hayır | `str` (IPv4/IPv6) | `None` | **Kullanılmaz** | **Kullanılmaz** | Yalnızca Kişi 2'nin IP başına pencere toplulaştırması ve uyarı bağlamı içindir. **Asla sayısal model özelliği değildir.** Verilirse `ipaddress.ip_address` ile doğrulanır. Ham IP raporlara/log dışına yazılmaz. |
| `status_code` | Hayır | `int` (100–599) veya rakam dizesi | `None` → NaN → eğitim medyanı ile doldurulur | Kullanılmaz | Sayısal özellik | HTTP yanıt durum kodu. CSIC 2010'da bulunmadığı için birincil modelde kullanılmaz. |
| `request_length` | Hayır | `int` ≥ 0 veya rakam dizesi | `None` | Kullanılmaz | Kullanılmaz | Biliniyorsa istek uzunluğu (bayt). Erişim loglarında genellikle yanıt boyutu (`%b`) bulunur; istek uzunluğu güvenilir biçimde yoktur. v1'de model özelliği değildir; ileri sürümler için saklanır. |
| `body` | Hayır | `str` veya `None` | `None` (boş kabul edilir) | **Kullanılmaz** | **Kullanılmaz** | İstek gövdesi. Standart erişim loglarında bulunmadığı ve CSIC ile eğitim-çıkarım parity'si korunması gerektiği için v1 profillerinde kullanılmaz. Sözleşme gereği kabul edilir ve doğrulanır (tip `str`/`None`). Gelecekteki gövde-farkındalıklı profil için ayrılmıştır. |
| `user_agent` | Hayır | `str` veya `None` | `None` | Kullanılmaz | Kullanılmaz | Kullanıcı aracısı. UA tabanlı ezber/yanlılığı önlemek için model özelliği değildir; yalnızca uyarı bağlamı içindir. |
| `request_rate` | Hayır | `float` ≥ 0 | `None` → NaN → eğitim medyanı ile doldurulur | Kullanılmaz | Sayısal özellik | Aynı `client_ip` için **son 60 saniyelik kayan pencerede** gözlenen istek sayısı (birim: istek / 60 sn). Kişi 2'nin `stream_detector` / `log_simulator` bileşeni hesaplar. Bu alan yoksa davranışsal model medyan ile doldurur; dizin tarama hassasiyeti için sağlanması önerilir. |
| `failed_request_ratio` | Hayır | `float` ∈ [0, 1] | `None` → NaN → eğitim medyanı ile doldurulur | Kullanılmaz | Sayısal özellik | Aynı `client_ip` penceresindeki isteklerden durum kodu ≥ 400 olanların oranı. `status_code` bilinmiyorsa `None` bırakılmalıdır; uydurulmamalıdır. |

### 1.1 Doğrulama kuralları ve hata davranışı

- `predict` / `predict_batch` çağrılarından önce her kayıt doğrulanır. İlk geçersiz kayıtta
  `InvalidRequestError` ( `ValueError` alt sınıfı ) yükseltilir; toplu çağrıda hata mesajı kayıt
  indeksini içerir (örn. `Kayıt #3: 'url' alanı zorunludur...`).
- `predict_batch([])` → `[]` döndürür.
- Toplu çağrı atomiktir: tüm kayıtlar önce doğrulanır, sonra tek seferde skorlanır; sıra korunur.
- Eksik/bozuk model artefaktı, sürüm uyuşmazlığı veya bozuk SHA-256 → `ModelArtifactError`.
- Yalnızca güvenilir yerel Joblib artefaktları yüklenir (`joblib.load` pickle tabanlıdır; güvenilmeyen
  dosyalar asla yüklenmemelidir). `Predictor(model_dir=...)` yalnızca güvenilen dizinler için kullanılır.
- Hata mesajları Türkçedir; hassas istek içerikleri (gövde, çerez, ham IP) hata mesajlarına yazılmaz.

### 1.2 URL ve zaman damgası kuralları

- `url` alanı, erişim logundaki istek satırının hedef kısmıdır: `"GET /tienda1/index.jsp?a=1 HTTP/1.1"`
  → `url="/tienda1/index.jsp?a=1"`.
- Absolute-form URL verilirse (`http://localhost:8080/tienda1/index.jsp?...`) şema, host ve port
  özellik çıkarımında yok sayılır; böylece eğitim (CSIC absolute-form) ile çalışma zamanı
  (origin-form) aynı özellikleri üretir.
- URL yüzde-kodlaması çözülmeden verilir. Özellik çıkarıcı hem ham kodlu (`%27`) hem de decode
  edilmiş (`'`) karakter istatistiklerini ayrı ayrı hesaplar. Decode işlemi UTF-8, geçersiz
  dizilerde `errors="replace"` ile yapılır (CSIC'deki Latin-1 baytları `%F1` gibi diziler
  bozulmadan tek karakter olarak sayılır).
- `timestamp` için önerilen biçim ISO-8601 + saat dilimi ofsetidir (`+03:00` veya `Z`). Unix epoch
  sayıları da kabul edilir. v1 modeli zaman damgasını özellik olarak kullanmaz.
- `request_length` **istek** uzunluğudur; erişim logundaki yanıt boyutuyla karıştırılmamalıdır.

### 1.3 IP tabanlı toplulaştırma beklentisi (Kişi 2 sorumluluğu)

Kişi 2, akış tabanlı tespitte her `client_ip` için kayan bir pencere (öneri: 60 saniye) tutar ve
her istek kaydına o anki pencere durumunu `request_rate` (pencere içi istek sayısı) ve
`failed_request_ratio` (pencere içi 4xx/5xx oranı) olarak ekler. Bu hesaplama **yalnızca Kişi 2'nin
gerçek zamanlı akış bileşeninde** yapılır; eğitim verisine uydurma IP/rate değerleri eklenmez.
Tekil istek modunda (`request_rate`/`failed_request_ratio` yoksa) davranışsal model eksik değerleri
eğitim medyanıyla doldurur; birincil model bu alanlara hiç ihtiyaç duymaz.

---

## 2. Çıktı Şeması — Tahmin Sonucu (`prediction-result-v1`)

`predict(request)` tek bir sözlük, `predict_batch(requests)` aynı sırada sözlük listesi döndürür.
Aşağıdaki örnek, `models/isolation_forest.joblib` (`core-http-v1`, `1.0.0`) ile şüpheli bir URL
için üretilmiş gerçek bir çıktıdır:

```json
{
  "anomaly_score": 0.6925356162286064,
  "threshold": 0.5384403345598547,
  "is_anomaly": true,
  "label": "anomaly",
  "model_version": "1.0.0",
  "profile": "core-http-v1"
}
```

| Alan | Tip | Anlam |
|---|---|---|
| `anomaly_score` | `float` | `-IsolationForest.score_samples(X)`; Liu ve ark. (2008) anomali skoru yönelimiyle **büyük değer = daha anormal**. Teorik aralık (0, 1]; olasılık **değildir**. |
| `threshold` | `float` | Doğrulama setinde kalibre edilmiş karar eşiği. Artefaktta saklanır. |
| `is_anomaly` | `bool` | `anomaly_score > threshold` (kesin büyüktür; eşitlik normal sayılır). |
| `label` | `str` | `"anomaly"` veya `"normal"`. |
| `model_version` | `str` | Birincil model: `"1.0.0"`; davranışsal model: `"1.0.0-behavioral"`. |
| `profile` | `str` | `"core-http-v1"` veya `"behavioral-v1"`. |

**Skor yönü ve karar fonksiyonu ilişkisi:** scikit-learn'de
`decision_function(X) = score_samples(X) - offset_`. Dolayısıyla
`decision_function = threshold - anomaly_score` olur ve `is_anomaly` koşulu
`decision_function < 0` ile eşdeğerdir. `contamination` parametresi ağaç yapısını değil yalnızca
`offset_` değerini (dolayısıyla eşiği) etkiler; bu projede eşik doğrulama setinden ayrıca kalibre
edilir ve artefaktta açıkça saklanır.

---

## 3. Python Arayüzü

```python
from src.predictor import Predictor, BehavioralPredictor

predictor = Predictor()  # varsayılan: models/isolation_forest.joblib
result = predictor.predict(
    {
        "method": "GET",
        "url": "/tienda1/publico/anadir.jsp?id=3&nombre=Vino+Rioja&precio=100",
        "status_code": 200,  # isteğe bağlı; birincil model kullanmaz
        "client_ip": "10.0.0.5",  # isteğe bağlı; model özelliği değildir
        "timestamp": "2026-12-16T10:15:30+03:00",
    }
)

results = predictor.predict_batch([request_1, request_2, ...])

# Tamamlayıcı, yalnızca sentetik veriyle eğitilmiş davranışsal model (isteğe bağlı):
behavioral = BehavioralPredictor()  # models/isolation_forest_behavioral.joblib
scan_result = behavioral.predict(
    {
        "method": "GET",
        "url": "/admin/login",
        "status_code": 404,
        "client_ip": "10.0.0.9",
        "request_rate": 85.0,
        "failed_request_ratio": 0.94,
    }
)
```

### 3.1 Çalıştırılabilir örnekler

```python
# Tekil tahmin
from src.predictor import Predictor

p = Predictor()
print(
    p.predict(
        {"method": "GET", "url": "/tienda1/publico/anadir.jsp?cantidad=%27%3B+DROP+TABLE+usuarios"}
    )
)
# -> {'anomaly_score': ..., 'threshold': ..., 'is_anomaly': True, 'label': 'anomaly', ...}

# Toplu tahmin (liste sırası korunur)
batch = [
    {"method": "GET", "url": "/tienda1/index.jsp"},
    {"method": "POST", "url": "/tienda1/publico/autenticar.jsp"},
]
for item, out in zip(batch, p.predict_batch(batch)):
    print(item["url"], out["label"], round(out["anomaly_score"], 4))
```

`predictor.predict` bir sözlük döndürdüğü için `result["is_anomaly"]`, `result["anomaly_score"]`,
`result["label"]` alanları Kişi 2'nin `stream_detector.py` ve `alert_manager.py` modülleri
tarafından doğrudan kullanılabilir. Uyarı kaydı için önerilen alanlar: `timestamp`, `client_ip`,
`method`, `url`, `status_code`, `anomaly_score`, `threshold`, `label`. (Uyarı üretimi Kişi 2'nin
sorumluluğundadır; bu sözleşme yalnızca tahmin çıktısını tanımlar.)

---

## 4. Özellik Şeması

### 4.1 `core-http-v1` (birincil, CSIC 2010 ile eğitilir)

Sıralı sütunlar (`CORE_FEATURE_COLUMNS`):

| # | Özellik | Tip | Tanım |
|---|---|---|---|
| 1 | `method` | kategorik | Büyük harfli HTTP metodu |
| 2 | `url_length` | sayısal | Normalize edilmiş hedefin (`path[?query]`) ham uzunluğu (karakter) |
| 3 | `path_length` | sayısal | Yol (`path`) uzunluğu |
| 4 | `query_length` | sayısal | Sorgu dizesi (`query`) uzunluğu; yoksa 0 |
| 5 | `path_segment_count` | sayısal | Boş olmayan yol parçalarının sayısı (`/a/b` → 2) |
| 6 | `max_path_segment_length` | sayısal | En uzun yol parçasının uzunluğu |
| 7 | `query_param_count` | sayısal | `&` ile ayrılmış boş olmayan parametre sayısı |
| 8 | `max_param_value_length` | sayısal | En uzun parametre değerinin decode edilmiş karakter uzunluğu |
| 9 | `encoded_char_count` | sayısal | Ham hedefteki `%XX` (iki onaltılık basamak) dizisi sayısı |
| 10 | `encoded_char_ratio` | sayısal | `encoded_char_count / url_length` (url_length 0 ise 0.0) |
| 11 | `special_char_count` | sayısal | Decode edilmiş hedefte `' " < > ( ) ; { } [ ] | \ ^ $ \`` kümesindeki karakter sayısı |
| 12 | `special_char_ratio` | sayısal | `special_char_count / len(decoded_url)` (boşsa 0.0) |
| 13 | `digit_count` | sayısal | Decode edilmiş hedefteki rakam sayısı |
| 14 | `digit_ratio` | sayısal | `digit_count / len(decoded_url)` (boşsa 0.0) |
| 15 | `unique_char_count` | sayısal | Decode edilmiş hedefteki farklı karakter sayısı |

Not: Özel karakter kümesi saldırı imzası değil, genel noktalama kompozisyonudur; anahtar kelime
(`UNION`, `SELECT`, `script` vb.) sayımı yapılmaz.

### 4.2 `behavioral-v1` (tamamlayıcı, yalnızca sentetik yerel simülasyon)

Sıralı sütunlar (`BEHAVIORAL_FEATURE_COLUMNS`):
`method` + 14 çekirdek sayısal özellik + `status_code`, `request_rate`, `failed_request_ratio`.

Bu profil yalnızca `src/behavioral_data.py` tarafından üretilen, etiketli ve tamamen sentetik
yerel simülasyon verisiyle eğitilir. Gerçek CSIC 2010 sonuçlarıyla **karıştırılmaz**. Dizin tarama
gibi zamansal/IP-davranışsal saldırıların tespiti için ayrı bir artefakt
(`models/isolation_forest_behavioral.joblib`) olarak sunulur.

### 4.3 Ön işleme

- Kategorik `method`: `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` — eğitimde
  görülmeyen metotlar (`PUT`, `DELETE`, ...) sıfır vektörle kodlanır.
- Sayısal özellikler: `SimpleImputer(strategy="median", keep_empty_features=True)` (davranışsal
  profilde eksik `status_code`/`request_rate`/`failed_request_ratio` için; çekirdek sayısal
  özellikler her zaman hesaplanır, NaN üretilmez). Ölçeklendirme yapılmaz; Isolation Forest
  ağaç tabanlı ve monoton ölçek dönüşümlerine duyarsızdır (bkz. `docs/MODEL_CARD.md`).
- Ön işleme yalnızca eğitim verisiyle fit edilir; modelle birlikte aynı artefaktta saklanır.

---

## 5. Sürümleme ve uyumluluk

- Sözleşmede geriye uyumsuz değişiklik (alan kaldırma/yeniden adlandırma, skor yönü değişimi,
  özellik sırası değişimi) → yeni sözleşme sürümü (`request-schema-v2`) ve yeni model sürümü.
- Yeni isteğe bağlı alan eklemek geriye uyumludur; ancak model özelliklerini değiştiriyorsa yeni
  profil adı (`core-http-v2`) ve yeni artefakt gerektirir.
- Artefakt, `profile`, `feature_schema_version`, `model_version`, `threshold` ve özellik listesini
  taşır; `Predictor` yükleme sırasında metadata ile tutarlılığı doğrular.
- Sözleşme değişiklikleri `PROJECT_STATUS.md` ve bu belgenin "Son güncelleme" satırına işlenir.
