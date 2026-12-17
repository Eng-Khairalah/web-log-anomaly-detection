# Entegrasyon Sözleşmesi (Integration Contract) — v1

**Sözleşme sürümü:** `request-schema-v1` (değişmedi; M11 eklemeleri geriye uyumludur)
**Özellik şeması sürümü:** `1.0` (`core-http-v1`, `behavioral-v1`); M11 opt-in adayları `1.1`
(`core-http-v2`, `extended-http-v1`)
**Birincil (varsayılan) model sürümü:** `1.0.0` (profil: `core-http-v1`)
**Tamamlayıcı davranışsal model sürümü:** `1.0.0-behavioral` (profil: `behavioral-v1`)
**M11 deneysel adayları (varsayılan DEĞİL):** `core-http-v2` / `2.0.0-candidate`;
`extended-http-v1` / `1.0.0-extended-candidate`
**Durum:** v1 — Person 2 entegrasyonu için kararlı sözleşme (M1'de tanımlandı; M8'de gerçek
artefaktlarla doğrulandı; M11'de yalnızca geriye uyumlu opt-in aday profiller eklendi, mevcut
alanlar/çıktılar değişmedi)
**Son güncelleme:** 2026-12-16 (M11 — geriye uyumlu aday profiller ve `select_predictor`)

Bu belge, Kişi 1'in (Veri ve Makine Öğrenmesi) ürettiği tahmin arayüzü ile Kişi 2'nin (Yazılım ve
Güvenlik Sistemi) log okuma / akış tespit / uyarı modülleri arasındaki **veri sözleşmesini** tanımlar.
Amaç, iki tarafın birbirinin iç implementasyonuna bağımlı olmadan bağımsız geliştirme yapabilmesidir.

> Bu sözleşme, gerçek CSIC 2010 veri setinin ve standart Apache/Nginx erişim loglarının gerçekten
> sağladığı alanlara dayanır. CSIC 2010'da **durum kodu, zaman damgası, istemci IP adresi, istek
> gövdesi ve istek hızı yoktur**; bu alanlar eğitimde uydurulmaz. Standart erişim loglarında da
> istek gövdesi ve tam başlık seti yoktur. Bu nedenle birincil model yalnızca `method` ve `url`
> alanlarından türetilen çekirdek özellikleri kullanır. M11 adayı `extended-http-v1` gövde
> içerebilen ortamlar için açıkça sağlanan `body` alanını kullanır (`docs/MODEL_CARD.md` §3);
> varsayılan `Predictor` ve `behavioral-v1` davranışı değişmemiştir.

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

**M11 opt-in aday profillerinde alan kullanımı (varsayılan değildir):**

| Alan | `core-http-v2` | `extended-http-v1` |
|---|---|---|
| `method` | Kategorik özellik | Kategorik özellik |
| `url` | `core-http-v1` 14 sayısal + 3 yeni URL/sorgu özelliği | `core-http-v2` 17 sayısal + 2 sorgu özelliği |
| `body` | Kullanılmaz (isteğe bağlı, `None`/`str`) | **Zorunlu açık `str`**. Eksik veya `null` → `InvalidRequestError`; boş metin `""` geçerlidir; metin dışı tip reddedilir. Yalnızca yapısal/istatistiksel sayısal özellikler türetilir; ham gövde saklanmaz. |
| `status_code`, `request_rate`, `failed_request_ratio` | Kullanılmaz | Kullanılmaz |
| `timestamp`, `client_ip`, `request_length`, `user_agent` | Kullanılmaz (bağlam/doğrulama) | Kullanılmaz (bağlam/doğrulama) |

`extended-http-v1` gövde gerektirdiği için standart Apache/Nginx erişim loglarıyla doğrudan
kullanılamaz; bu ortamlarda varsayılan `Predictor` (`core-http-v1`) kullanılmalıdır. Adayların
seçimi `select_predictor(profile=...)` ile açıkça yapılır (§3.2); `Predictor()` varsayılanı
değişmemiştir.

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
- `ExtendedHttpPredictor` / `extended-http-v1` çağrılarında `body` eksik, `null` veya metin
  dışıysa `InvalidRequestError` yükseltilir; boş dize `""` geçerlidir. Bu kural yalnızca
  `extended-http-v1` içindir; diğer profillerde `body` isteğe bağlıdır ve hiçbir profilde
  (`extended-http-v1` dışında) model özelliği değildir.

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
| `threshold` | `float` | O istek için geçerli, doğrulama setinde kalibre edilmiş karar eşiği. Varsayılan `core-http-v1` ve `behavioral-v1` tek global eşik kullanır. M11 adayları `method_aware` şemadaysa `GET`/`POST` için metoda özel eşik, `PUT`/bilinmeyen metotlar için global eşik uygular ve sonuçta bu etkin eşik döndürülür. Artefaktta saklanır. |
| `is_anomaly` | `bool` | `anomaly_score > threshold` (kesin büyüktür; eşitlik normal sayılır). |
| `label` | `str` | `"anomaly"` veya `"normal"`. |
| `model_version` | `str` | Varsayılan: `"1.0.0"`; davranışsal: `"1.0.0-behavioral"`; adaylar: `"2.0.0-candidate"` (`core-http-v2`), `"1.0.0-extended-candidate"` (`extended-http-v1`). |
| `profile` | `str` | `"core-http-v1"`, `"behavioral-v1"`, `"core-http-v2"` veya `"extended-http-v1"`. |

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

### 3.2 M11 adaylarının açık seçimi (opsiyonel, varsayılan değil)

`Predictor()` varsayılanı değişmemiştir. Adaylar yalnızca açık seçimle yüklenir:

```python
from src.predictor import ExtendedHttpPredictor, select_predictor

# Erişim logu uyumlu aday (gövde kullanmaz):
core_v2 = select_predictor(profile="core-http-v2")
core_v2.predict({"method": "GET", "url": "/tienda1/index.jsp"})
# -> anomaly_score 0.4888591571596626; threshold 0.5299868401533097;
#    is_anomaly False; model_version "2.0.0-candidate"; profile "core-http-v2"

# Gövde gerektiren aday: body açıkça verilmelidir ("" geçerli):
extended = ExtendedHttpPredictor()  # select_predictor(profile="extended-http-v1") eşdeğeri
extended.predict({"method": "GET", "url": "/tienda1/index.jsp", "body": ""})
# -> anomaly_score 0.49663642792460144; threshold 0.5063294797404153;
#    is_anomaly False; model_version "1.0.0-extended-candidate"; profile "extended-http-v1"

# Toplu tahminde de aynı doğrulama/atomiklik/sıra kuralları geçerlidir.
```

`select_predictor(profile=...)` desteklenen profiller: `"core-http-v1"` (`Predictor`),
`"core-http-v2"` (`CoreHttpV2Predictor`), `"extended-http-v1"` (`ExtendedHttpPredictor`) ve
`"behavioral-v1"` (`BehavioralPredictor`). Bilinmeyen profil açık hata verir. Adaylar deneyseldir;
`extended-http-v1` yalnızca gövde sağlanabilen ortamlarda ve insan incelemesiyle kullanılmalıdır.
M11 adaylarının ölçülen performansı ve sınırlamaları `docs/MODEL_CARD.md` §3 ve
`reports/optimization/M11_OPTIMIZATION_REPORT.md` içindedir.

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

### 4.3 M11 aday profilleri (şema `1.1`, opt-in)

Bu profiller **deneysel adaydır**; varsayılan `Predictor` ve M10 sözleşmesi değişmemiştir.
Eski profiller (`core-http-v1`, `behavioral-v1`) `1.0` şemasında kalır.

**`core-http-v2`** (`CORE_V2_FEATURE_COLUMNS`, 18 sütun: `method` + 17 sayısal): `core-http-v1`
sütunları + `query_encoded_ratio`, `query_special_char_ratio`, `url_letter_ratio`.

| # | Yeni özellik | Tanım |
|---|---|---|
| 16 | `query_encoded_ratio` | Ham sorgudaki `%XX` dizisi sayısı / `query_length` (sorgu yoksa 0,0) |
| 17 | `query_special_char_ratio` | Decode edilmiş sorgudaki özel karakter sayısı / decode edilmiş sorgu uzunluğu (boşsa 0,0) |
| 18 | `url_letter_ratio` | Decode edilmiş hedefteki alfabetik karakter sayısı / hedef uzunluğu (boşsa 0,0) |

**`extended-http-v1`** (`EXTENDED_FEATURE_COLUMNS`, 24 sütun: `method` + 23 sayısal):
`core-http-v2` sütunları + `query_entropy`, `query_param_value_length_mean`,
`body_encoded_ratio`, `body_special_char_ratio`, `body_non_alnum_ratio_ns`, `body_length`.

| # | Yeni özellik | Tanım |
|---|---|---|
| 18 | `query_entropy` | Decode edilmiş sorgunun karakter dağılımının Shannon entropisi (bit/karakter; boşsa 0,0) |
| 19 | `query_param_value_length_mean` | Boş olmayan ham parametrelerde decode edilmiş değer uzunluklarının ortalaması (parametre yoksa 0,0) |
| 20 | `url_letter_ratio` | `core-http-v2` ile aynı tanım (decode edilmiş hedefteki alfabetik karakter oranı) |
| 21 | `body_encoded_ratio` | Ham gövdedeki `%XX` dizisi sayısı / `body_length` (boşsa 0,0) |
| 22 | `body_special_char_ratio` | Decode edilmiş gövdedeki özel karakter sayısı / decode edilmiş gövde uzunluğu (boşsa 0,0) |
| 23 | `body_non_alnum_ratio_ns` | Form-decode (`unquote_plus`) edilmiş gövdede alfanümerik ve boşluk olmayan karakter sayısı / aynı metnin uzunluğu (boşsa 0,0) |
| 24 | `body_length` | Ham gövde metninin karakter uzunluğu |

- `extended-http-v1` için `body` **açıkça sağlanmalıdır** (bkz. §1 ve §1.1). Gövde özellikleri
  yalnızca yapısal/istatistikseldir; anahtar kelime, imza veya kural listesi yoktur. Ham gövde
  artefakta, çıktıya veya hata mesajına yazılmaz.
- `core-http-v2` ve `extended-http-v1` `status_code`, `request_rate`, `failed_request_ratio`
  kullanmaz; bu alanlar yalnızca `behavioral-v1` içindir.
- Adayların seçimi ve değerlendirmesi yalnızca `m11-dev-grouped-v1` doğrulamasında yapılmıştır;
  resmi test betimseldir. Ayrıntı: `docs/MODEL_CARD.md` §3.

### 4.4 Ön işleme

- Kategorik `method`: `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` — eğitimde
  görülmeyen metotlar (`PUT`, `DELETE`, ...) sıfır vektörle kodlanır.
- Sayısal özellikler: `SimpleImputer(strategy="median", keep_empty_features=True)` (davranışsal
  profilde eksik `status_code`/`request_rate`/`failed_request_ratio` için; çekirdek sayısal
  özellikler her zaman hesaplanır, NaN üretilmez). Ölçeklendirme yapılmaz; Isolation Forest
  ağaç tabanlı ve monoton ölçek dönüşümlerine duyarsızdır (bkz. `docs/MODEL_CARD.md`).
- Ön işleme yalnızca eğitim verisiyle fit edilir; modelle birlikte aynı artefaktta saklanır.

### 4.5 M11 metot bazlı eşik düzeni (yalnızca adaylar)

- `core-http-v1` ve `behavioral-v1` tek bir global eşik kullanır; bu davranış değişmemiştir.
- M11 adaylarında artefakt/metadata `threshold_scheme` (`"method_aware"`), global `threshold`
  ve `method_thresholds` (yalnızca `GET`/`POST`) taşır. Metot bazlı eşik yalnızca doğrulamada
  en az 100 normal ve 50 anomali desteği olan `GET`/`POST` için kalibre edilir ve doğrulama
  F1'i global eşikten kesin yüksekse ve doğrulama FPR'ı bütçeyi aşmıyorsa seçilir; `PUT` ve
  bilinmeyen metotlar global eşiğe düşer.
- `prediction-result-v1` içindeki `threshold`, o istek için uygulanan **etkin** eşiktir (metoda
  özel eşik varsa o, yoksa global eşik). Karar her zaman kesin `anomaly_score > threshold`'dur.
- Eşikler yalnızca doğrulamada kalibre edilir; gruplanmış iç değerlendirmeye taşınması garanti
  değildir (`extended-http-v1` doğrulama %5 FPR bütçesi iç değerlendirmede %11,43, betimsel
  resmi testte %8,09 FPR üretmiştir; ayrıntı `reports/optimization/M11_OPTIMIZATION_REPORT.md`).
- Hiçbir değerlendirme bölümünde normal `PUT` kaydı yoktur; `PUT` için FPR ölçülemez.

---

## 5. Sürümleme ve uyumluluk

- Sözleşmede geriye uyumsuz değişiklik (alan kaldırma/yeniden adlandırma, skor yönü değişimi,
  özellik sırası değişimi) → yeni sözleşme sürümü (`request-schema-v2`) ve yeni model sürümü.
- Yeni isteğe bağlı alan eklemek geriye uyumludur; ancak model özelliklerini değiştiriyorsa yeni
  profil adı (`core-http-v2`) ve yeni artefakt gerektirir.
- **M11 (geriye uyumlu, sözleşme v1):** `core-http-v2` ve `extended-http-v1` yeni opt-in profil
  adlarıdır ve `feature_schema_version="1.1"` taşır; mevcut `request-schema-v1` alanları,
  `prediction-result-v1` alanları/tipleri, skor yönü, karar kuralı ve varsayılan `Predictor`
  değişmemiştir. `extended-http-v1` için `body` zorunluluğu yalnızca bu profilin kendi kuralıdır;
  diğer profillerde `body` isteğe bağlı ve model özelliği değildir. Adaylar varsayılan
  yapılmadığından M10 tüketicileri için kırıcı değişiklik yoktur.
- Artefakt, `profile`, `feature_schema_version`, `model_version`, `threshold` ve özellik listesini
  taşır; `Predictor` / aday tahmincileri yükleme sırasında metadata ile tutarlılığı doğrular.
- Sözleşme değişiklikleri `PROJECT_STATUS.md` ve bu belgenin "Son güncelleme" satırına işlenir.
