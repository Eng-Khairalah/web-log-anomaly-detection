# Model Kartı (Model Card) — HTTP Anomali Tespiti Modelleri

**Proje:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
**Ders:** Yazılım Güvenliği — Dönem Projesi
**Sorumlu:** Kişi 1 (Veri ve Makine Öğrenmesi)
**Son güncelleme:** 2026-12-16 (M11 — deneysel aday profilleri ve aday artefaktlar eklendi; varsayılan model değişmedi)
**İlgili belgeler:** `docs/INTEGRATION_CONTRACT.md`, `docs/DATASET.md`, `reports/person1_report.md`,
`reports/optimization/M11_OPTIMIZATION_REPORT.md`

Bu model kartı iki varsayılan/tamamlayıcı modeli ve M11 deneysel adaylarını belgeler.
**Farklı veri kaynaklarına veya protokollere ait metrikler asla tek bir performans skorunda
birleştirilmez.** `core-http-v1`, `core-http-v2` ve `extended-http-v1` gerçek CSIC 2010 verisiyle
ilgilidir; `behavioral-v1` yalnızca sentetik yerel simülasyona aittir. `core-http-v2` ve
`extended-http-v1` deneysel adaylardır; varsayılan `Predictor` değişmemiştir (bkz. §3).

| | Birincil model (çekirdek) | Tamamlayıcı model (davranışsal) |
|---|---|---|
| Artefakt | `models/isolation_forest.joblib` | `models/isolation_forest_behavioral.joblib` |
| Metadata | `models/model_metadata.json` | `models/model_metadata_behavioral.json` |
| Profil | `core-http-v1` | `behavioral-v1` |
| Model sürümü | `1.0.0` | `1.0.0-behavioral` |
| Özellik şeması | `1.0` | `1.0` |
| Eğitim verisi | **Gerçek** CSIC 2010 normal eğitim kayıtları (26.991) | **Yalnızca sentetik** yerel simülasyon normal kayıtları (1.500) |
| Kullanım | Standart erişim loglarından çıkarılabilen birincil tespit | İsteğe bağlı, davranışsal/zamansal dizin tarama sinyalleri |
| Arayüz | `src.predictor.Predictor` | `src.predictor.BehavioralPredictor` |

---

## 1. Birincil Model — `core-http-v1` (`1.0.0`)

### 1.1 Amaç ve kullanım kapsamı

- **Amaç:** HTTP erişim kayıtlarında (`method`, `url`) normal trafikten sapan istekleri, yalnızca
  normal trafikle eğitilmiş denetimsiz bir Isolation Forest modeliyle skorlamak ve doğrulama
  setinde kalibre edilmiş sabit bir eşikle işaretlemek.
- **Uygun kullanım:** Apache/Nginx erişim logları veya `request-schema-v1` biçimine dönüştürülmüş
  HTTP istek kayıtları üzerinde ikincil bir uyarı/triage sinyali; ders projesi kapsamında
  kontrollü ve çevrimdışı değerlendirme.
- **Uygun olmayan kullanım:** Tek başına otomatik engelleme (WAF yerine geçmez), gövde/oturum
  gerektiren saldırıların tek tespit katmanı olarak kullanılması, olasılık/kalibre edilmiş risk
  skoru olarak yorumlanması, farklı trafik dağılımlarında yeniden kalibrasyon yapılmadan
  kullanılması.

### 1.2 Girdiler ve ön işleme

- **Zorunlu alanlar:** `method` (HTTP metodu) ve `url` (ham, yüzde-kodlu istek hedefi).
  Absolute-form URL'ler özellik çıkarımında origin-form'a indirgenir.
- **Kullanılmayan alanlar:** `status_code`, `timestamp`, `client_ip`, `request_length`, `body`,
  `user_agent`, `request_rate`, `failed_request_ratio` sözleşme gereği kabul edilir/doğrulanır
  ancak bu modelde **özellik değildir**. CSIC 2010'da bulunmayan alanlar eğitimde uydurulmaz.
- **15 özellik (sıralı):** `method` (kategorik) + 14 sayısal URL istatistiği:
  `url_length`, `path_length`, `query_length`, `path_segment_count`,
  `max_path_segment_length`, `query_param_count`, `max_param_value_length`,
  `encoded_char_count`, `encoded_char_ratio`, `special_char_count`, `special_char_ratio`,
  `digit_count`, `digit_ratio`, `unique_char_count`.
- **Ön işleme:** `OneHotEncoder(handle_unknown="ignore")` + `SimpleImputer(strategy="median")`;
  sayısal ölçeklendirme yok. Ön işleme yalnızca eğitim verisinde fit edilir ve artefakttaki
  `Pipeline(preprocessor, IsolationForest)` içinde saklanır. `StandardScaler` deneyinde skorların
  birebir aynı kaldığı (maksimum mutlak fark 0,0) doğrulanmıştır.

### 1.3 Eğitim, seçim ve eşik kalibrasyonu

- **Veri:** HTTP Dataset CSIC 2010 (Torrano-Giménez ve ark., 2010); resmi Wayback arşivlerinden
  indirilen üç dosya SHA-256 ile doğrulanmıştır. Toplam 97.065 kayıt (72.000 normal, 25.065
  anomali), 34.593 benzersiz model parmak izi, ham birebir kopya 0, geçersiz kayıt 0.
- **Bölümleme (seed 42, grup bazlı):** Eğitim 26.991 normal; doğrulama 9.009 normal + 10.095
  anomali (19.104); dokunulmamış test 36.000 normal + 14.970 anomali (50.970). Test bölümleri
  eğitim, hiperparametre seçimi ve eşik kalibrasyonunda **kullanılmamıştır**.
- **Aday ızgarası:** 36 aday (`n_estimators` 100/200/300 × `max_samples` auto/0.5/0.75/1.0 ×
  `max_features` 0.5/0.75/1.0); seçim ölçütü doğrulama PR-AUC (eşitlikte ROC-AUC).
- **Seçilen aday (6 numaralı aday):** `n_estimators=100`, `max_samples=0.75`,
  `max_features=0.5`, `contamination="auto"`, `bootstrap=false`, `random_state=42`.
- **Eşik politikası:** `maximize_validation_f1_subject_to_fpr_budget` (hedef FPR ≤ 0,05; 3.282
  aday eşik değerlendirildi). Seçilen eşik **0,5384403345598547**'dir. Karar kuralı:
  `is_anomaly = anomaly_score > threshold` (kesin büyüktür).
- **Skor tanımı:** `anomaly_score = -IsolationForest.score_samples(X)`; **büyük değer daha
  anormaldir**; skor bir olasılık değildir. `contamination` yalnızca `offset_`/eşik anlamını
  taşır; skorları değiştirmediği (maksimum fark 0,0) doğrulanmıştır.

### 1.4 Değerlendirme sonuçları (gerçek CSIC 2010 verisi)

Pozitif sınıf = anomali. Kesinlik = TP/(TP+FP), duyarlılık = TP/(TP+FN), FPR = FP/(TN+FP).

| Veri bölümü | N | TP | TN | FP | FN | Kesinlik | Duyarlılık | F1 | FPR | Özgüllük | Doğruluk | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Doğrulama (9.009 normal / 10.095 anomali) | 19.104 | 2.770 | 8.781 | 228 | 7.325 | 0,9239 | 0,2744 | 0,4231 | 0,0253 | 0,9747 | 0,6046 | 0,7537 | 0,7836 |
| **Dokunulmamış test** (36.000 normal / 14.970 anomali) | 50.970 | 3.988 | 34.904 | 1.096 | 10.982 | 0,7844 | 0,2664 | 0,3977 | 0,0304 | 0,9696 | 0,7630 | 0,7722 | 0,6202 |

- Test seti anomali oranı 0,2937'dir; PR-AUC için bu oran taban çizgisidir.
- Eğitim sırasında kullanılan özellik/ön işleme hattı ile çıkarım hattının aynı olduğu
  doğrulanmıştır: doğrulama bölümü `Predictor` API'siyle yeniden skorlandığında tüm tamsayı
  sayaçlar eşleşmiş, maksimum mutlak kayan nokta farkı **0,0** olmuştur.

**HTTP metoduna göre test kırılımı:**

| Metot | Normal / anomali | TP | FP | Duyarlılık | FPR | Kesinlik | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GET | 28.000 / 8.978 | 3.988 | 1.096 | 0,4442 | 0,0391 | 0,7844 | 0,5672 | 0,8681 | 0,7235 |
| POST | 8.000 / 5.754 | 0 | 0 | 0,0000 | 0,0000 | tanımsız | tanımsız | 0,5121 | 0,4203 |
| PUT | 0 / 238 | 0 | 0 | 0,0000 | tanımsız | tanımsız | tanımsız | tanımsız | tanımsız |

Tüm doğru tespitler GET isteklerinden gelmektedir. CSIC 2010'daki POST/PUT anormal
kayıtlarının saldırı yükleri istek gövdesinde taşınır; `core-http-v1` gövdeyi görmediği için bu
kayıtları URL istatistikleriyle ayırt edemez. Bu durum modelin bilinçli tasarımının sonucu olan
belgelenmiş bir sınırlamadır.

**Duyarlılık analizleri (yalnızca normal test kayıtlarından kesişim dışlanır; anomalilerin
tamamı korunur):**

| Analiz | Çıkarılan normal | Kalan N | TN | FP | FPR | Kesinlik | Duyarlılık | F1 | Doğruluk | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Resmi test (tümü) | 0 | 50.970 | 34.904 | 1.096 | 0,0304 | 0,7844 | 0,2664 | 0,3977 | 0,7630 | 0,7722 | 0,6202 |
| Eğitim kesişimi dışlanmış | 19.560 | 31.410 | 15.403 | 1.037 | 0,0631 | 0,7936 | 0,2664 | 0,3989 | 0,6174 | 0,6736 | 0,6880 |
| Eğitim + doğrulama-normal kesişimi dışlanmış | 26.704 | 24.266 | 8.270 | 1.026 | 0,1104 | 0,7954 | 0,2664 | 0,3991 | 0,5052 | 0,5777 | 0,7384 |

### 1.5 Artefakt ve bütünlük

- `models/isolation_forest.joblib`: 3.242.373 bayt, `joblib.dump(..., compress=3)` ile atomik
  yazım; SHA-256 `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29`.
- Paket: `pipeline` (fit edilmiş `Pipeline(preprocessor, IsolationForest)`), `artifact_version`,
  `model_version`, `profile`, `feature_schema_version`, `feature_columns`,
  `categorical_features`, `numeric_features`, `preprocessor_output_features`,
  `hyperparameters`, `threshold`, `threshold_calibration`, `threshold_direction`,
  `score_definition`, `random_seed`, `training_rows`, `trained_at_utc`, `dataset_checksums`.
- `Predictor` yüklemede artefakt kimliği/şema/metadata tutarlılığını doğrular; eksik veya bozuk
  dosyada `ModelArtifactError` yükseltir.
- **Güvenlik uyarısı:** Joblib/pickle tabanlıdır; yalnızca güvenilir yerel artefaktlar
  yüklenmelidir. Dışarıdan alınan dosyalar asla yüklenmemeli, SHA-256 değeri doğrulanmalıdır.

### 1.6 Sınırlamalar

1. Model yalnızca metot ve normalize URL'den türetilen özellikleri görür; durum kodu, zaman, IP,
   istek hızı, yanıt bilgisi ve gövde CSIC 2010'da yoktur ve kullanılmaz.
2. POST/PUT gövdesinde taşınan saldırılar (testte 0/5.754 POST, 0/238 PUT tespiti) kaçırılır.
3. Eğitim normal verisi ile resmi `normalTrafficTest.txt` arasında doğal istek tekrarları vardır;
   resmi test bozulmadan bırakılmıştır ve dışlama duyarlılık analizi FPR'ın yükseldiğini gösterir.
4. Eşik doğrulama setinde FPR ≤ 0,05 kısıtıyla kalibre edilmiştir; üretim trafiğinde dağılım
   kayması durumunda FPR/TPR farklı olabilir. Bu eşik uyarı/triage amaçlıdır.
5. `anomaly_score` bir olasılık değildir; yalnızca göreli anormallik sıralaması ve sabit eşik
   kararı için kullanılır.
6. CSIC 2010'da kayıt bazlı saldırı kategorisi etiketi yoktur; kategorilere göre (SQLi, XSS,
   dizin tarama) kırılım yalnızca açıkça sentetik simülasyon için verilebilir.

---

## 2. Tamamlayıcı Davranışsal Model — `behavioral-v1` (`1.0.0-behavioral`)

> **Önemli:** Bu bölümdeki tüm veriler, eğitim ve metrikler **yalnızca sentetik yerel
> simülasyona** aittir (`src/behavioral_data.py`, seed 42). Gerçek CSIC 2010 verisi
> kullanılmamıştır ve bu sonuçlar gerçek veri metrikleriyle karşılaştırılmaz veya
> birleştirilmez.

### 2.1 Amaç ve kapsam

- **Amaç:** Dizin tarama gibi zamansal/IP-davranışsal saldırıları ayırt etmeye yardımcı olmak
  üzere çekirdek URL özelliklerine `status_code`, `request_rate` (son 60 saniyelik pencerede
  istemci başına istek sayısı) ve `failed_request_ratio` (aynı pencerede durum kodu ≥ 400
  oranı) ekleyen tamamlayıcı bir Isolation Forest modeli sunmak.
- **Uygun kullanım:** Kişi 2'nin akış bileşeni bu alanları sağlayabildiğinde isteğe bağlı ikincil
  sinyal; sentetik senaryo gösterimi ve entegrasyon testi.
- **Uygun olmayan kullanım:** Gerçek trafikte saha doğrulanmış tespit iddiası, tek başına
  engelleme kararı, sentetik metriklerin CSIC gerçek sonuçları yerine sunulması.
- `status_code`, `request_rate`, `failed_request_ratio` sağlanmazsa değerler `None` → NaN →
  eğitim medyanı ile doldurulur; bu durumda davranışsal hassasiyet azalır.

### 2.2 Eğitim ve kalibrasyon

- **Profil:** `behavioral-v1`; `method` + 14 URL özelliği + `status_code`, `request_rate`,
  `failed_request_ratio` (toplam 18 sütun). Ön işleme `core-http-v1` ile aynıdır
  (`OneHotEncoder(handle_unknown="ignore")` + `SimpleImputer(median)`, ölçekleme yok).
- **Sentetik fixture'lar:** `behavioral_train.jsonl` 1.500 normal; `behavioral_val.jsonl` 1.350
  kayıt (450 normal + 300 SQLi + 300 XSS + 300 dizin tarama); `scenario_eval.jsonl` 1.250 kayıt
  (500 normal + 250 SQLi + 250 XSS + 250 dizin tarama; SHA-256
  `7da38c23a6375ddd1d3c0d29c5eae1fec1cbf1514087a0275eadb3696502c29d`).
- **Seçim:** 36 aday üzerinden doğrulama PR-AUC (eşitlikte ROC-AUC); seçilen 21 numaralı aday:
  `n_estimators=200`, `max_samples=1.0`, `max_features=0.5`, `contamination="auto"`,
  `bootstrap=false`, `random_state=42`.
- **Eşik:** `maximize_validation_f1_subject_to_fpr_budget` (hedef FPR ≤ 0,05, 901 aday eşik);
  seçilen eşik **0,5796683565499241**. Karar kuralı ve skor yönü birincil modelle aynıdır.
- **Artefakt:** `models/isolation_forest_behavioral.joblib`, 4.652.573 bayt, SHA-256
  `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882`.

### 2.3 Sentetik doğrulama ve senaryo sonuçları

**Sentetik doğrulama (`behavioral_val.jsonl`, 450 normal / 900 anomali, N = 1.350):**
TP 729, TN 428, FP 22, FN 171; kesinlik 0,9707, duyarlılık 0,8100, F1 0,8831, doğruluk 0,8570,
FPR 0,0489, özgüllük 0,9511, dengeli doğruluk 0,8806, ROC-AUC 0,9623, PR-AUC 0,9806.

**Sentetik senaryo değerlendirmesi (`scenario_eval.jsonl`, N = 1.250):**
TP 600, TN 469, FP 31, FN 150; kesinlik 0,9509, duyarlılık 0,8000, F1 0,8689, doğruluk 0,8552,
FPR 0,0620, özgüllük 0,9380, dengeli doğruluk 0,8690, ROC-AUC 0,9549, PR-AUC 0,9708.

| Kategori (sentetik) | N | İşaretlenen | Tespit oranı | Skor ort. | Skor medyanı | Normal'e karşı kesinlik | Normal'e karşı F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal (FPR) | 500 | 31 | 0,0620 | 0,5170 | 0,5128 | — | — |
| SQL enjeksiyonu | 250 | 203 | 0,8120 | 0,6056 | 0,6078 | 0,8675 | 0,8388 |
| XSS | 250 | 147 | 0,5880 | 0,5876 | 0,5934 | 0,8258 | 0,6869 |
| Dizin tarama | 250 | 250 | 1,0000 | 0,6507 | 0,6530 | 0,8897 | 0,9416 |

### 2.4 Sınırlamalar

1. Model yalnızca kural tabanlı deterministik sentetik simülasyon dağılımını öğrenir; gerçek
   trafikte saha doğrulaması yapılmamıştır ve gerçek dünyadaki tüm davranışsal saldırıları
   temsil ettiği iddia edilemez.
2. Dizin tarama tespiti `request_rate` ve `failed_request_ratio` alanlarına dayanır; bu alanlar
   sağlanmadığında eğitim medyanıyla doldurulur ve hassasiyet azalır. Bu alanları Kişi 2'nin
   akış toplulaştırıcısı üretmelidir (`docs/INTEGRATION_CONTRACT.md` §1.3).
3. `anomaly_score` olasılık değildir; eşik sentetik doğrulama setinde FPR ≤ 0,05 kısıtıyla
   kalibre edilmiştir.
4. Hiçbir metrik CSIC 2010 gerçek veri sonuçlarıyla birleştirilmez.

---

## 3. M11 Deneysel Adayları — `core-http-v2` ve `extended-http-v1`

> **Durum:** Deneysel aday (`candidate_status`). Varsayılan model **değildir**; `Predictor()`
> hâlâ `core-http-v1` / `1.0.0` modelini yükler. Adaylar yalnızca açık
> `select_predictor(profile=...)`, `CoreHttpV2Predictor()` veya `ExtendedHttpPredictor()` ile
> kullanılır. Aşağıdaki tüm sayılar **gerçek CSIC 2010** geliştirme verisinden türetilen
> `m11-dev-grouped-v1` protokolüne (seed 42) aittir ve M10 varsayılan sonuçlarıyla
> karıştırılmaz; tam kanıt `reports/optimization/M11_OPTIMIZATION_REPORT.md` içindedir.

| | Aday `core-http-v2` | Aday `extended-http-v1` |
|---|---|---|
| Artefakt | `models/isolation_forest_core_v2.joblib` | `models/isolation_forest_extended.joblib` |
| Metadata | `models/model_metadata_core_v2.json` | `models/model_metadata_extended.json` |
| Model sürümü | `2.0.0-candidate` | `1.0.0-extended-candidate` |
| Özellik şeması | `1.1` (18 sütun: `method` + 17 sayısal) | `1.1` (24 sütun: `method` + 23 sayısal) |
| Erişim logu uyumu | Evet (gövde kullanılmaz) | Hayır — açıkça `body` gerekir |
| Tahmin sınıfı | `CoreHttpV2Predictor` | `ExtendedHttpPredictor` |
| Eşik düzeni | `method_aware` (GET/POST/global) | `method_aware` (GET/POST/global) |
| Karar | Terfi için önerilmez | Deneysel aday olarak korunur |

### 3.1 Amaç, kapsam ve yeni özellikler

- **`core-http-v2`:** `core-http-v1`'e 3 URL özelliği ekler (`query_encoded_ratio`,
  `query_special_char_ratio`, `url_letter_ratio`). Standart erişim loglarıyla uyumludur; gövde
  görmediği için POST sorununu çözmez.
- **`extended-http-v1`:** `core-http-v2`'ye 2 sorgu (`query_entropy`,
  `query_param_value_length_mean`) ve 4 gövde özelliği (`body_encoded_ratio`,
  `body_special_char_ratio`, `body_non_alnum_ratio_ns`, `body_length`) ekler. Gövde özellikleri
  yalnızca yapısal/istatistikseldir; anahtar kelime, imza veya kural listesi kullanılmaz.
- **`body` zorunluluğu:** `extended-http-v1` isteklerinde `body` açıkça verilmelidir; eksik veya
  `null` gövde `InvalidRequestError` ile reddedilir, boş metin `""` geçerlidir. Ham gövde model
  çıktısına veya artefakta yazılmaz; yalnızca türetilmiş sayısal özelliklere dönüştürülür.
- **Eski profiller korunmuştur:** `core-http-v1` ve `behavioral-v1` `1.0` şemasında, M10
  artefaktları ve eşikleri değişmeden kalır.

### 3.2 Eğitim, seçim ve eşik kalibrasyonu (yalnızca doğrulama)

- **Protokol `m11-dev-grouped-v1`:** Yalnızca M10 geliştirme verisi yeniden gruplanır:
  `train_normal` 20.036, `val_normal` 8.004, `val_anomalous` 5.168, `eval_normal` 7.960,
  `eval_anomalous` 4.927. Kanonik grup ve tam parmak izi kesişimi tüm bölüm çiftlerinde 0'dır;
  resmi test kayıtlarıyla kesişim 0'dır. Resmi teste yalnızca dondurma sonrası betimsel
  kıyaslamada dokunulur.
- **Izgara:** Her aday profil için 48 aday (toplam 144 fit); seçim doğrulama PR-AUC (eşitlikte
  ROC-AUC) ile yapılır. `core-http-v2` seçilen aday 9: `n_estimators=100`, `max_samples=0.75`,
  `max_features=0.3`; `extended-http-v1` seçilen aday 10: `n_estimators=100`, `max_samples=0.75`,
  `max_features=0.4`; her ikisinde `contamination="auto"`, `bootstrap=false`, seed 42.
- **Eşikler:** Global eşik doğrulamada F1'i FPR ≤ 0,05 kısıtı altında büyükler. Metot bazlı
  eşik yalnızca doğrulamada en az 100 normal ve 50 anomali desteği olan `GET`/`POST` için
  kalibre edilir ve doğrulama F1'i global eşikten kesin yüksekse seçilir; `PUT` ve bilinmeyen
  metotlar global eşiğe düşer. Kural her zaman kesin `anomaly_score > threshold`'dur.

| Profil | Global eşik | GET eşiği | POST eşiği | Seçilen şema | Doğrulama F1 (global → etkin) | Doğrulama FPR (global → etkin) |
|---|---:|---:|---:|---|---:|---:|
| `core-http-v2` | 0,5187536120804185 | 0,5299868401533097 | 0,4873825916308537 | `method_aware` | 0,4784 → 0,5010 | 0,0497 → 0,0374 |
| `extended-http-v1` | 0,5074613315569155 | 0,5063294797404153 | 0,5074613315569155 | `method_aware` | 0,7135 → 0,7179 | 0,0469 → 0,0476 |

- **Artefaktlar:** `models/isolation_forest_core_v2.joblib` 2.250.405 bayt, SHA-256
  `9c9b0ce15bf4fa76fc41651f4f8f2116e39f547d9b99ddcb80ada42331454809`; metadata 15.344 bayt,
  SHA-256 `64ec4b87214ee63ba4a3c1557f130c6c60649864a5edc3ebaf5831e997f8e309`.
  `models/isolation_forest_extended.joblib` 2.912.438 bayt, SHA-256
  `bf205b5b10f8e4eb0efeecfe896c85e972c620ec1c115298949f95a090e33d1f`; metadata 15.780 bayt,
  SHA-256 `27b663999d9104af724f003c69f253e90ef464dae584650f0bc1449d1fc15397`.
- **Eşlik (parity):** Her iki aday için 13.172 doğrulama kaydında (8.004 normal + 5.168 anomali)
  artefakt ve metadata skor/eşik maksimum mutlak farkı 0,0, karar uyumu %100'dür.

### 3.3 Doğrulama, iç değerlendirme ve betimsel resmi test sonuçları

**Doğrulama (seçim için kullanılır; iyimserdir; etkin eşikler):**

| Profil | Seçilen aday | Doğrulama PR-AUC | Doğrulama ROC-AUC | Doğrulama F1 | Doğrulama FPR |
|---|---:|---:|---:|---:|---:|
| `core-http-v1` (M11 refit) | 11 | 0,7563 | 0,8236 | 0,4892 | 0,0500 |
| `core-http-v2` | 9 | 0,7687 | 0,8211 | 0,5010 | 0,0374 |
| `extended-http-v1` | 10 | 0,8404 | 0,8865 | 0,7179 | 0,0476 |

`extended-http-v1` doğrulamada P 0,8908, R 0,6012, F1 0,7179, ROC-AUC 0,8865, FPR 0,0476 ile
beş araştırma hedefini de sağlar; bu metrikler seçim iyimserliği taşır.

**İç gruplanmış değerlendirme (`eval_normal` 7.960 + `eval_anomalous` 4.927 = 12.887; etkin
eşikler):**

| Model | Eşik düzeni | TP | TN | FP | FN | Kesinlik | Duyarlılık | F1 | FPR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M10 temel (tarihsel, kontamine referans) | global | 1.388 | 7.744 | 216 | 3.539 | 0,8653 | 0,2817 | 0,4250 | 0,0271 | 0,7022 | 0,6621 |
| M11 refit `core-http-v1` | global | 1.700 | 7.019 | 941 | 3.227 | 0,6437 | 0,3450 | 0,4493 | 0,1182 | 0,6334 | 0,6212 |
| Aday `core-http-v2` | method-aware | 1.665 | 7.127 | 833 | 3.262 | 0,6665 | 0,3379 | 0,4485 | 0,1046 | 0,5521 | 0,5875 |
| Aday `extended-http-v1` | method-aware | 2.740 | 7.050 | 910 | 2.187 | 0,7507 | 0,5561 | 0,6389 | 0,1143 | 0,7022 | 0,7174 |

- M10 temel satırı `eval_normal` kayıtlarının tamamını eğitim/doğrulama sırasında gördüğü için
  kontamine referanstır; temiz karşılaştırma `baseline_m11_refit` iledir. `extended-http-v1`
  refit'e göre F1 +0,1897, duyarlılık +0,2111, kesinlik +0,1070, FPR −0,0039, ROC-AUC +0,0689,
  PR-AUC +0,0962; FN 3.227 → 2.187 (−%32,2).
- Bootstrap (%95 GA, 1.000 tekrar, seed 42; `extended-http-v1`): F1 0,6389 [0,6275; 0,6499],
  duyarlılık 0,5561 [0,5419; 0,5697], kesinlik 0,7507 [0,7381; 0,7626], FPR 0,1143
  [0,1077; 0,1212], ROC-AUC 0,7022 [0,6921; 0,7120], PR-AUC 0,7174 [0,7077; 0,7273].
  `core-http-v2` F1 0,4485 [0,4343; 0,4616], FPR 0,1046 [0,0980; 0,1117], ROC-AUC 0,5521
  [0,5411; 0,5631].
- `core-http-v2` global eşiği iç değerlendirmede F1 0,4706/FPR 0,0510 üretir; method-aware
  şema F1'i 0,4485'e düşürür ve FPR'ı 0,1046'ya çıkarır (POST eşiği POST normal FPR'ını doğrulamada
  0 yaparken iç değerlendirmede %35,18'e taşır).

**Metot kırılımı (iç değerlendirme, etkin eşikler):**

| Model | Metot | Normal / anomali | TP | FP | Duyarlılık | FPR | Kesinlik | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Refit `core-http-v1` | GET | 6.476 / 2.779 | 1.552 | 419 | 0,5585 | 0,0647 | 0,7874 | 0,6535 | 0,8100 |
| Refit `core-http-v1` | POST | 1.484 / 2.047 | 148 | 522 | 0,0723 | 0,3518 | 0,2209 | 0,1089 | 0,2968 |
| Aday `core-http-v2` | GET | 6.476 / 2.779 | 1.517 | 311 | 0,5459 | 0,0480 | 0,8299 | 0,6586 | 0,7618 |
| Aday `core-http-v2` | POST | 1.484 / 2.047 | 148 | 522 | 0,0723 | 0,3518 | 0,2209 | 0,1089 | 0,2969 |
| Aday `extended-http-v1` | GET | 6.476 / 2.779 | 1.668 | 302 | 0,6002 | 0,0466 | 0,8467 | 0,7025 | 0,7492 |
| Aday `extended-http-v1` | POST | 1.484 / 2.047 | 1.072 | 608 | 0,5237 | 0,4097 | 0,6381 | 0,5753 | 0,6083 |

PUT için doğrulama ve değerlendirmede normal kayıt yoktur (0 normal); PUT FPR ölçülemez ve
`extended-http-v1` dışında PUT duyarlılığı 0/101'dir.

**Betimsel resmi test (N=50.970: 36.000 normal + 14.970 anomali; dondurma sonrası, bağımsız
doğrulama değil):**

| Model | Eşik düzeni | TP | TN | FP | FN | Kesinlik | Duyarlılık | F1 | FPR | Doğruluk | Dengeli doğ. | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M10 temel `core-http-v1` | global | 3.988 | 34.904 | 1.096 | 10.982 | 0,7844 | 0,2664 | 0,3977 | 0,0304 | 0,7630 | 0,6180 | 0,7722 | 0,6202 |
| M11 refit `core-http-v1` | global | 5.149 | 32.915 | 3.085 | 9.821 | 0,6253 | 0,3440 | 0,4438 | 0,0857 | 0,7468 | 0,6291 | 0,7548 | 0,6045 |
| Aday `core-http-v2` | method-aware | 5.127 | 33.472 | 2.528 | 9.843 | 0,6698 | 0,3425 | 0,4532 | 0,0702 | 0,7573 | 0,6361 | 0,7395 | 0,6045 |
| Aday `extended-http-v1` | method-aware | 8.537 | 33.088 | 2.912 | 6.433 | 0,7457 | 0,5703 | 0,6463 | 0,0809 | 0,8167 | 0,7447 | 0,8258 | 0,7255 |

Resmi testte `extended-http-v1` POST duyarlılığı 0,5643 / POST FPR 0,1828, GET duyarlılığı
0,5884 / GET FPR 0,0518, PUT 7/238'dir. Beş araştırma hedefi iç değerlendirmede ve betimsel
resmi testte 0/5 sağlanır; hedefler yalnızca seçim için kullanılan doğrulamada 5/5'tir.

### 3.4 Eşik aktarımı, ablasyon, gecikme ve sınırlamalar

- **Eşik aktarımı:** Doğrulamada %5'lik FPR bütçesiyle kalibre edilen eşik gruplanmış iç
  değerlendirmede `extended-http-v1` için %11,43, refit `core-http-v1` için %11,82 FPR üretir;
  resmi testte `extended-http-v1` FPR'ı %8,09'dur. `extended-http-v1` için doğrulamada %3
  bütçesiyle kalibre edilen eşikte iç FPR %3,19 ve F1 0,6052 olur. Eşiklerin gruplar arası
  taşınabilirliği sınırlıdır.
- **Ablasyon (doğrulama, 11 varyant, ortak referans hiperparametreleri):** Gövde özellikleri
  en büyük katkıyı sağlar: gövdesiz `core + 5 URL` varyantı F1 0,3944 iken 4 gövde özelliğiyle
  F1 0,6429'a, tam `extended` F1 0,7135'e çıkar. `query_param_value_length_mean` çıkarıldığında
  PR-AUC hafifçe 0,8450'ye yükselirken F1 0,6760'a düşer; ileride yeniden değerlendirilebilir.
- **Gecikme ve boyut (tek makine/oturum gözlemi):** Tekil istek medyanı `core-http-v2`
  31,4 ms, `extended-http-v1` 47,6 ms (M10 31,8 ms); 1.000 kayıtlık toplu çağrıda kayıt başına
  0,2509 ms ve 0,2866 ms (M10 0,1227 ms; sırasıyla ~2,0× ve ~2,3×). Artefakt boyutları
  M10'dan küçüktür (`core-http-v2` ~2,15 MB, `extended-http-v1` ~2,78 MB, M10 ~3,09 MB).
- **Sınırlamalar:** `core-http-v2` POST sorununu çözmez ve temiz refit'e göre istikrarlı
  üstünlük sağlamaz; terfi için önerilmez. `extended-http-v1` gövde gerektirir, standart
  erişim loglarında doğrudan kullanılamaz, POST FPR'ı yüksektir (%40,97 iç, %18,28 betimsel
  resmi test) ve seçilen eşik FPR bütçesini aşar. Hiçbir değerlendirme bölümünde normal PUT
  kaydı yoktur; CSIC 2010'da kayıt bazlı saldırı türü etiketi yoktur. Adaylar kullanılacaksa
  insan incelemesi, gövde toplama imkânı ve daha sıkı eşik bütçesiyle yeniden değerlendirme
  gerekir.
- **Kod ve yeniden üretim:** `src/m11_protocol.py`, `src/m11_optimization.py`,
  `src/m11_experiment.py`, `src/m11_plots.py`, `scripts/m11_optimization_experiment.py`;
  `python scripts/m11_optimization_experiment.py` (tohum 42, toplam 606,65 sn, 25 çıktı,
  `reports/optimization/experiment_manifest.json`). M10 artefakt SHA-256'ları değişmemiştir.

---

## 4. Ortak Güvenlik, Gizlilik ve Kullanım Notları

- **Gizlilik:** Ham IP adresleri, kullanıcı aracıları, çerezler ve istek gövdeleri model
  özelliği değildir; yalnızca deneysel `extended-http-v1` adayı açıkça sağlanan `body` alanından
  türetilen yapısal/istatistiksel sayısal özellikleri kullanır, ham gövdeyi saklamaz. Hata
  mesajlarına ve üretilen tahmin sonuçlarına ham içerik yazılmaz. Uyarı kayıtlarında
  bağlam alanları yalnızca operasyonel günlükleme amacıyla kullanılmalı, erişim yetkisi ve
  saklama süresi sınırlandırılmalıdır.
- **Yanlış pozitif/negatif etkisi:** Sabit eşik nedeniyle yanlış pozitifler güvenlik ekibi için
  inceleme yükü, yanlış negatifler ise kaçırılmış saldırı riski oluşturur. Yanlış pozitiflerin
  bir kısmı GET isteklerindeki olağandışı URL yapılarından kaynaklanır; insan incelemesi
  önerilir.
- **Sürümleme:** Artefaktlar `profile`, `model_version`, `feature_schema_version`, eşik ve
  özellik sırasını taşır. Şema değişikliği yeni sözleşme sürümü ve yeni eğitim gerektirir.
- **Yeniden üretilebilirlik:** Tüm sonuçlar sabit tohum (42) ve sabitlenmiş kütüphane
  sürümleriyle (`requirements.txt`: Python 3.13.5, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
  scikit-learn 1.10.0, joblib 1.6.0, matplotlib 3.11.2) üretilmiştir. Komutlar: `README.md`.
- **Doğrulama belgeleri:** `reports/metrics/*.json` / `.csv`, `reports/figures/*.png`,
  `reports/person1_report.md` / `.docx`, `docs/REQUIREMENTS_TRACEABILITY.md`.

## 5. Kaynakça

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
