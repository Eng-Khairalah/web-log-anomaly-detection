# M11 Optimizasyon Raporu — Gerçek CSIC 2010 Üzerinde Sızıntı Kontrollü Aday Model Deneyleri

**Proje:** Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti
**Sorumlu:** Kişi 1 — Veri ve Makine Öğrenmesi (`feature/ml-pipeline`)
**Tarih:** 2026-12-16
**Kapsam:** Gerçek CSIC 2010 verisi (`core-http-v1`, `core-http-v2`, `extended-http-v1`);
sentetik `behavioral-v1` modeli bu raporun dışındadır.
**Protokol:** `m11-dev-grouped-v1` (`reports/optimization/M11_EVALUATION_PROTOCOL.md`)
**Makine-okunur kanıtlar:** `reports/optimization/*.json`, `reports/optimization/*.csv`;
tüm çalıştırma çıktılarının boyut ve SHA-256 listesi
`reports/optimization/experiment_manifest.json` içindedir.
**Yeniden üretim:** `python scripts/m11_optimization_experiment.py` (tohum 42; toplam
606,65 sn; kod commit'i `4113e22`).

> **Okuma notu:** Bu rapordaki tüm sayılar yukarıdaki JSON/CSV çıktılarından alınmıştır.
> Doğrulama (validation) metrikleri özellik/ hiperparametre/eşik seçiminde kullanıldığı için
> iyimserdir; iç gruplanmış değerlendirme (internal eval) seçim sonrası ilk temiz ölçümdür;
> resmi test sonuçları M10'da gözlemlendiği için yalnızca **dondurma sonrası betimsel
> kıyaslama**dır, yeni bağımsız doğrulama değildir.

---

## 1. Yönetici özeti

M11'in amacı, M10'da dondurulmuş `core-http-v1` (`1.0.0`) modelini değiştirmeden, gerçek
CSIC 2010 verisinde POST/PUT tespitindeki zayıflığı iyileştirmek üzere iki aday profili
(`core-http-v2`, `extended-http-v1`) sızıntı kontrollü gruplanmış iç bölümlerde denemekti.
M10 artefaktları, M10 metrikleri ve varsayılan `Predictor` **değiştirilmedi**; adaylar yalnızca
açık `select_predictor(profile)` çağrısıyla yüklenir.

Başlıca bulgular (`reports/optimization/internal_eval_results.json`,
`reports/optimization/official_test_descriptive_results.json`):

- **`extended-http-v1`** (5 ek URL + 4 gövde özelliği; açıkça sağlanan `body` zorunlu):
  gruplanmış iç değerlendirmede etkin F1 **0,6389**, duyarlılık **0,5561**, kesinlik
  **0,7507**, FPR **0,1143**, ROC-AUC **0,7022**, PR-AUC **0,7174**; POST duyarlılığı
  **0,5237** (M10'da 0). Betimsel resmi testte F1 **0,6463** (M10: 0,3977), duyarlılık
  **0,5703** (M10: 0,2664), POST duyarlılığı **0,5643** (M10: 0), ancak FPR **0,0809**
  (M10: 0,0304) ve kesinlik **0,7457**.
- **`core-http-v2`** (3 ek URL özelliği; erişim logu uyumlu): iç değerlendirmede etkin F1
  **0,4485**, FPR **0,1046**, ROC-AUC **0,5521**; POST duyarlılığı yalnızca **0,0723**.
  Gövde görmediği için POST sorununu çözmedi ve temiz M11 yeniden eğitimine göre istikrarlı
  bir üstünlük göstermedi.
- **Temiz referans `baseline_m11_refit`** (aynı gruplama protokolü, `core-http-v1`): iç
  değerlendirmede F1 **0,4493**, FPR **0,1182**, ROC-AUC **0,6334**.
- **Araştırma hedefleri:** `extended-http-v1` yalnızca seçim için kullanılan doğrulama
  bölümünde beş sayısal hedefi de sağlar (P 0,8908, R 0,6012, F1 0,7179, ROC-AUC 0,8865,
  FPR 0,0476); bu metrikler seçim iyimserliği taşır. İç gruplanmış değerlendirmede ve
  betimsel resmi testte beş hedefin hiçbiri sağlanmamıştır (bkz. Bölüm 9.3).
  Özellikle FPR seçilen %5 bütçesinde gruplar arası dağılım kayması nedeniyle iç
  değerlendirmede %11,43'e çıkmıştır; %3 bütçesiyle kalibre edilen eşikte iç FPR %3,19,
  F1 0,6052 olmaktadır (Bölüm 7.2).
- **Karar:** Varsayılan model `core-http-v1` / `1.0.0` olarak kalır. `extended-http-v1`
  yalnız gövde sağlanabilen ortamlar için deneysel aday olarak korunur; `core-http-v2`
  terfi için önerilmez. Adayların hiçbiri sessizce varsayılan yapılmamıştır.

![Temel model ve adayların temel metrik karşılaştırması](../figures/optimization/baseline_vs_candidate_metrics.png)

---

## 2. Değiştirilmeyen M10 temeli ve M11 değerlendirme protokolü

### 2.1 Dondurulmuş M10 referansı

- `models/isolation_forest.joblib` — `core-http-v1`, `1.0.0`, eşik
  `0.5384403345598547`, SHA-256
  `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29` (değişmedi).
- `models/isolation_forest_behavioral.joblib` — `behavioral-v1`, sentetik, SHA-256
  `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882` (değişmedi).
- M10 resmi test sonuçları (`reports/metrics/heldout_test_results.json`) M11 çalıştırmasında
  yeniden üretildi: tüm karmaşıklık matrisi sayaçları aynı, oranlar 1e-9 toleransı içinde
  (`baseline_m10_reproduction_check` = true). M10 dosyalarına yazılmadı.

### 2.2 `m11-dev-grouped-v1` gruplanmış bölümleme

M11, M10 geliştirme aşamasında görülmüş verileri (normal: `normalTrafficTraining.txt` 36.000;
anomali: M10 `validation_anomalous` payı 10.095) yeniden böler; resmi test bölümleri
kullanılmaz. Kanonik grup anahtarı `sha256(method + kanonik origin-form URL + body)` olup
yüzde-kodlama hex büyük/küçük harf farkı ve parametre sırası farkı aynı grupta toplanır.
Bölümler (seed 42, `reports/optimization/m11_protocol.json`):

| Bölüm | Kayıt | GET | POST | PUT | Kanonik grup |
|---|---:|---:|---:|---:|---:|
| `train_normal` | 20.036 | 15.530 | 4.506 | 0 | 5.820 |
| `val_normal` | 8.004 | 5.994 | 2.010 | 0 | 1.938 |
| `val_anomalous` | 5.168 | 3.331 | 1.779 | 58 | 3.598 |
| `eval_normal` | 7.960 | 6.476 | 1.484 | 0 | 1.886 |
| `eval_anomalous` | 4.927 | 2.779 | 2.047 | 101 | 3.501 |

- Tüm ikili bölüm çiftlerinde kanonik grup kesişimi **0**, tam-parmak izi kesişimi **0**
  (`canonical_group_leakage_total = 0`, `exact_fingerprint_leakage_total = 0`).
- Kaba yapısal şablon (sayfa/parametre iskeleti) kesişimi CSIC 2010'un doğası gereği
  sürer (örneğin `val_anomalous` ↔ `eval_anomalous` 101 şablon); bu tanısal olarak
  raporlanır, bölümlemeyi çökertmemek için kullanılmaz.
- Resmi test kayıt kimlikleriyle kesişim **0**'dır; resmi test yalnızca dondurma sonrası
  betimsel değerlendirmede skorlanır.

### 2.3 Baseline M10'un iç değerlendirmedeki yorum sınırı

M10 `core-http-v1` modeli 36.000 `normalTrafficTraining` normal kaydının tamamını (26.991
eğitim + 9.009 doğrulama) görmüştür. M11'in normal bölümleri aynı 36.000 kaydın yeniden
gruplanması olduğundan, M10 modeli `eval_normal` kayıtlarının tamamını eğitim veya doğrulama
sırasında görmüştür. Bu nedenle `baseline_m10` satırı iç değerlendirmede **tarihsel/kontamine
referans**tır; temiz protokol karşılaştırması `baseline_m11_refit` (aynı M11 bölümleri,
`core-http-v1`) üzerinden yapılır. Betimsel resmi testte M10 bu test kayıtlarıyla
eğitilmediği için karşılaştırma daha anlamlıdır; yine de sonuçlar M10'da gözlemlendiğinden
bağımsız doğrulama sayılmaz.

---

## 3. Kök neden analizi özeti (M11.2)

M11.2 (`reports/optimization/root_cause_analysis.md`) yalnızca M10 doğrulama bölümlerini
(9.009 normal + 10.095 anomali = 19.104 kayıt) kullandı; resmi test incelenmedi.

- M10 `core-http-v1` doğrulama performansı: P 0,9239, R 0,2744, F1 0,4231, FPR 0,0253,
  ROC-AUC 0,7537, PR-AUC 0,7836; FN 7.325.
- FN dağılımı: POST **%52,2**, GET **%45,6**, PUT **%2,2**.
- POST duyarlılığı **0/3.826 (0,0)**; tüm doğrulama POST anomalileri, normal POST
  trafiğinde de kullanılan **8 POST URL'sinden** gelmektedir. GET duyarlılığı 0,4534/FPR
  0,0305, ROC-AUC 0,8720; PUT 0/159 (doğrulama normal kümesinde hiç PUT yok).
- POST gövde istatistikleri: anormal POST `body_special_char_ratio` ortalaması 0,0163,
  normal POST 0,0001; ortalama `%` sayısı 5,04'e karşı 1,19.
- Bu gözlemler M11.3'te ek URL istatistikleri ve gövde tabanlı yapısal/istatistiksel
  özelliklerle sınandı; anahtar kelime/imza kuralı kullanılmadı.

---

## 4. Aday profilleri, `1.1` şema sürümü ve tahmin API'si

Eski profiller (`core-http-v1`, `behavioral-v1`) ve eski artefaktlar `"1.0"` şemasında
korunmuştur. Yeni profiller `"1.1"` şemasındadır (`src/feature_extractor.py`):

| Profil | Sütun | Sayısal özellik | Erişim logu uyumu | Gövde |
|---|---:|---:|---|---|
| `core-http-v1` | 15 | 14 | Evet (değişmedi) | Kullanılmaz |
| `core-http-v2` | 18 | 17 | Evet | Kullanılmaz |
| `extended-http-v1` | 24 | 23 | Hayır (gövde gerekir) | Açıkça sağlanmalı |
| `behavioral-v1` | 18 | 17 | Ayrı sentetik model | Kullanılmaz |

- `core-http-v2` ek özellikleri: `query_encoded_ratio`, `query_special_char_ratio`,
  `url_letter_ratio`.
- `extended-http-v1` ek özellikleri: yukarıdakilere ek olarak `query_entropy`,
  `query_param_value_length_mean` ve gövde için `body_encoded_ratio`,
  `body_special_char_ratio`, `body_non_alnum_ratio_ns`, `body_length` (yalnızca yapısal/
  istatistiksel; anahtar kelime/imza yok).
- `extended-http-v1` isteklerinde `body` açıkça verilmelidir; eksik veya `null` gövde
  `InvalidRequestError` ile reddedilir; boş metin `""` geçerlidir.
- Açık tahminci sınıfları: `CoreHttpV2Predictor` (`isolation_forest_core_v2.joblib`,
  sürüm `2.0.0-candidate`) ve `ExtendedHttpPredictor`
  (`isolation_forest_extended.joblib`, sürüm `1.0.0-extended-candidate`);
  seçim `select_predictor(profile="core-http-v1")` ile yapılır ve varsayılan değişmez.
- Metot bazlı eşik desteği: yalnızca doğrulamada en az 100 normal ve 50 anomali desteği
  olan `GET`/`POST` için ayrı eşik kalibre edilebilir; `PUT` ve bilinmeyen metotlar global
  eşiğe düşer. Eşik kuralı her zaman kesin `anomaly_score > threshold`'dur.
- Artefakt eşlik (parity) kontrolü: her iki aday için 13.172 doğrulama kaydında (8.004 normal
  + 5.168 anomali) skor ve eşik maksimum mutlak farkı **0,0**, karar uyumu **%100**;
  metot eşikleri artefakt ve metadata arasında birebir eşleşmektedir.

---

## 5. Özellik grubu ablasyonu

Ortak referans hiperparametrelerle (`n_estimators=100`, `max_samples=0.75`,
`max_features=0.4`, `contamination="auto"`, `bootstrap=False`, seed 42) 11 varyant
yalnızca doğrulamada (`val_normal` + `val_anomalous`) eğitilip değerlendirildi
(`reports/optimization/feature_ablation.csv`):

| Varyant | Sayısal | P | R | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `core_v1_baseline` | 14 | 0,8347 | 0,3771 | 0,5195 | 0,0482 | 0,7953 | 0,7200 |
| `core_v2_exported` | 17 | 0,8437 | 0,4114 | 0,5531 | 0,0492 | 0,8182 | 0,7560 |
| `core_url5_no_body` | 19 | 0,9080 | 0,2519 | 0,3944 | 0,0165 | 0,7987 | 0,7035 |
| `core_plus_body4` | 18 | 0,8686 | 0,5103 | 0,6429 | 0,0499 | 0,8570 | 0,8166 |
| `extended_exported` | 23 | 0,8913 | 0,5948 | 0,7135 | 0,0469 | 0,8865 | 0,8404 |
| `extended - body_encoded_ratio` | 22 | 0,8831 | 0,5290 | 0,6617 | 0,0452 | 0,8606 | 0,8090 |
| `extended - body_special_char_ratio` | 22 | 0,8724 | 0,5290 | 0,6586 | 0,0500 | 0,8779 | 0,8325 |
| `extended - body_non_alnum_ratio_ns` | 22 | 0,8791 | 0,4897 | 0,6291 | 0,0435 | 0,8672 | 0,8065 |
| `extended - body_length` | 22 | 0,9066 | 0,5017 | 0,6460 | 0,0334 | 0,8687 | 0,8124 |
| `extended - query_param_value_length_mean` | 22 | 0,8789 | 0,5491 | 0,6760 | 0,0489 | 0,8873 | 0,8450 |
| `extended - query_entropy` | 22 | 0,8826 | 0,5700 | 0,6927 | 0,0490 | 0,8742 | 0,8263 |

Yorum:

- Gövde özellikleri en büyük katkıyı sağlar: gövde olmadan (core + 5 URL) F1 0,3944'e
  düşerken 4 gövde özelliği eklemek F1'i 0,6429'a, tam `extended` 0,7135'e çıkarır.
- `query_param_value_length_mean` çıkarıldığında doğrulama PR-AUC'u hafifçe 0,8450'ye
  (tam model 0,8404) ve ROC-AUC 0,8873'e yükselirken F1 0,6760'a düşer; bu özellik
  gelecekte yeniden değerlendirilmek üzere sınırlamalar bölümünde not edilmiştir.
- Ablasyon referans hiperparametreleri ile yapılmıştır; seçilen hiperparametrelerle
  nihai metrikler Bölüm 6–8'dedir.

![Özellik grubu ablasyonu](../figures/optimization/feature_ablation.png)

---

## 6. Hiperparametre ızgarası ve seçim

Her profil için 48 adaylı ızgara (`n_estimators` ∈ {100, 200, 300}, `max_samples` ∈
{0,33, 0,5, 0,75, 1,0}, `max_features` ∈ {0,2, 0,3, 0,4, 0,5}; toplam 144 fit), yalnızca
`val_normal` + `val_anomalous` üzerinde değerlendirildi. Seçim ölçütü doğrulama PR-AUC
(eşitlikte ROC-AUC, sonra ızgara sırası); eşik her aday için doğrulamada F1'i FPR ≤ 0,05
kısıtı altında büyütecek şekilde kalibre edildi (`reports/optimization/hyperparameter_search.csv`,
`reports/optimization/candidate_selection.json`).

| Profil | Seçilen aday | n_estimators | max_samples | max_features | Doğrulama PR-AUC | Doğrulama ROC-AUC | Doğrulama F1 | Doğrulama FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `core-http-v1` (yeniden eğitim) | 11 | 100 | 0,75 | 0,5 | 0,7563 | 0,8236 | 0,4892 | 0,0500 |
| `core-http-v2` | 9 | 100 | 0,75 | 0,3 | 0,7687 | 0,8211 | 0,5010* | 0,0374* |
| `extended-http-v1` | 10 | 100 | 0,75 | 0,4 | 0,8404 | 0,8865 | 0,7179* | 0,0476* |

\* `core-http-v2` ve `extended-http-v1` için method-aware eşiklerle etkin doğrulama
metrikleri; global eşikte sırasıyla F1 0,4784/FPR 0,0497 ve F1 0,7135/FPR 0,0469'dur.

Izgara aramasında dikkat çeken noktalar:

- `core-http-v1` seçilen aday 11 en yüksek PR-AUC'a (0,7563) sahiptir; ancak aday 31
  (`n=200, max_samples=1.0, max_features=0.5`) daha yüksek F1 (0,5982) ve daha düşük
  PR-AUC (0,7497) üretmiştir. Seçim PR-AUC'a bağlı olduğundan F1'i doğrudan en büyüklemez.
- `core-http-v2` seçilen aday 9 PR-AUC 0,7687; F1 0,4784 (global). Yakın aday 14
  (`n=100, max_samples=1.0, max_features=0.4`) F1 0,5556/PR-AUC 0,7596 üretmiştir.
- `extended-http-v1` seçilen aday 10 hem en yüksek PR-AUC (0,8404) hem en yüksek
  doğrulama F1'ine (0,7135) sahiptir; grid aramasında en net ayrışan profildir.
- Izgara süresi toplam 342,30 sn; aday başına seçim süreleri sırasıyla 117,0 / 120,25 /
  105,0 sn'dir.

![Hiperparametre ızgarası — doğrulama PR-AUC sıralaması](../figures/optimization/hyperparameter_search.png)

---

## 7. Eşik kalibrasyonu, metot bazlı eşikler ve duyarlılık analizi

### 7.1 Global ve metot bazlı eşik seçimi (yalnızca doğrulama)

Global eşik doğrulamada F1'i FPR ≤ 0,05 altında büyükler. `core-http-v1` protokol gereği
tek global eşik kullanır (0,515141). Adaylarda `GET`/`POST` için ayrı eşik kalibre edilir;
metot bazlı şema yalnızca doğrulama F1'i global eşikten kesin yüksekse ve doğrulama FPR'ı
bütçeyi aşmıyorsa seçilir (`src/m11_experiment.py`, `threshold_scheme_analysis`).

| Profil | Global eşik | GET eşiği | POST eşiği | Seçilen şema | Doğrulama F1 (global → etkin) | Doğrulama FPR (global → etkin) |
|---|---:|---:|---:|---|---:|---:|
| `core-http-v1` refit | 0,5151405573799533 | — | — | `global` | 0,4892 | 0,0500 |
| `core-http-v2` | 0,5187536120804185 | 0,5299868401533097 | 0,4873825916308537 | `method_aware` | 0,4784 → 0,5010 | 0,0497 → 0,0374 |
| `extended-http-v1` | 0,5074613315569155 | 0,5063294797404153 | 0,5074613315569155 | `method_aware` | 0,7135 → 0,7179 | 0,0469 → 0,0476 |

`core-http-v2` için POST eşiği (0,4874) doğrulamada POST normal FPR'ını 0 yaparken POST
duyarlılığı 0,1220, F1 0,2174'tür; bu eşik iç değerlendirmede POST FPR'ını %35,18'e
taşımıştır. `extended-http-v1` için seçilen GET/POST eşikleri global eşikten çok az
farklıdır; iç değerlendirmede etkin ve global sonuçlar neredeyse aynıdır (F1 0,6389'a
karşı 0,6366).

### 7.2 Eşik duyarlılığı (FPR bütçeleri)

Duyarlılık analizi, her profil için yalnızca doğrulamada farklı FPR bütçeleriyle kalibre
edilen **global** eşiği kullanır (`reports/optimization/threshold_sensitivity.csv`;
metot bazlı eşik kullanılmaz). `extended-http-v1` satırları:

| Hedef FPR bütçesi | Eşik | Doğrulama F1 | Doğrulama FPR | İç F1 | İç duyarlılık | İç kesinlik | İç FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| %1 | 0,556061 | 0,4920 | 0,0100 | 0,5019 | 0,3400 | 0,9588 | 0,0090 |
| %3 | 0,522678 | 0,5961 | 0,0290 | 0,6052 | 0,4563 | 0,8985 | 0,0319 |
| %5 (seçilen) | 0,507461 | 0,7135 | 0,0469 | 0,6366 | 0,5527 | 0,7506 | 0,1137 |
| %10 | 0,506329 | 0,7186 | 0,0516 | 0,6447 | 0,5657 | 0,7494 | 0,1171 |
| %20 | 0,506329 | 0,7186 | 0,0516 | 0,6447 | 0,5657 | 0,7494 | 0,1171 |

`core-http-v1` refit için iç FPR bütçesi %5'te 0,1182, %3'te 0,0310; `core-http-v2` için
%5'te 0,0510, %10'da 0,5319'a sıçrar (0,4874 POST eşiğinin normal POST dağılımıyla
çakışması). Bu sonuçlar, doğrulama kümesinden kalibre edilen %5'lik FPR bütçesinin
gruplanmış iç değerlendirmeye **doğrudan taşınmadığını** gösterir; eşik seçimi dağılım
kaymasına duyarlıdır.

![Eşik duyarlılığı](../figures/optimization/threshold_sensitivity.png)

---

## 8. İç gruplanmış değerlendirme, metot kırılımı ve belirsizlik

### 8.1 Etkin eşiklerle iç değerlendirme (N = 12.887: 7.960 normal + 4.927 anomali)

`reports/optimization/internal_eval_results.json`,
`reports/optimization/internal_eval_summary.csv` (etkin eşik = metot bazlı varsa onunla,
yoksa global eşikle; `anomaly_score > threshold`):

| Model | Eşik düzeni | TP | TN | FP | FN | P | R | F1 | FPR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M10 temel (tarihsel, kontamine) | global | 1.388 | 7.744 | 216 | 3.539 | 0,8653 | 0,2817 | 0,4250 | 0,0271 | 0,7022 | 0,6621 |
| M11 refit `core-http-v1` | global | 1.700 | 7.019 | 941 | 3.227 | 0,6437 | 0,3450 | 0,4493 | 0,1182 | 0,6334 | 0,6212 |
| Aday `core-http-v2` | method-aware | 1.665 | 7.127 | 833 | 3.262 | 0,6665 | 0,3379 | 0,4485 | 0,1046 | 0,5521 | 0,5875 |
| Aday `extended-http-v1` | method-aware | 2.740 | 7.050 | 910 | 2.187 | 0,7507 | 0,5561 | 0,6389 | 0,1143 | 0,7022 | 0,7174 |

- Temiz referans `baseline_m11_refit`e göre `extended-http-v1` nokta farkları: kesinlik
  +0,1070, duyarlılık +0,2111, F1 +0,1897, FPR −0,0039, ROC-AUC +0,0689, PR-AUC +0,0962;
  FN 3.227'den 2.187'ye (−1.040, %32,2 azalma) inerken FP 941'den 910'a geriler.
- `core-http-v2` method-aware şeması iç değerlendirmede global şemasına göre F1'i
  0,4706'dan 0,4485'e düşürür ve FPR'ı 0,0510'dan 0,1046'ya çıkarır; iç değerlendirmede
  `core-http-v2` global eşiği (P 0,8017, R 0,3331, F1 0,4706, FPR 0,0510) adayın en iyi
  iç sonucudur, ancak `extended`'ın gerisindedir.
- M10 temel satırı Bölüm 2.3'te açıklandığı gibi kontamine olduğundan yalnızca tarihsel
  referanstır; örneğin M10 `eval_normal` üzerinde çok düşük FPR gösterirken M11 refit'i
  aynı veride %11,82 FPR üretir. Bu fark, protokol farkı ve grup dağılım kaymasıdır.

### 8.2 Bootstrap güven aralıkları (iç değerlendirme, 1.000 tekrar, seed 42, %95 GA)

`reports/optimization/internal_eval_results.json` → `bootstrap_confidence_intervals`:

| Model | F1 [%95 GA] | Duyarlılık [%95 GA] | Kesinlik [%95 GA] | FPR [%95 GA] | ROC-AUC [%95 GA] | PR-AUC [%95 GA] |
|---|---|---|---|---|---|---|
| M10 temel (referans) | 0,4250 [0,4098; 0,4404] | 0,2817 [0,2695; 0,2945] | 0,8653 [0,8474; 0,8813] | 0,0271 [0,0235; 0,0309] | 0,7022 [0,6919; 0,7124] | 0,6621 [0,6518; 0,6728] |
| M11 refit `core-http-v1` | 0,4493 [0,4355; 0,4627] | 0,3450 [0,3320; 0,3580] | 0,6437 [0,6269; 0,6596] | 0,1182 [0,1112; 0,1258] | 0,6334 [0,6231; 0,6439] | 0,6212 [0,6102; 0,6320] |
| Aday `core-http-v2` | 0,4485 [0,4343; 0,4616] | 0,3379 [0,3253; 0,3503] | 0,6665 [0,6491; 0,6830] | 0,1046 [0,0980; 0,1117] | 0,5521 [0,5411; 0,5631] | 0,5875 [0,5762; 0,5979] |
| Aday `extended-http-v1` | 0,6389 [0,6275; 0,6499] | 0,5561 [0,5419; 0,5697] | 0,7507 [0,7381; 0,7626] | 0,1143 [0,1077; 0,1212] | 0,7022 [0,6921; 0,7120] | 0,7174 [0,7077; 0,7273] |

Bootstrap farkları `baseline_m10` referansına göre hesaplanmıştır (`differences_vs_reference`):
`extended` için ΔF1 +0,2139 [0,2015; 0,2276], Δduyarlılık +0,2744 [0,2616; 0,2868],
Δkesinlik −0,1147 [−0,1293; −0,0994], ΔFPR +0,0872 [0,0808; 0,0932], ΔPR-AUC +0,0553
[0,0464; 0,0636], ΔROC-AUC +0,0000 [−0,0098; 0,0102]. ROC-AUC farkı sıfırı içerdiğinden
istatistiksel olarak belirgin değildir; F1/duyarlılık/PR-AUC artışları belirgindir. Bu
farklar kontamine M10 iç referansına göre olduğundan temiz karşılaştırma Bölüm 8.1'deki
`baseline_m11_refit` nokta farklarıdır.

### 8.3 Metot kırılımı (iç değerlendirme, etkin eşikler)

`reports/optimization/method_detection.csv`:

| Model | Metot | Normal / Anomali | TP | FP | FN | Duyarlılık | FPR | Kesinlik | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M10 temel | GET | 6.476 / 2.779 | 1.388 | 216 | 1.391 | 0,4995 | 0,0334 | 0,8653 | 0,6334 | 0,8764 |
| M10 temel | POST | 1.484 / 2.047 | 0 | 0 | 2.047 | 0,0000 | 0,0000 | — | — | 0,2969 |
| M10 temel | PUT | 0 / 101 | 0 | 0 | 101 | 0,0000 | — | — | — | — |
| M11 refit | GET | 6.476 / 2.779 | 1.552 | 419 | 1.227 | 0,5585 | 0,0647 | 0,7874 | 0,6535 | 0,8100 |
| M11 refit | POST | 1.484 / 2.047 | 148 | 522 | 1.899 | 0,0723 | 0,3518 | 0,2209 | 0,1089 | 0,2968 |
| M11 refit | PUT | 0 / 101 | 0 | 0 | 101 | 0,0000 | — | — | — | — |
| Aday `core-http-v2` | GET | 6.476 / 2.779 | 1.517 | 311 | 1.262 | 0,5459 | 0,0480 | 0,8299 | 0,6586 | 0,7618 |
| Aday `core-http-v2` | POST | 1.484 / 2.047 | 148 | 522 | 1.899 | 0,0723 | 0,3518 | 0,2209 | 0,1089 | 0,2969 |
| Aday `core-http-v2` | PUT | 0 / 101 | 0 | 0 | 101 | 0,0000 | — | — | — | — |
| Aday `extended-http-v1` | GET | 6.476 / 2.779 | 1.668 | 302 | 1.111 | 0,6002 | 0,0466 | 0,8467 | 0,7025 | 0,7492 |
| Aday `extended-http-v1` | POST | 1.484 / 2.047 | 1.072 | 608 | 975 | 0,5237 | 0,4097 | 0,6381 | 0,5753 | 0,6083 |
| Aday `extended-http-v1` | PUT | 0 / 101 | 0 | 0 | 101 | 0,0000 | — | — | — | — |

- `extended-http-v1` POST duyarlılığını 0'dan 0,5237'ye çıkarır ve GET F1'ini 0,7025'e
  taşır; ancak POST normal FPR'ı 0,4097'dir (POST normallerin %41'i yanlış alarm).
- `core-http-v2` POST duyarlılığı yalnızca 0,0723'tür; gövde olmadan POST ayrımı
  iyileşmez.
- PUT için doğrulama veya değerlendirmede normal PUT kaydı yoktur (0 normal); bu nedenle
  PUT FPR ölçülemez, metot bazlı eşik kapsamı dışındadır ve PUT duyarlılığı 0/101'dir.

![Karışıklık matrisleri](../figures/optimization/confusion_matrices.png)

![Metot bazlı tespit oranları — iç değerlendirme](../figures/optimization/method_detection_rates.png)

![Yanlış negatif azalması](../figures/optimization/false_negative_reduction.png)

---

## 9. Resmi test betimsel kıyaslaması, hedef değerlendirmesi, gecikme ve boyut

### 9.1 Resmi test (N = 50.970: 36.000 normal + 14.970 anomali; dondurma sonrası, betimsel)

M10'daki resmi test sonuçları bilindiği için bu tablo yeni bağımsız doğrulama değildir
(`is_independent_confirmation=false`; `reports/optimization/official_test_descriptive_results.json`,
`official_test_descriptive_summary.csv`). M10 temel satırı M10 yayınıyla birebir
yeniden üretilmiştir:

| Model | Eşik düzeni | TP | TN | FP | FN | P | R | F1 | FPR | Doğruluk | Dengeli doğ. | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M10 temel `core-http-v1` | global | 3.988 | 34.904 | 1.096 | 10.982 | 0,7844 | 0,2664 | 0,3977 | 0,0304 | 0,7630 | 0,6180 | 0,7722 | 0,6202 |
| M11 refit `core-http-v1` | global | 5.149 | 32.915 | 3.085 | 9.821 | 0,6253 | 0,3440 | 0,4438 | 0,0857 | 0,7468 | 0,6291 | 0,7548 | 0,6045 |
| Aday `core-http-v2` | method-aware | 5.127 | 33.472 | 2.528 | 9.843 | 0,6698 | 0,3425 | 0,4532 | 0,0702 | 0,7573 | 0,6361 | 0,7395 | 0,6045 |
| Aday `extended-http-v1` | method-aware | 8.537 | 33.088 | 2.912 | 6.433 | 0,7457 | 0,5703 | 0,6463 | 0,0809 | 0,8167 | 0,7447 | 0,8258 | 0,7255 |

- `extended-http-v1` M10 temeline göre F1'i +0,2486, duyarlılığı +0,3039, ROC-AUC'u
  +0,0536, PR-AUC'u +0,1053 yükseltir; TP 3.988 → 8.537, FN 10.982 → 6.433 (−41,4%).
  Bedeli FP 1.096 → 2.912 (FPR %3,04 → %8,09) ve kesinlik 0,7844 → 0,7457'dir.
- `core-http-v2` etkin F1 0,4532, FPR 0,0702; global eşikte F1 0,4496, FPR 0,0574.
  Betimsel testte de POST'u büyük ölçüde kaçırır (aşağıdaki metot kırılımı).
- M11 refit `core-http-v1` yalnızca %60 (20.036) normal veriyle eğitildiğinden M10'un
  (26.991) yerini tutmaz; M10 temel modeli hâlâ daha düşük FPR ve daha yüksek ROC-AUC
  vermektedir.

### 9.2 Resmi test metot kırılımı (etkin eşikler)

| Model | Metot | Normal / Anomali | TP | FP | FN | Duyarlılık | FPR | Kesinlik | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M10 temel | GET | 28.000 / 8.978 | 3.988 | 1.096 | 4.990 | 0,4442 | 0,0391 | 0,7844 | 0,5672 | 0,8681 |
| M10 temel | POST | 8.000 / 5.754 | 0 | 0 | 5.754 | 0,0000 | 0,0000 | — | — | 0,5121 |
| M10 temel | PUT | 0 / 238 | 0 | 0 | 238 | 0,0000 | — | — | — | — |
| Aday `extended-http-v1` | GET | 28.000 / 8.978 | 5.283 | 1.450 | 3.695 | 0,5884 | 0,0518 | 0,7846 | 0,6725 | 0,8479 |
| Aday `extended-http-v1` | POST | 8.000 / 5.754 | 3.247 | 1.462 | 2.507 | 0,5643 | 0,1828 | 0,6895 | 0,6207 | 0,7789 |
| Aday `extended-http-v1` | PUT | 0 / 238 | 7 | 0 | 231 | 0,0294 | — | 1,0000 | 0,0571 | — |

`core-http-v2` resmi POST duyarlılığı aynı refit gibi 0,1024 / FPR 0,1250'dir; gövde
olmadığı için POST kazancı `extended` dışında gerçekleşmemiştir. PUT için normal kayıt
olmadığından yalnızca `extended` 7/238 anomaliyi yakalar; PUT FPR'ı ölçülemez. Resmi
testte `extended-http-v1` POST FPR'ı %18,28, GET FPR'ı %5,18'dir; genel FPR hedefi
%5'in üzerindedir.

![Kesinlik-duyarlılık (PR) eğrileri](../figures/optimization/precision_recall_curves.png)

### 9.3 Araştırma hedeflerine göre değerlendirme

Hedefler: Kesinlik ≥ 0,80, Duyarlılık ≥ 0,60, F1 ≥ 0,65, ROC-AUC ≥ 0,85, FPR ≤ 0,05.
Aşağıdaki tablo `extended-http-v1` içindir:

| Küme | P | R | F1 | ROC-AUC | FPR | Hedeflerin durumu |
|---|---:|---:|---:|---:|---:|---|
| Doğrulama (seçim) | 0,8908 | 0,6012 | 0,7179 | 0,8865 | 0,0476 | 5/5 sağlanır (seçim iyimserliği) |
| İç gruplanmış değerlendirme | 0,7507 | 0,5561 | 0,6389 | 0,7022 | 0,1143 | 0/5 sağlanır (hiçbiri karşılanmaz) |
| Resmi test (betimsel) | 0,7457 | 0,5703 | 0,6463 | 0,8258 | 0,0809 | 0/5 sağlanır (hiçbiri karşılanmaz) |

Doğrulama dışındaki kümelerde beş hedefin hiçbiri sağlanmaz; en yakın değerler
resmi testte F1 0,6463 (hedef 0,65) ve duyarlılık 0,5703'tür (hedef 0,60). Bu nedenle M11
adayı "hedefleri karşılayan model" olarak sunulmaz; iyileşme yönü ve maliyeti ölçülmüş bir
araştırma adayıdır.

### 9.4 Gecikme ve artefakt boyutu

Ölçüm: 200 tek kayıt çağrısı (5 ısınma sonrası) ve 1.000 kayıtlık toplu çağrı (10 tekrar),
medyan; Windows 11, Python 3.13.5 (`reports/optimization/latency_benchmark.json`,
`latency_benchmark.csv`).

| Model | Artefakt boyutu | Tek GET medyan (p95) | Tek POST medyan (p95) | Toplu 1.000 medyan | Toplu kayıt başına |
|---|---:|---:|---:|---:|---:|
| M10 temel `core-http-v1` | 3.242.373 bayt (3,09 MB) | 31,799 ms (50,408 ms) | 30,935 ms (44,497 ms) | 122,682 ms | 0,1227 ms |
| Aday `core-http-v2` | 2.250.405 bayt (2,15 MB) | 31,362 ms (112,917 ms) | 31,155 ms (98,030 ms) | 250,875 ms | 0,2509 ms |
| Aday `extended-http-v1` | 2.912.438 bayt (2,78 MB) | 47,600 ms (153,279 ms) | 46,116 ms (149,404 ms) | 286,586 ms | 0,2866 ms |

Tek kayıt medyanları 31–48 ms aralığındadır; toplu çıkarımda `core-http-v2` M10'un
~2,0 katı, `extended-http-v1` ~2,3 katı süre harcar (kayıt başına sırasıyla 0,251 ve
0,287 ms). Boyutlar M10'dan küçüktür; ancak tek kayıt p95 kuyrukları adaylarda daha
yüksektir. Ölçümler tek makine/oturum gözlemidir, üretim SLA'sı değildir.

![Gecikme ve model boyutu](../figures/optimization/latency_and_model_size.png)

---

## 10. Karar, sınırlamalar, teslim edilenler ve yeniden üretim

### 10.1 Karar

1. **Varsayılan model değişmez:** `Predictor()` çağrısı `core-http-v1` / `1.0.0` ve
   `0.5384403345598547` eşiğiyle çalışmaya devam eder. `request-schema-v1`,
   `prediction-result-v1` ve M10 artefakt/metrik dosyaları değiştirilmemiştir.
2. **`extended-http-v1`** deneysel aday olarak korunur. POST tespitini belirgin biçimde
   iyileştirir (iç POST duyarlılığı 0,5237, resmi test 0,5643), ancak seçilen eşikte FPR
   bütçeyi aşar ve gövde zorunludur. Terfi ancak insan incelemesi, gövde toplama imkânı ve
   daha sıkı eşik bütçesi (ör. doğrulamada %3 bütçeyle iç FPR %3,19) ile yeniden
   değerlendirme sonrası düşünülmelidir.
3. **`core-http-v2`** terfi için önerilmez: erişim logu uyumlu olsa da POST sorununu
   çözmez ve iç/resmi değerlendirmede temiz M11 refitine göre istikrarlı üstünlük sağlamaz.
4. `behavioral-v1` sentetik modeli bu kararlara dahil değildir; kendi ayrı metrikleriyle
   kalır.

### 10.2 Sınırlamalar

- **Sızıntı ve tekrar kullanım:** M11 iç bölümleri M10 geliştirme verisinden yeniden
  gruplanmıştır; kanonik/tam kopya sızıntısı 0'dır ancak CSIC şablon tekrarları doğaldır.
  Resmi test M10'da gözlemlendiği için M11 resmi test sayıları betimseldir, bağımsız yeni
  doğrulama değildir. M10 temel satırı iç değerlendirmede kontaminatedir.
- **Dağılım kayması:** %5 FPR bütçesiyle doğrulamada kalibre edilen eşik gruplanmış iç
  değerlendirmede %11,43, resmi testte %8,09 FPR üretir. Eşiklerin taşınabilirliği
  sınırlıdır; metot bazlı eşikler `core-http-v2`'de iç değerlendirmeyi kötüleştirir.
- **Gövde gereksinimi:** `extended-http-v1` standart Apache/Nginx erişim loglarında
  gövde bulunmadığından doğrudan kullanılamaz; gövde yoksa `Predictor` (`core-http-v1`)
  kullanılmalıdır. Boş gövde `""` geçerli, eksik/`null` gövde hatadır.
- **PUT ve sınıf dengesizliği:** Normal PUT kaydı hiçbir değerlendirme bölümünde yoktur;
  PUT FPR ölçülemez ve PUT duyarlılığı çok düşüktür (iç 0/101, resmi 7/238).
- **Etiket ayrıntısı:** CSIC 2010 kayıt bazında saldırı türü etiketi yoktur; yalnızca
  normal/anomali ve HTTP metodu kırılımı raporlanabilir. SQLi/XSS gibi tür iddiaları
  yapılmaz.
- **Özellik seçimi:** `query_param_value_length_mean` ablasyonda PR-AUC'u hafifçe
  artırmıştır; ileride yeniden değerlendirilebilir. Eşik ve hiperparametre seçimi aynı
  doğrulama bölümünü paylaşır (seçim iyimserliği).
- **Gecikme:** ölçümler tek ortam/oturum gözlemidir; farklı donanım ve `n_jobs`
  ayarlarında değişebilir.

### 10.3 Teslim edilen M11 dosyaları

- Planlama/analiz: `reports/optimization/M11_EVALUATION_PROTOCOL.md`,
  `m11_protocol.json`, `baseline_snapshot.json`, `baseline_snapshot.md`,
  `root_cause_analysis.md`, `root_cause_analysis_data.json`.
- Deney çıktıları: `candidate_selection.json`, `hyperparameter_search.csv`,
  `feature_ablation.csv`, `threshold_sensitivity.csv` / `.json`,
  `internal_eval_results.json` / `internal_eval_summary.csv`,
  `official_test_descriptive_results.json` / `official_test_descriptive_summary.csv`,
  `method_detection.csv`, `latency_benchmark.json` / `.csv`,
  `experiment_manifest.json` (25 çıktının SHA-256'sı).
- Aday artefaktlar: `models/isolation_forest_core_v2.joblib` +
  `models/model_metadata_core_v2.json` (SHA-256 `9c9b0ce15bf4fa76fc41651f4f8f2116e39f547d9b99ddcb80ada42331454809`),
  `models/isolation_forest_extended.joblib` + `models/model_metadata_extended.json`
  (SHA-256 `bf205b5b10f8e4eb0efeecfe896c85e972c620ec1c115298949f95a090e33d1f`).
- Görseller: `reports/figures/optimization/` altında 9 Türkçe PNG (temel vs aday, PR
  eğrileri, eşik duyarlılığı, metot tespiti, karışıklık matrisleri, ablasyon,
  hiperparametre araması, gecikme/boyut, yanlış negatif azalması).
- Kod: `src/m11_protocol.py`, `src/m11_optimization.py`, `src/m11_experiment.py`,
  `src/m11_plots.py`, `scripts/m11_optimization_experiment.py`; aday profiller/tahminciler
  `src/feature_extractor.py` ve `src/predictor.py` içinde.

### 10.4 Yeniden üretim ve doğrulama

```powershell
# Tüm M11 deneyi (yaklaşık 10 dakika; tohum 42)
python scripts/m11_optimization_experiment.py

# Test, lint ve biçim kontrolü
python -m pytest -v
ruff check .
ruff format --check .
```

Manifest, çalışma zamanı (toplam 606,65 sn), kütüphane sürümleri (Python 3.13.5,
numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0), 25 çıktının SHA-256'sı ve M10
artefaktlarının değişmediği doğrulamasını içerir. Çalıştırma sonrasında M10 birincil ve
davranışsal artefakt SHA-256'ları başlangıçtaki değerlerle aynıdır.
