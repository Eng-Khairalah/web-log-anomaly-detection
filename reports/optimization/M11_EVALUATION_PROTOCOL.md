# M11 Değerlendirme Protokolü — Sızıntı Kontrollü İç Geliştirme Bölümlemesi

**Sürüm:** `m11-dev-grouped-v1`
**Tarih:** 2026-12-16
**Kapsam:** Kişi 1 — gerçek CSIC 2010 optimizasyon deneyleri (M11)
**İlgili dosyalar:** `src/m11_protocol.py`, `reports/optimization/m11_protocol.json`,
`reports/optimization/baseline_snapshot.json`, `reports/optimization/baseline_snapshot.md`

## 1. Neden yeni bir protokol?

M10'da birincil `core-http-v1` modeli resmi CSIC 2010 bölümleriyle eğitilmiş, doğrulama
bölümünde kalibre edilmiş ve resmi dokunulmamış test bölümünde değerlendirilmiştir. Bu test
sonuçları artık bilinmektedir. M11'de aynı resmi testi tekrar kullanıp "yeni bağımsız doğrulama"
demek bilimsel olarak yanıltıcı olur. Bu nedenle:

- M10 artefaktları, `reports/metrics/heldout_test_results.json` ve diğer tarihsel kanıtlar
  **değiştirilmez**.
- M11'de özellik, hiperparametre ve eşik seçimi yalnızca M10 geliştirme aşamasında görülmüş
  veriden türetilen **yeni, gruplanmış iç bölümlerde** yapılır.
- Resmi test bölümleri yalnızca aday model ve eşikler **dondurulduktan sonra** betimsel
  kıyaslama (descriptive benchmark) amacıyla kullanılır; bağımsız yeni doğrulama olarak
  sunulmaz.

## 2. Kullanılan veri kaynakları

| Kaynak | Kayıt | M11'de rolü |
|---|---:|---|
| `normalTrafficTraining.txt` (resmi eğitim normal) | 36.000 | Yeni eğitim / doğrulama / iç değerlendirme normal bölümlerine gruplanarak ayrılır |
| M10 `validation_anomalous` payı (`anomalousTrafficTest.txt`'in deterministik %40 geliştirme payı) | 10.095 | Yeni doğrulama / iç değerlendirme anomali bölümlerine gruplanarak ayrılır |
| M10 `test_normal` + `test_anomalous` (resmi test) | 36.000 + 14.970 | M11 bölümlemesine **girmez**; yalnızca dondurma sonrası betimsel kıyaslama |

M10 resmi test kayıtları ile M11 bölümleri arasındaki `record_id` kesişimi
`reports/optimization/m11_protocol.json` içinde `official_test_record_id_overlap = 0` olarak
doğrulanmıştır.

## 3. Gruplama ve sızıntı önleme

Her kayıt için kanonik grup anahtarı:

```text
sha256( method + "\n" + kanonik_origin_form_URL + "\n" + body )
```

Kanonikleştirme: absolute-form hedef origin-form'a indirgenir, yüzde-kodlama hex harfleri büyük
harfe çevrilir, sorgu parametreleri sıralanır. Böylece yalnızca yüzde-kodlama büyük/küçük harf
farkı veya parametre sırası farkı taşıyan yakın-kopya istekler aynı grupta kalır.

- **Normal bölümler:** gruplar hash kovasıyla deterministik olarak %60 eğitim / %20 doğrulama /
  %20 iç değerlendirme normal olarak ayrılır.
- **Anomali bölümler:** her HTTP metodu içinde gruplar hash kovasıyla %50 doğrulama / %50 iç
  değerlendirme anomalisi olarak ayrılır (PUT dahil).
- Aynı kanonik grup iki farklı bölümde yer alamaz; `m11_protocol.json` tüm ikili kesişimleri
  `0` olarak raporlar.
- Daha kaba yapısal şablon (sayfa/parametre iskeleti) kesişimi ayrıca şeffaflık için raporlanır;
  CSIC 2010 normal trafiği az sayıda sayfa şablonunun rastgele değerli varyantlarından
  üretildiğinden şablon düzeyi kesişim veri setinin doğasıdır ve bölümlemeyi çökertmemek için
  kullanılmaz.

## 4. Gerçekleşen bölümler (seed 42)

| Bölüm | Kayıt | GET | POST | PUT | Kanonik grup | Gövde içeren kayıt |
|---|---:|---:|---:|---:|---:|---:|
| `train_normal` | 20.036 | 15.530 | 4.506 | 0 | 5.820 | 4.506 |
| `val_normal` | 8.004 | 5.994 | 2.010 | 0 | 1.938 | 2.010 |
| `val_anomalous` | 5.168 | 3.331 | 1.779 | 58 | 3.598 | 1.837 |
| `eval_normal` | 7.960 | 6.476 | 1.484 | 0 | 1.886 | 1.484 |
| `eval_anomalous` | 4.927 | 2.779 | 2.047 | 101 | 3.501 | 2.148 |

## 5. Eğitim, seçim ve değerlendirme sırası

1. Ön işleyici yalnızca `train_normal` üzerinde fit edilir.
2. Isolation Forest yalnızca `train_normal` normal kayıtlarıyla eğitilir (denetimsiz).
3. Özellik grubu ablasyonu, hiperparametre seçimi ve eşik kalibrasyonu yalnızca
   `val_normal` + `val_anomalous` üzerinde yapılır.
4. Metot bazlı eşikler yalnızca yeterli normal ve anomali doğrulama kaydı bulunan metotlar için
   doğrulama verisinde kalibre edilir; normal doğrulama kaydı olmayan PUT ve bilinmeyen metotlar
   global eşiğe geri döner ve otomatik olarak saldırı sayılmaz.
5. Seçilen konfigürasyon, eşikler ve artefaktlar dondurulduktan sonra `eval_normal` +
   `eval_anomalous` üzerinde iç değerlendirme yapılır.
6. Resmi test bölümü yalnızca dondurulmuş adaylar için ayrı bir "betimsel" dosyada raporlanır;
   M10 `heldout_test_results.json` değiştirilmez.
7. `behavioral-v1` sentetik modeli bu gerçek veri protokolüne dahil edilmez; kendi sentetik
   değerlendirme izini korur.

## 6. Ölçütler ve raporlama

- Eşik kalibrasyonu: `maximize_validation_f1_subject_to_fpr_budget` (FPR bütçeleri %1, %3, %5,
  %10) ve kesin `anomaly_score > threshold` kuralı. `anomaly_score` bir olasılık değildir.
- İç değerlendirme metrikleri: kesinlik, duyarlılık, F1, doğruluk, dengeli doğruluk, FPR, FNR,
  özgüllük, ROC-AUC, PR-AUC, karışıklık matrisi, metot bazlı tespit oranları.
- Belirsizlik: iç değerlendirme setinde sabit tohumlu bootstrap ile %95 güven aralıkları.
- Gecikme ve boyut: dondurulmuş artefaktlarla tek kayıt ve toplu tahmin gecikmesi, model boyutu
  ve SHA-256.
- Tüm sayılar `reports/optimization/` altındaki JSON/CSV çıktılarından gelir.
