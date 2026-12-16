# M11 Baseline Anlık Görüntüsü (M10 — `core-http-v1`)

- **Anlık görüntü kimliği:** `m10-baseline-core-http-v1` (`m11-baseline-v1`)
- **Oluşturma (UTC):** 2026-12-16T17:09:16+00:00
- **Özgün commit:** `edede099d9db47fc182e987b215793a7d97ab4a5` (`feature/ml-pipeline`)
- **PR:** https://github.com/Eng-Khairalah/web-log-anomaly-detection/pull/1

Bu dosya M11 optimizasyonundan önce doğrulanmış M10 tesliminin değiştirilemez referans
özetidir. Büyük artefaktlar ve geçmiş değerlendirme dosyaları kopyalanmamış, yalnızca
yol ve SHA-256 ile referanslanmıştır; özgün dosyalar korunmuştur.

## Birincil model (gerçek CSIC 2010)

| Alan | Değer |
|---|---|
| Profil / sürüm | `core-http-v1` / `1.0.0` |
| Özellik şeması | `1.0` |
| Artefakt | `models/isolation_forest.joblib` (3,242,373 bayt) |
| SHA-256 | `e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29` |
| Eşik | `0.5384403345598547` |
| Karar kuralı | `anomaly_score > threshold` (kesin büyüktür) |
| Eğitim kaydı | 26,991 normal |

### M10 resmi dokunulmamış test sonuçları (tarihsel, değiştirilmedi)

| Metrik | Değer |
|---|---:|
| N | 50,970 |
| TP / TN / FP / FN | 3,988 / 34,904 / 1,096 / 10,982 |
| Kesinlik | 0.7844 |
| Duyarlılık | 0.2664 |
| F1 | 0.3977 |
| Doğruluk | 0.7630 |
| FPR | 0.0304 |
| ROC-AUC | 0.7722 |
| PR-AUC | 0.6202 |

## Tamamlayıcı sentetik model (`behavioral-v1`, gerçek CSIC'den ayrı)

- Artefakt: `models/isolation_forest_behavioral.joblib`; SHA-256: `c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882`
- Eşik: `0.5796683565499241`
- Senaryo değerlendirmesi (`reports/metrics/scenario_eval_results.json`): kesinlik 0.9509, duyarlılık 0.8000, F1 0.8689.

## Koruma politikası

- Özgün `core-http-v1` ve `behavioral-v1` artefaktları ile M10 resmi test dosyaları
  değiştirilmez; M11 çıktıları `reports/optimization/` altında ayrı tutulur.
- M11 iç değerlendirmesi yalnızca geliştirme verisinden yeni gruplanmış bölümler kullanır
  (`reports/optimization/m11_protocol.json`); resmi test yalnızca dondurma sonrası betimsel
  kıyaslama içindir.
- Sentetik `behavioral-v1` metrikleri hiçbir zaman gerçek CSIC metrikleriyle birleştirilmez.
- Makine-okunur tam anlık görüntü: `reports/optimization/baseline_snapshot.json`.
