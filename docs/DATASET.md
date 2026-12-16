# Veri Seti Dokümantasyonu — CSIC 2010 HTTP Dataset

**Son güncelleme:** 2026-12-16 (M2 — veri temini, ayrıştırma, denetim ve bölümleme)
**Sorumlu:** Kişi 1 (Veri ve Makine Öğrenmesi)
**İlgili dosyalar:** `scripts/acquire_dataset.py`, `src/dataset_loader.py`,
`src/url_normalization.py`, `reports/metrics/dataset_audit.json`,
`reports/metrics/split_statistics.json`

Bu belge, projede kullanılan CSIC 2010 HTTP Dataset'in kökenini, indirme/doğrulama yöntemini,
ayrıştırma ve temizleme kurallarını, veri denetimi sonuçlarını ve eğitim/doğrulama/test
bölümlemesini belgeler. Buradaki tüm sayılar `data/raw/` altındaki resmi dosyalar üzerinde
`src/dataset_loader.py` çalıştırılarak üretilmiştir.

## 1. Veri Seti Kimliği ve Kökeni

- **Ad:** HTTP Dataset CSIC 2010
- **Geliştirenler:** Carmen Torrano-Giménez, Alejandro Pérez-Villegas, Gonzalo Álvarez Marañón
  (İspanya Ulusal Araştırma Konseyi, Bilgi Güvenliği Enstitüsü — CSIC).
- **Resmi sayfa:** `http://www.iec.csic.es/dataset/`
- **Erişilebilir arşiv kopyası (Wayback Machine):**
  `http://web.archive.org/web/20120620123424/http://www.iec.csic.es/dataset/` (20 Haziran 2012
  yakalaması). Proje sırasında `www.tic.itefi.csic.es/dataset` ve `www.iec.csic.es` adreslerine
  doğrudan erişilememiştir; bu nedenle resmi dağıtım arşivleri Internet Archive üzerindeki resmi
  yakalamalardan indirilmiştir.
- **İçerik:** Bir e-ticaret web uygulamasına (`tienda1`) karşı üretilmiş HTTP istekleri: normal
  trafik eğitim ve test dosyaları ile saldırı (anomalous) test dosyası. Resmi sayfaya göre
  yaklaşık 36.000 normal + 25.000'den fazla anormal istek içerir. Anormal istekler SQL Injection,
  XSS, buffer overflow, CRLF injection, dosya ifşası, dizin tarama gibi saldırıları içerir; ancak
  **dosyalarda kayıt bazında saldırı türü etiketi yoktur** (yalnızca normal/anormal ikili etiketi).
- **Lisans/kullanım notu:** Resmi sayfada açık bir açık kaynak lisans metni bulunmamaktadır;
  veri seti web saldırı tespit sistemlerini test etmek için dağıtılmaktadır. Bu nedenle ham veri
  dosyaları depoya (Git) eklenmez; `scripts/acquire_dataset.py` ile yeniden indirilir ve SHA-256
  ile doğrulanır.
- **Ham dosyaların durumu:** `data/raw/` altında tutulur, `.gitignore` ile Git dışında bırakılır.

## 2. Dosyalar, Kaynaklar ve SHA-256 Doğrulaması

Resmi RAR arşivleri Internet Archive'dan indirilir, arşiv SHA-256'sı doğrulanır ve Windows
`tar.exe` (bsdtar/libarchive RAR desteği) ile çıkarılır. Çıkarılan metin dosyaları CRLF satır sonu
kullanır. Ek doğrulama olarak bu dosyaların LF'ye çevrilmiş kopyaları, sabit commit'e bağlı
`msudol/Web-Application-Attack-Datasets` GitHub aynasındaki dosyalarla birebir karşılaştırılmıştır:

| Dosya | Kayıt | Resmi RAR URL'si (Wayback, `id_` ham kopya) | RAR SHA-256 | Çıkarılan CRLF `.txt` boyutu | CRLF `.txt` SHA-256 | LF eşdeğeri SHA-256 |
|---|---|---:|---|---:|---|---|
| `normalTrafficTraining.txt` | 36.000 normal | `.../web/20120620123719id_/http://www.iec.csic.es/dataset/normalTrafficTraining.rar` | `8c3bb9091ac3d934d9f9ec0fe576c79171a4ef679acc111d637318e77ea69078` | 20.640.988 bayt | `d3344377d4721b03b906ca232ab44bfd81b9c1356f967ec9d348532ec420f000` | `d51de812d9201ef2b173b6ae3e3e740c309047ac85545c06c51d6fb1ddbc1e63` |
| `normalTrafficTest.txt` | 36.000 normal | `.../web/20120620123712id_/http://www.iec.csic.es/dataset/normalTrafficTest.rar` | `0b71decfc65b0b1f1f193e626b4ac947fdfb103cbb71e033a2f23db33bb8b7e0` | 20.599.204 bayt | `f4526669566789be7fd99f79e1bc2989ab39e74ab7ed5d667621fe23dce4ea6f` | `f05dfc312d5d14fd1ed8371de27a9e4deab3dc09265f5d7f9df2643df8385089` |
| `anomalousTrafficTest.txt` | 25.065 anormal | `.../web/20120620123705id_/http://www.iec.csic.es/dataset/anomalousTrafficTest.rar` | `4f0ce237c1ec326223d3f4f3282f38d3e9af2155d763e05586a11e04c41243c3` | 16.090.299 bayt | `ec77d784966896330869c5b596ede6a716101c14b5f139144915bb10822a03e1` | `12fa4f0d496ceb859bb2652abf7f0f0ed8c59e1d9ce501b8a9a0ef38a625c046` |

GitHub aynası: `https://github.com/msudol/Web-Application-Attack-Datasets`, commit
`fb9abf4cf69af49065ccb3978525b74ed3ca08b5`, dizin `OriginalDataSets/csic_2010/`. Aynadaki LF
dosyaları, resmi CRLF dosyalarının yalnızca satır sonları LF'ye çevrilmiş haliyle bayt bayt
aynıdır (indirme sonrası doğrulandı).

### 2.1 İndirme komutu ve kaynak önceliği

```powershell
# Önce resmi Wayback RAR arşivleri; başarısız olursa sabit commit'li GitHub aynası
python scripts/acquire_dataset.py

# Yalnızca bir kaynağı zorlamak için:
python scripts/acquire_dataset.py --source wayback
python scripts/acquire_dataset.py --source github
```

Script her dosyanın SHA-256'sını beklenen özetle karşılaştırır; uyuşmazlıkta hata verir ve dosyayı
yazmaz. Başarılı indirmede `data/raw/PROVENANCE.json` dosyasına kaynak URL'leri, boyutlar,
SHA-256 özetleri, satır sonu türü ve indirme zamanı yazılır. Bu proje çalıştırmasında üç dosya da
resmi Wayback RAR arşivlerinden indirilip CRLF biçiminde çıkarılmıştır (yukarıdaki tablodaki
özetlerle doğrulanmıştır).

## 3. Ham Veri Biçimi ve Ayrıştırma Kuralları

- Dosyalar ASCII/Latin-1 baytlarından oluşur; resmi kopyada satır sonları CRLF'dir. Loader dosyayı
  Latin-1 olarak çözer (kayıp bayt olmaz) ve CRLF/CR satır sonlarını LF'ye normalize eder.
- Her kayıt ham bir HTTP isteğidir: istek satırı (`METHOD absolute-URI HTTP/1.x`), başlık
  satırları, başlık/gövde ayırıcı boş satır ve POST/PUT için gövde.
- Kayıtlar naif biçimde boş satırlardan bölünmez; çünkü POST isteklerinde başlık/gövde arasında
  zorunlu bir boş satır vardır. Loader, `^METHOD <hedef> HTTP/\d(\.\d)?$` biçimindeki yeni istek
  satırlarını kayıt sınırı olarak kullanır. Gövde, gövde içinde yeni istek satırı desenine
  rastlanmayacak biçimde tek satırlık form verisidir.
- **URL normalizasyonu:** Resmi dosyalarda istek hedefi her zaman absolute-form'dur
  (`http://localhost:8080/tienda1/...`). Loader, şema + host + port kısmını atarak origin-form
  (`/tienda1/...?sorgu`) üretir. Böylece eğitimdeki absolute-form ile standart erişim
  loglarındaki origin-form aynı özellikleri üretir (`src/url_normalization.py`).
- **Başlıklar:** Yalnızca `User-Agent`, `Content-Type`, `Content-Length` seçili alanlar olarak
  saklanır. `Accept:text/html` gibi iki nokta sonrası boşluksuz başlıklar RFC 7230'a uygun kabul
  edilir (`^\s*` sıfır boşlukla eşleşir). Gerçekten ayrıştırılamayan başlık satırı sayısı
  `malformed_header_lines` olarak raporlanır.
- **İçerik uzunluğu doğrulaması:** `Content-Length` başlığı bulunan kayıtlarda gövde bayt uzunluğu
  ile karşılaştırılır; uyuşmazlıklar `content_length_mismatches` olarak raporlanır. Başlık yoksa
  değer `NA`/`None` kalır (GET isteklerinde beklenen durumdur).
- **Geçersiz kayıtlar:** Geçersiz istek satırı veya başlık/gövde ayırıcı boş satırın bulunmadığı
  bloklar kayıt olarak **yayınlanmaz**; `invalid_records` sayacı ve örneklerle raporlanır.
  Sessizce normal veri sayılmaz.
- **Parmak izleri:**
  - `request_fingerprint = sha256(method + "\n" + normalized_url + "\n" + body)` — modelin
    görebildiği istek içeriği (URL + gövde).
  - `raw_fingerprint` — başlıklar dâhil tüm kanonik istek bloğu. Çerez/oturum farkları nedeniyle
    neredeyse tüm kayıtlar ham düzeyde benzersizdir.

## 4. Veri Denetimi Sonuçları (`reports/metrics/dataset_audit.json`)

Komut: `python -m src.dataset_loader --raw-dir data/raw`

| Ölçüt | Değer |
|---|---:|
| Toplam kayıt | 97.065 |
| Normal kayıt | 72.000 |
| Anormal kayıt | 25.065 |
| Anormal oranı | %25,82 |
| Geçersiz kayıt | 0 |
| Ayrıştırılamayan başlık satırı | 0 |
| `Content-Length` uyuşmazlığı | 0 |
| HTTP metotları (tüm veri) | GET: 71.088; POST: 25.580; PUT: 397 |

### 4.1 Dosya/bölüm bazında dağılım

| Bölüm (dosya) | Kayıt | GET | POST | PUT | Benzersiz model parmak izi | Ham benzersiz kayıt |
|---|---:|---:|---:|---:|---:|---:|
| `normal_training` | 36.000 | 28.000 | 8.000 | 0 | 9.644 | 36.000 |
| `normal_test` | 36.000 | 28.000 | 8.000 | 0 | 9.622 | 36.000 |
| `anomalous_test` | 25.065 | 15.088 | 9.580 | 397 | 15.953 | 25.065 |
| **Toplam** | **97.065** | **71.088** | **25.580** | **397** | **34.593** | **97.065** |

### 4.2 Eksik/boş değerler ve tekrarlar

- `content_type` ve `content_length_declared`: 71.088 kayıtta yok — bunların tamamı gövdesiz GET
  istekleridir; eksik veri değil, HTTP yapısının doğal sonucudur.
- Boş gövde: 71.088 kayıt (tüm GET'ler). POST/PUT kayıtlarının tamamında gövde vardır.
- Eksik `url`, `method`, `user_agent` veya `partition`: **0**.
- Ham düzeyde birebir kopya: **0** (tüm 97.065 ham parmak izi benzersizdir).
- Model-girdisi parmak izi (`method + url + body`): 34.593 benzersiz; 62.472 kayıt başka bir
  kayıtla aynı parmak izini paylaşır. En sık tekrarlanan parmak izi 2.000 kez görülür (normal
  trafikteki tekrarlayan bir istek). Bu tekrarlar **silinmemiştir**; çünkü gerçek trafik
  dağılımının parçasıdır ve resmi bölümleri korumak gerekir.

### 4.3 Bölümler arası örtüşme (denetim)

`request_fingerprint` kesişimleri:

| Bölüm çifti | Ortak benzersiz parmak izi | Sol kayıt | Sağ kayıt |
|---|---:|---:|---:|
| `normal_training` ↔ `normal_test` | 626 | 26.694 | 26.704 |
| `anomalous_test` ↔ `normal_training` | 0 | 0 | 0 |
| `anomalous_test` ↔ `normal_test` | 0 | 0 | 0 |

Yorum: Resmi `normalTrafficTest.txt` içindeki normal isteklerin büyük bölümü, eğitim dosyasındaki
aynı `(method, url, body)` üçlüsüne sahip isteklerle içerik olarak örtüşür (oturum çerezleri
farklı olduğu için ham kayıtlar benzersizdir). Bu durum resmi dağıtımın doğasıdır. Model
geliştirmede bu örtüşme nedeniyle:

1. Eğitim ile doğrulama-normal arasında parmak izi kesişimi **sıfırdır** (grup bazlı bölümleme).
2. Resmi test dosyası **bozulmadan** dokunulmamış test seti olarak korunur.
3. `evaluate.py`, eğitimle örtüşen test-normal kayıtlarını dışlayan bir **duyarlılık analizi**
   ayrıca raporlar; birincil sonuç resmi test setinin tamamı üzerindendir.

### 4.4 Veri setinde bulunmayan alanlar

Aşağıdaki alanlar CSIC 2010 ham dosyalarında **yoktur** ve eğitimde asla uydurulmaz:

- `status_code` (HTTP yanıt durum kodu)
- `timestamp` (istek zamanı)
- `client_ip` (istemci IP adresi)
- `request_rate` (istek hızı)
- `failed_request_ratio` (başarısız istek oranı)
- `response_size`
- kayıt bazında `attack_category` (yalnızca dosya bazlı normal/anormal etiketi vardır)

Bu nedenle birincil model (`core-http-v1`) yalnızca `method` ve normalize `url` alanlarından
türetilen 15 özellikle eğitilir; `status_code`, `request_rate`, `failed_request_ratio` ekleyen
`behavioral-v1` profili ayrı bir sentetik simülasyon modeli olarak tutulur (bkz.
`docs/INTEGRATION_CONTRACT.md`, `docs/MODEL_CARD.md`).

## 5. Bölümleme (`reports/metrics/split_statistics.json`)

Amaç: doğrulama setini hiperparametre seçimi ve eşik kalibrasyonu için kullanmak; dokunulmamış
test setini yalnızca nihai değerlendirmede açmak; eğitim ↔ doğrulama-normal arasında veri
sızıntısını önlemek.

- **Seed:** 42; deterministik SHA-256 kova ataması (satır sırasından bağımsız).
- **Normal eğitim verisi:** `normalTrafficTraining.txt` kayıtları `request_fingerprint` gruplarına
  ayrılır; her grup hash kovasıyla %80 eğitim / %20 doğrulama-normal olarak bölünür. Aynı parmak
  izine sahip kayıtlar aynı tarafta kalır.
- **Anormal veri:** `anomalousTrafficTest.txt` kayıtları `record_id + fingerprint` hash kovasıyla
  %40 doğrulama-anormal / %60 test-anormal olarak bölünür.
- **Test-normal:** `normalTrafficTest.txt` dosyasının tamamı (36.000 kayıt) dokunulmadan
  test-normal olarak kullanılır.
- **Test seti:** test-normal + test-anormal (50.970 kayıt; %29,37 anormal).

| Bölüm | Kayıt | Normal | Anormal | GET | POST | PUT | Benzersiz parmak izi |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eğitim (`train`) | 26.991 | 26.991 | 0 | 20.527 | 6.464 | 0 | 7.714 |
| Doğrulama-normal | 9.009 | 9.009 | 0 | 7.473 | 1.536 | 0 | 1.930 |
| Doğrulama-anormal | 10.095 | 0 | 10.095 | 6.110 | 3.826 | 159 | 7.099 |
| **Doğrulama (toplam)** | **19.104** | **9.009** | **10.095** | 13.583 | 5.362 | 159 | 9.029 |
| Test-normal | 36.000 | 36.000 | 0 | 28.000 | 8.000 | 0 | 9.622 |
| Test-anormal | 14.970 | 0 | 14.970 | 8.978 | 5.754 | 238 | 10.041 |
| **Test (toplam, dokunulmamış)** | **50.970** | **36.000** | **14.970** | 36.978 | 13.754 | 238 | 19.663 |

### 5.1 Bölümleme sonrası sızıntı kontrolleri

| Kontrol | Ortak benzersiz parmak izi | Sol kayıt | Sağ kayıt |
|---|---:|---:|---:|
| Eğitim ↔ doğrulama-normal | **0** | 0 | 0 |
| Eğitim ↔ test-normal | 501 | 19.562 | 19.560 |
| Doğrulama-normal ↔ test-normal | 125 | 7.132 | 7.144 |
| Eğitim ↔ doğrulama-anormal | 0 | 0 | 0 |
| Eğitim ↔ test-anormal | 0 | 0 | 0 |
| Doğrulama-anormal ↔ test-anormal | 1.187 | 4.061 | 5.648 |

- Eğitim ile doğrulama-normal **tamamen ayrıktır** (sızıntı yoktur).
- Normal/anormal sınıfları arasında `(method, url, body)` parmak izi örtüşmesi yoktur.
- Test-normal ile eğitim/doğrulama-normal arasındaki örtüşme, resmi `normalTrafficTraining` ve
  `normalTrafficTest` dosyaları arasındaki doğal tekrardan kaynaklanır. Hiçbir kayıt silinmez;
  resmi test seti korunur ve duyarlılık analiziyle ayrıca raporlanır.
- Bölümleme `src/dataset_loader.py` içindeki `split_csic_dataset` ile her çalıştırmada aynı
  sonucu üretir; testlerde satır sırası değiştirildiğinde bile aynı kayıtların aynı bölüme
  atandığı doğrulanır (`tests/test_dataset_loader.py`).

## 6. Veri Kalitesi Kararları

1. **Ham dosyalar değiştirilmez:** Resmi dosyalara dokunulmaz; tüm dönüşümler kod içinde yapılır.
2. **Latin-1 çözümleme:** Veri setinde Türkçe/İspanyolca karakterler ve yüzde-kodlu baytlar
   bulunduğundan bayt kaybı olmadan çözümleme için Latin-1 kullanılır.
3. **Tekrarlar korunur:** Tekrarlayan istekler gerçek trafik dağılımının parçasıdır; silinmesi
   normal profil dağılımını yapay biçimde değiştirir. Bunun yerine grup bazlı bölümleme ve
   duyarlılık analizi uygulanır.
4. **Etiket sızıntısı yok:** `label` yalnızca dosya üyeliğinden atanır ve model özelliklerine
   dâhil edilmez. Saldırı türü etiketi veride olmadığı için CSIC üzerinde tür bazlı metrik
   üretilmez; tür bazlı senaryo değerlendirmesi yalnızca açıkça sentetik fixture'larla yapılır.
5. **Yeniden üretilebilirlik:** Veri indirme, ayrıştırma, bölümleme ve denetim komutları
   `README.md` ve `PROJECT_STATUS.md` içinde listelenir; tüm çıktılar `reports/metrics/`
   altında JSON olarak saklanır.
