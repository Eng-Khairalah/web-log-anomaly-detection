# Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti

**Kişi 1 (Veri ve Makine Öğrenmesi) Akademik Rapor Bölümleri — Bölüm 2, 3, 4 ve 8**

| Alan | Bilgi |
|---|---|
| Ders | Yazılım Güvenliği — Dönem Projesi |
| Proje başlığı | Uygulama Katmanı Log Analizi ve Isolation Forest (İzolasyon Ormanı) ile Anomali Tespiti |
| Sorumlu | Kişi 1 — Veri ve Makine Öğrenmesi |
| Bu dosyanın kapsamı | Bölüm 2, 3, 4 ve 8 |
| Depo / dal | `https://github.com/Eng-Khairalah/web-log-anomaly-detection` — `feature/ml-pipeline` |
| Rapor tarihi | 16 Aralık 2026 |
| Kaynak dosya | `reports/person1_report.md` (DOCX: `reports/person1_report.docx`, `scripts/build_report_docx.py`) |
| Biçim | Times New Roman 12 pt, 1,5 satır aralığı, A4 |

> **Kapsam notu.** Bu rapor yalnızca Kişi 1'in sorumluluğundaki Bölüm 2, 3, 4 ve 8'i içerir.
> Bölüm 1 (Giriş), Bölüm 5 (Sistem Mimarisi ve Log Analizi), Bölüm 6 (Gerçek Zamanlı Tespit ve
> Uyarı Sistemi), Bölüm 7 (Saldırı Senaryoları ve Sistem Testleri) ve Bölüm 9 (Tamamlanma
> Kriterleri) ortak veya Kişi 2 sorumluluğundadır ve bu dosyaya dâhil edilmemiştir. Bu rapordaki
> tüm sayısal değerler, depodaki `reports/metrics/` altında saklanan JSON/CSV çıktılarından ve
> gerçekten çalıştırılmış komutlardan alınmıştır; hiçbir veri, metrik veya atıf uydurulmamıştır.

## Bölüm 2 — Anomali Tespitinin Teorik Temelleri

### 2.1 Uygulama katmanında anomali tespiti

Bir web uygulamasına yönelik HTTP trafiği, istemcilerin belirli bir protokol ve uygulama mantığı
çerçevesinde gönderdiği isteklerden oluşur. Her istek bir HTTP metodu (`GET`, `POST`, `PUT`,
`DELETE` vb.), bir hedef URI (yol ve sorgu dizesi), başlıklar, isteğe bağlı bir gövde ve — erişim
loglarında — bir yanıt durum kodu ile zaman damgası taşır. Normal kullanım, uygulamanın beklediği
sayfa, form ve parametre yapılarını izler; saldırı girişimleri ise bu dağılımın dışına çıkan
yapılar üretir: örneğin sorgu parametrelerine eklenen SQL parçaları, `<script>` etiketleri,
rastgele dizin adlarına yapılan yoğun istekler veya beklenmeyen gövde içerikleri.

Uygulama katmanı (HTTP) anomali tespiti, ağ paketi düzeyindeki imza tabanlı sistemlerden farklı
olarak, uygulamanın gerçekten gördüğü istek yapısını inceler. Bu yaklaşımın iki temel güçlüğü
vardır. Birincisi, saldırıların sürekli değişmesi nedeniyle etiketli saldırı örnekleriyle
eğitilmiş denetimli bir sınıflandırıcı yeni saldırı türlerine karşı kırılgan olabilir. İkincisi,
gerçek loglarda saldırı örnekleri normal trafiğe kıyasla son derece seyrektir (yüksek sınıf
dengesizliği); bu da doğruluk (accuracy) gibi ölçütlerin yanıltıcı olmasına yol açar. Bu nedenle
bu projede **normal trafiğin yoğun olduğu bir veri kümesiyle eğitilen, denetimsiz (unsupervised)
bir anomali tespiti yaklaşımı** benimsenmiştir.

Chandola, Banerjee ve Kumar (2009), anomali tespiti yöntemlerini genel bir çerçevede inceleyerek
anomalileri noktasal, bağlamsal ve kolektif anomaliler olarak sınıflandırır. HTTP trafiğinde
tek bir istek noktasal bir anomali olabileceği gibi, aynı istemcinin kısa sürede ürettiği çok
sayıda başarısız dizin isteği kolektif bir anomali davranışı oluşturur. Bu proje, iki farklı
özellik profilini bu ayrımla uyumlu biçimde kullanır: yalnızca istek metodu ve URL yapısından
beslenen birincil `core-http-v1` profili ile istek hızı ve başarısız istek oranı gibi bağlamsal
sinyalleri ekleyen, ancak yalnızca sentetik simülasyon verisiyle eğitilen tamamlayıcı
`behavioral-v1` profili.

### 2.2 Isolation Forest algoritması

Isolation Forest, Liu, Ting ve Zhou (2008, 2012) tarafından önerilen, ağaç tabanlı ve denetimsiz
bir anomali tespiti algoritmasıdır. Temel sezgisi, azınlıkta bulunan anormal gözlemlerin normal
gözlemlerden çok daha az sayıda rastgele bölmeyle "izole edilebilmesi"dir. Algoritma, veri
kümesinden rastgele seçilen küçük bir alt örneklem üzerinde çok sayıda **izolasyon ağacı** (iTree)
oluşturur. Her ağaç düğümünde rastgele bir özellik seçilir ve bu özelliğin gözlenen en küçük ve
en büyük değerleri arasında rastgele bir bölme değeri belirlenir; gözlem bölme değerinin altında
veya üstünde kalacak biçimde iki alt düğüme ayrılır. Bu işlem, düğümde tek gözlem kalana veya
önceden belirlenen derinlik sınırına ulaşılana kadar yinelenir.

Bir x gözlemi için izolasyon ağacındaki yol uzunluğu h(x), kökten yaprağa kadar geçilen kenar
sayısıdır. Anormal bir gözlem, normal gözlemlere kıyasla daha erken bir ayrışma noktasında tek
başına kalma eğiliminde olduğundan yol uzunluğu daha kısadır. Ağaçların ortalama yol uzunluğu
E[h(x)] ile bir dış düğümün beklenen arama maliyeti olan c(n) karşılaştırılarak normalize edilmiş
anomali skoru hesaplanır:

`c(n) = 2·H(n − 1) − 2·(n − 1)/n` ve `s(x, n) = 2^(−E[h(x)] / c(n))`

Burada H(n) harmonik sayıyı, n alt örneklem boyutunu gösterir. Yukarıdaki klasik skor biçiminde
s(x, n) değeri 1'e yaklaştıkça gözlem daha anormal, 0'a yaklaştıkça daha normal kabul edilir.
scikit-learn (Pedregosa vd., 2011) uygulamasında `score_samples(X)` bu değerin negatifine karşılık
gelecek biçimde döndürülür; yani daha düşük `score_samples` değeri daha anormal bir gözlemi
gösterir. Bu projede skor yönünü açık ve tutarlı kılmak için:

`anomaly_score = −IsolationForest.score_samples(X)`

olarak tanımlanmıştır. Böylece **büyük skor her zaman daha anormal** anlamına gelir. Bu skor bir
olasılık değildir; yalnızca göreli bir anormallik sırası ve eşik kararı için kullanılır. Eşik
kararı katı biçimde `is_anomaly = anomaly_score > threshold` olarak uygulanır; skorun eşiğe eşit
olması normal kabul edilir.

scikit-learn `IsolationForest` uygulaması `decision_function(X) = score_samples(X) − offset_`
hesabını yapar. Bu projedeki skor yönüyle bu eşitlik `decision_function = threshold − anomaly_score`
biçimine dönüşür; dolayısıyla `anomaly_score > threshold` koşulu `decision_function < 0` koşuluyla
eşdeğerdir. `contamination` parametresi ağaçların yapısını değil, yalnızca scikit-learn'ün yerleşik
`offset_` değerini (dolayısıyla yerleşik karar eşiğini) değiştirir. Bu projede eşik, doğrulama
verisinden ayrı bir kalibrasyon politikasıyla seçilip artefaktta açıkça saklandığı için
`contamination` parametresi `auto` bırakılmış; bu davranış Bölüm 4.5'te deneysel olarak
doğrulanmıştır.

Isolation Forest'ın bu proje için seçilmesinin başlıca nedenleri şunlardır: (i) eğitim sırasında
yalnızca normal trafiğe ihtiyaç duyar ve saldırı etiketlerine bağımlı değildir; (ii) doğrusal
olmayan ve çok boyutlu özellik uzayında ölçekleme duyarsız, ağaç tabanlı bir bölümleme yapar;
(iii) eğitim ve çıkarım maliyeti orta ölçekli günlük analizi için yönetilebilirdir; (iv) skor
üretimi hızlıdır ve akan trafikte istek bazında değerlendirmeye uygundur. Öte yandan Isolation
Forest, hangi özelliğin anormalliğe ne kadar katkıda bulunduğunu doğal olarak açıklamaz; bu
nedenle bulgular HTTP metodu gibi gruplar üzerinden ve özellik profili sınırları içinde
yorumlanmalıdır.

### 2.3 Eşik değeri, kalibrasyon ve karar kuralı

Anomali skoru sürekli bir değer olduğundan ikili karar için bir eşik değerine ihtiyaç vardır.
Eşiğin test verisinde seçilmesi, test sonuçlarının iyimser ve yanlı olmasına yol açar; bu nedenle
bu projede eşik **yalnızca doğrulama setinde** kalibre edilmiştir. Kullanılan politika
`maximize_validation_f1_subject_to_fpr_budget` olarak adlandırılmıştır: doğrulama setindeki
gözlenen benzersiz skor değerleri aday eşik olarak değerlendirilir; yanlış pozitif oranı (FPR)
hedef bütçeyi (varsayılan olarak 0,05) aşmayan adaylar arasından doğrulama F1 skorunu en
büyükleyen eşik seçilir. Eşitlik durumunda sırasıyla daha düşük FPR, daha yüksek duyarlılık
(recall) ve daha yüksek eşik tercih edilir. Karar kuralı katı büyüktür (`>`); bu nedenle karar
yalnızca gözlenen skor değerlerinde değişir ve aykırı skorların tekrar ettiği (berabere kaldığı)
durumlarda F1 ile FPR arasında ödünleşim oluşabilir. Nihai üretim eşiği 0,538440 olarak
kalibre edilmiş ve test değerlendirmesi boyunca sabit tutulmuştur.

### 2.4 Sınıf dengesizliği ve değerlendirme ölçütleri

Anomali tespiti pratiğinde normal kayıtlar anormal kayıtlardan çok daha fazladır. Bu nedenle
yalnızca doğruluk oranına bakmak yanıltıcıdır: tüm istekleri normal sayan bir model yüksek
doğruluk elde edebilirken hiçbir saldırıyı yakalamaz. Bu projede karışıklık matrisi (TP, TN, FP,
FN) üzerinden kesinlik (precision), duyarlılık (recall/TPR), F1 skoru, doğruluk, özgüllük
(specificity/TNR), yanlış pozitif oranı (FPR), yanlış negatif oranı (FNR), dengeli doğruluk
(balanced accuracy), ROC-AUC ve kesinlik-duyarlılık eğrisi altında kalan alan (PR-AUC)
hesaplanmaktadır. ROC eğrisi sınıf dengesinden bağımsız bir sıralama ölçütü sunarken (Fawcett,
2006), Saito ve Rehmsmeier (2015) dengesiz veri kümelerinde kesinlik-duyarlılık (PR) eğrisinin
ROC eğrisine kıyasla daha bilgilendirici olduğunu göstermiştir. Bu nedenle hiperparametre
seçiminde birincil ölçüt doğrulama PR-AUC'si, eşitlik durumunda doğrulama ROC-AUC'si kullanılmış;
test setinde ise tüm ölçütler birlikte raporlanmıştır. PR eğrisinin rastgele sınıflandırıcı için
taban çizgisi, test setindeki anomali oranı olan 0,2937'dir.

### 2.5 Sızıntı önleme ve değerlendirme protokolü

Denetimsiz bir modelde bile değerlendirme sızıntısı ciddi bir risk taşır: aynı istek birden fazla
bölümde yer alırsa model bu isteği "tanıdığı" için yapay biçimde iyi performans gösterebilir.
Bu projede uygulanan protokol dört ilkeye dayanır:

1. **Grup bazlı bölümleme:** Normal eğitim verisi, aynı istek parmak izine sahip kayıtlar aynı
   tarafta kalacak biçimde deterministik olarak eğitim ve doğrulama-normal kümelerine ayrılır.
   Anormal kayıtlar ise deterministik olarak doğrulama ve test kümelerine bölünür.
2. **Yalnızca eğitimde fit:** Ön işleme dönüşümleri ve model yalnızca eğitim normal kayıtları
   üzerinde fit edilir. Etiketler model girdisi olarak kullanılmaz.
3. **Doğrulama ile seçim ve kalibrasyon:** Hiperparametre seçimi ve eşik kalibrasyonu yalnızca
   doğrulama setinde yapılır; test bölümleri bu aşamalarda hiçbir biçimde kullanılmaz.
4. **Dokunulmamış test ve duyarlılık analizi:** Resmi test dosyası bozulmadan bırakılır. Eğitim
   verisiyle doğal olarak örtüşen normal test kayıtları silinmez; resmi sonuçların yanında bu
   örtüşmeyi dışlayan duyarlılık analizleri de raporlanır. Sentetik davranışsal profilin
   sonuçları gerçek CSIC 2010 sonuçlarından ayrı dosyalarda ve ayrı başlıklar altında tutulur.

## Bölüm 3 — Veri Seti, Özellik Çıkarma ve Ön İşleme

### 3.1 CSIC 2010 HTTP Dataset'in temini ve kökeni

Projede İspanya Ulusal Araştırma Konseyi Bilgi Güvenliği Enstitüsü (CSIC) tarafından yayımlanan
**HTTP Dataset CSIC 2010** kullanılmıştır (Torrano-Giménez, Pérez-Villegas ve Álvarez Marañón,
2010). Veri seti, bir e-ticaret uygulamasına yönelik normal trafik ile SQL Injection, XSS, buffer
overflow, CRLF enjeksiyonu, dosya ifşası ve dizin tarama gibi saldırıları içeren anormal
isteklerden oluşur. Resmi dosyalar yalnızca ikili normal/anormal etiketi taşır; kayıt bazında
saldırı türü etiketi **yoktur**.

Resmi indirme adreslerine doğrudan erişilemediğinden üç arşiv, Internet Archive (Wayback Machine)
üzerindeki resmi CSIC yakalamalarından indirilmiş, arşivlerin SHA-256 özetleri doğrulanmış ve
Windows `tar.exe` ile çıkarılmıştır. Ek doğrulama olarak çıkarılan CRLF satır sonlu metin
dosyalarının SHA-256 özetleri, sabit commit'e (`fb9abf4cf69af49065ccb3978525b74ed3ca08b5`) bağlı
GitHub aynasındaki LF satır sonlu kopyalarla içerik düzeyinde birebir karşılaştırılmıştır.
Ayrıntılı köken bilgisi `data/raw/PROVENANCE.json` ve `docs/DATASET.md` dosyalarında yer alır.
Ham veri dosyaları lisans ve boyut nedenleriyle Git deposuna eklenmez; `scripts/acquire_dataset.py`
ile yeniden indirilir ve `data/raw/` altında tutulur.

**Tablo 3.1 — CSIC 2010 resmi ham dosyaları ve SHA-256 doğrulaması**

| Ham dosya | Kayıt sayısı | Bölüm | Çıkarılan CRLF boyutu (bayt) | Çıkarılan dosya SHA-256 |
|---|---|---|---|---|
| `normalTrafficTraining.txt` | 36.000 normal | Eğitim/doğrulama normal | 20.640.988 | `d3344377d4721b03b906ca232ab44bfd81b9c1356f967ec9d348532ec420f000` |
| `normalTrafficTest.txt` | 36.000 normal | Test normal | 20.599.204 | `f4526669566789be7fd99f79e1bc2989ab39e74ab7ed5d667621fe23dce4ea6f` |
| `anomalousTrafficTest.txt` | 25.065 anormal | Doğrulama/test anormal | 16.090.299 | `ec77d784966896330869c5b596ede6a716101c14b5f139144915bb10822a03e1` |

### 3.2 Veri denetimi ve kalite bulguları

`src/dataset_loader.py` ve `reports/metrics/dataset_audit.json` üzerinden yapılan denetimde elde
edilen temel bulgular Tablo 3.2'de özetlenmiştir. Üç ham dosyada toplam **97.065** kayıt
bulunmaktadır: 72.000 normal ve 25.065 anormal kayıt (anormal oranı %25,82). Ayrıştırma
sırasında geçersiz kayıt, ayrıştırılamayan başlık satırı veya `Content-Length` uyuşmazlığı
saptanmamıştır (her biri 0). HTTP metodu dağılımı tüm veri kümesinde GET 71.088, POST 25.580 ve
PUT 397'dir.

**Tablo 3.2 — CSIC 2010 veri denetimi özeti (`reports/metrics/dataset_audit.json`)**

| Denetim ölçütü | Değer | Yorum |
|---|---|---|
| Toplam kayıt | 97.065 | Üç resmi dosyanın toplamı |
| Normal / anormal kayıt | 72.000 / 25.065 | Anormal oranı %25,82 |
| HTTP metodu dağılımı | GET 71.088; POST 25.580; PUT 397 | PUT yalnızca anormal dosyada |
| Geçersiz kayıt | 0 | Sessizce normal sayılan kayıt yok |
| Ayrıştırılamayan başlık satırı | 0 | Toleranslı başlık ayrıştırması ile |
| `Content-Length` uyuşmazlığı | 0 | Gövde bayt uzunluğu başlıkla tutarlı |
| Boş gövde | 71.088 | Tümü gövdesiz GET istekleri; eksik veri değil |
| `content_type` / `content_length_declared` eksikliği | 71.088 | Gövdesiz GET isteklerinde doğal olarak yok |
| Ham düzeyde birebir kopya | 0 | Ham parmak izleri (başlıklar dâhil) benzersiz |
| Benzersiz model parmak izi | 34.593 | `sha256(method + LF + normalized_url + LF + body)` |
| Model parmak izi paylaşan kayıt | 62.472 | Tekrarlar silinmedi; gerçek dağılımın parçası |
| En sık yinelenen parmak izi | 2.000 kayıt | Normal trafikteki tekrarlayan istek |
| Kayıt bazında saldırı kategorisi | Yok | Yalnızca normal/anormal ikili etiketi mevcut |
| Durum kodu, zaman, IP, istek hızı, yanıt boyutu | Yok | CSIC 2010'da bulunmaz; eğitimde uydurulmaz |

Bu bulgular iki önemli tasarım kararını doğrudan etkilemiştir. Birincisi, CSIC 2010'da durum
kodu, zaman damgası, istemci IP adresi, istek hızı ve yanıt bilgisi bulunmadığından birincil
model yalnızca **HTTP metodu ve normalize edilmiş URL'den** türetilebilen özellikleri kullanır;
standart Apache/Nginx erişim loglarında da bulunan ortak bilgi budur. İkincisi, kayıt bazında
saldırı türü etiketi bulunmadığından CSIC 2010 üzerinde SQL Injection, XSS veya dizin tarama
gibi tür bazlı doğruluk metrikleri üretilmez; CSIC'de yalnızca HTTP metoduna göre alt grup
analizi yapılabilir. Tür bazlı senaryo değerlendirmesi, yalnızca açıkça sentetik olarak
etiketlenmiş yerel simülasyon fixture'ları üzerinde ve gerçek veri sonuçlarından ayrı olarak
raporlanır.

### 3.3 Ayrıştırma, doğrulama ve URL normalizasyonu

CSIC 2010 dosyaları Latin-1 baytlarından oluşur ve resmi kopyada CRLF satır sonları kullanılır.
Ayrıştırıcı dosyaları Latin-1 olarak çözer (bayt kaybı olmaz) ve satır sonlarını LF'ye normalize
eder. Kayıt sınırları naif boş satır bölmesiyle değil, `^METHOD <hedef> HTTP/\d(\.\d)?$`
desenine uyan yeni istek satırlarıyla belirlenir; çünkü POST/PUT isteklerinde başlıklar ile gövde
arasında zorunlu bir boş satır bulunur. Seçili başlıklar (`User-Agent`, `Content-Type`,
`Content-Length`) ayrıştırılır; gerçekten bozuk başlık satırları sayılır.

Resmi dosyalardaki istek hedefleri absolute-form (`http://localhost:8080/tienda1/...`)
biçimindedir. `src/url_normalization.py` ile şema, host ve port kısmı atılarak origin-form
(`/tienda1/...?sorgu`) elde edilir; böylece eğitimdeki URL biçimi ile Kişi 2'nin erişim
loglarından üreteceği origin-form istekler aynı özellikleri üretir. `Content-Length` bulunan
kayıtlarda gövdenin bayt uzunluğu başlıktaki değerle karşılaştırılır. Her kayıt için iki parmak
izi hesaplanır:

- `request_fingerprint = sha256(method + "\n" + normalized_url + "\n" + body)`: modelin
  görebildiği istek içeriğini (metot, URL ve gövde) temsil eder.
- `raw_fingerprint`: başlıklar dâhil tüm kanonik istek bloğunun parmak izidir.

Bu parmak izleri denetim, tekrar tespiti ve bölümleme sızıntı kontrollerinde kullanılır.

### 3.4 Eğitim, doğrulama ve test bölümlemesi

Bölümleme `src/dataset_loader.py` içindeki `split_csic_dataset` fonksiyonu ile seed 42 sabit
tutularak deterministik SHA-256 kova atamasıyla yapılır ve satır sırasından bağımsızdır.
Normal eğitim dosyasındaki kayıtlar `request_fingerprint` gruplarına ayrılır; her grup %80 eğitim
ve %20 doğrulama-normal kümesine atanır; aynı parmak izine sahip kayıtlar aynı tarafta kalır.
Anormal test dosyasındaki kayıtlar `record_id + fingerprint` kovalarıyla %40 doğrulama-anormal ve
%60 test-anormal olarak bölünür. `normalTrafficTest.txt` dosyasının tamamı dokunulmamış test-normal
kümesi olarak korunur. Bu bölümlemede hiçbir kayıt silinmez.

**Tablo 3.3 — Bölümlere göre kayıt dağılımı (`reports/metrics/split_statistics.json`)**

| Bölüm | Kayıt | Normal | Anormal | GET | POST | PUT | Benzersiz parmak izi |
|---|---|---|---|---|---|---|---|
| Eğitim (`train`) | 26.991 | 26.991 | 0 | 20.527 | 6.464 | 0 | 7.714 |
| Doğrulama-normal | 9.009 | 9.009 | 0 | 7.473 | 1.536 | 0 | 1.930 |
| Doğrulama-anormal | 10.095 | 0 | 10.095 | 6.110 | 3.826 | 159 | 7.099 |
| **Doğrulama (toplam)** | **19.104** | **9.009** | **10.095** | 13.583 | 5.362 | 159 | 9.029 |
| Test-normal | 36.000 | 36.000 | 0 | 28.000 | 8.000 | 0 | 9.622 |
| Test-anormal | 14.970 | 0 | 14.970 | 8.978 | 5.754 | 238 | 10.041 |
| **Test (toplam, dokunulmamış)** | **50.970** | **36.000** | **14.970** | 36.978 | 13.754 | 238 | 19.663 |

Bölümleme sonrasında parmak izi kesişimleri denetlenmiştir. Eğitim ile doğrulama-normal arasında
parmak izi kesişimi **sıfırdır**; bu, hiperparametre seçimi ve eşik kalibrasyonunun görülmemiş
normal istekler üzerinde yapıldığını garanti eder. Eğitim ile test anormal veya doğrulama anormal
kümeleri arasında da kesişim yoktur. Buna karşılık resmi `normalTrafficTraining` ve
`normalTrafficTest` dosyaları arasında doğal tekrarlar nedeniyle eğitim ile test-normal arasında
501 benzersiz parmak izi (19.562 / 19.560 kayıt) ve doğrulama-normal ile test-normal arasında
125 benzersiz parmak izi (7.132 / 7.144 kayıt) örtüşmesi vardır. Bu örtüşmeler resmi test setini
bozmamak için silinmemiş, bunun yerine Bölüm 8.4'teki duyarlılık analizleriyle etkileri ayrıca
raporlanmıştır. Doğrulama ve test anormal kümeleri arasında 1.187 ortak parmak izi bulunur;
anormal kayıtlar hiçbir koşulda atılmaz.

### 3.5 Özellik çıkarma: iki ayrı profil

Özellik çıkarımı `src/feature_extractor.py` modülünde tek bir ortak yoldan
(`extract_feature_frame`) yapılır; eğitim sırasında DataFrame, tahmin sırasında istek sözlükleri
aynı doğrulama ve hesaplama fonksiyonlarından geçirilir. Özellik şeması sürümü `1.0`, sözleşme
sürümü `request-schema-v1`'dir. İki profil tanımlanmıştır:

- **`core-http-v1` (birincil):** Yalnızca `method` ve `url` alanlarından üretilen 15 özellik
  (1 kategorik + 14 sayısal). CSIC 2010'dan ve standart erişim loglarından birebir aynı biçimde
  hesaplanabilir. Gerçek veri eğitimi ve değerlendirmesi bu profille yapılır.
- **`behavioral-v1` (tamamlayıcı, yalnızca sentetik):** Çekirdek 15 özelliğe ek olarak
  `status_code`, `request_rate` ve `failed_request_ratio` alanlarını (toplam 18 özellik, 1
  kategorik + 17 sayısal) kullanır. Bu alanlar CSIC 2010'da bulunmadığından bu profil yalnızca
  `src/behavioral_data.py` tarafından üretilen sentetik yerel simülasyon verisiyle eğitilir ve
  değerlendirilir; gerçek CSIC 2010 sonuçlarıyla asla birleştirilmez.

**Tablo 3.4 — `core-http-v1` özellik şeması (15 özellik)**

| # | Özellik | Tip | Tanım |
|---|---|---|---|
| 1 | `method` | Kategorik | Büyük harfe çevrilmiş HTTP metodu (GET, POST, ...) |
| 2 | `url_length` | Sayısal | Normalize hedefin (`path` + varsa `?query`) ham karakter uzunluğu |
| 3 | `path_length` | Sayısal | Yolun (`path`) karakter uzunluğu |
| 4 | `query_length` | Sayısal | Sorgu dizesinin karakter uzunluğu; yoksa 0 |
| 5 | `path_segment_count` | Sayısal | Boş olmayan yol parçalarının sayısı (`/a/b` için 2) |
| 6 | `max_path_segment_length` | Sayısal | En uzun yol parçasının karakter uzunluğu |
| 7 | `query_param_count` | Sayısal | `&` ile ayrılmış boş olmayan sorgu parametresi sayısı |
| 8 | `max_param_value_length` | Sayısal | En uzun parametre değerinin decode edilmiş uzunluğu |
| 9 | `encoded_char_count` | Sayısal | Ham hedefteki `%XX` biçimli yüzde-kodlu bayt sayısı |
| 10 | `encoded_char_ratio` | Sayısal | `encoded_char_count / url_length` (bölen sıfırsa 0.0) |
| 11 | `special_char_count` | Sayısal | Decode edilmiş hedefte seçili özel karakter kümesinin eleman sayısı |
| 12 | `special_char_ratio` | Sayısal | `special_char_count / len(decoded_url)` (boşsa 0.0) |
| 13 | `digit_count` | Sayısal | Decode edilmiş hedefteki rakam sayısı |
| 14 | `digit_ratio` | Sayısal | `digit_count / len(decoded_url)` (boşsa 0.0) |
| 15 | `unique_char_count` | Sayısal | Decode edilmiş hedefteki farklı karakter sayısı |

Özel karakter kümesi kesme işareti, çift tırnak, küçüktür/büyüktür, parantezler, noktalı virgül,
küme parantezleri, köşeli parantezler, dikey çizgi, ters bölü, düzeltme işareti, dolar işareti
ve ters tırnak karakterlerinden oluşur. Bu küme bir saldırı imzası veya anahtar kelime listesi
değil, genel noktalama kompozisyonu göstergesidir; `UNION`, `SELECT`, `script` gibi anahtar
kelimeler sayılmaz. Yüzde-kodlama çözülmeden önce ve çözüldükten sonra ilgili istatistikler ayrı
ayrı hesaplanır; decode işlemi UTF-8 ile ve geçersiz dizilerde `errors="replace"` ile yapılır.

Girdi doğrulaması sıkıdır: `method` ve `url` zorunludur; `method` RFC 7230 token karakterlerine
uymalıdır, `url` boş olamaz ve CR/LF/NUL içeremez. İsteğe bağlı `timestamp`, `client_ip`,
`status_code`, `request_length`, `body`, `user_agent`, `request_rate` ve `failed_request_ratio`
alanları verilirse doğrulanır; `client_ip`, `timestamp`, `user_agent` ve `body` hiçbir biçimde
model özelliği olarak kullanılmaz. `client_ip` yalnızca `ipaddress` ile doğrulanır ve hata
mesajlarına dahi yazılmaz. Sözleşmede tanımlı olmayan ek alanlar yok sayılır. Geçersiz herhangi
bir kayıtta `InvalidRequestError` (ValueError alt sınıfı) yükseltilir ve toplu çağrı atomiktir:
tüm kayıtlar önce doğrulanır, sonra tek seferde skorlanır ve giriş sırası korunur.

### 3.6 Ön işleme hattı

Ön işleme `src/preprocessor.py` modülünde scikit-learn `ColumnTransformer` ile kurulur. Kategorik
`method` sütunu `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` ile kodlanır;
sayısal sütunlar `SimpleImputer(strategy="median", keep_empty_features=True)` ile eksik
değerlerde eğitim medyanına doldurulur. Eğitim normal verisinde yalnızca GET ve POST bulunduğu
için `PUT` gibi eğitimde görülmeyen metotlar `handle_unknown="ignore"` sayesinde sıfır vektörle
kodlanır ve hata oluşturmaz. Çekirdek profilde tüm sayısal özellikler her istekte hesaplandığı
için NaN oluşmaz; davranışsal profilde eksik `status_code`, `request_rate` veya
`failed_request_ratio` değerleri eğitim medyanıyla doldurulur.

Ağaç tabanlı Isolation Forest tek özellik üzerinde eşik bölmeleri yaptığından, her özelliğin
monoton (örneğin standartlaştırma gibi) dönüşümlerine teorik olarak duyarsızdır. Bu nedenle
üretim hattında sayısal ölçeklendirme **yapılmamıştır**; bu karar Bölüm 4.5'te deneysel olarak
`StandardScaler` eklenmiş bir varyantla karşılaştırılarak doğrulanmıştır (maksimum mutlak skor
farkı 0,0). Ön işleme yalnızca eğitim verisiyle fit edilir ve modelle aynı `Pipeline` içinde
saklanır. Core profil için ön işleme çıktısı 16 sütun (`method_GET`, `method_POST` ve 14 sayısal
özellik), behavioral profil için 19 sütundur. Eğitim ve çıkarım aynı `Pipeline` ve aynı özellik
çıkarıcı kodunu kullandığından eğitim-çıkarım tutarlılığı (training-serving parity) korunur;
doğrulama setinin `Predictor` API'siyle yeniden skorlanması sonucu metadata'daki eğitim zamanı
doğrulama metrikleriyle birebir aynıdır (maksimum fark 0,0; Bölüm 8.1).

## Bölüm 4 — Isolation Forest Modeli, Eğitim ve Kalibrasyon

### 4.1 Eğitim hattı ve deneysel kurulum

Model eğitimi `src/train_model.py` modülü ile yürütülmektedir. Eğitim hattı şu adımlardan oluşur:
(i) CSIC 2010 ham dosyalarının yüklenmesi, doğrulanması ve deterministik bölümlenmesi; (ii)
eğitim, doğrulama-normal ve doğrulama-anormal bölümlerinden `core-http-v1` özellik çerçevelerinin
çıkarılması; (iii) yalnızca **26.991 eğitim normal kaydı** üzerinde her aday
`Pipeline(preprocessor, IsolationForest)` modelinin fit edilmesi (hiçbir anormal kayıt eğitimde
kullanılmaz); (iv) her aday için doğrulama skorlarının hesaplanması ve eşiğin doğrulama
setinde kalibre edilmesi; (v) adayların doğrulama PR-AUC'sine göre karşılaştırılması; (vi)
seçilen modelin kalibre edilmiş eşiğiyle birlikte Joblib artefaktı ve JSON metadata olarak
atomik biçimde kaydedilmesi.

Deneysel kurulumda kullanılan yazılım sürümleri: Python 3.13.5, NumPy 2.5.5, pandas 3.1.2,
SciPy 1.18.1, scikit-learn 1.10.0, joblib 1.6.0, Matplotlib 3.11.2, pytest 9.2.0. Rastgelelik
içeren tüm adımlar (`IsolationForest` `random_state`, bölümleme) 42 tohumuyla sabitlenmiştir;
bölümleme ayrıca satır sırasından bağımsız hash tabanlıdır. Eğitim verisi hiçbir zaman test
bölümlerini içermez ve `reports/metrics/split_statistics.json` bu durumu belgeler.

### 4.2 Hiperparametre araması

Hiperparametre araması 36 adaylı bir ızgara üzerinde yürütülmüştür: `n_estimators` ∈ {100, 200,
300}, `max_samples` ∈ {`auto`, 0.5, 0.75, 1.0} ve `max_features` ∈ {0.5, 0.75, 1.0}. Diğer
parametreler tüm adaylarda sabittir: `contamination="auto"`, `bootstrap=False`,
`random_state=42`. Her aday yalnızca eğitim normal verisiyle fit edilmiş, doğrulama skorları
üzerinden kendi eşiği kalibre edilmiş ve doğrulama setinde (9.009 normal + 10.095 anormal)
değerlendirilmiştir. Seçim ölçütü doğrulama PR-AUC'si, eşitlik durumunda doğrulama ROC-AUC'sidir;
test seti bu aşamada kullanılmamıştır. Arama toplamı olarak 96,45 saniye sürmüş ve tüm 36 adayın
sonuçları `reports/metrics/validation_results.json` ve `.csv` dosyalarında saklanmıştır.

36 adayın doğrulama PR-AUC değerleri 0,7336–0,7836 aralığında (medyan 0,7587), doğrulama F1
değerleri 0,3482–0,4369 aralığında (medyan 0,4107), doğrulama FPR değerleri ise 0,0176–0,04995
aralığında gerçekleşmiştir. FPR üst sınırı 0,05 hedef bütçesini aşmamakla birlikte skorların
kesikli (tekrarlı) yapısı nedeniyle bazı adaylarda gerçekleşen FPR hedefe çok yakın çıkmıştır.
Seçim ölçütüne göre en iyi aday **6 numaralı aday** olmuştur: `n_estimators=100`,
`max_samples=0.75`, `max_features=0.5`. Tablo 4.1 seçim ölçütüne göre ilk beş adayı ve en yüksek
doğrulama F1'ine ulaşan adayı göstermektedir.

**Tablo 4.1 — Doğrulama seti sonuçlarına göre öne çıkan adaylar (`validation_results.json`)**

| Sıra | Aday | `n_estimators` | `max_samples` | `max_features` | Eşik | Kesinlik | Duyarlılık | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (seçilen) | 6 | 100 | 0.75 | 0.5 | 0,53844 | 0,9239 | 0,2744 | 0,4231 | 0,0253 | 0,7537 | 0,7836 |
| 2 | 9 | 100 | 1.0 | 0.5 | 0,54107 | 0,9330 | 0,2677 | 0,4160 | 0,0215 | 0,7525 | 0,7826 |
| 3 | 22 | 200 | 1.0 | 0.75 | 0,53771 | 0,9320 | 0,2649 | 0,4125 | 0,0216 | 0,7473 | 0,7812 |
| 4 | 19 | 200 | 0.75 | 0.75 | 0,54041 | 0,9303 | 0,2672 | 0,4151 | 0,0224 | 0,7474 | 0,7804 |
| 5 | 16 | 200 | 0.5 | 0.75 | 0,54144 | 0,9251 | 0,2717 | 0,4201 | 0,0246 | 0,7478 | 0,7802 |
| En yüksek F1 | 15 | 200 | 0.5 | 0.5 | 0,53127 | 0,9117 | 0,2873 | 0,4369 | 0,0312 | 0,7088 | 0,7582 |

Tablo 4.1'de görüldüğü gibi 15 numaralı aday doğrulama F1'i açısından en yüksek değere (0,4369)
ulaşmasına karşın PR-AUC değeri 0,7582 ile seçilen adayın (0,7836) gerisindedir. Bu fark,
eşikten bağımsız sıralama kalitesini ölçen PR-AUC ile belirli bir eşikteki F1 arasındaki ayrımı
göstermektedir; seçim ölçütü önceden PR-AUC olarak tanımlandığı için 6 numaralı aday seçilmiştir.
Şekil 4.1, 36 adayın doğrulama PR-AUC ve kalibre eşikteki doğrulama F1 değerlerini
karşılaştırmaktadır.

![Şekil 4.1 — Doğrulama seti hiperparametre adaylarının PR-AUC ve F1 düzleminde karşılaştırması (36 aday; yıldız seçilen aday).](figures/validation_hyperparameter_search.png)

### 4.3 Eşik kalibrasyonu

Seçilen her aday için eşik, `calibrate_threshold` fonksiyonu ile doğrulama setinde kalibre
edilmiştir. Aday eşikler, doğrulama normal ve anormal skorlarının birleşimindeki benzersiz
değerlerdir (`n=19.104` skor için 3.282 benzersiz aday); katı `>` karar kuralı nedeniyle karar
yalnızca bu değerlerde değişir. FPR ≤ 0,05 kısıtını sağlayan adaylar arasından F1'i en büyükleyen
eşik seçilir; eşitlikte daha düşük FPR, sonra daha yüksek duyarlılık, sonra daha yüksek eşik
tercih edilir. Seçilen aday için kalibre edilen eşik **0,5384403345598547** olmuştur. Doğrulama
setindeki karışıklık matrisi Tablo 4.2'de, ayrıntılı doğrulama metrikleri Tablo 4.3'te
verilmiştir. Gerçekleşen doğrulama FPR'si 0,0253 (228 / 9.009) ile hedef bütçenin (0,05) oldukça
altındadır; bunun nedeni skorların tekrarlı yapısı nedeniyle bir sonraki benzersiz eşiğe geçişin
FPR'yi sıçratması ve F1'in bu noktada en yüksek olmasıdır.

**Tablo 4.2 — Seçilen modelin doğrulama seti karışıklık matrisi (eşik = 0,538440)**

| | Tahmin: Normal | Tahmin: Anomali |
|---|---:|---:|
| **Gerçek: Normal (9.009)** | TN = 8.781 | FP = 228 |
| **Gerçek: Anomali (10.095)** | FN = 7.325 | TP = 2.770 |

**Tablo 4.3 — Seçilen birincil modelin doğrulama seti metrikleri (`model_metadata.json`)**

| Ölçüt | Değer |
|---|---:|
| Kayıt sayısı (normal / anomali) | 19.104 (9.009 / 10.095) |
| TP / TN / FP / FN | 2.770 / 8.781 / 228 / 7.325 |
| Doğruluk (accuracy) | 0,6046 |
| Kesinlik (precision) | 0,9239 |
| Duyarlılık (recall / TPR) | 0,2744 |
| F1 skoru | 0,4231 |
| Özgüllük (specificity / TNR) | 0,9747 |
| Yanlış pozitif oranı (FPR) | 0,0253 |
| Yanlış negatif oranı (FNR) | 0,7256 |
| Dengeli doğruluk (balanced accuracy) | 0,6245 |
| ROC-AUC | 0,7537 |
| PR-AUC | 0,7836 |

Doğrulama setinde HTTP metoduna göre dağılım da incelenmiştir: GET isteklerinde (7.473 normal,
6.110 anomali) duyarlılık 0,4534, FPR 0,0305, kesinlik 0,9239, F1 0,6083, ROC-AUC 0,8720 ve
PR-AUC 0,8626'dır. POST isteklerinde (1.536 normal, 3.826 anomali) hiçbir istek eşiği aşmamıştır
(TP = 0, FP = 0, duyarlılık 0, FPR 0); PUT isteklerinde (0 normal, 159 anomali) yine TP = 0'dır.
Bu dağılım, Bölüm 8.3'teki test bulgularıyla tutarlıdır ve birincil modelin ayırt edici
sinyalinin ağırlıklı olarak GET URL yapılarından geldiğini göstermektedir.

### 4.4 Seçilen modelin doğrulama başarımı

Tablo 4.3'te özetlenen doğrulama başarımı, modelin görülmemiş doğrulama-normal isteklerinde
oldukça düşük yanlış pozitif oranıyla (FPR = 0,0253) çalıştığını, ancak anormal isteklerin
yalnızca %27,44'ünü yakalayabildiğini göstermektedir. Kesinlik 0,9239 ile yüksektir: modelin
anomali olarak işaretlediği isteklerin büyük çoğunluğu gerçekten anormaldir. Buna karşılık
duyarlılık 0,2744 ve F1 0,4231 düzeyindedir. Bu tablo, tek bir "doğruluk" sayısının
gizleyebileceği güvenlik açısından kritik bir gerçeği açıkça ortaya koymaktadır: model temkinli
davranmakta, az sayıda yanlış alarm üretmekte, fakat anormal isteklerin önemli bir kısmını
kaçırmaktadır. Doğrulama metrikleri hiperparametre seçimi ve eşik kalibrasyonu için kullanıldığı
için nihai ve yansız performans göstergesi değildir; nihai değerlendirme Bölüm 8'de dokunulmamış
test seti üzerinde yapılmıştır. Şekil 4.2, doğrulama setinde normal ve anormal skorların
dağılımını kalibre edilmiş eşikle birlikte göstermektedir.

![Şekil 4.2 — Doğrulama seti anomali skoru dağılımı ve doğrulama setinde kalibre edilmiş sabit eşik (0,538440).](figures/validation_score_threshold.png)

### 4.5 Ölçekleme ve `contamination` doğrulama deneyleri

Sayısal ölçeklendirmenin bu ağaç tabanlı model üzerindeki etkisini deneysel olarak doğrulamak
için seçilen hiperparametrelerle ve aynı eğitim verisiyle, ön işleme hattına `StandardScaler`
eklenmiş ikinci bir model fit edilmiş ve doğrulama skorları karşılaştırılmıştır. İki modelin
doğrulama skorları arasındaki maksimum mutlak fark 0,0 ve ortalama mutlak fark 0,0 olarak
ölçülmüştür; tüm skorlar 1e-12 toleransı içinde eşittir. Bu bulgu, üretim hattında sayısal
ölçekleme yapılmaması kararını destekler.

`contamination` parametresinin etkisini incelemek için aynı model yapısı `contamination` ∈
{`auto`, 0.01, 0.05, 0.10} değerleriyle yeniden fit edilmiş ve `score_samples` tabanlı anomali
skorları karşılaştırılmıştır. Tüm varyantlarda skorlar birebir aynı kalmıştır (seçilene göre
maksimum mutlak fark 0,0); değişen tek şey scikit-learn'ün yerleşik `offset_` değeri ve buna
bağlı yerleşik eşiktir. Tablo 4.4 bu değerleri göstermektedir. Üretimde bu yerleşik eşikler
kullanılmaz; karar her zaman artefaktta açıkça saklanan doğrulama-kalibre eşiği (0,538440) ile
verilir. Bu nedenle `contamination="auto"` seçimi modelin ağaç yapısını veya sıralama kalitesini
etkilemez.

**Tablo 4.4 — `contamination` varyantlarının yerleşik `offset_` ve eşik değerleri**

| `contamination` | Yerleşik `offset_` | Yerleşik eşik | Seçilene göre maksimum skor farkı |
|---|---:|---:|---:|
| `auto` | −0,500000 | 0,500000 | 0,0 |
| 0.01 | −0,576989 | 0,576989 | 0,0 |
| 0.05 | −0,537340 | 0,537340 | 0,0 |
| 0.10 | −0,509186 | 0,509186 | 0,0 |

### 4.6 Modelin kaydedilmesi, artefakt yapısı ve tahmin API'si

Seçilen model, `joblib.dump(..., compress=3)` ile atomik olarak (önce geçici dosya, sonra yer
değiştirme) `models/isolation_forest.joblib` dosyasına kaydedilmiştir. Artefakt 3.242.373 bayt
boyutundadır ve SHA-256 özeti
`e365698c5ed076367e89e30e17fd609027780048a7172b9cb39f01d89e66ff29`'dur. Joblib paketi bir
sözlük olup `artifact_version`, `model_version` (`1.0.0`), `profile` (`core-http-v1`),
`feature_schema_version`, sıralı `feature_columns`, `categorical_features`, `numeric_features`,
`preprocessor_output_features`, `pipeline` (fit edilmiş `Pipeline(preprocessor, IsolationForest)`),
`hyperparameters`, `threshold`, `threshold_calibration`, `threshold_direction`, `score_definition`,
`random_seed`, `training_rows`, `trained_at_utc` ve `dataset_checksums` anahtarlarını taşır.
İnsan-okunur `models/model_metadata.json` dosyası ise veri kökeni ve ham
dosya SHA-256 özetleri, bölümleme istatistikleri, hiperparametre ızgarası ve seçim sonuçları,
eşik kalibrasyonu, doğrulama metrikleri, ölçekleme ve `contamination` denetimleri, kütüphane
sürümleri, bilinen sınırlamalar ve gerçek kaynakça bilgilerini içerir.

`src/predictor.py` modülü, artefaktları yükleyen ve doğrulayan `Predictor` (birincil model) ile
`BehavioralPredictor` (tamamlayıcı sentetik model) sınıflarını sağlar. Yükleme sırasında artefakt
dosyasının SHA-256'sı metadata ile karşılaştırılır; paket anahtarları, profil, şema, sütun
sırası, ön işleme çıktısının sayısal/sonlu olması, metadata ile artefakt arasındaki eşik ve sürüm
tutarlılığı denetlenir. Herhangi bir eksik, bozuk veya tutarsız artefakt `ModelArtifactError`
istisnasıyla reddedilir. `Predictor.predict(request)` tek bir sözlük, `predict_batch(requests)`
ise aynı sırada sözlük listesi döndürür (`[]` girişi için `[]`). Çıktı sözleşmesi
`prediction-result-v1` olup `anomaly_score`, `threshold`, `is_anomaly`, `label` (`anomaly` veya
`normal`), `model_version` ve `profile` alanlarını içerir. Güvenilmeyen Joblib dosyaları
yüklenmemelidir; `joblib.load` pickle tabanlıdır ve yalnızca güvenilen yerel artefaktlar için
kullanılmalıdır. Birim testleri artefakt gidiş-dönüşünü, SHA-256 kurcalama tespitini, eşik
sınırında katı karar kuralını ve toplu doğrulamanın atomikliğini kapsar.

### 4.7 Tamamlayıcı sentetik davranışsal model (`behavioral-v1`)

CSIC 2010'da bulunmayan durum kodu, istek hızı ve başarısız istek oranı sinyallerini modellemek
üzere tamamlayıcı bir `behavioral-v1` profili geliştirilmiştir. Bu model yalnızca
`src/behavioral_data.py` içindeki deterministik sentetik veri üreticisiyle (seed 42, ağ erişimi
yok) oluşturulan yerel simülasyon verisiyle eğitilir; hiçbir gerçek CSIC 2010 kaydı
kullanılmaz. Eğitim fixture'ı 1.500 normal kayıttan, doğrulama fixture'ı 450 normal ve 900
anormal kayıttan (300 SQL enjeksiyonu, 300 XSS, 300 dizin tarama), senaryo değerlendirme
fixture'ı ise 500 normal ve 750 anormal kayıttan (her saldırı kategorisinden 250) oluşur.
Fixture dosyaları `data/fixtures/` altında sürümlenir ve üreticiyle bayt düzeyinde eşleştikleri
testlerle doğrulanır.

`behavioral-v1` için de aynı 36 adaylı ızgara, aynı seçim ölçütü (doğrulama PR-AUC, eşitlikte
ROC-AUC) ve aynı eşik kalibrasyon politikası uygulanmıştır. Seçilen aday 21 numaralı adaydır:
`n_estimators=200`, `max_samples=1.0`, `max_features=0.5`. Kalibre edilen eşik
**0,5796683565499241**'dir. Sentetik doğrulama setinde (450 normal, 900 anomali) TP = 729,
TN = 428, FP = 22, FN = 171; kesinlik 0,9707, duyarlılık 0,8100, F1 0,8831, doğruluk 0,8570,
özgüllük 0,9511, FPR 0,0489, dengeli doğruluk 0,8806, ROC-AUC 0,9623 ve PR-AUC 0,9806 elde
edilmiştir. Artefakt `models/isolation_forest_behavioral.joblib` (4.652.573 bayt, SHA-256
`c046ac295ccb43e3601bfcd52844317eb1d6e2bd4a0f0069cab076077284f882`) ve metadata dosyası
`models/model_metadata_behavioral.json`'dur. Bu modelin tüm sonuçları sentetiktir, saha
doğrulaması yapılmamıştır ve Bölüm 8.5'te gerçek CSIC 2010 sonuçlarından ayrı olarak
sunulmuştur. Üretimde `status_code`, `request_rate` ve `failed_request_ratio` alanları
sağlanmadığında model eksik değerleri eğitim medyanıyla doldurur; dizin tarama ayrımı için bu
alanların Kişi 2'nin akış toplulaştırıcısı tarafından sağlanması gerekir.

## Bölüm 8 — Performans Değerlendirmesi ve Bulgular

### 8.1 Değerlendirme protokolü, ölçüt tanımları ve doğrulama parity kontrolü

Nihai değerlendirme `src/evaluate.py` modülü ile yapılır. Değerlendirme hiçbir model fit etmez,
hiçbir eşik veya hiperparametre seçmez. Dondurulmuş `models/isolation_forest.joblib` artefaktı
`Predictor` üzerinden, tamamlayıcı davranışsal artefakt `BehavioralPredictor` üzerinden yüklenir;
CSIC 2010 verisi metadata'daki bölümleme tohumu (42) ile yeniden bölümlenir ve metadata'daki
`test_partitions_used_during_training = false` alanı doğrulanır. Test skorları yalnızca
`Predictor` API'si üzerinden üretilir; bu sayede eğitimde kullanılan özellik/ön işleme hattı ile
çıkarım hattının aynı olduğu fiilen sınanır. Doğrulama seti de API ile yeniden skorlanmış ve
metadata'daki doğrulama metrikleriyle karşılaştırılmıştır: tüm tamsayı sayaçları eşleşmiş,
kayan nokta değerlerinin maksimum mutlak farkı **0,0** olmuştur (`validation_parity_check.passed
= true`).

Karışıklık matrisi normal sınıfı negatif (0), anomali sınıfı pozitif (1) kabul edilerek
oluşturulur. Ölçüt tanımları: Kesinlik = TP / (TP + FP); Duyarlılık (recall/TPR) = TP / (TP + FN);
F1 = 2 × Kesinlik × Duyarlılık / (Kesinlik + Duyarlılık); Doğruluk = (TP + TN) / N; Özgüllük
(TNR) = TN / (TN + FP); FPR = FP / (TN + FP); FNR = FN / (TP + FN); Dengeli doğruluk = (TPR + TNR)
/ 2; ROC-AUC, ROC eğrisi altında kalan normalized alan; PR-AUC ise kesinlik-duyarlılık adım
eğrisi altında kalan alandır (`sklearn.metrics.precision_recall_curve` çıktısı üzerinden
hesaplanır). Metrik sözlüklerinde sıfıra bölme durumunda tanımsız oranlar 0,0 olarak raporlanır
ve `auc_defined` alanı ile belirtilir; HTTP metodu bazındaki alt grup tablolarında ise paydası
sıfır olan oranlar (örneğin hiç normal test kaydı bulunmayan PUT metodu için FPR) `None` olarak
bırakılır ve `fpr_defined` / `recall_defined` alanlarıyla açıkça işaretlenir. Bu ayrım, alt
grup tablolarında yanıltıcı sıfır oranı gösterilmesini önler.

Değerlendirme komutu `python -m src.evaluate` olup tüm metrik ve grafikleri üretir;
`reports/metrics/evaluation_manifest.json` hangi dosyaların üretildiğini ve model özetlerini
listeler. Son çalıştırmada `evaluation_manifest.json` kalemlerine göre veri yükleme ve çekirdek
değerlendirme 22,01 saniye, senaryo değerlendirmesi 1,35 saniye, grafik üretimi 13,09 saniye ve
metrik yazımı 0,15 saniye sürmüştür; bu kalemlerin toplamı 36,60 saniyedir (komutun duvar süresi
44,94 saniye).

### 8.2 Gerçek CSIC 2010 dokunulmamış test sonuçları

Birincil `core-http-v1` modelinin dokunulmamış CSIC 2010 test setindeki (36.000 normal + 14.970
anomali = 50.970 kayıt; anomali oranı %29,37) performansı Tablo 8.1'de özetlenmiştir. Eşik
doğrulama setinde kalibre edilen 0,5384403345598547 değeri olup test sırasında değiştirilmemiştir.
Sonuçlar `reports/metrics/heldout_test_results.json` ve `heldout_test_summary.csv` dosyalarında
saklanmıştır.

**Tablo 8.1 — Birincil modelin gerçek CSIC 2010 dokunulmamış test metrikleri (`core-http-v1`)**

| Ölçüt | Değer |
|---|---:|
| Test kaydı (normal / anomali) | 50.970 (36.000 / 14.970) |
| TP / TN / FP / FN | 3.988 / 34.904 / 1.096 / 10.982 |
| Doğruluk (accuracy) | 0,7630 |
| Kesinlik (precision) | 0,7844 |
| Duyarlılık (recall / TPR) | 0,2664 |
| F1 skoru | 0,3977 |
| Özgüllük (specificity / TNR) | 0,9696 |
| Yanlış pozitif oranı (FPR) | 0,0304 |
| Yanlış negatif oranı (FNR) | 0,7336 |
| Dengeli doğruluk (balanced accuracy) | 0,6180 |
| ROC-AUC | 0,7722 |
| PR-AUC | 0,6202 |
| PR eğrisi taban çizgisi (anomali oranı) | 0,2937 |
| Sabit karar eşiği | 0,538440 |

**Tablo 8.2 — Test seti karışıklık matrisi (eşik = 0,538440)**

| | Tahmin: Normal | Tahmin: Anomali |
|---|---:|---:|
| **Gerçek: Normal (36.000)** | TN = 34.904 | FP = 1.096 |
| **Gerçek: Anomali (14.970)** | FN = 10.982 | TP = 3.988 |

Test setinde model 14.970 anormal isteğin 3.988'ini yakalamış (duyarlılık %26,64), 10.982'sini
kaçırmıştır. 36.000 normal isteğin 1.096'sı yanlış alarm olarak işaretlenmiş (FPR %3,04), 34.904'ü
doğru biçimde normal bulunmuştur (özgüllük %96,96). Kesinlik %78,44'tür; yani alarmların
yaklaşık beşte biri yanlış pozitiftir. ROC-AUC 0,7722 ve PR-AUC 0,6202'dir; PR-AUC, test
setindeki %29,37'lik anomali taban çizgisinin belirgin biçimde üzerindedir, ancak mükemmel bir
sıralayıcıdan uzaktır. Doğrulama ile karşılaştırıldığında test PR-AUC'u 0,7836'dan 0,6202'ye,
ROC-AUC 0,7537'den 0,7722'ye değişmiştir; test FPR'si 0,0253'ten 0,0304'e yükselmiş, duyarlılık
0,2744'ten 0,2664'e düşmüştür. Bu farklar, doğrulama başarımının test setine birebir
genellenemediğini ve test setinin model geliştirmede kullanılmamasının önemini göstermektedir.

Test skor dağılımı da bu tabloyu desteklemektedir. Test normal kayıtlarında ortalama skor 0,4613,
medyan 0,4626, 95. yüzdelik dilim 0,5384 (kalibre eşiğe eşit) ve en büyük değer 0,7277'dir.
Test anormal kayıtlarında ortalama skor 0,5292, medyan 0,4979, 75. yüzdelik dilim 0,5548, 95.
yüzdelik dilim 0,7441 ve en büyük değer 0,8217'dir. Anormal dağılımın üst kuyruğu eşiğin
üzerindedir; ancak anormal skorların medyanı (0,4979) eşiğin altında kaldığı için anormal
isteklerin yarısından fazlası karar sınırının altında kalmaktadır. Skorlar normal dağılım
göstermemekte, tekrarlı değerler içermekte ve bir olasılık değeri taşımamaktadır. Şekil
8.1–8.4 sırasıyla karışıklık matrisini, ROC eğrisini, kesinlik-duyarlılık eğrisini ve skor
dağılımını göstermektedir.

![Şekil 8.1 — CSIC 2010 dokunulmamış test seti karışıklık matrisi (core-http-v1, sabit eşik = 0,538440).](figures/core_test_confusion_matrix.png)

![Şekil 8.2 — CSIC 2010 test seti ROC eğrisi (ROC-AUC = 0,7722).](figures/core_test_roc_curve.png)

![Şekil 8.3 — CSIC 2010 test seti kesinlik-duyarlılık eğrisi (PR-AUC = 0,6202; taban çizgisi = 0,2937).](figures/core_test_precision_recall_curve.png)

![Şekil 8.4 — CSIC 2010 test seti anomali skoru dağılımı (log ölçekli istek sayısı; düşey kesikli çizgi kalibre eşik = 0,538440).](figures/core_test_score_distribution.png)

### 8.3 HTTP metoduna göre bulgular

Test setinin HTTP metoduna göre ayrıştırılması Tablo 8.3'te verilmiştir. Belirsiz oranlar
(örneğin PUT için normal kayıt bulunmadığından FPR) "—" ile gösterilmiştir. Şekil 8.5 test
setindeki metot bazlı tespit ve yanlış pozitif oranlarını görselleştirir.

**Tablo 8.3 — Dokunulmamış test setinde HTTP metoduna göre sonuçlar (`heldout_test_by_method.csv`)**

| Metot | Normal | Anomali | TP | FP | FN | TN | Duyarlılık | FPR | Kesinlik | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GET | 28.000 | 8.978 | 3.988 | 1.096 | 4.990 | 26.904 | 0,4442 | 0,0391 | 0,7844 | 0,5672 | 0,8681 | 0,7235 |
| POST | 8.000 | 5.754 | 0 | 0 | 5.754 | 8.000 | 0,0000 | 0,0000 | — | — | 0,5121 | 0,4203 |
| PUT | 0 | 238 | 0 | 0 | 238 | 0 | 0,0000 | — | — | — | — | — |

**Tablo 8.4 — Doğrulama setinin API ile yeniden skorlanmasında HTTP metoduna göre sonuçlar**

| Metot | Normal | Anomali | TP | FP | Duyarlılık | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GET | 7.473 | 6.110 | 2.770 | 228 | 0,4534 | 0,0305 | 0,8720 | 0,8626 |
| POST | 1.536 | 3.826 | 0 | 0 | 0,0000 | 0,0000 | 0,3232 | 0,6229 |
| PUT | 0 | 159 | 0 | 0 | 0,0000 | — | — | — |

Tablo 8.3 ve 8.4'te açıkça görüldüğü gibi birincil modelin tüm doğru tespitleri GET
isteklerinden gelmektedir: GET anormal isteklerinin %44,42'si yakalanırken (FPR %3,91, kesinlik
%78,44, F1 %56,72) POST ve PUT anormal isteklerinde TP = 0'dır. Tüm yanlış pozitifler de GET
isteklerinde (1.096) oluşmaktadır; POST normal isteklerinde hiç yanlış pozitif yoktur. Bu sonuç
bir hata değil, birincil profilin bilinçli tasarımının doğrudan sonucudur: `core-http-v1`
yalnızca HTTP metodunu ve URL'yi görür; CSIC 2010'daki POST/PUT kayıtlarının tamamı (25.977
kayıt; bunların 9.977'si anormal dosyada) gövde taşır ve anormal POST/PUT isteklerinin saldırı
yükleri bu gövdede yer alır. Gövde modele verilmediği için POST ve PUT
istekleri URL istatistikleri açısından normal POST isteklerinden ayrıştırılamamakta, model
tarafından normal olarak skorlanmaktadır. POST için ROC-AUC'un testte 0,5121 ve doğrulamada
0,3232 gibi rastgele tahmin düzeyinde (hatta altında) kalması da bu açıklamayla tutarlıdır.
Sonuç olarak `core-http-v1`, URL tabanlı GET saldırılarında anlamlı bir sinyal üretirken
gövde kaynaklı POST/PUT saldırılarında tek başına yeterli değildir; bu sınırlama raporun
hiçbir yerinde gizlenmemiştir.

![Şekil 8.5 — CSIC 2010 test setinde HTTP metoduna göre anomali tespit oranı (TPR) ve yanlış pozitif oranı (FPR); PUT için normal kayıt bulunmadığından FPR tanımsızdır.](figures/core_test_method_breakdown.png)

### 8.4 Duyarlılık analizleri: test-normal örtüşmeleri

Bölüm 3.4'te belirtildiği gibi resmi `normalTrafficTest.txt` içindeki bazı normal istekler,
eğitim dosyasındaki isteklerle aynı `(method, URL, body)` parmak izini paylaşmaktadır. Resmi
test seti bozulmadan bırakılmış, ancak bu örtüşmenin sonuçları ne ölçüde etkilediğini görmek için
iki ek analiz yapılmıştır: (i) eğitim parmak iziyle örtüşen test-normal kayıtlarının dışlanması,
(ii) eğitim ve doğrulama-normal parmak izleriyle örtüşen test-normal kayıtlarının dışlanması.
Her iki analizde tüm anormal test kayıtları (14.970) korunmuş, eşik değiştirilmemiştir. Sonuçlar
Tablo 8.5'te verilmiştir (`heldout_test_summary.csv` ve `heldout_test_results.json`).

**Tablo 8.5 — Test-normal örtüşmelerini dışlayan duyarlılık analizleri (eşik sabit = 0,538440)**

| Değişken | Dışlanan normal | Kalan normal | TP | TN | FP | FN | FPR | Kesinlik | Duyarlılık | F1 | Doğruluk | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Resmi test (tümü) | 0 | 36.000 | 3.988 | 34.904 | 1.096 | 10.982 | 0,0304 | 0,7844 | 0,2664 | 0,3977 | 0,7630 | 0,7722 | 0,6202 |
| Eğitim örtüşmesi dışlanmış | 19.560 | 16.440 | 3.988 | 15.403 | 1.037 | 10.982 | 0,0631 | 0,7936 | 0,2664 | 0,3989 | 0,6174 | 0,6736 | 0,6880 |
| Eğitim + doğrulama-normal örtüşmesi dışlanmış | 26.704 | 9.296 | 3.988 | 8.270 | 1.026 | 10.982 | 0,1104 | 0,7954 | 0,2664 | 0,3991 | 0,5052 | 0,5777 | 0,7384 |

Örtüşme dışlandığında yanlış pozitif sayısı 1.096'dan 1.037'ye, ardından 1.026'ya düşmekte;
ancak kalan normal kayıt sayısı çok daha büyük oranda azaldığı için FPR belirgin biçimde
yükselmektedir: resmi testte %3,04 iken eğitim örtüşmesi dışlandığında %6,31'e, eğitim ve
doğrulama-normal örtüşmesi dışlandığında %11,04'e çıkmaktadır. Kesinlik hafifçe artmakta
(0,7844 → 0,7936 → 0,7954), duyarlılık ise anormal kayıtların tamamı korunduğu için hiç
değişmemektedir (0,2664). F1 neredeyse sabit kalmakta (0,3977 → 0,3989 → 0,3991), doğruluk ise
sınıf dengesi değiştiği için düşmektedir (0,7630 → 0,6174 → 0,5052). ROC-AUC ve PR-AUC
değişimleri de sıralama kalitesinin kalan normal kümesine göre farklılaştığını göstermektedir.
Bu bulgu, resmi test metriklerinin bir bölümünün eğitimde tekrarlanan normal isteklerin düşük
skor almasından kaynaklandığını; eğitimde hiç görülmemiş normal isteklerde yanlış alarm
oranının daha yüksek olabileceğini göstermektedir. Duyarlılık analizleri resmi sonucun yerine
geçmez; resmi ve tamamlayıcı sonuçlar birlikte raporlanarak okuyucuya şeffaf bir tablo
sunulmuştur.

### 8.5 Sentetik davranışsal senaryo değerlendirmesi (`behavioral-v1`)

> **Ayrım uyarısı.** Bu alt bölümdeki tüm sayılar `data/fixtures/scenario_eval.jsonl`
> dosyasındaki deterministik sentetik yerel simülasyon verisine aittir. Hiçbir gerçek CSIC 2010
> kaydı bu değerlendirmede kullanılmamıştır; bu metrikler Bölüm 8.2–8.4'teki gerçek veri
> sonuçlarıyla karşılaştırılmamalı, birleştirilmemeli veya tek bir performans skoru olarak
> sunulmamalıdır.

Tamamlayıcı `behavioral-v1` modelinin dokunulmamış sentetik senaryo fixture'ındaki (1.250 kayıt:
500 normal + 250 SQL enjeksiyonu + 250 XSS + 250 dizin tarama) sonuçları Tablo 8.6'da, kategori
bazlı tespit oranları Tablo 8.7'de verilmiştir. Eşik sentetik doğrulama setinde kalibre edilen
0,5796683565499241 değeridir. Sonuçlar `reports/metrics/scenario_eval_results.json`,
`scenario_eval_summary.csv` ve `scenario_eval_by_category.csv` dosyalarında saklanır.

**Tablo 8.6 — Sentetik senaryo değerlendirmesi genel metrikleri (`behavioral-v1`, sentetik veri)**

| Ölçüt | Değer |
|---|---:|
| Senaryo kaydı (normal / anomali) | 1.250 (500 / 750) |
| TP / TN / FP / FN | 600 / 469 / 31 / 150 |
| Doğruluk (accuracy) | 0,8552 |
| Kesinlik (precision) | 0,9509 |
| Duyarlılık (recall / TPR) | 0,8000 |
| F1 skoru | 0,8689 |
| Özgüllük (specificity / TNR) | 0,9380 |
| Yanlış pozitif oranı (FPR) | 0,0620 |
| Dengeli doğruluk (balanced accuracy) | 0,8690 |
| ROC-AUC | 0,9549 |
| PR-AUC | 0,9708 |
| Sabit karar eşiği | 0,579668 |

**Tablo 8.7 — Sentetik senaryoda kategori bazlı tespit oranları (tümü sentetik)**

| Kategori | Kayıt (n) | İşaretlenen | Tespit oranı | Tanım | Skor medyanı | Normal karşısında kesinlik | Normal karşısında F1 |
|---|---:|---:|---:|---|---:|---:|---:|
| Normal | 500 | 31 | 0,0620 | Yanlış pozitif oranı (FPR) | 0,5128 | — | — |
| SQL enjeksiyonu | 250 | 203 | 0,8120 | Duyarlılık (recall) | 0,6078 | 0,8675 | 0,8388 |
| XSS | 250 | 147 | 0,5880 | Duyarlılık (recall) | 0,5934 | 0,8258 | 0,6869 |
| Dizin tarama | 250 | 250 | 1,0000 | Duyarlılık (recall) | 0,6530 | 0,8897 | 0,9416 |

Sentetik senaryoda model normal kayıtların %6,20'sini yanlış alarm olarak işaretlerken SQL
enjeksiyonu kayıtlarının %81,20'sini, XSS kayıtlarının %58,80'ini ve dizin tarama kayıtlarının
%100,00'ünü tespit etmiştir. Dizin tarama kayıtlarının tamamının yakalanması, bu kategoride
`request_rate` (yüksek istek hızı), `failed_request_ratio` (yüksek başarısız istek oranı) ve
`status_code` (404) sinyallerinin normal trafikten belirgin biçimde ayrılmasından
kaynaklanmaktadır; bu sinyaller olmadan modelin davranışsal hassasiyetinin azalacağı unutulmamalıdır.
Şekil 8.6 ve 8.7 sentetik senaryo karışıklık matrisini ve kategori bazlı tespit oranlarını
göstermektedir. Bu sonuçlar yalnızca kural tabanlı sentetik üreticinin dağılımı için geçerlidir;
gerçek saldırı trafiği üzerinde saha doğrulaması yapılmamıştır ve bu modelin gerçek CSIC 2010
performansı hakkında hiçbir kanıt sunmaz.

![Şekil 8.6 — Sentetik senaryo değerlendirmesi karışıklık matrisi (behavioral-v1, sentetik veri, sabit eşik = 0,579668).](figures/behavioral_scenario_confusion_matrix.png)

![Şekil 8.7 — Sentetik senaryoda kategori bazlı tespit oranları (normal için FPR; diğer kategoriler için duyarlılık).](figures/behavioral_scenario_category_rates.png)

### 8.6 Bulguların yorumlanması, sınırlılıklar ve geçerlilik tehditleri

Bulgular üç ana tema etrafında özetlenebilir:

1. **Birincil model gerçek CSIC 2010 test setinde orta düzeyde bir sıralama kalitesi ve düşük
   duyarlılık göstermektedir.** ROC-AUC 0,7722 ve PR-AUC 0,6202, modelin anormal istekleri
   rastgele sıralamadan belirgin biçimde daha iyi sıraladığını gösterir; ancak %5 FPR bütçesi
   altında kalibre edilen eşikte anormal isteklerin yalnızca %26,64'ü yakalanabilmektedir.
   Kesinlik %78,44 ile görece yüksek olsa da %73,36'lık yanlış negatif oranı, modelin tek başına
   bir güvenlik kontrolü olarak kullanılmasının uygun olmadığını göstermektedir. Eşik politikası
   FPR'yi sınırlamak üzere tasarlandığından, uygulamanın yanlış alarm maliyetine göre farklı bir
   hedef FPR veya farklı bir maliyet-duyarlı eşik politikası seçilmesi gerekebilir; böyle bir
   değişiklik test yerine doğrulama setinde değerlendirilmelidir.
2. **Birincil profilin performansı HTTP metoduna göre keskin biçimde ayrışmaktadır.** GET
   isteklerinde duyarlılık %44,42 ve ROC-AUC 0,8681 iken POST ve PUT isteklerinde TP = 0'dır.
   Bunun yapısal nedeni, CSIC 2010'daki POST/PUT saldırı yüklerinin çoğunlukla gövdede
   bulunması ve `core-http-v1` profilinin gövdeyi görmemesidir. Standart Apache/Nginx erişim
   loglarında da istek gövdesi bulunmadığından bu sınırlama yalnızca CSIC'e özgü değildir;
   gövde gerektiren saldırılar için gövde/oturum bağlamına erişen ek bir profil veya bütünleyici
   imza/IDS katmanı gereklidir. Bu proje kapsamında gövde tabanlı bir profil
   geliştirilmemiştir; böyle bir adım yeni bir özellik şeması sürümü ve yeni bir model sürümü
   gerektirir.
3. **Sentetik davranışsal profil yalnızca simülasyon içinde anlamlıdır.** `behavioral-v1`'in
   sentetik senaryodaki güçlü sonuçları (F1 0,8689, ROC-AUC 0,9549), modelin kural tabanlı
   üreticinin sinyallerini öğrendiğini gösterir; gerçek trafikte bu sinyallerin dağılımı,
   gürültüsü ve saldırı çeşitliliği farklı olacağından sonuçlar sahaya genellenemez. Ayrıca
   dizin tarama tespiti `request_rate` ve `failed_request_ratio` alanlarına bağımlıdır; bu
   alanlar sağlanmazsa model medyan doldurma yapar ve davranışsal ayrım zayıflar.

Başlıca sınırlılıklar ve geçerlilik tehditleri şunlardır:

- **Özellik kısıtı ve iç geçerlilik:** CSIC 2010'da durum kodu, zaman damgası, istemci IP'si ve
  istek hızı yoktur; birincil modelin kullanabileceği bilgi yalnızca metot ve URL'dir. Gövde
  ve bağlamsal sinyallerin yokluğu duyarlılığı doğrudan sınırlar.
- **Test-normal örtüşmeleri:** Eğitim ile test-normal arasındaki doğal tekrarlar resmi test
  sonuçlarını bir miktar iyimser kılabilir; duyarlılık analizleri örtüşme dışlandığında FPR'nin
  %11,04'e kadar yükseldiğini göstermektedir. Sonuçlar bu iki bakış açısıyla birlikte
  sunulmuştur.
- **Etiket sınırlılığı:** CSIC 2010'da kayıt bazında saldırı türü etiketi yoktur; bu nedenle
  gerçek veri üzerinde SQL Injection, XSS ve dizin tarama başlıkları altında tür bazlı başarı
  metriği hesaplanmamıştır. HTTP metoduna göre alt grup analizi yapılabilmiş, tür bazlı analiz
  yalnızca sentetik fixture'larla sınırlı tutulmuştur.
- **Eşik ve skor yorumu:** `anomaly_score` bir olasılık değildir; model kalibrasyonu yapılmamış
  ham göreli skor üretir. Eşik doğrulama setine özgüdür; üretimde trafik dağılımı değiştiğinde
  (veri kayması) FPR ve TPR değişebilir. Periyodik izleme ve gerekirse yeni doğrulama verisiyle
  eşik yenileme önerilir.
- **Dış geçerlilik:** Model yalnızca CSIC 2010 dağılımı (bir e-ticaret uygulaması) üzerinde
  eğitilmiş ve değerlendirilmiştir; farklı uygulamalar, farklı URL yapıları ve farklı saldırı
  araçları için performans farklı olabilir. Sentetik davranışsal model ise hiçbir gerçek saha
  verisiyle doğrulanmamıştır.
- **Yazılım bağımlılığı:** Artefaktlar scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2 ve
  joblib 1.6.0 ile üretilmiştir. Farklı büyük sürümlerle yüklenen Joblib artefaktları uyumsuz
  olabilir; bu nedenle `requirements.txt` sürümleri sabitlenmiştir ve güvenilmeyen artefaktlar
  yüklenmemelidir.
- **Gizlilik ve güvenlik:** `client_ip`, `user_agent`, `body` ve `timestamp` alanları doğrulanır
  ancak model özelliği olarak kullanılmaz ve hata mesajlarına yazılmaz. Üretimde erişim
  loglarının ham IP ve oturum bilgisi içerdiği unutulmamalı; uyarı kayıtlarında veri
  minimizasyonu ilkesi gözetilmelidir. Joblib `pickle` tabanlı olduğundan yalnızca güvenilen
  yerel artefaktlar yüklenmelidir.

### 8.7 Yeniden üretilebilirlik, testler ve çıktı dosyaları

Tüm sonuçlar proje kökünden aşağıdaki komutlarla yeniden üretilebilir (Windows PowerShell,
`.venv` etkinleştirilmiş):

```powershell
python scripts/acquire_dataset.py
python -m src.dataset_loader --raw-dir data/raw
python -m src.behavioral_data --output-dir data/fixtures
python -m src.train_model --include-behavioral
python -m src.evaluate
python scripts/build_report_docx.py
python -m pytest -v
ruff check .
ruff format --check .
```

Bu proje çalıştırmasında doğrulanan sonuçlar şunlardır: `python -m src.train_model
--include-behavioral` çıkış kodu 0 (toplam 188,98 saniye duvar süresi; çekirdek model eğitimi
119,13 saniye, davranışsal model eğitimi 58,78 saniye), `python -m src.evaluate` çıkış kodu 0
(44,94 saniye duvar süresi; manifest kalemleri toplamı 36,60 saniye), `python -m pytest -q` → **82 test
geçti** (12 veri yükleyici, 37 özellik çıkarıcı/ön işleme, 18 model, 7 davranışsal model, 8
değerlendirme testi) ve `ruff check .` / `ruff format --check .` temizdir. GitHub Actions CI iş
akışı (`.github/workflows/ci.yml`, Python 3.13, bağımlılık kurulumu, `ruff check .`,
`ruff format --check .`, `pytest -v`; veri seti indirmez) ilk çalıştırmasında başarıyla
tamamlanmıştır (çalıştırma: https://github.com/Eng-Khairalah/web-log-anomaly-detection/actions/runs/49845274057).
Tüm testler ham CSIC verisine ihtiyaç duymayan küçük kontrollü fixture'lar ve gömülü test
verileriyle çalışır.

**Tablo 8.8 — Rapor sayılarının kaynağı olan başlıca çıktı dosyaları**

| Çıktı dosyası | İçerik | Bu raporda kullanıldığı yer |
|---|---|---|
| `reports/metrics/dataset_audit.json` | Ham veri denetimi, eksik/tekrar/örtüşme bulguları | Bölüm 3.2–3.4 |
| `reports/metrics/split_statistics.json` | Bölüm sayıları, metot dağılımları, sızıntı kontrolleri | Bölüm 3.4 |
| `reports/metrics/validation_results.json` / `.csv` | 36 core adayının doğrulama metrikleri | Bölüm 4.2–4.3 |
| `reports/metrics/validation_results_behavioral.json` / `.csv` | 36 behavioral adayının doğrulama metrikleri | Bölüm 4.7 |
| `models/model_metadata.json` | Core artefakt SHA-256, hiperparametre, eşik, doğrulama metrikleri | Bölüm 4.3–4.6 |
| `models/model_metadata_behavioral.json` | Sentetik model metadata'sı | Bölüm 4.7 |
| `reports/metrics/heldout_test_results.json` | Gerçek test metrikleri, metot kırılımı, duyarlılık, parity | Bölüm 8.2–8.4 |
| `reports/metrics/heldout_test_summary.csv` | Üç duyarlılık varyantının özeti | Bölüm 8.4 |
| `reports/metrics/heldout_test_by_method.csv` | Test ve doğrulama metot kırılımı | Bölüm 8.3 |
| `reports/metrics/heldout_roc_curve.csv`, `heldout_precision_recall_curve.csv` | ROC/PR eğri noktaları | Şekil 8.2–8.3 |
| `reports/metrics/scenario_eval_results.json` / `scenario_eval_summary.csv` / `scenario_eval_by_category.csv` | Sentetik senaryo metrikleri (gerçek veriden ayrı) | Bölüm 8.5 |
| `reports/metrics/evaluation_manifest.json` | Değerlendirmede üretilen dosyalar, süreler, model özetleri | Bölüm 8.1 |
| `reports/figures/*.png` | Dokuz Türkçe etiketli grafik | Şekil 4.1–4.2, 8.1–8.7 |

### 8.8 Sonuç ve öneriler

Bu projede CSIC 2010 HTTP Dataset üzerinde, yalnızca eğitim normal trafiğiyle fit edilen ve
doğrulama setinde hiperparametreleri seçilip eşiği kalibre edilen bir Isolation Forest anomali
tespit sistemi geliştirilmiştir. Sistem; veri temini ve denetimi, deterministik bölümleme, iki
ayrı özellik profili, ortak ön işleme hattı, 36 adaylı hiperparametre araması, doğrulama tabanlı
eşik kalibrasyonu, Joblib artefakt kaydı, doğrulamalı tahmin API'si, dokunulmamış test
değerlendirmesi, duyarlılık analizleri, sentetik senaryo değerlendirmesi ve Türkçe grafiklerden
oluşan bütünsel ve yeniden üretilebilir bir hattır.

Gerçek CSIC 2010 dokunulmamış test setinde birincil `core-http-v1` modeli %26,64 duyarlılık,
%78,44 kesinlik, %3,04 FPR, 0,3977 F1, 0,7722 ROC-AUC ve 0,6202 PR-AUC elde etmiştir. Bu
sonuçlar modelin URL tabanlı GET anormalliklerini sınırlı ama anlamlı biçimde yakalayabildiğini;
POST/PUT gövde saldırılarında ise tek başına yetersiz kaldığını göstermektedir. Tamamlayıcı
`behavioral-v1` modeli sentetik senaryoda yüksek tespit oranlarına ulaşmış olsa da bu sonuçlar
yalnızca simülasyon dağılımı için geçerlidir ve gerçek CSIC sonuçlarıyla karıştırılmamalıdır.

Gelecek çalışmalar için öneriler: (i) erişim loglarının izin verdiği ölçüde gövde/başlık
sinyallerini içeren yeni bir özellik profili (`core-http-v2` gibi yeni bir sürüm) tanımlanması
ve bu profilin yalnızca gövde içerebilen bir veri kaynağıyla eğitilmesi; (ii) uygulamanın
yanlış alarm/kaçırma maliyetine göre farklı FPR bütçeleri veya maliyet-duyarlı eşik politikasının
doğrulama setinde karşılaştırılması; (iii) Kişi 2'nin akış toplulaştırıcısının sağladığı gerçek
`request_rate` ve `failed_request_ratio` sinyalleriyle davranışsal profilin gerçek trafikte
sınanması; (iv) veri kayması izleme ve periyodik yeniden kalibrasyon mekanizması eklenmesi;
(v) skorların olasılığa dönüştürülmesine ihtiyaç duyulursa ayrı bir kalibrasyon katmanının
doğrulama setinde değerlendirilmesi.

## Kaynaklar

1. Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly Detection: A Survey. *ACM Computing
   Surveys*, 41(3), Article 15. https://doi.org/10.1145/1541880.1541882
2. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8),
   861–874. https://doi.org/10.1016/j.patrec.2005.10.010
3. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *Proceedings of the 8th IEEE
   International Conference on Data Mining (ICDM)*, 413–422.
   https://doi.org/10.1109/ICDM.2008.17
4. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2012). Isolation-Based Anomaly Detection. *ACM
   Transactions on Knowledge Discovery from Data*, 6(1), Article 3.
   https://doi.org/10.1145/2133360.2133363
5. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M.,
   Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher,
   M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. *Journal of
   Machine Learning Research*, 12, 2825–2830.
6. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the
   ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3),
   e0118432. https://doi.org/10.1371/journal.pone.0118432
7. Torrano-Giménez, C., Pérez-Villegas, A., & Álvarez Marañón, G. (2010). *HTTP Dataset CSIC
   2010*. Information Security Institute, Spanish National Research Council (CSIC).
   http://www.iec.csic.es/dataset/ (Bu projede Internet Archive Wayback Machine üzerindeki
   resmi yakalama aracılığıyla erişilmiştir.)
8. scikit-learn geliştiricileri (2026). *scikit-learn 1.10.0 dokümantasyonu: IsolationForest*.
   https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
