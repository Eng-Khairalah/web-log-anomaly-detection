# Uygulama Katmanı Log Analizi ve Isolation Forest ile Anomali Tespiti

**Depo:** https://github.com/Eng-Khairalah/web-log-anomaly-detection (özel / private)
**Ders:** Yazılım Güvenliği — Dönem Projesi
**Sürüm:** 1.0.0 (geliştirme aşamasında — güncel durum için `PROJECT_STATUS.md`)

Bu proje, web uygulamalarının HTTP erişim loglarını toplu (batch) veya akış biçiminde analiz ederek
Isolation Forest algoritmasıyla anomali tespiti yapan modüler bir güvenlik sistemi geliştirmeyi
amaçlar. Sistem; HTTP metodu ve istek URI yapısı, mevcutsa durum kodu, istemci IP davranışı (istek
sıklığı, başarısız istek oranı) gibi sinyalleri kullanarak SQL Injection, Cross-Site Scripting (XSS)
ve dizin tarama girişimlerini yakalamayı hedefler.

> Bu README şu anda M1 (mimari ve sözleşme) aşamasındaki başlangıç sürümüdür. Kurulum, veri seti
> hazırlama, model eğitimi, değerlendirme ve sonuç bölümleri M8'de gerçek çalıştırma sonuçlarıyla
> tamamlanacaktır. Güncel ilerleme: `PROJECT_STATUS.md`.

## Hızlı Bağlantılar

- Mimari: `docs/ARCHITECTURE.md`
- Entegrasyon sözleşmesi (Kişi 2 için): `docs/INTEGRATION_CONTRACT.md`
- Kişi 2 devir dokümanı: `docs/HANDOFF_PERSON2.md` (M9'da tamamlanır)
- Gereksinim izlenebilirlik matrisi: `docs/REQUIREMENTS_TRACEABILITY.md`
- Çalışma kuralları: `AGENTS.md`

## Dallar (Branches)

| Dal | Sorumlu | Amaç |
|---|---|---|
| `main` | Ortak | İncelenmiş, kararlı ortak başlangıç |
| `feature/ml-pipeline` | Kişi 1 (Veri ve Makine Öğrenmesi) | Veri, özellik, model, değerlendirme, rapor |
| `feature/log-detection` | Kişi 2 (Yazılım ve Güvenlik Sistemi) | Log ayrıştırma, akış tespiti, uyarılar, arayüz |

## Ekip

- **Kişi 1 — Veri ve Makine Öğrenmesi:** Veri seti temini ve temizliği, özellik çıkarma, ön işleme,
  Isolation Forest eğitimi ve hiperparametre/eşik kalibrasyonu, model kaydı, tahmin API'si,
  değerlendirme ve görseller, raporun 2, 3, 4 ve 8. bölümleri.
- **Kişi 2 — Yazılım ve Güvenlik Sistemi:** Log okuma/ayrıştırma, log simülasyonu, gerçek zamanlı
  tespit, uyarı yönetimi, CLI/Streamlit, entegrasyon testleri ve raporun 1, 5, 6, 7, 9. bölümleri.
