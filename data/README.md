# Veri Dizini

Bu dizin, CSIC 2010 HTTP Dataset ham dosyalarını ve türetilmiş veri fixture'larını barındırır.

```
data/
├── raw/        # Resmi CSIC 2010 ham metin dosyaları (Git tarafından izlenmez)
├── processed/  # Türetilmiş/önbellek veri dosyaları (Git tarafından izlenmez; gerekirse yeniden üretilir)
├── fixtures/   # Küçük, sentetik, etiketli kontrollü senaryo fixture'ları (Git tarafından izlenir)
└── README.md
```

## Ham veri (`data/raw/`)

Resmi CSIC 2010 dağıtımı üç metin dosyasından oluşur:

| Dosya | İçerik | Kayıt sayısı |
|---|---|---|
| `normalTrafficTraining.txt` | Normal trafik (eğitim) | 36.000 |
| `normalTrafficTest.txt` | Normal trafik (test) | 36.000 |
| `anomalousTrafficTest.txt` | Saldırı trafiği (test) | 25.065 |

Bu dosyalar telif/lisans ve boyut nedenleriyle Git'e eklenmez. Proje kökünden çalıştırın:

```powershell
python scripts/acquire_dataset.py
```

Script, resmi CSIC 2010 dosyalarını Internet Archive'daki resmi dağıtım kopyasından (tercihen)
veya doğrulanmış GitHub aynasından indirir, SHA-256 özetlerini doğrular ve `data/raw/` altına
yerleştirir. Ayrıntılı köken bilgisi ve checksum'lar için `docs/DATASET.md` ve
`data/raw/PROVENANCE.json` dosyalarına bakın.

## Fixture'lar (`data/fixtures/`)

`data/fixtures/` altındaki JSONL dosyaları `src/behavioral_data.py` tarafından deterministik olarak
üretilen, tamamen **sentetik** ve etiketli kontrollü senaryo verileridir (normal, SQL Injection,
XSS, dizin tarama). Gerçek CSIC 2010 verisi değildir; yalnızca davranışsal profil ve senaryo
değerlendirmesi için kullanılır. Yeniden üretmek için:

```powershell
python -m src.behavioral_data --output-dir data/fixtures
```
