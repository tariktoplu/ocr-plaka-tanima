# ocr-plaka-tanima

OpenCV ve OCR tabanli plaka tanima projesi. Sistem MP4 video veya RTSP kamera akisi uzerinde secilen ROI icinde plaka adaylarini bulur, OCR ile okur, coklu kare oylamasi yapar ve sonucu event olarak kaydeder.

## Ozellikler

- MP4 video uzerinden test
- Hikvision/RTSP kamera akisi icin canli pipeline
- Elle ROI secimi veya komuttan ROI verme
- OpenCV tabanli plaka aday tespiti
- `fast-plate-ocr` ile OCRp
- Cok kareli voting ve karar mantigi
- Canli preview uzerinde ROI, plaka kutusu ve okunan plakalar paneli
- Event JSON, CSV ve debug crop kaydi
- Video altyazisi/renkli overlay gibi yanlis adaylari azaltmak icin kalite filtreleri

## Kurulum

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps fast-plate-ocr
```

CMD:

```bat
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps fast-plate-ocr
```

OpenCV pencere hatasi alirsan GUI destekli OpenCV paketini kur:

```powershell
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
python -m pip install "opencv-python>=4.8,<5"
python -m pip install --no-deps fast-plate-ocr
```

## MP4 Test

Interaktif ROI secimi ve canli preview:

```powershell
python tools/process_video.py --video youtube.mp4 --select-roi --preview --frame-step 2 --min-candidate-score 0.35 --max-candidates-per-frame 2 --no-ocr-variants
```

ROI koordinatlarini komuttan vermek:

```powershell
python tools/process_video.py --video youtube.mp4 --roi 14 635 1888 1049 --preview --frame-step 2 --min-candidate-score 0.35 --max-candidates-per-frame 2 --no-ocr-variants
```

Video overlay/yazi bolgeleri yanlis plaka adayi olursa:

```powershell
python tools/process_video.py --video youtube.mp4 --select-roi --preview --frame-step 2 --min-candidate-score 0.35 --max-candidates-per-frame 2 --no-ocr-variants --max-green-ratio 0.08
```

FPS dusukse daha hizli test:

```powershell
python tools/process_video.py --video youtube.mp4 --select-roi --preview --frame-step 3 --min-candidate-score 0.35 --max-candidates-per-frame 1 --no-ocr-variants
```

## Canli Kamera

`.env` dosyasi olustur:

```powershell
copy .env.example .env
```

`.env` icine RTSP adresini yaz:

```env
RTSP_URL=rtsp://username:password@192.168.12.50:554/Streaming/Channels/101
```

RTSP baglanti testi:

```powershell
python tools/test_rtsp.py
```

Ana canli uygulama:

```powershell
python main.py
```

## Kalibrasyon

```powershell
python tools/calibrate_virtual_line.py
```

Kisayollar:

- `W/S`: cizgiyi yukari/asagi tasi
- `A/D`: cizgi x araligini daralt/genislet
- `I/K`: ROI ust offset degerini degistir
- `U/O`: ROI alt offset degerini degistir
- `J/L`: ROI side margin degerini degistir
- `ENTER`: YAML degerlerini terminale yazdir
- `Q` veya `ESC`: cikis

## Ayarlar

Ana ayar dosyasi:

```text
config/settings.yaml
```

Onemli bolumler:

- `camera`: RTSP env adi, FPS ve reconnect ayarlari
- `virtual_line`: sanal cizgi ve hareket tetikleme ayarlari
- `plate_search_roi`: plaka arama ROI ayarlari
- `event`: event suresi, frame ve OCR limitleri
- `ocr`: model adi ve voting esikleri
- `output`: JSON, CSV ve debug crop kayit ayarlari

## Cikti Dosyalari

Uretilen event, log, video ve debug ciktilari GitHub'a eklenmez. Bunlar `.gitignore` ile disarida tutulur:

- `data/events/`
- `data/logs/plate_events.csv`
- `*.mp4`, `*.avi`, `*.mov`, `*.mkv`
- model dosyalari: `*.pt`, `*.pth`, `*.onnx`, `*.engine`

## Klasor Yapisi

```text
ocr-plaka-tanima/
  main.py
  requirements.txt
  README.md
  config/
    settings.yaml
  app/
    camera/
    trigger/
    detection/
    ocr/
    voting/
    pipeline/
    storage/
    actions/
    ui/
  tools/
    process_video.py
    test_rtsp.py
    calibrate_virtual_line.py
```

## Notlar

- Gercek sifre veya kamera URL'si repoya yazilmaz.
- Test videolari boyut nedeniyle repoya eklenmez; ayni isimde lokal dosya ile test edilir.
- OpenCV preview kullanmak icin `opencv-python-headless` degil GUI destekli `opencv-python` kurulmalidir.
