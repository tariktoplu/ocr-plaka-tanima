# Virtual Line ANPR

RTSP canlı görüntü üzerinden çalışan, Hikvision ISAPI/smart event kullanmayan sade ANPR projesidir. Araç olayı program içindeki sanal çizgi etrafındaki hareketle tetiklenir. Plaka arama tüm görüntüde değil, çizginin üstündeki küçük `plate_search_roi` içinde yapılır.

## Kurulum

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps fast-plate-ocr
copy .env.example .env
```

OpenCV pencere hatası alırsan mevcut paketi kaldırıp GUI destekli 4.x sürümü kur:

```powershell
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install "opencv-python>=4.8,<5"
python -m pip install --no-deps fast-plate-ocr
```

`.env` dosyasını açıp gerçek kamera adresini yaz:

```env
RTSP_URL=rtsp://username:password@192.168.12.50:554/Streaming/Channels/101
```

Gerçek şifre kod içine yazılmaz.

## Ayarlar

Ana ayar dosyası: `config/settings.yaml`

Önemli bölümler:

- `camera`: RTSP env adı, varsayılan FPS, reconnect bekleme süresi.
- `virtual_line`: sanal çizgi koordinatları, trigger band yüksekliği, hareket eşiği ve cooldown.
- `plate_search_roi`: çizgiye göre plaka arama alanı. ROI çizginin üstünde hesaplanır.
- `event`: olay süresi, kullanılacak maksimum frame ve OCR çağrı sınırları.
- `ocr`: fast-plate-ocr model adı ve voting eşikleri.
- `output`: event JSON, CSV, best crop ve debug crop kayıt ayarları.

## RTSP Test

```powershell
python tools/test_rtsp.py
```

Beklenen çıktı:

```text
RTSP OK: 3632x1632 @ 15.0 fps
```

Bir pencere açılır ve kameradan alınan kare gösterilir.

## Kalibrasyon

```powershell
python tools/calibrate_virtual_line.py
```

Klavye:

- `W/S`: çizgiyi yukarı/aşağı taşı
- `A/D`: çizgi x aralığını daralt/genişlet
- `I/K`: ROI üst offset değerini değiştir
- `U/O`: ROI alt offset değerini değiştir
- `J/L`: ROI side margin değerini değiştir
- `ENTER`: terminale YAML formatında değerleri yazdır
- `Q` veya `ESC`: çıkış

Terminale yazdırılan `virtual_line` ve `plate_search_roi` değerlerini `config/settings.yaml` içine taşıyabilirsin.

## Ana Program

```powershell
python main.py
```

## MP4 Video Test

Canlı kamera yerine proje klasöründeki MP4 dosyasını işlemek için:

```powershell
python tools/process_video.py --video video_kopya_plaka.mp4 --select-roi --preview
```

Açılan ilk karede plakanın görüneceği sarı arama bölgesini mouse ile seç, `ENTER` ile onayla. Araç videoda o bölgeye geldiğinde plaka ölçülerine uygun adaylar OCR'a gönderilir.

Birden fazla ROI seçebilirsin:

- Mouse sol tuş sürükle-bırak: yeni ROI ekle
- `U`: son ROI'yi sil
- `C`: tüm ROI'leri temizle
- `ENTER`: seçimi onayla
- `ESC` veya `Q`: iptal

ROI koordinatlarını biliyorsan interaktif seçim yerine doğrudan verebilirsin:

```powershell
python tools/process_video.py --video video_kopya_plaka.mp4 --roi 0 250 360 380 --preview
```

Birden fazla ROI'yi komuttan vermek için `--roi` parametresini tekrar kullan:

```powershell
python tools/process_video.py --video video_kopya_plaka.mp4 --roi 0 250 360 380 --roi 700 450 1200 680 --preview
```

Sonuçlar yine `data/events/VID_...` klasörüne `event.json`, `best_plate.png`, candidate crop'ları ve ROI örnekleriyle kaydedilir.

Kalite filtreli test için:

```powershell
python tools/process_video.py --video video_kopya_plaka.mp4 --select-roi --preview --frame-step 1 --min-candidate-score 0.25 --max-candidates-per-frame 4
```

Bu modda sadece yeterli boyut, netlik, karakter kenarı yoğunluğu ve düşük kırmızı ışık oranına sahip candidate'lar OCR'a gönderilir. İlk candidate görüldükten sonra varsayılan olarak 1.8 saniyelik OCR penceresi kullanılır; plaka kilitlenirse preview devam eder ama yeni OCR sonuçları kilidi bozmaz.

Canlı pencerede sanal çizgi, trigger band, plate search ROI, motion score ve son karar görünür.

Klavye:

- `Q` veya `ESC`: çıkış
- `S`: manuel event başlat
- `D`: debug crop kaydını aç/kapat

Varsayılan modda event, sarı plate search ROI içinde plaka ölçülerine uygun aday birkaç kare üst üste görüldüğünde başlar. Sistem RAM'deki kareleri ve kısa canlı pencereyi işler, ROI içinde plaka adayları bulur, OCR yapar, voting ile karar verir ve sonucu kaydeder.

Beklenen terminal çıktısı:

```text
ANPR RESULT
Plate: 34YR8255
Status: ONAYLANDI
Votes: 4/5
Confidence: 0.96
Frames used: 8
OCR calls: 12
Decision time: 1.12 sec
Event folder: data\events\EVT_YYYYMMDD_HHMMSS_34YR8255_ONAYLANDI
```

`ONAYLANDI` durumunda terminale ayrıca şunu yazar:

```text
BARRIER OPEN REQUESTED: 34YR8255 | EVT_YYYYMMDD_HHMMSS
```

`MANUEL_KONTROL` ve `OKUNAMADI` durumlarında bariyer çağrısı yapılmaz.

## Klasör Yapısı

```text
yeni_proje/
  main.py
  requirements.txt
  README.md
  .env.example
  config/settings.yaml
  app/
    camera/        RTSP okuma ve RAM frame buffer
    trigger/       Sanal çizgi ve motion trigger
    detection/     ROI içinde OpenCV plaka aday dedektörü
    ocr/           fast_plate_ocr wrapper
    voting/        Çok kareli plaka oylama
    pipeline/      Ana canlı akış
    storage/       event.json, crop ve CSV kayıtları
    actions/       Bariyer kontrol stub
    ui/            Canlı overlay
  data/
    events/        Event klasörleri
    debug/         Opsiyonel debug alanı
    crops/         Opsiyonel crop alanı
    logs/          plate_events.csv
  tools/
    test_rtsp.py
    calibrate_virtual_line.py
```

## Sorun Giderme

- RTSP açılmıyorsa `.env` içindeki `RTSP_URL` değerini, kamera IP erişimini ve kullanıcı/şifreyi kontrol et.
- Pencere açılıyor ama tetikleme olmuyorsa `motion_threshold` değerini düşür veya `min_motion_area` değerini azalt.
- Çok sık event oluşuyorsa `cooldown_seconds`, `motion_threshold` veya `min_motion_area` değerini artır.
- Plaka bulunmuyorsa önce `tools/calibrate_virtual_line.py` ile çizgi ve ROI değerlerini sahaya göre ayarla.
- OCR yavaşsa `max_frames_per_event`, `max_candidates_per_frame` ve `max_total_ocr_calls` değerlerini düşür.
