\# Plaka Tanıma Projesi — Codex Devam Özeti



\## Proje klasörü



C:\\Users\\fatih\\Desktop\\yeni\_proje



\## Amaç



OpenCV tabanlı plaka tanıma sistemi geliştiriliyor.



Sistem:



\- MP4 videoyu kare kare okumalı

\- Kullanıcının seçtiği ROI içinde plaka aramalı

\- Plakanın çevresine kutu çizmeli

\- OCR ile Türk plakasını okumalı

\- Okunan plakayı videonun üzerinde göstermeli

\- Video oynarken canlı ön izleme sağlamalı

\- Daha sonra Hikvision RTSP kameraya geçirilmelidir



\## Mevcut test komutu



python tools\\process\_video.py --video youtube.mp4 --select-roi --preview --frame-step 2 --min-candidate-score 0.35 --max-candidates-per-frame 2 --no-ocr-variants



\## Önemli dosya



tools/process\_video.py



\## Codex için talimat



1\. Önce bu dosyayı tamamen oku.

2\. git status ve git log sonuçlarını incele.

3\. tools/process\_video.py dosyasını tamamen incele.

4\. Çalışan kodları bozma veya projeyi baştan oluşturma.

5\. Mevcut sistemin hangi aşamada olduğunu özetle.

6\. Son yapılan çalışmalardan kaldığımız yerden devam et.

