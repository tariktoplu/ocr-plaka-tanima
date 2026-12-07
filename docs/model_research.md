# OCR model araştırması (2026-09-01)

Güvenilir kaynaklarda indirilebilir ağırlıkları, açık lisansı ve Türkiye plaka kırpımlarıyla OCR fine-tune kanıtı birlikte doğrulanabilen hafif bir model bulunamadı. Bu nedenle projeye uydurma bir `turkish` model adı eklenmedi.

## Doğrulanan referans

- [`cct-s-v2-global-model`, fast-plate-ocr model hub](https://github.com/ankandrew/fast-plate-ocr). Türkiye'ye özel değildir; global plaka verisiyle eğitilmiştir. Kod MIT lisanslıdır. ONNX Runtime kullanır; CPU provider seçilebilir. [Resmî inference sözleşmesine](https://ankandrew.github.io/fast-plate-ocr/latest/reference/inference/inference_class/) göre girdi `uint8`, channels-last ve modelin grayscale/RGB ayarıyla uyumlu olmalıdır; RGB modelinde OpenCV BGR doğrudan verilmemelidir. Modelin kesin giriş ölçüsü, normalizasyonu ve sözlüğü indirilen `model_config.yaml` ile `plate_config.yaml` dosyalarının otoritesindedir. Resmî benchmark RTX 3090/TensorRT/CUDA üzerinde olduğundan Raspberry Pi sonucu değildir. ARM64 uyumluluğu kullanılan ONNX Runtime wheel'ine bağlıdır ve bu projede fiziksel Pi üzerinde doğrulanmadı.
- Daha küçük global referans olarak aynı hub'daki `cct-xs-v2-global-model` denenebilir. Bu da Türkiye fine-tune modeli değildir.

## Reddedilen adaylar

- [`Semihocakli/turkish-plate-recognition-w-yolov8-onnx-to-engine-cpp`](https://github.com/Semihocakli/turkish-plate-recognition-w-yolov8-onnx-to-engine-cpp): Apache-2.0 kod deposu ve Türkiye iddiası var; ancak belgelenen yol YOLO/TensorRT ağırlıklı ve indirilebilir OCR ağırlığının sürüm, girdi sözleşmesi, sözlük ve ağırlık lisansı doğrulanamadı. Pi varsayılanı olamaz.
- [`utkuatasoy/License-Plate-Recognition-System`](https://github.com/utkuatasoy/License-Plate-Recognition-System): Türkiye görüntülerini içeren karma veriyle plaka **tespiti** eğitimi var; OCR EasyOCR. Türkiye'ye fine-tune edilmiş hafif OCR ağırlığı kanıtı değildir.
- [`alperenarsslann/Automatic-Number-Plate-Recognition`](https://github.com/alperenarsslann/Automatic-Number-Plate-Recognition): eğitim pipeline'ı tarif ediyor, fakat hazır Türkiye OCR ağırlığı yerine generic profil/yeniden eğitim yolu sunuyor.

Yerel fine-tune tamamlandığında `ocr.backend: fast_plate_ocr_local`, ONNX `model_path` ve onunla eşleşen `plate_config_path` kullanılır. Sözlük, renk, boyut ve normalizasyon bu config ile taşınmalıdır; ağırlık/model kartı ayrıca sürümlenmelidir.
