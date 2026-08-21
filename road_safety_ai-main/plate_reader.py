# plate_reader.py
import cv2
import re
import os
from ultralytics import YOLO
from config.config import Config

# TEKNOFEST SPEC plaka regex
PLATE_PATTERN = re.compile(
    r"^(0[1-9]|[1-7][0-9]|8[01])"
    r"(([A-Z])(\d{4,5})|([A-Z]{2})(\d{3,4})|([A-Z]{3})(\d{2,3}))$"
)


def normalize_plate(raw_text: str) -> str | None:
    """
    Ham OCR metnini Türkiye plaka formatına normalize eder.
    - Boşlukları ve tire işaretlerini kaldırır
    - Büyük harfe çevirir
    - TEKNOFEST regex ile doğrular
    Geçerliyse birleşik string döner, değilse None döner.
    """
    if not raw_text:
        return None

    cleaned = raw_text.upper()
    # Boşluk ve tire kaldır
    cleaned = re.sub(r"[\s\-]", "", cleaned)
    # Sadece harf ve rakam bırak
    cleaned = re.sub(r"[^A-Z0-9]", "", cleaned)

    if PLATE_PATTERN.match(cleaned):
        return cleaned
    return None


class PlateReader:
    def __init__(self):
        self.cfg         = Config()
        self.reader      = None
        self.plate_model = None
        self._load_ocr()
        self._load_plate_model()

    def _load_ocr(self):
        try:
            import easyocr
            # GPU varsa GPU kullan (TEKNOFEST sunucusunda T4 var)
            use_gpu = self.cfg.DEVICE == "cuda"
            self.reader = easyocr.Reader(["en"], gpu=use_gpu)
            print(f"✅ EasyOCR yüklendi! (GPU: {use_gpu})")
        except Exception as e:
            print(f"⚠️  EasyOCR yüklenemedi: {e}")

    def _load_plate_model(self):
        """
        Plaka tespit modeli — varsa yükle, yoksa geç.
        """
        try:
            self.plate_model = YOLO(self.cfg.PLATE_MODEL)
            print("✅ Plaka tespit modeli yüklendi!")
        except Exception as e:
            print(f"ℹ️  Plaka tespit modeli yok, OCR tek başına çalışacak. ({e})")
            self.plate_model = None

    def read_plate(self, frame, bbox) -> str | None:
        """
        Verilen araç bounding box'ından plaka oku ve TEKNOFEST regex ile doğrula.
        Döner: normalize edilmiş plaka string'i veya None.
        """
        if self.reader is None:
            return None

        try:
            x1, y1, x2, y2 = bbox
            h, w = frame.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            vehicle_crop = frame[y1:y2, x1:x2]
            if vehicle_crop.size == 0:
                return None

            plate_img = None
            if self.plate_model is not None:
                # Modeli kullanarak plakanın tam yerini bul
                res = self.plate_model(vehicle_crop, verbose=False, device=self.cfg.DEVICE, conf=self.cfg.PLATE_CONF)
                boxes = res[0].boxes
                if boxes is not None and len(boxes) > 0:
                    # En yüksek olasılıklı plaka kutusunu al
                    px1, py1, px2, py2 = map(int, boxes[0].xyxy[0])
                    plate_img = vehicle_crop[py1:py2, px1:px2]
            
            if plate_img is None or plate_img.size == 0:
                # Modeli bulamazsa veya model yoksa eski yönteme (alt %30) düş
                plate_y1  = int(vehicle_crop.shape[0] * 0.70)
                plate_img = vehicle_crop[plate_y1:, :]
                if plate_img.size == 0:
                    return None

            # Görüntüyü 3x büyüt (OCR doğruluğunu artırır)
            plate_big = cv2.resize(plate_img, None, fx=3, fy=3,
                                   interpolation=cv2.INTER_CUBIC)

            # Gri + adaptif eşikleme (karanlık/parlak koşullar için)
            gray      = cv2.cvtColor(plate_big, cv2.COLOR_BGR2GRAY)
            processed = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
            plate_final = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

            results = self.reader.readtext(
                plate_final,
                detail=0,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -"
            )

            if not results:
                return None

            raw_text = " ".join(results)
            return normalize_plate(raw_text)

        except Exception as e:
            print(f"⚠️  Plaka okuma hatası: {e}")
            return None