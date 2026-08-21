# ai_service.py
import cv2
import numpy as np
import time
import os
from ultralytics import YOLO
from config.config import Config
from tracker import Tracker
from plate_reader import PlateReader

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


# ── TEKNOFEST FTR Etiket Eşlemesi ──────────────────────────────────────────
# Behavior model çıktısı → TEKNOFEST ASCII-safe etiket
BEHAVIOR_LABEL_MAP = {
    # Yaygın İngilizce etiketler
    "talking_phone":    "telefonla_konusma",
    "texting_phone":    "telefonla_konusma",
    "phone":            "telefonla_konusma",
    "cell_phone":       "telefonla_konusma",
    "using_phone":      "telefonla_konusma",
    "yawning":          "esneme",
    "yawn":             "esneme",
    "sleeping":         "esneme",
    "drowsy":           "esneme",
    "smoking":          "sigara_icme",
    "smoke":            "sigara_icme",
    "drinking":         "su_icme",
    "drink":            "su_icme",
    "looking_back":     "arkaya_bakma",
    "look_back":        "arkaya_bakma",
    "looking_around":   "etrafa_bakinma",
    "distracted":       "etrafa_bakinma",
    "no_seatbelt":      "emniyet_kemeri_ihlali",
    "no_belt":          "emniyet_kemeri_ihlali",
    "seatbelt":         "emniyet_kemeri_ihlali",
    # Türkçe isimli modeller (ASCII-safe)
    "telefonla_konusma": "telefonla_konusma",
    "esneme":            "esneme",
    "sigara_icme":       "sigara_icme",
    "su_icme":           "su_icme",
    "arkaya_bakma":      "arkaya_bakma",
    "etrafa_bakinma":    "etrafa_bakinma",
    "emniyet_kemeri_ihlali": "emniyet_kemeri_ihlali",
    "slalom":            "slalom",
}

# Geçerli TEKNOFEST etiket setleri
VALID_SOFOR_EYLEMLERI = {
    "arkaya_bakma", "esneme", "sigara_icme", "su_icme",
    "telefonla_konusma", "slalom", "etrafa_bakinma", "emniyet_kemeri_ihlali"
}
VALID_NESNELER  = {"teknocan", "bilgisayar"}
VALID_YOLCULAR  = {"arka_koltuk_1", "arka_koltuk_2", "on_koltuk"}


class AIService:
    def __init__(self):
        print("🔄 Modeller yükleniyor...")
        self.cfg = Config()

        # ── Hafif model (YOLOv8n) ──
        try:
            self.light_model = YOLO(self.cfg.LIGHT_MODEL)
            print(f"✅ YOLOv8n yüklendi: {self.cfg.LIGHT_MODEL}")
        except Exception as e:
            print(f"❌ YOLOv8n yüklenemedi: {e}")
            self.light_model = None

        # ── Ağır model (RT-DETR) ──
        try:
            self.heavy_model = YOLO(self.cfg.HEAVY_MODEL)
            print(f"✅ RT-DETR yüklendi: {self.cfg.HEAVY_MODEL}")
        except Exception as e:
            print(f"⚠️  RT-DETR yüklenemedi: {e}")
            self.heavy_model = None

        # ── Su içme modeli (best.pt) ──
        try:
            self.su_icme_model = YOLO(self.cfg.SU_ICME_MODEL)
            print(f"✅ Su içme modeli yüklendi: {self.cfg.SU_ICME_MODEL}")
        except Exception as e:
            print(f"⚠️  Su içme modeli yüklenemedi: {e}")
            self.su_icme_model = None

        # ── Araç renk modeli ──
        try:
            self.color_model = YOLO(self.cfg.COLOR_MODEL)
            print(f"🎨 Renk modeli yüklendi: {self.cfg.COLOR_MODEL}")
        except Exception as e:
            print(f"⚠️  Renk modeli yüklenemedi: {e}")
            self.color_model = None

        # ── Sigara içme modeli ──
        try:
            self.sigara_model = YOLO(self.cfg.SIGARA_MODEL)
            print("✅ Sigara içme modeli yüklendi!")
        except Exception:
            print("ℹ️  Sigara içme modeli yok, atlanıyor.")
            self.sigara_model = None

        # ── Sürücü davranış modeli (ilerleyen aşamada eklenecek) ──
        try:
            self.behavior_model = YOLO(self.cfg.BEHAVIOR_MODEL)
            print(f"✅ Sürücü davranış modeli yüklendi!")
        except Exception:
            print("ℹ️  Davranış modeli yok, atlanıyor.")
            self.behavior_model = None

        # ── Telefonla konuşma modeli ──
        try:
            self.telefon_model = YOLO(self.cfg.TELEFON_MODEL)
            print("✅ Telefonla konuşma modeli yüklendi!")
        except Exception:
            print("ℹ️  Telefon modeli yok, atlanıyor.")
            self.telefon_model = None

        # ── Araç tip modeli ──
        try:
            self.kemer_model = YOLO(self.cfg.KEMER_MODEL)
            print("✅ Emniyet kemeri modeli yüklendi!")
        except Exception:
            print("ℹ️  Emniyet kemeri modeli yok, atlanıyor.")
            self.kemer_model = None

        # ── Araç tip modeli ──
        try:
            self.tip_model = YOLO(self.cfg.TIP_MODEL)
            print("✅ Araç tip modeli yüklendi!")
        except Exception:
            print("ℹ️  Araç tip modeli yok, atlanıyor.")
            self.tip_model = None

        # ── Slalom Tespiti ──
        try:
            from slalom_detector import SlalomDetector
            self.slalom_detector = SlalomDetector()
            print("✅ Slalom dedektörü yüklendi!")
        except Exception as e:
            print(f"⚠️ Slalom dedektörü yüklenemedi: {e}")
            self.slalom_detector = None

        # ── Tracker ve plaka okuma ──
        self.tracker      = Tracker()
        self.plate_reader = PlateReader()
        self.detected_plates = {}

        # ── MediaPipe yüz ve el landmarker ──
        self.face_landmarker = None
        self.hand_landmarker = None
        self._init_mediapipe()

        # ── EAR göz takibi ──
        self.LEFT_EYE  = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.ear_counter = 0
        self.drowsy      = False

        # ── Telefon cooldown ──
        self.phone_last_detected = 0

        print("─" * 40)
        print("🚀 Tüm modeller hazır!")

    # ── MediaPipe Başlatma ───────────────────────────────────────────────────
    def _init_mediapipe(self):
        if not MEDIAPIPE_AVAILABLE:
            return
        import mediapipe as mp
        self.mp = mp

        # Yüz landmarker
        try:
            model_path = self.cfg.FACE_LANDMARKER
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
            print("✅ Face landmarker yüklendi!")
        except Exception as e:
            print(f"⚠️  Face landmarker: {e}")

        # El landmarker
        try:
            model_path = self.cfg.HAND_LANDMARKER
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
            print("✅ Hand landmarker yüklendi!")
        except Exception as e:
            print(f"⚠️  Hand landmarker: {e}")

    # ── Hafif Çıkarım ───────────────────────────────────────────────────────
    def run_light(self, frame):
        """
        Hafif model + su içme modeli + MediaPipe + renk sınıflandırması.
        Döndürülen signals sözlüğü risk_engine ve decision_layer tarafından kullanılır.
        """
        signals = {
            "vehicle_detected":   False,
            "vehicle_proximity":  0.0,
            "vehicle_color":      None,
            "vehicle_color_conf": 0.0,
            "vehicle_type":       None,   # sedan, suv, kamyon vb.
            "phone_detected":     False,
            "hand_on_wheel":      True,
            "ear_value":          1.0,
            "drowsy":             False,
            "behavior":           None,   # TEKNOFEST etiket veya None
            "behavior_conf":      0.0,
            "plates":             [],
            "tracks":             [],
            "tracker_stable":     False,
            "detections":         [],
            "passengers":         [],     # [{label, conf}]
        }

        if frame is None:
            return signals

        h, w = frame.shape[:2]

        # ── 1. YOLOv8n tespiti ──────────────────────────────────────────────
        if self.light_model is not None:
            try:
                results = self.light_model(
                    frame,
                    conf=self.cfg.VEHICLE_CONF,
                    device=self.cfg.DEVICE,
                    verbose=False
                )
                boxes = results[0].boxes
                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        conf   = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        # Araç tespiti
                        if cls_id in self.cfg.VEHICLE_CLASSES:
                            signals["vehicle_detected"] = True
                            bbox_area  = (x2 - x1) * (y2 - y1)
                            frame_area = h * w
                            signals["vehicle_proximity"] = min(bbox_area / frame_area, 1.0)
                            # Araç tipini COCO class'tan çıkar
                            if signals["vehicle_type"] is None:
                                signals["vehicle_type"] = self.cfg.COCO_TO_VEHICLE_TYPE.get(
                                    cls_id, "sedan"
                                )

                        # Eski YOLO telefon tespiti silindi, yerine telefon modeli kullanılacak

                        # Yolcu (person class)
                        if cls_id == self.cfg.PERSON_CLASS and conf >= 0.5:
                            seat = self._classify_seat(x1, y1, x2, y2, w, h)
                            signals["passengers"].append({
                                "label": seat,
                                "conf":  conf
                            })

                        signals["detections"].append({
                            "class": cls_id,
                            "conf":  conf,
                            "bbox":  [x1, y1, x2, y2]
                        })
            except Exception as e:
                print(f"⚠️  YOLOv8 tespiti hatası: {e}")

        # ── 2. Su içme modeli (best.pt) ─────────────────────────────────────
        # best.pt: task=detect, names={0: 'su_icme'} → boxes kullan
        if self.su_icme_model is not None:
            try:
                su_result = self.su_icme_model(
                    frame, verbose=False, device=self.cfg.DEVICE,
                    conf=self.cfg.SU_ICME_CONF
                )
                boxes = su_result[0].boxes
                if boxes is not None and len(boxes) > 0:
                    # En yüksek confidence'lı tespiti al
                    best_conf = 0.0
                    for box in boxes:
                        cls_id    = int(box.cls[0])
                        box_conf  = float(box.conf[0])
                        cls_name  = su_result[0].names[cls_id].lower()
                        if "su" in cls_name or "drink" in cls_name or "icme" in cls_name:
                            if box_conf > best_conf:
                                best_conf = box_conf
                    if best_conf >= self.cfg.SU_ICME_CONF:
                        signals["behavior"]      = "su_icme"
                        signals["behavior_conf"] = best_conf
                        print(f"💧 Su içme tespit edildi! ({best_conf:.2f})")
            except Exception as e:
                print(f"⚠️  Su içme modeli hatası: {e}")

        # ── 2.5 Sigara içme modeli ──────────────────────────────────────────
        if self.sigara_model is not None and signals["behavior"] is None:
            try:
                sig_result = self.sigara_model(
                    frame, verbose=False, device=self.cfg.DEVICE,
                    conf=self.cfg.SIGARA_CONF
                )
                boxes = sig_result[0].boxes
                if boxes is not None and len(boxes) > 0:
                    best_conf = 0.0
                    for box in boxes:
                        cls_id    = int(box.cls[0])
                        cls_name  = sig_result[0].names[cls_id].lower()
                        box_conf  = float(box.conf[0])
                        if "sigara" in cls_name and box_conf > best_conf:
                            best_conf = box_conf
                    
                    if best_conf >= self.cfg.SIGARA_CONF:
                        signals["behavior"]      = "sigara_icme"
                        signals["behavior_conf"] = best_conf
                        print(f"🚬 Sigara içme tespit edildi! ({best_conf:.2f})")
            except Exception as e:
                print(f"⚠️  Sigara modeli hatası: {e}")

        # ── 2.6 Telefonla konuşma modeli ────────────────────────────────────
        if self.telefon_model is not None and signals["behavior"] is None:
            try:
                tel_result = self.telefon_model(
                    frame, verbose=False, device=self.cfg.DEVICE,
                    conf=self.cfg.TELEFON_CONF
                )
                boxes = tel_result[0].boxes
                if boxes is not None and len(boxes) > 0:
                    best_conf = 0.0
                    for box in boxes:
                        cls_id    = int(box.cls[0])
                        cls_name  = tel_result[0].names[cls_id].lower()
                        box_conf  = float(box.conf[0])
                        if "talking_phone" in cls_name and box_conf > best_conf:
                            best_conf = box_conf
                    
                    if best_conf >= self.cfg.TELEFON_CONF:
                        signals["behavior"]      = "telefonla_konusma"
                        signals["behavior_conf"] = best_conf
                        print(f"📱 Telefonla konuşma tespit edildi! ({best_conf:.2f})")
            except Exception as e:
                print(f"⚠️  Telefon modeli hatası: {e}")

        # ── 3. Sürücü davranış modeli (varsa) ───────────────────────────────
        if self.behavior_model is not None and signals["behavior"] is None:
            try:
                beh_result = self.behavior_model(
                    frame, verbose=False, device=self.cfg.DEVICE,
                    conf=self.cfg.BEHAVIOR_CONF
                )
                boxes = beh_result[0].boxes
                if boxes is not None and len(boxes) > 0:
                    best_conf = 0.0
                    best_label = None
                    for box in boxes:
                        cls_id    = int(box.cls[0])
                        box_conf  = float(box.conf[0])
                        raw_name  = beh_result[0].names[cls_id].lower()
                        
                        teknofest_label = BEHAVIOR_LABEL_MAP.get(raw_name, raw_name)
                        
                        if box_conf > best_conf:
                            best_conf = box_conf
                            best_label = teknofest_label
                            
                    if best_label and best_conf >= self.cfg.BEHAVIOR_CONF:
                        signals["behavior"]      = best_label
                        signals["behavior_conf"] = best_conf
                        print(f"👀 Davranış tespit edildi: {best_label} ({best_conf:.2f})")
            except Exception as e:
                print(f"⚠️  Behavior model hatası: {e}")

        # ── 3.5 Emniyet kemeri kontrolü ─────────────────────────────────────
        if self.kemer_model is not None and signals["behavior"] is None:
            try:
                kemer_result = self.kemer_model(
                    frame, verbose=False, device=self.cfg.DEVICE,
                    conf=self.cfg.KEMER_CONF
                )
                boxes = kemer_result[0].boxes
                if boxes is not None and len(boxes) > 0:
                    best_conf = 0.0
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = kemer_result[0].names[cls_id].lower()
                        box_conf = float(box.conf[0])
                        if cls_name == "no-seatbelt" and box_conf > best_conf:
                            best_conf = box_conf
                    
                    if best_conf >= self.cfg.KEMER_CONF:
                        signals["behavior"]      = "emniyet_kemeri_ihlali"
                        signals["behavior_conf"] = best_conf
                        print(f"🚨 Emniyet kemeri ihlali tespit edildi! ({best_conf:.2f})")
            except Exception as e:
                print(f"⚠️  Kemer modeli hatası: {e}")

        # ── 4. Araç tip tespiti (Özel model) ────────────────────────────────
        if self.tip_model is not None and signals["vehicle_detected"]:
            try:
                tip_result = self.tip_model(
                    frame, verbose=False, device=self.cfg.DEVICE, conf=self.cfg.TIP_CONF
                )
                boxes = tip_result[0].boxes
                if boxes is not None and len(boxes) > 0:
                    best_conf = 0.0
                    best_label = None
                    for box in boxes:
                        box_conf = float(box.conf[0])
                        if box_conf > best_conf:
                            best_conf = box_conf
                            cls_id = int(box.cls[0])
                            best_label = tip_result[0].names[cls_id].lower()
                    if best_label:
                        signals["vehicle_type"] = best_label
            except Exception as e:
                print(f"⚠️  Araç tip modeli hatası: {e}")

        # ── 4.5 Araç renk sınıflandırması ───────────────────────────────────
        if self.color_model is not None:
            try:
                color_result = self.color_model(
                    frame, verbose=False, device=self.cfg.DEVICE
                )
                if color_result[0].probs is not None:
                    top1_idx  = color_result[0].probs.top1
                    top1_conf = float(color_result[0].probs.top1conf)
                    color_name = color_result[0].names[top1_idx].lower()
                    signals["vehicle_color"]      = color_name
                    signals["vehicle_color_conf"] = top1_conf
            except Exception as e:
                print(f"⚠️  Renk tespiti hatası: {e}")

        # ── 5. MediaPipe — Yüz (EAR / uyuklama) ────────────────────────────
        if self.face_landmarker:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = self.mp.Image(
                    image_format=self.mp.ImageFormat.SRGB,
                    data=rgb
                )
                result = self.face_landmarker.detect(mp_image)
                if result.face_landmarks:
                    lm  = result.face_landmarks[0]
                    ear = self._calc_ear(lm, w, h)
                    signals["ear_value"] = ear

                    if ear < self.cfg.EAR_THRESHOLD:
                        self.ear_counter += 1
                        if self.ear_counter >= self.cfg.EAR_CONSEC_FRAMES:
                            signals["drowsy"] = True
                            self.drowsy       = True
                            # Uyuklamayı "esneme" olarak da raporla (sinyal üretmek için)
                            if signals["behavior"] is None:
                                signals["behavior"]      = "esneme"
                                signals["behavior_conf"] = 0.75
                    else:
                        self.ear_counter = 0
                        self.drowsy      = False
            except Exception:
                pass

        # ── 6. MediaPipe — El (direksiyonda el var mı) ──────────────────────
        if self.hand_landmarker:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = self.mp.Image(
                    image_format=self.mp.ImageFormat.SRGB,
                    data=rgb
                )
                result = self.hand_landmarker.detect(mp_image)
                if not result.hand_landmarks:
                    signals["hand_on_wheel"] = False
            except Exception:
                pass

        # ── 7. Tracker + Plaka okuma ve Slalom Tespiti ───────────────────────
        if signals["detections"]:
            try:
                tracks, is_stable = self.tracker.update(signals["detections"], frame)
                signals["tracks"]         = tracks
                signals["tracker_stable"] = is_stable

                if self.slalom_detector:
                    now = time.time()
                    for t in tracks:
                        x1, y1, x2, y2 = t["bbox"]
                        cx = (x1 + x2) / 2.0
                        if self.slalom_detector.update(t["id"], cx, now):
                            signals["behavior"] = "slalom"
                            signals["behavior_conf"] = 0.95
                            print(f"🚨 Araç {t['id']} SLALOM ihlali yapıyor!")

                for det in signals["detections"]:
                    if det["class"] in self.cfg.VEHICLE_CLASSES and det["conf"] > 0.6:
                        plate = self.plate_reader.read_plate(frame, det["bbox"])
                        if plate:
                            signals["plates"].append(plate)
                            print(f"🚗 Plaka: {plate}")
            except Exception as e:
                print(f"⚠️  Tracker/plaka hatası: {e}")

        return signals

    # ── Koltuk Pozisyonu Belirleme ────────────────────────────────────────
    def _classify_seat(self, x1, y1, x2, y2, frame_w, frame_h):
        """
        Kişi bounding box'ının yatay merkez konumuna göre koltuk belirle.
        Sol üçte → arka_koltuk_1
        Orta üçte → on_koltuk
        Sağ üçte → arka_koltuk_2
        """
        cx = (x1 + x2) / 2
        third = frame_w / 3
        if cx < third:
            return "arka_koltuk_1"
        elif cx < 2 * third:
            return "on_koltuk"
        else:
            return "arka_koltuk_2"

    # ── EAR Hesaplama ─────────────────────────────────────────────────────
    def _calc_ear(self, landmarks, w, h):
        def get_point(idx):
            lm = landmarks[idx]
            return np.array([lm.x * w, lm.y * h])

        def ear_for_eye(indices):
            p = [get_point(i) for i in indices]
            A = np.linalg.norm(p[1] - p[5])
            B = np.linalg.norm(p[2] - p[4])
            C = np.linalg.norm(p[0] - p[3])
            return (A + B) / (2.0 * C + 1e-6)

        left  = ear_for_eye(self.LEFT_EYE)
        right = ear_for_eye(self.RIGHT_EYE)
        return (left + right) / 2.0

    # ── Ağır Çıkarım (RT-DETR) ──────────────────────────────────────────
    def run_heavy(self, frame):
        if self.heavy_model is None:
            return []
        try:
            results = self.heavy_model(
                frame,
                conf=0.4,
                device=self.cfg.DEVICE,
                verbose=False
            )
            heavy_detections = []
            boxes = results[0].boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    heavy_detections.append({
                        "class": cls_id,
                        "conf":  conf,
                        "bbox":  [x1, y1, x2, y2]
                    })
            return heavy_detections
        except Exception as e:
            print(f"⚠️  RT-DETR hatası: {e}")
            return []