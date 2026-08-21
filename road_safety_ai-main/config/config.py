# config/config.py
import os
import torch

def _model_path(filename):
    """Docker ortamında /app/models/, yerel ortamda models/ dizinini kullanır."""
    docker_path = f"/app/models/{filename}"
    local_path  = os.path.join("models", filename)
    root_path   = filename  # proje kökü (yolov8n.pt, rtdetr-l.pt)
    if os.path.exists(docker_path):
        return docker_path
    if os.path.exists(local_path):
        return local_path
    return root_path

class Config:
    # ── Giriş / Çıkış yolları (TEKNOFEST SPEC) ──
    INPUT_VIDEO  = "/app/data/input/video.mp4"
    OUTPUT_JSON  = "/app/data/output/results.json"

    # Yerel geliştirme fallback
    LOCAL_INPUT  = "data/test.mp4"
    LOCAL_OUTPUT = "outputs/results.json"

    # ── Model ağırlık dosyaları ──
    LIGHT_MODEL    = _model_path("yolov8n.pt")          # hafif tespit
    HEAVY_MODEL    = _model_path("rtdetr-l.pt")         # ağır tespit
    COLOR_MODEL    = _model_path("renk_modeli.pt")      # araç rengi
    SU_ICME_MODEL  = _model_path("best.pt")             # su içme tespiti
    FACE_LANDMARKER = _model_path("face_landmarker.task")
    HAND_LANDMARKER = _model_path("hand_landmarker.task")

    # Sürücü davranış modeli (arkaya bakma, etrafa bakınma vb.)
    BEHAVIOR_MODEL = _model_path("arkaya_bakma_modeli.pt")
    BEHAVIOR_CONF  = 0.55   # davranış modeli minimum güven

    # Emniyet kemeri modeli
    KEMER_MODEL = _model_path("yeni_kemer_modeli.pt")
    KEMER_CONF  = 0.55

    # Plaka tespit modeli
    PLATE_MODEL = _model_path("plaka_modeli.pt")
    PLATE_CONF  = 0.50

    # Araç tipi modeli
    TIP_MODEL = _model_path("arac_tip_modeli.pt")
    TIP_CONF  = 0.50

    # Sigara içme modeli
    SIGARA_MODEL = _model_path("sigara_modeli.pt")
    SIGARA_CONF  = 0.50

    # Telefonla konuşma modeli
    TELEFON_MODEL = _model_path("telefon_modeli.pt")
    TELEFON_CONF  = 0.50

    # ── Görüntü boyutu ──
    IMG_SIZE = 640

    # ── Risk eşikleri ──
    T1 = 0.40
    T2 = 0.55

    # ── EAR (göz kırpma) eşiği ──
    EAR_THRESHOLD      = 0.25
    EAR_CONSEC_FRAMES  = 20

    # ── Tespit güven eşikleri ──
    VEHICLE_CONF = 0.5
    PHONE_CONF   = 0.20
    PLATE_CONF   = 0.4
    SU_ICME_CONF = 0.60   # su içme minimum güven

    # ── Cihaz ──
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ── COCO sınıf ID'leri ──
    VEHICLE_CLASSES = [2, 3, 5, 7]   # car, motorcycle, bus, truck
    PERSON_CLASS    = 0

    # ── COCO → Araç tipi eşlemesi (TEKNOFEST SPEC) ──
    COCO_TO_VEHICLE_TYPE = {
        2: "sedan",       # car → varsayılan sedan
        3: "sedan",       # motorcycle → en yakın, sedan (geçici)
        5: "minibus",     # bus → minibus
        7: "kamyon",      # truck → kamyon
    }

    # ── Telefon cooldown (saniye) ──
    PHONE_COOLDOWN_SEC = 5

    # ── Plaka regex (TEKNOFEST SPEC) ──
    PLATE_REGEX = (
        r"^(0[1-9]|[1-7][0-9]|8[01])"
        r"(([A-Z])(\d{4,5})|([A-Z]{2})(\d{3,4})|([A-Z]{3})(\d{2,3}))$"
    )

    # ── Yolcu tespiti — bölge eşiği ──
    # Frame genişliğini 3 eşit bölgeye böl: sol=arka1, orta=ön, sağ=arka2
    PASSENGER_ZONES = {
        "left":   "arka_koltuk_1",
        "center": "on_koltuk",
        "right":  "arka_koltuk_2",
    }