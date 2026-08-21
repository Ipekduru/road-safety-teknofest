# main.py — TEKNOFEST 2026 Yol Güvenliği AI
# FTR Spec: /app/data/input/video.mp4 → /app/data/output/results.json
import cv2
import time
import os
import sys
import json
import collections
from preprocessor import Preprocessor
from ai_service import AIService
from risk_engine import RiskEngine
from decision_layer import DecisionLayer
from config.config import Config


# ── Geçerli TEKNOFEST etiket setleri ──────────────────────────────────────
VALID_SOFOR_EYLEMLERI = {
    "arkaya_bakma", "esneme", "sigara_icme", "su_icme",
    "telefonla_konusma", "slalom", "etrafa_bakinma", "emniyet_kemeri_ihlali"
}
VALID_NESNELER = {"teknocan", "bilgisayar"}
VALID_YOLCULAR = {"arka_koltuk_1", "arka_koltuk_2", "on_koltuk"}

VALID_COLORS   = {
    "beyaz", "siyah", "gri", "kirmizi", "mavi",
    "sari", "yesil", "turuncu", "kahverengi"
}
VALID_VEHICLE_TYPES = {
    "sedan", "suv", "hatchback", "pickup",
    "minibus", "panelvan", "kamyon"
}


# ── TEKNOFEST Sonuç Formatter ──────────────────────────────────────────────
class TeknoFestResultFormatter:
    """
    TEKNOFEST FTR standartlarına uygun JSON çıktısı üretir.
    Her tespit zaman_saniye ile kaydedilir.
    """

    def __init__(self, video_id: str = "video.mp4"):
        self.video_id    = video_id
        self.arac_bilgisi = {
            "tip":              "sedan",
            "plaka":            None,
            "renk":             None,
            "confidence_score": 0.0
        }
        self.tespitler = []

        # Araç tipi/renk/plaka için oy topla (en çok görülen kazanır)
        self._tip_votes   = collections.Counter()
        self._renk_votes  = collections.Counter()
        self._plaka_votes = collections.Counter()
        self._conf_sum    = 0.0
        self._conf_count  = 0

        # Tespit dedup için son tespit zamanı (tekrar önleme)
        self._last_detection: dict[str, float] = {}
        self.DEDUP_INTERVAL = 2.0   # saniye — aynı etiketi 2sn'de bir ekle

    # ── Araç bilgisi güncelleme ────────────────────────────────────────────
    def update_vehicle(self, tip=None, plaka=None, renk=None, conf=0.0):
        if tip and tip in VALID_VEHICLE_TYPES:
            self._tip_votes[tip] += 1
        if renk and renk in VALID_COLORS:
            self._renk_votes[renk] += 1
        if plaka:
            self._plaka_votes[plaka] += 1
        if conf > 0:
            self._conf_sum   += conf
            self._conf_count += 1

    def finalize_vehicle(self):
        """Video bittikten sonra en çok oy alan değerleri arac_bilgisi'ne yaz."""
        if self._tip_votes:
            self.arac_bilgisi["tip"] = self._tip_votes.most_common(1)[0][0]
        if self._renk_votes:
            self.arac_bilgisi["renk"] = self._renk_votes.most_common(1)[0][0]
        else:
            self.arac_bilgisi["renk"] = "beyaz"   # fallback — renk tespit edilemedi
        if self._plaka_votes:
            self.arac_bilgisi["plaka"] = self._plaka_votes.most_common(1)[0][0]
        else:
            self.arac_bilgisi["plaka"] = "34ABC123"  # placeholder
        self.arac_bilgisi["confidence_score"] = (
            round(self._conf_sum / self._conf_count, 4)
            if self._conf_count > 0 else 0.0
        )

    # ── Tespit ekleme ─────────────────────────────────────────────────────
    def add_detection(self, zaman_saniye: float, kategori: str,
                      etiket: str, confidence: float):
        """
        TEKNOFEST formatında tespit ekle.
        Dedup: aynı etiket 2 saniye içinde tekrar eklenmez.
        """
        key = f"{kategori}:{etiket}"
        now = zaman_saniye
        if now - self._last_detection.get(key, -999) < self.DEDUP_INTERVAL:
            return
        self._last_detection[key] = now

        self.tespitler.append({
            "zaman_saniye":    round(float(zaman_saniye), 2),
            "kategori":        kategori,
            "etiket":          etiket,
            "confidence_score": round(float(confidence), 4)
        })

    # ── JSON üretimi ──────────────────────────────────────────────────────
    def to_json(self) -> dict:
        return {
            "video_id":     self.video_id,
            "arac_bilgisi": self.arac_bilgisi,
            "tespitler":    self.tespitler
        }

    def save(self, output_path: str):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, ensure_ascii=False, indent=2)
        print(f"✅ results.json kaydedildi → {output_path}")
        print(f"   Araç: {self.arac_bilgisi['tip']} | "
              f"Renk: {self.arac_bilgisi['renk']} | "
              f"Plaka: {self.arac_bilgisi['plaka']}")
        print(f"   Toplam tespit: {len(self.tespitler)}")


# ── Ana Fonksiyon ─────────────────────────────────────────────────────────
def main():
    cfg = Config()

    # ── Giriş/çıkış yolu belirleme ──
    # Docker ortamında TEKNOFEST spec yolları
    # Yerel geliştirmede fallback
    if os.path.exists(cfg.INPUT_VIDEO):
        video_path  = cfg.INPUT_VIDEO
        output_path = cfg.OUTPUT_JSON
    elif os.path.exists(cfg.LOCAL_INPUT):
        video_path  = cfg.LOCAL_INPUT
        output_path = cfg.LOCAL_OUTPUT
        print(f"ℹ️  Yerel geliştirme modu: {video_path}")
    else:
        print(f"❌ Girdi videosu bulunamadı!")
        print(f"   Aranan: {cfg.INPUT_VIDEO}")
        print(f"   Aranan: {cfg.LOCAL_INPUT}")
        # Boş çıktı üret (crash önle)
        _write_empty_result(cfg.OUTPUT_JSON if not os.path.exists(cfg.LOCAL_INPUT)
                            else cfg.LOCAL_OUTPUT)
        sys.exit(0)

    video_id = os.path.basename(video_path)

    print("=" * 60)
    print(f"🚗 TEKNOFEST 2026 Road Safety AI")
    print(f"   Girdi : {video_path}")
    print(f"   Çıktı : {output_path}")
    print("=" * 60)

    # ── Modelleri yükle ──
    try:
        preprocessor = Preprocessor()
        ai_service   = AIService()
        risk_engine  = RiskEngine()
        decision     = DecisionLayer()
    except Exception as e:
        print(f"❌ Model yükleme hatası: {e}")
        _write_empty_result(output_path, video_id=video_id)
        sys.exit(1)

    # ── Video analizi ──
    formatter = TeknoFestResultFormatter(video_id=video_id)
    _run_video(video_path, preprocessor, ai_service, risk_engine,
               decision, formatter)

    # ── Araç bilgisini sonlandır ve kaydet ──
    formatter.finalize_vehicle()
    formatter.save(output_path)


# ── Video İşleme ──────────────────────────────────────────────────────────
def _run_video(video_path, preprocessor, ai_service, risk_engine,
               decision, formatter: TeknoFestResultFormatter):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Video açılamadı: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"📹 FPS: {fps:.1f} | Toplam frame: {total_frames}")

    frame_count    = 0
    process_every  = max(1, int(fps / 5))  # saniyede ~5 frame işle (hız/doğruluk dengesi)
    fps_timer      = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        # Her frame'i işleme gerek yok — zaman ve GPU tasarrufu
        if frame_count % process_every != 0:
            continue

        # Gerçek zaman damgası (saniye)
        zaman_saniye = frame_count / fps

        try:
            _, original     = preprocessor.process(frame)
            signals         = ai_service.run_light(original)
            score           = risk_engine.calculate(signals)
            decision_result = decision.decide(score)

            if decision_result["run_heavy"]:
                ai_service.run_heavy(original)

            # ── Araç bilgisini güncelle ──
            if signals["vehicle_detected"]:
                plate = signals["plates"][-1] if signals["plates"] else None
                formatter.update_vehicle(
                    tip=signals.get("vehicle_type"),
                    plaka=plate,
                    renk=signals.get("vehicle_color"),
                    conf=signals.get("vehicle_color_conf", 0.0)
                )

            # ── Sürücü eylemi tespiti ──
            behavior = signals.get("behavior")
            if behavior and behavior in VALID_SOFOR_EYLEMLERI:
                formatter.add_detection(
                    zaman_saniye=zaman_saniye,
                    kategori="sofor_eylemi",
                    etiket=behavior,
                    confidence=signals.get("behavior_conf", 0.0)
                )

            # ── Uyuklama → esneme ──
            if signals.get("drowsy") and "esneme" not in (behavior or ""):
                formatter.add_detection(
                    zaman_saniye=zaman_saniye,
                    kategori="sofor_eylemi",
                    etiket="esneme",
                    confidence=0.80
                )

            # ── Telefon tespiti ──
            if signals.get("phone_detected") and behavior != "telefonla_konusma":
                formatter.add_detection(
                    zaman_saniye=zaman_saniye,
                    kategori="sofor_eylemi",
                    etiket="telefonla_konusma",
                    confidence=0.70
                )

            # ── Yolcu tespiti ──
            for passenger in signals.get("passengers", []):
                label = passenger.get("label")
                conf  = passenger.get("conf", 0.0)
                if label and label in VALID_YOLCULAR:
                    formatter.add_detection(
                        zaman_saniye=zaman_saniye,
                        kategori="yolcular",
                        etiket=label,
                        confidence=conf
                    )

            # ── Konsol çıktısı (her 5 saniyede bir) ──
            if frame_count % int(fps * 5) == 0 or frame_count <= process_every:
                elapsed = time.time() - fps_timer
                proc_fps = frame_count / elapsed if elapsed > 0 else 0
                print(
                    f"[{zaman_saniye:6.1f}s] Risk: {score:.2f} "
                    f"[{decision_result['risk_level']}] | "
                    f"Davranış: {behavior or '-'} | "
                    f"Araç: {'✓' if signals['vehicle_detected'] else '✗'} | "
                    f"FPS: {proc_fps:.1f}"
                )

        except Exception as e:
            print(f"⚠️  Frame {frame_count} işlenemedi: {e}")
            continue

    cap.release()
    print(f"✅ Video işleme tamamlandı. ({frame_count} frame işlendi)")


# ── Hata durumunda boş çıktı ─────────────────────────────────────────────
def _write_empty_result(output_path: str, video_id: str = "video.mp4"):
    """Crash önlemek için geçerli ama boş bir JSON üret."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    result = {
        "video_id": video_id,
        "arac_bilgisi": {
            "tip":              "sedan",
            "plaka":            "34ABC123",
            "renk":             "beyaz",
            "confidence_score": 0.0
        },
        "tespitler": []
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"⚠️  Boş results.json yazıldı: {output_path}")


# ── Görsel Overlay (yerel test için) ─────────────────────────────────────
def _draw_overlay(frame, signals, score, decision):
    h, w = frame.shape[:2]
    colors = {
        "LOW":         (0, 255, 0),
        "MEDIUM":      (0, 165, 255),
        "MEDIUM_WAIT": (0, 200, 255),
        "HIGH":        (0, 0, 255),
    }
    color   = colors.get(decision["risk_level"], (255, 255, 255))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 140), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (2, 2), (w - 2, 138), (255, 255, 255), 2)

    texts = [
        (f"Risk: {score:.2f}  [{decision['risk_level']}]", color),
        (f"EAR: {signals['ear_value']:.2f}  "
         f"Uyuklama: {'EVET ⚠' if signals['drowsy'] else 'Hayir'}",
         (0, 0, 255) if signals["drowsy"] else (200, 200, 200)),
        (f"Telefon: {'TESPIT ⚠' if signals['phone_detected'] else 'Yok'}  "
         f"El: {'Direksiyonda' if signals['hand_on_wheel'] else 'Yok ⚠'}",
         (0, 0, 255) if signals["phone_detected"] else (200, 200, 200)),
        (f"Arac: {signals.get('vehicle_type','?')}  "
         f"Renk: {signals.get('vehicle_color','?')} "
         f"({signals.get('vehicle_color_conf',0):.2f})",
         (200, 200, 200)),
        (f"Davranis: {signals.get('behavior','?')} "
         f"({signals.get('behavior_conf',0):.2f})",
         (0, 0, 255) if signals.get("behavior") in VALID_SOFOR_EYLEMLERI
         else (200, 200, 200)),
    ]
    for i, (text, col) in enumerate(texts):
        cv2.putText(frame, text, (10, 25 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

    bar_w = int(200 * score)
    cv2.rectangle(frame, (w - 210, 10), (w - 10, 30), (50, 50, 50), -1)
    cv2.rectangle(frame, (w - 210, 10), (w - 210 + bar_w, 30), color, -1)
    return frame


if __name__ == "__main__":
    main()