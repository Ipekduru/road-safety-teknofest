"""
validate_output.py - TEKNOFEST FTR JSON cikti dogrulama scripti
Kullanim: python validate_output.py [results.json yolu]
"""
import json
import re
import sys
import os

# Gecerli etiket setleri (TEKNOFEST FTR Spec)
VALID_SOFOR_EYLEMLERI = {
    "arkaya_bakma", "esneme", "sigara_icme", "su_icme",
    "telefonla_konusma", "slalom", "etrafa_bakinma", "emniyet_kemeri_ihlali"
}
VALID_NESNELER   = {"teknocan", "bilgisayar"}
VALID_YOLCULAR   = {"arka_koltuk_1", "arka_koltuk_2", "on_koltuk"}
VALID_KATEGORILER = {"sofor_eylemi", "nesneler", "yolcular"}

VALID_COLORS = {
    "beyaz", "siyah", "gri", "kirmizi", "mavi",
    "sari", "yesil", "turuncu", "kahverengi"
}
VALID_VEHICLE_TYPES = {
    "sedan", "suv", "hatchback", "pickup",
    "minibus", "panelvan", "kamyon"
}

PLATE_REGEX = re.compile(
    r"^(0[1-9]|[1-7][0-9]|8[01])"
    r"(([A-Z])(\d{4,5})|([A-Z]{2})(\d{3,4})|([A-Z]{3})(\d{2,3}))$"
)


def validate(path: str) -> bool:
    errors  = []
    warns   = []
    ok_msgs = []

    if not os.path.exists(path):
        print(f"[HATA] Dosya bulunamadi: {path}")
        return False

    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"[HATA] Gecersiz JSON: {e}")
            return False

    # 1. video_id
    if "video_id" not in data:
        errors.append("'video_id' anahtari eksik")
    else:
        ok_msgs.append(f"video_id: {data['video_id']}")

    # 2. arac_bilgisi
    ab = data.get("arac_bilgisi")
    if ab is None:
        errors.append("'arac_bilgisi' anahtari eksik")
    else:
        tip = ab.get("tip")
        if tip not in VALID_VEHICLE_TYPES:
            errors.append(f"arac_bilgisi.tip gecersiz: '{tip}' | gecerliler: {sorted(VALID_VEHICLE_TYPES)}")
        else:
            ok_msgs.append(f"arac_bilgisi.tip: {tip}")

        plaka = ab.get("plaka")
        if plaka and not PLATE_REGEX.match(str(plaka)):
            warns.append(f"arac_bilgisi.plaka regex uyusmuyor: '{plaka}'")
        elif plaka:
            ok_msgs.append(f"arac_bilgisi.plaka: {plaka}")
        else:
            warns.append("arac_bilgisi.plaka bos (None)")

        renk = ab.get("renk")
        if renk is None:
            errors.append(f"arac_bilgisi.renk None! Gecerliler: {sorted(VALID_COLORS)}")
        elif renk not in VALID_COLORS:
            errors.append(f"arac_bilgisi.renk gecersiz: '{renk}' | gecerliler: {sorted(VALID_COLORS)}")
        else:
            ok_msgs.append(f"arac_bilgisi.renk: {renk}")

        conf = ab.get("confidence_score")
        if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            errors.append(f"arac_bilgisi.confidence_score gecersiz: {conf}")
        else:
            ok_msgs.append(f"arac_bilgisi.confidence_score: {conf}")

    # 3. tespitler
    tespitler = data.get("tespitler")
    if tespitler is None:
        errors.append("'tespitler' anahtari eksik")
    elif not isinstance(tespitler, list):
        errors.append("'tespitler' liste olmali")
    else:
        ok_msgs.append(f"tespitler: {len(tespitler)} kayit")
        for i, t in enumerate(tespitler):
            prefix = f"tespitler[{i}]"

            if "zaman_saniye" not in t:
                errors.append(f"{prefix}: 'zaman_saniye' eksik")
            elif not isinstance(t["zaman_saniye"], (int, float)):
                errors.append(f"{prefix}: 'zaman_saniye' sayi olmali")

            kat = t.get("kategori")
            if kat not in VALID_KATEGORILER:
                errors.append(f"{prefix}: 'kategori' gecersiz: '{kat}'")

            etiket = t.get("etiket")
            if kat == "sofor_eylemi" and etiket not in VALID_SOFOR_EYLEMLERI:
                errors.append(f"{prefix}: sofor_eylemi etiketi gecersiz: '{etiket}'")
            elif kat == "nesneler" and etiket not in VALID_NESNELER:
                errors.append(f"{prefix}: nesneler etiketi gecersiz: '{etiket}'")
            elif kat == "yolcular" and etiket not in VALID_YOLCULAR:
                errors.append(f"{prefix}: yolcular etiketi gecersiz: '{etiket}'")

            c = t.get("confidence_score")
            if not isinstance(c, (int, float)) or not (0.0 <= c <= 1.0):
                errors.append(f"{prefix}: confidence_score gecersiz: {c}")

    # Rapor
    print("\n" + "=" * 60)
    print(f"[RAPOR] TEKNOFEST FTR Dogrulama: {path}")
    print("=" * 60)
    for msg in ok_msgs:
        print(f"  [OK]   {msg}")
    for w in warns:
        print(f"  [WARN] {w}")
    for e in errors:
        print(f"  [HATA] {e}")
    print("-" * 60)
    if not errors:
        print(f"[GECTI] {len(warns)} uyari")
        return True
    else:
        print(f"[BASARISIZ] {len(errors)} hata, {len(warns)} uyari")
        return False


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "outputs/results.json"
    ok   = validate(path)
    sys.exit(0 if ok else 1)
