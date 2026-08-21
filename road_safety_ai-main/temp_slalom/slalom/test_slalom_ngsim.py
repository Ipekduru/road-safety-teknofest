"""
test_slalom_ngsim.py
--------------------
slalom_detector.py'yi NGSIM US-101 / I-80 dataset'i ile test eder.

Dataset indirme:
    Kaggle: https://www.kaggle.com/datasets/nigelwilliams/ngsim-vehicle-trajectory-data-us-101
    Resmi : https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj

Kolonlar (NGSIM):
    Vehicle_ID, Frame_ID, Total_Frames, Global_Time,
    Local_X, Local_Y,   ← piksel koordinatları (feet)
    v_length, v_Width, v_Class, v_Vel, v_Acc, Lane_ID, ...

Kullanım:
    python test_slalom_ngsim.py --csv trajectories-0750am-0805am.csv
    python test_slalom_ngsim.py --csv trajectories-0750am-0805am.csv --synthetic
"""

import argparse
import sys
import time
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# slalom_detector.py ile aynı dizinde olduğunu varsayıyoruz
sys.path.insert(0, str(Path(__file__).parent))
from slalom_detector import SlalomDetector


# ── Parametreler ────────────────────────────────────────────────────────────
FEET_TO_PIXELS = 5.0   # NGSIM feet → piksel dönüşüm katsayısı (ayarlanabilir)
FPS            = 10    # NGSIM 10 Hz örnekleme
MIN_TRACK_LEN  = 50    # çok kısa track'leri atla (frame sayısı)
MAX_VEHICLES   = 200   # test için kaç araç işlensin (None = hepsi)
# ────────────────────────────────────────────────────────────────────────────


def load_ngsim(csv_path: str) -> pd.DataFrame:
    """NGSIM CSV'yi yükle ve temel temizlik yap."""
    print(f"Yükleniyor: {csv_path}")
    df = pd.read_csv(csv_path)

    # Kolon isimlerini normalize et (farklı NGSIM versiyonlarında değişiyor)
    df.columns = df.columns.str.strip()
    rename = {
        'v_id':       'Vehicle_ID',
        'Frame_ID':   'Frame_ID',
        'Local_X':    'Local_X',
        'Local_Y':    'Local_Y',
        'Lane_ID':    'Lane_ID',
        'v_Vel':      'v_Vel',
        'v_Class':    'v_Class',
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    required = {'Vehicle_ID', 'Frame_ID', 'Local_X', 'Local_Y'}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV'de eksik kolonlar: {missing}\nMevcut: {list(df.columns)}")

    # Feet → piksel
    df['px_x'] = df['Local_X'] * FEET_TO_PIXELS
    df['px_y'] = df['Local_Y'] * FEET_TO_PIXELS

    # Timestamp (saniye)
    df['timestamp'] = df['Frame_ID'] / FPS

    print(f"  {len(df):,} satır, {df['Vehicle_ID'].nunique()} araç yüklendi.")
    return df


def run_detector(df: pd.DataFrame, detector: SlalomDetector) -> dict:
    """
    Her aracın frame'lerini sırayla işle, slalom tespitlerini kaydet.
    Dönüş: {vehicle_id: {'slalom_frames': [...], 'x_series': [...], 't_series': [...]}}
    """
    vehicle_ids = df['Vehicle_ID'].unique()
    if MAX_VEHICLES:
        vehicle_ids = vehicle_ids[:MAX_VEHICLES]

    results = {}
    total_slalom = 0

    for vid in vehicle_ids:
        track = df[df['Vehicle_ID'] == vid].sort_values('Frame_ID')
        if len(track) < MIN_TRACK_LEN:
            continue

        slalom_frames = []
        x_series = track['px_x'].tolist()
        t_series = track['timestamp'].tolist()

        for _, row in track.iterrows():
            detected = detector.update(int(vid), row['px_x'], row['timestamp'])
            if detected:
                slalom_frames.append(row['Frame_ID'])

        detector.remove_track(int(vid))

        results[int(vid)] = {
            'slalom_frames': slalom_frames,
            'x_series':      x_series,
            't_series':      t_series,
            'lane_changes':  _count_lane_changes(track),
        }
        if slalom_frames:
            total_slalom += 1

    print(f"\n=== Sonuçlar ===")
    print(f"İşlenen araç         : {len(results)}")
    print(f"Slalom tespit edilen : {total_slalom} ({100*total_slalom/max(len(results),1):.1f}%)")
    return results


def _count_lane_changes(track: pd.DataFrame) -> int:
    """Şerit değiştirme sayısını hesapla (NGSIM Lane_ID'den)."""
    if 'Lane_ID' not in track.columns:
        return 0
    lanes = track['Lane_ID'].values
    return int(np.sum(np.diff(lanes) != 0))


def plot_results(results: dict, n_examples: int = 6):
    """Slalom tespit edilen araçların x-t grafiklerini çiz."""
    slalom_vehicles = {k: v for k, v in results.items() if v['slalom_frames']}
    normal_vehicles = {k: v for k, v in results.items() if not v['slalom_frames']}

    print(f"\nSlalom araçları: {len(slalom_vehicles)}")
    print(f"Normal araçlar : {len(normal_vehicles)}")

    # ── Örnek trajectory grafikleri ──────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Slalom Tespiti — Örnek Trajectory\'ler (NGSIM)', fontsize=14)
    axes = axes.flatten()

    sample_slalom = list(slalom_vehicles.items())[:3]
    sample_normal = list(normal_vehicles.items())[:3]
    samples = [('SLALOM', s) for s in sample_slalom] + \
              [('NORMAL', s) for s in sample_normal]

    for i, (label, (vid, data)) in enumerate(samples):
        ax = axes[i]
        color = 'crimson' if label == 'SLALOM' else 'steelblue'
        ax.plot(data['t_series'], data['x_series'], color=color, lw=1.2)
        ax.set_title(f"Araç {vid} [{label}]  |  şerit değ.: {data['lane_changes']}", fontsize=9)
        ax.set_xlabel('Zaman (s)', fontsize=8)
        ax.set_ylabel('X Koordinatı (px)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)

        # Tespit anlarını işaretle
        if data['slalom_frames']:
            for sf in data['slalom_frames']:
                t_alert = sf / FPS
                ax.axvline(t_alert, color='orange', lw=1.5, alpha=0.8, linestyle='--')

    slalom_patch = mpatches.Patch(color='crimson',   label='Slalom')
    normal_patch = mpatches.Patch(color='steelblue', label='Normal')
    alert_line   = plt.Line2D([0], [0], color='orange', lw=1.5, linestyle='--', label='Alert anı')
    fig.legend(handles=[slalom_patch, normal_patch, alert_line],
               loc='lower right', fontsize=9)

    plt.tight_layout()
    plt.savefig('slalom_test_results.png', dpi=150, bbox_inches='tight')
    print("\nGrafik kaydedildi: slalom_test_results.png")
    plt.show()

    # ── İstatistik özeti ─────────────────────────────────────────────────
    slalom_lc = [v['lane_changes'] for v in slalom_vehicles.values()]
    normal_lc = [v['lane_changes'] for v in normal_vehicles.values()]
    print(f"\nOrtalama şerit değişikliği:")
    print(f"  Slalom araçlar: {np.mean(slalom_lc):.2f}")
    print(f"  Normal araçlar: {np.mean(normal_lc):.2f}")


# ── Sentetik test (gerçek CSV olmadan) ──────────────────────────────────────
def run_synthetic_test():
    """
    Gerçek dataset olmadan küçük ölçekli sentetik test.
    Sinüs dalgası → slalom, düz çizgi → normal.
    """
    print("\n=== Sentetik Test ===")
    detector = SlalomDetector(
        window_seconds=3.0,
        min_direction_changes=3,
        min_lateral_pixels=15,
    )

    FPS_SYN = 30
    duration = 5.0  # saniye
    t_vals   = np.linspace(0, duration, int(duration * FPS_SYN))

    test_cases = {
        'Slalom (sinüs, 1Hz)':  np.sin(2 * np.pi * 1.0 * t_vals) * 80 + 320,
        'Slalom (sinüs, 0.7Hz)': np.sin(2 * np.pi * 0.7 * t_vals) * 60 + 320,
        'Hafif sallanma':        np.sin(2 * np.pi * 0.3 * t_vals) * 10 + 320,
        'Düz gidiş':             np.ones_like(t_vals) * 320,
        'Tek şerit değişimi':    np.concatenate([np.ones(75)*320, np.ones(75)*400]),
    }

    fig, axes = plt.subplots(1, len(test_cases), figsize=(18, 4))
    fig.suptitle('Slalom Detector — Sentetik Test', fontsize=13)

    for ax, (name, x_vals) in zip(axes, test_cases.items()):
        alerts = []
        track_id = hash(name) % 10000

        for i, (t, x) in enumerate(zip(t_vals, x_vals)):
            if detector.update(track_id, x, t):
                alerts.append(t)
        detector.remove_track(track_id)

        color   = 'crimson' if alerts else 'steelblue'
        result  = f"✓ SLALOM ({len(alerts)} alert)" if alerts else "✗ Normal"
        ax.plot(t_vals, x_vals, color=color, lw=1.5)
        ax.set_title(f"{name}\n{result}", fontsize=8)
        ax.set_xlabel('Zaman (s)', fontsize=7)
        ax.set_ylabel('X (px)', fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        for at in alerts:
            ax.axvline(at, color='orange', lw=1.2, alpha=0.8, linestyle='--')

    plt.tight_layout()
    plt.savefig('slalom_synthetic_test.png', dpi=150, bbox_inches='tight')
    print("Grafik kaydedildi: slalom_synthetic_test.png")
    plt.show()


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Slalom Detector Test — NGSIM')
    parser.add_argument('--csv',       type=str,  help='NGSIM CSV dosyası yolu')
    parser.add_argument('--synthetic', action='store_true',
                        help='Gerçek CSV olmadan sentetik test çalıştır')
    parser.add_argument('--window',    type=float, default=3.0,  help='Zaman penceresi (sn)')
    parser.add_argument('--min_dc',    type=int,   default=3,    help='Min yön değişikliği')
    parser.add_argument('--min_px',    type=float, default=20.0, help='Min lateral piksel')
    args = parser.parse_args()

    if args.synthetic or not args.csv:
        run_synthetic_test()
        if not args.csv:
            print("\nNot: Gerçek NGSIM testi için --csv <dosya.csv> argümanı ekle.")
            print("Dataset: https://www.kaggle.com/datasets/nigelwilliams/ngsim-vehicle-trajectory-data-us-101")
            sys.exit(0)

    if args.csv:
        detector = SlalomDetector(
            window_seconds=args.window,
            min_direction_changes=args.min_dc,
            min_lateral_pixels=args.min_px,
        )
        df      = load_ngsim(args.csv)
        results = run_detector(df, detector)
        plot_results(results)
