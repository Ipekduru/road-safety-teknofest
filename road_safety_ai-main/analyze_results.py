import json
from collections import Counter

d = json.load(open('outputs/results.json', encoding='utf-8'))
print('=== ARAC BILGISI ===')
print(json.dumps(d['arac_bilgisi'], ensure_ascii=False, indent=2))

print()
print('=== TESPIT OZETI ===')
print(f'Toplam: {len(d["tespitler"])} tespit')

kat_counter    = Counter(t['kategori'] for t in d['tespitler'])
etiket_counter = Counter(f"{t['kategori']}/{t['etiket']}" for t in d['tespitler'])

print()
print('Kategori dagilimi:')
for k, v in kat_counter.most_common():
    print(f'  {k}: {v}')

print()
print('Etiket dagilimi (top 10):')
for k, v in etiket_counter.most_common(10):
    print(f'  {k}: {v}')

print()
print('Ilk 5 tespit:')
for t in d['tespitler'][:5]:
    print(f"  t={t['zaman_saniye']}s | {t['kategori']} | {t['etiket']} | conf={t['confidence_score']}")

print()
print('Son 5 tespit:')
for t in d['tespitler'][-5:]:
    print(f"  t={t['zaman_saniye']}s | {t['kategori']} | {t['etiket']} | conf={t['confidence_score']}")
