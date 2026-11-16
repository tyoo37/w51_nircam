"""Digitize the 12 cloud curves of Pokhrel et al. (2021, ApJL 912, L19) Fig. 2a, 2b and Fig. 3 by colour.

The paper gives only linear fits (Table 1). The curves come from the figure PNGs of the arXiv source (2104.04551):
    curl -L -o src.tar.gz https://arxiv.org/e-print/2104.04551 && tar xzf src.tar.gz
    python digitize_pokhrel21.py <dir with the PNGs> pokhrel21_digitized_curves.csv
Axes are calibrated on the tick marks. Each cloud is followed column by column; where it is hidden under other curves the
output has y = NaN. Fig. 2 and Fig. 3 of the paper differ by a constant 0.14 dex in eps_ff (Fig. 2b x is 0.14 dex larger than
Fig. 3 implies), and the dashed line of Fig. 2b sits 0.04-0.19 dex below the stated eps_ff = 0.026 on the tick scale.
"""
import sys
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label

SRC = sys.argv[1]
NAMES = ['Ophiuchus', 'Perseus', 'Orion-A', 'Orion-B', 'Aquila-North', 'Aquila-South', 'NGC 2264', 'S140', 'AFGL 490',
         'Cep OB3', 'Mon R2', 'Cygnus-X']
RGB = [(19, 234, 201), (6, 154, 243), (0, 0, 0), (229, 0, 0), (193, 248, 10), (169, 86, 30), (252, 90, 80), (5, 73, 7),
       (237, 13, 217), (250, 194, 5), (146, 149, 145), (199, 159, 239)]
# panel: file, pixel box (c0, c1, r0, r1) inside the frame, x(col) and y(row) from the tick marks, dashed line y(x) to mask
PANELS = {
    '2a': (f'{SRC}/0stargas_gasampled_cl1.png', (116, 831, 17, 515), lambda c: 1.8 + (c - 114) / 450, lambda r: 2.5 - (r - 31) / 162,
           lambda x: 2.0 * x - 4.11),
    '2b': (f'{SRC}/0stargas_siggasVsepsff_cl1.png'.replace('0stargas_siggasVsepsff_cl1', '0stargas_gasampled_cl1'),
           (836, 1550, 17, 515), lambda c: 1.5 + (c - 912) / 200, lambda r: 2.5 - (r - 31) / 162, lambda x: x - 1.59),
    '3': (f'{SRC}/0stargas_siggasVsepsff_cl1.png', (129, 750, 17, 510), lambda c: 1.8 + (c - 127) / 390.6,
          lambda r: -0.75 - (r - 28) / 248.7, lambda x: -1.59 + 0 * x),
}


def track(mask, tol_jump=8, max_gap=12):
    """one y per column: the run of matching pixels nearest the previous column's y; gaps up to max_gap columns interpolated"""
    ys = np.full(mask.shape[1], np.nan)
    prev, last_c = None, None
    for c in range(mask.shape[1]):
        lab, n = label(mask[:, c])
        if n == 0:
            continue
        runs = [np.flatnonzero(lab == i + 1) for i in range(n)]
        runs = [r for r in runs if r.size <= 45]  # shading blobs are larger
        if not runs:
            continue
        if prev is None:
            r = min(runs, key=len)
        else:
            r = min(runs, key=lambda r: np.abs(r - prev).min())
            if np.abs(r - prev).min() > tol_jump + (c - last_c) * 1.5:
                continue
        ys[c] = r.mean()
        prev, last_c = ys[c], c
    # drop points off the running median (jumps onto a stray pixel of the same colour), then fill short gaps
    med = pd.Series(ys).rolling(21, center=True, min_periods=5).median().values
    ys[np.abs(ys - med) > 6] = np.nan
    good = np.flatnonzero(np.isfinite(ys))
    for a, b in zip(good[:-1], good[1:]):
        if 1 < b - a <= max_gap:
            ys[a:b] = np.interp(np.arange(a, b), [a, b], [ys[a], ys[b]])
    return ys


out = {}
for key, (f, (c0, c1, r0, r1), xc, yr, dash) in PANELS.items():
    im = np.asarray(Image.open(f).convert('RGB')).astype(float)[r0:r1, c0:c1]
    rows, cols = np.mgrid[r0:r1, c0:c1]
    # dashed fit line, located from its own pixels (in 2b it sits off the stated eps_ff = 0.026 line on the tick scale)
    ydash_row = {'2a': lambda c: 31 + (2.5 - dash(xc(c))) * 162, '2b': lambda c: 426 + (c - 950) * (45 - 426) / 500,
                 '3': lambda c: 28 + (-0.75 - dash(xc(c))) * 248.7}[key]
    near_dash = np.abs(rows - ydash_row(cols)) < 5
    for name, rgb in zip(NAMES, RGB):
        d = np.sqrt(((im - np.array(rgb)) ** 2).sum(2))
        mask = d < (25 if name == 'Mon R2' else 45)  # grey: the band edges blend to ~172
        if name in ('Orion-A', 'Mon R2'):  # black and grey also match the dashed fit line (anti-aliased) and the panel letter
            mask &= ~near_dash & ~((rows < 75) & (cols < c0 + 110))
        ys = track(mask)
        ok = np.isfinite(ys)
        # drop isolated fragments shorter than 6 columns
        lab, n = label(ok)
        for i in range(1, n + 1):
            if (lab == i).sum() < 15:
                ok[lab == i] = False
        ys[~ok] = np.nan
        last = np.flatnonzero(ok)[-1] + 1
        first = np.flatnonzero(ok)[0]
        out[(key, name)] = np.c_[xc(np.arange(c0, c1)[first:last]), yr(ys[first:last] + r0)]  # NaN where the curve is hidden
rows = [(k[0], k[1], x, y) for k, v in out.items() for x, y in v]
pd.DataFrame(rows, columns=['figure', 'cloud', 'x', 'y']).to_csv(sys.argv[2], index=False, float_format='%.4f')
for k, v in out.items():
    print(k, f'{np.isfinite(v[:, 1]).mean():.2f} covered', f'x {v[0, 0]:.2f}-{v[-1, 0]:.2f}  y {v[0, 1]:.2f}-{v[-1, 1]:.2f}')
