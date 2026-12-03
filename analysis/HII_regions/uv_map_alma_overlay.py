"""Page 0b of the Dawson-vs-Yoo gallery (ionizing-photon flux without IR-excess stars) with
ALMA B3 long-baseline continuum contours of W51e and W51n/IRS2 and the W51 Main HII outline (JWST F405N).

Reuses build_gallery.py (uv_page, geometry, star list) unchanged and only draws on top of its map axis.
Usage: python uv_map_alma_overlay.py [OUTDIR]
"""
import sys

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

GAL = '/orange/adamginsburg/web/secure/w51/dawson_vs_yoo_20261202/gallery'
sys.path.insert(0, GAL)
import build_gallery as bg  # noqa: E402
import radio_compare as rc  # noqa: E402

LB = '/orange/adamginsburg/w51/TaehwaYoo/2017.1.00293.S_W51_B3_LB/may2021_successful_imaging/'
ALMA = {'W51e': LB + 'w51e2.spw0thru19.14500.robust0.thr0.075mJy.mfs.I.startmod.selfcal7.image.tt0.pbcor.fits',
        'IRS2': LB + 'w51n.spw0thru19.14500.robust0.thr0.075mJy.mfs.I.startmod.selfcal7.image.tt0.pbcor.fits'}
K = 50                       # block size: 0.007" pixels -> 0.35", enough for a 5' map
NSIG = (10, 100, 1000)       # contour levels in units of the image-centre rms


def alma_contours(ax, fn):
    """Block-max the 14500^2 image (keeps 0.066" compact sources) and contour it on the map's arcmin grid."""
    h = fits.open(fn, memmap=True)[0]
    d = h.data.squeeze()
    n = d.shape[0] // K * K
    c = d.shape[0] // 2
    rms = mad_std(d[c - 1000:c + 1000, c - 1000:c + 1000], ignore_nan=True)
    blk = np.nanmax(d[:n, :n].reshape(n // K, K, n // K, K), axis=(1, 3))
    yy, xx = np.mgrid[:n // K, :n // K] * K + (K - 1) / 2
    ra, dec = WCS(h.header).celestial.pixel_to_world_values(xx, yy)
    x, y = bg._off(ra, dec)
    ax.contour(x, y, np.nan_to_num(blk / rms), levels=NSIG, colors='#00FF7F', linewidths=(0.5, 0.8, 1.1), zorder=6)
    return rms


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else GAL
    df, _ = bg.build_table()
    geom = bg.build_key_geometry()
    stars = bg.uv.load_stars()
    df = bg.add_uv_columns(df, stars)
    # same colour scale as the published page 0b, which takes it from page 0a
    f1, vlim = bg.uv_page(stars, geom, df, pageno='0a')
    plt.close(f1)
    fig, _ = bg.uv_page(stars, geom, df, keep=stars['cat'] != 'excess', vlim=vlim, pageno='0b')
    ax = fig.axes[0]
    xl, yl = ax.get_xlim(), ax.get_ylim()
    # W51 Main HII region: same F405N mask the gallery uses for the 'W51 Main HII' label
    ax.contour(geom['xs'], geom['ys'], gaussian_filter(geom['mask'].astype(float), 0.8), levels=[0.5],
               colors='#00E5FF', linewidths=1.2, linestyles='--', zorder=4)
    rms = {nm: alma_contours(ax, fn) for nm, fn in ALMA.items()}
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    hnd = ax.get_legend().legend_handles + [
        mlines.Line2D([], [], color='#00E5FF', ls='--', lw=1.2, label=f'W51 Main HII (F405N > {bg.HII_PCT:g}th pct)'),
        mlines.Line2D([], [], color='#00FF7F', lw=0.8, label='ALMA B3 LB: ' + ', '.join(f'{s:g}' for s in NSIG) + r' $\sigma$')]
    ax.legend(handles=hnd, loc='lower left', fontsize=7, facecolor='0.2', edgecolor='0.2', framealpha=0.9, labelcolor='w')
    fig.text(0.655, 0.035, 'Overlay: ALMA 2017.1.00293.S Band 3 long-baseline continuum (beam 0.066"), '
             f'W51e2 field rms {rms["W51e"] * 1e6:.0f} uJy/beam,\nW51n field rms {rms["IRS2"] * 1e6:.0f} uJy/beam; '
             f'block max over {K * 0.007:.2f}" pixels; contours relative to field-centre rms.\n'
             'Dashed cyan: W51 Main HII outline (smoothed F405N above the 86th percentile inside the footprint).',
             fontsize=6.5, va='bottom', color='0.2')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{outdir}/uv_map_noexcess_alma.{ext}', dpi=130)
    print('wrote', f'{outdir}/uv_map_noexcess_alma.png', rms)


if __name__ == '__main__':
    main()
