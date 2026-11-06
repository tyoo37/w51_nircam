"""Transmission curves of the NIRCam medium bands and UKIDSS JHK (SVO Filter Profile Service)."""
import matplotlib.pyplot as plt
import numpy as np
from astroquery.svo_fps import SvoFps

MEDIUM = ['F140M', 'F162M', 'F182M', 'F210M', 'F335M', 'F360M', 'F410M', 'F480M']
JHK = ['J', 'H', 'K']
OUT = '/blue/adamginsburg/t.yoo/w51_nircam/analysis/plots_for_paper/figures/paper_figures/filter_transmission.png'

fig, ax = plt.subplots(figsize=(10, 4))
cmap = plt.get_cmap('viridis')
for i, f in enumerate(MEDIUM):
    t = SvoFps.get_transmission_data(f'JWST/NIRCam.{f}')
    color = cmap(i / (len(MEDIUM) - 1))
    ax.plot(t['Wavelength'] / 1e4, t['Transmission'], color=color, lw=1.5)
    ax.text((t['Wavelength'] * t['Transmission']).sum() / t['Transmission'].sum() / 1e4,
            t['Transmission'].max() + 0.02, f, color=color,
            ha='center', va='bottom', fontsize=9)
for f in JHK:
    t = SvoFps.get_transmission_data(f'UKIRT/UKIDSS.{f}')
    ax.fill_between(np.asarray(t['Wavelength']) / 1e4, np.asarray(t['Transmission']), color='gray', alpha=0.25, lw=0)
    ax.text((t['Wavelength'] * t['Transmission']).sum() / t['Transmission'].sum() / 1e4, 0.05,
            f, color='k', ha='center', fontsize=11)

ax.set_xlabel(r'Wavelength [$\mu$m]')
ax.set_ylabel('Transmission')
ax.set_xlim(1.0, 5.2)
ax.set_ylim(0, 0.6)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print(OUT)
