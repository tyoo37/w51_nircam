"""Write paper_figures_v5.ipynb: paper_figures.ipynb on the v5 catalog (final_catalog_v5_cfit_cut_lwq_forced.fits).

Re-run after editing paper_figures.ipynb to keep the mirror in step. Every replacement must match exactly once, so a change in
the original that breaks one fails here instead of silently drawing the old catalog.
"""
import json

NBDIR = '/blue/adamginsburg/t.yoo/w51_nircam/analysis/plots_for_paper'
nb = json.load(open(f'{NBDIR}/paper_figures.ipynb'))
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None

HEADER = """# Paper figures, v5 catalog (mirror of `paper_figures.ipynb`)

Written by `make_paper_figures_v5.py` from `paper_figures.ipynb`: edit the original and re-run the script. Figures go to
`figures/paper_figures_v5/`. Same definitions, colors and cuts; what changes:

- **Catalog**: `final_catalog_v5_cfit_cut_lwq_forced.fits` (nmatch_bands > 3 already applied) in place of
  `final_catalog_new_cfit_cut.fits`, for the MIRI-notebook setup cells and the A<sub>V</sub>-map cells. Catalog magnitudes use
  only bands with `phot_flag` = catalog; v5 forced fluxes are set to NaN there, so the catalog populations are built from catalog
  detections, as in the original.
- **Tentative branches**: from v5's own forced photometry (`phot_flag` forced: NIRCam per-frame S/N > 6; forced_nondet:
  `flux_lim` as an F162M/F210M limit) in place of `forced_photometry_branches.ipynb`'s ecsv (3σ forced PSF fits on the residual
  maps). Targets and classification rules are those of `forced_photometry_branches.ipynb` cells 3 and 7.
- **Section 12/13** (ALMA/VLA): catalog matches recomputed on v5; catalog-missing counterparts that v5 now matches within 0.1"
  are dropped from the missing list (the rest keep the old forced photometry).
- **Section 14** (`lower_branch_isomass_lyc.png`): the highlighted sources, their photometry and masses still come from the
  old-catalog json of `population_alma_vla_properties.ipynb`; only the background points are v5.
- **Section 16**: the VLA d7 catalog index is found from its position.
- **Section 17**: the spectroscopic counterparts of the old catalog are moved to the v5 source within 0.1" and get v5 colors
  and populations.

"""
nb['cells'][0]['source'] = HEADER + ''.join(nb['cells'][0]['source'])

OLD_READ = "catalog = Table.read('/orange/adamginsburg/w51/TaehwaYoo/jwst_w51/catalogs/final_catalog_new_cfit_cut.fits')"

EDITS = {  # cell: {old: new}
    1: {"OUTDIR = f'{NBDIR}/figures/paper_figures'": "OUTDIR = f'{NBDIR}/figures/paper_figures_v5'"},
    3: {"FORCED_CLASSES = f'{NBDIR}/figures/forced_photometry_branches/forced_photometry_branch_classes.ecsv'\n":
        "CATALOG_V5 = '/orange/adamginsburg/jwst/w51/catalogs/final_catalog_v5_cfit_cut_lwq_forced.fits'\n"
        "OLD_CATALOG = '/orange/adamginsburg/w51/TaehwaYoo/jwst_w51/catalogs/final_catalog_new_cfit_cut.fits'\n"
        f"OLD_READ = {OLD_READ!r}\n"
        "# v5 in place of OLD_READ in the setup cells of other notebooks: catalog fluxes only (forced ones become tentative)\n"
        "V5_READ = f'''catalog = Table.read({CATALOG_V5!r})\n"
        "for _b in [_c[len('phot_flag_'):] for _c in catalog.colnames if _c.startswith('phot_flag_')]:\n"
        "    _nc = np.asarray(catalog['phot_flag_' + _b]).astype(str) != 'catalog'\n"
        "    for _c in ('flux_fit_', 'flux_err_'):\n"
        "        catalog[_c + _b] = np.where(_nc, np.nan, np.ma.filled(catalog[_c + _b].astype(float), np.nan))'''\n"},
    5: {"[(3, 'def get_wave'), (4, 'def color_err'), (5, 'populations =')]))":
        "[(3, 'def get_wave'), (4, 'def color_err'), (5, 'populations =')], replace={OLD_READ: V5_READ}))",
        "forced_cls = Table.read(FORCED_CLASSES)\n": '''

def v5_forced_classes():
    """tentative classes from v5's forced F162M/F210M ('forced': magnitude, 'forced_nondet': flux_lim as a limit), targets and
    rules of forced_photometry_branches.ipynb cells 3 and 7"""
    target = np.isfinite(f360) & np.isfinite(f480) & (~np.isfinite(f162) | ~np.isfinite(f210))
    mag_n, lim_n = {}, {}
    for b, m in [('f162m', f162), ('f210m', f210)]:
        flag = np.asarray(catalog[f'phot_flag_{b}']).astype(str)
        vm = np.ma.filled(catalog[f'{b}_vegamag'].astype(float), np.nan)
        ff = np.asarray(catalog[f'flux_fit_{b}'], float)
        cat_rows = (flag == 'catalog') & np.isfinite(vm) & np.isfinite(m)
        assert np.allclose(vm[cat_rows], m[cat_rows], atol=0.01), b  # v5 vegamag = this notebook's catalog magnitude
        zp = np.median(vm[cat_rows] + 2.5 * np.log10(ff[cat_rows]))  # vegamag = zp - 2.5 log10(flux), exact in v5
        mag_n[b] = np.where(np.isfinite(m), m, np.where(flag == 'forced', vm, np.nan))
        lim = zp - 2.5 * np.log10(np.ma.filled(catalog[f'flux_lim_{b}'].astype(float), np.nan))
        lim_n[b] = np.where(~np.isfinite(mag_n[b]) & (flag == 'forced_nondet'), lim, np.nan)
    d162, d210 = np.isfinite(mag_n['f162m']), np.isfinite(mag_n['f210m'])
    l162, l210 = np.isfinite(lim_n['f162m']), np.isfinite(lim_n['f210m'])
    kind = np.select([d162 & d210, l162 & d210, d162 & l210], ['eq', 'gt', 'lt'], 'none')
    m162 = np.where(d162, mag_n['f162m'], lim_n['f162m'])
    c162 = m162 - np.where(d210, mag_n['f210m'], lim_n['f210m'])
    av_t = get_av(c162, m162)
    above = f360 - f480 > BRANCH_INTERCEPT + BRANCH_SLOPE * c162
    branch = np.select([(kind == 'eq') & above, (kind == 'eq') & ~above, (kind == 'gt') & ~above, (kind == 'lt') & above],
                       ['upper', 'lower', 'lower', 'upper'], '')
    fg_t = ((kind == 'eq') | (kind == 'lt')) & (av_t < AV_FG)
    emb_t = ((kind == 'eq') | (kind == 'gt')) & (av_t > AV_FG)
    cls = np.select([s870 < BG_870, fg_t, kind == 'none', branch == '', ~emb_t, branch == 'upper', branch == 'lower'],
                    ['background-dominated', 'foreground', 'undetermined: no F162M-F210M', 'undetermined: limit on the wrong side',
                     'undetermined: A_V not fixed', 'tentative upper', 'tentative lower'], '')
    t = np.flatnonzero(target)
    print('v5 forced targets:', dict(zip(*np.unique(cls[t], return_counts=True))))
    return Table({'catalog_index': t, 'ra': sky.ra.deg[t], 'class': cls[t], 'color_kind': kind[t],
                  'f162m_mag': mag_n['f162m'][t], 'f210m_mag': mag_n['f210m'][t], 'f162m_lim': lim_n['f162m'][t],
                  'f162m_f210m': c162[t], 'av': av_t[t]})


forced_cls = v5_forced_classes()
'''},
    10: {"(4, 'pixcoord_ref =')])": "(4, 'pixcoord_ref =')], replace={OLD_READ: V5_READ})"},
    12: {"run_cells('paper_figures.ipynb'": "run_cells('paper_figures_v5.ipynb'"},
    32: {"miss = Table.read(ALMA_MISSING)\n":
         "miss = Table.read(ALMA_MISSING)\n"
         "# v5: counterparts missing from the old catalog that v5 matches within 0.1\" are catalog matches now\n"
         "print('now v5 catalog matches, dropped from the missing list:', [n for n in miss['name'] if n in alma_labels.values()])\n"
         "miss = miss[~np.isin(miss['name'], list(alma_labels.values()))]\n",
         "json.load(open(f'{NBDIR}/paper_figures.ipynb'))['cells'][18]": "json.load(open(f'{NBDIR}/paper_figures_v5.ipynb'))['cells'][18]"},
    40: {"DIFFUSE_IDX = [4685]\n": '',
         "assert sky[DIFFUSE_IDX[0]].separation(_d7) < 0.1 * u.arcsec  # idx 4685 is the 0.1\" match of VLA d7":
         "DIFFUSE_IDX = [int(_d7.match_to_catalog_sky(sky)[0])]  # v5: the catalog source of VLA d7, from its position\n"
         "assert sky[DIFFUSE_IDX[0]].separation(_d7) < 0.1 * u.arcsec\n"
         "print('VLA d7: v5 catalog idx', DIFFUSE_IDX)"},
    42: {"lit = pd.read_csv(f'{NBDIR}/figures/spectroscopic_stars_match/spectroscopic_stars_match.csv')\n":
         "lit = pd.read_csv(f'{NBDIR}/figures/spectroscopic_stars_match/spectroscopic_stars_match.csv')\n"
         "# v5: the csv holds old-catalog counterparts; move each to the v5 source within 0.1\" of the old one, with v5 colors and population\n"
         "_old = Table.read(OLD_CATALOG)\n"
         "_old_sky = _old['skycoord_ref'][_old['nmatch_bands'] > 3]\n"
         "_POP = {'lower', 'upper', 'tentative lower', 'tentative upper', 'very red', 'foreground', 'background', 'unclassified'}\n"
         "_mv = lit.population.isin(_POP) & (lit.idx >= 0)\n"
         "_j, _sep, _ = _old_sky[lit.idx[_mv].values].match_to_catalog_sky(sky)\n"
         "_j = np.where(_sep < 0.1 * u.arcsec, _j, -1)\n"
         "_v5pop = np.select([lower_idx, upper_idx, tent_lower_idx, tent_upper_idx, very_red_idx, foreground_mask | (cls_forced == 'foreground'),\n"
         "                    background_mask], ['lower', 'upper', 'tentative lower', 'tentative upper', 'very red', 'foreground', 'background'],\n"
         "                   'unclassified')\n"
         "_c3648 = f360 - f480\n"
         "lit.loc[_mv, 'idx'] = _j\n"
         "lit.loc[_mv, 'c162'] = np.where(_j >= 0, c162_all[_j], np.nan)\n"
         "lit.loc[_mv, 'c3648'] = np.where(_j >= 0, _c3648[_j], np.nan)\n"
         "lit.loc[_mv, 'population'] = np.where(_j >= 0, _v5pop[_j], 'no v5 counterpart')\n"
         "print(lit.loc[_mv, ['name', 'idx', 'population', 'c162', 'c3648']].to_string())\n"},
}

for i, reps in EDITS.items():
    src = ''.join(nb['cells'][i]['source'])
    for old, new in reps.items():
        assert src.count(old) == 1, (i, old)
        src = src.replace(old, new)
    nb['cells'][i]['source'] = src.splitlines(keepends=True)

# ---- v5 only: disk fraction vs mass limit (disk_fraction.ipynb Section 8 and 8b) ----
MASS_LIM_MD = """## v5. Disk fraction vs mass limit (`disk_fraction.ipynb` Sections 8, 8b on v5)

f<sub>disk</sub>(> M<sub>min</sub>) = N<sub>upper</sub>(M > M<sub>min</sub>) / [N<sub>upper</sub> + N<sub>lower</sub>](M > M<sub>min</sub>), upper and lower branch
(catalog + tentative), no very red sources; field (870 µm ≥ 1.5 Jy/beam) and protocluster selections. `disk_fraction.ipynb`
cells 1–4, 6, 18 run on v5 (its cell 2 takes the populations of this notebook); cells 24, 26, 28 draw the figures here, written to
`figures/disk_fraction_v5/`. Upper-branch S1–S3 ΔQ draws (`upper_branch_dq_draws.npz`, old catalog) are moved to the v5 source
within 0.1" of each old source; the other upper-branch sources take pooled draws, as in the original. The draws keep the
old-catalog F480M excess. The F140M constant offset (8b) is catalog-independent."""

MASS_LIM_SETUP = """# ---- disk_fraction.ipynb setup cells on v5 (its own namespace); per-source dQ draws moved to v5 indices ----
from astropy.coordinates import SkyCoord
df = run_cells('disk_fraction.ipynb', [(1, 'f480m_fn ='), (2, 'veryred_mask_alt'), (3, 's870_at_source'), (4, 'protocluster_pix'),
                                       (6, 'def sources_in'), (18, 'def iso_mass')],
               replace={OLD_READ: V5_READ, "/paper_figures.ipynb'))['cells']": "/paper_figures_v5.ipynb'))['cells']"})
df['FIGDIR'] = f'{NBDIR}/figures/disk_fraction_v5'  # os.path.dirname(FIGDIR) stays figures/ (cell 28 reads the F140M meta there)
os.makedirs(df['FIGDIR'], exist_ok=True)
assert np.allclose(df['catalog']['skycoord_ref'].ra.deg, sky.ra.deg)  # v5, same source order as this notebook

_dq = np.load(f'{NBDIR}/figures/upper_branch_isochrone_mass_reliability/upper_branch_dq_draws.npz')
_old = Table.read(OLD_CATALOG)
_old_sky = _old['skycoord_ref'][_old['nmatch_bands'] > 3]
_j, _sep, _ = _old_sky[_dq['cat_idx']].match_to_catalog_sky(sky)
_keep = np.flatnonzero(_sep < 0.1 * u.arcsec)
_keep = _keep[np.unique(_j[_keep], return_index=True)[1]]  # one old source per v5 source, sorted by v5 index
df['dq_file'] = {'R_VEC': _dq['R_VEC'], 'cat_idx': _j[_keep], **{s: _dq[s][_keep] for s in ('S1', 'S2', 'S3')}}
print(f"dQ draws: {len(_keep)} of {len(_dq['cat_idx'])} old upper-branch sources have a v5 source within 0.1\\"; "
      f"{np.isin(_j[_keep], np.flatnonzero(df['upper_mask'])).sum()} of them are v5 upper branch")
del _old, _old_sky


def run_df_cell(i, extra=None):
    \"\"\"disk_fraction.ipynb cell i in the df namespace, figures shown here; outputs renamed _cfit003 -> _v5\"\"\"
    src = ''.join(json.load(open(f'{NBDIR}/disk_fraction.ipynb'))['cells'][i]['source'])
    assert '_cfit003' in src, i
    for old, new in (extra or {}).items():
        assert src.count(old) == 1, (i, old)
        src = src.replace(old, new)
    exec(src.replace('_cfit003', '_v5'), df)
"""

MASS_LIM_CELLS = [
    ("# ---- disk_fraction.ipynb cell 24: f_disk(> M_min), upper as measured and corrected (S1-S3) ----\n"
     "run_df_cell(24, {\"dq_file = np.load(f'{os.path.dirname(FIGDIR)}/upper_branch_isochrone_mass_reliability/upper_branch_dq_draws.npz')\": '',\n"
     "                 \"assert np.allclose(m_meas[dq_file['cat_idx']], dq_file['M_measured'], rtol=1e-3)  # same masses as the reliability notebook\": ''})"),
    "# ---- disk_fraction.ipynb cell 26: S3 only, field ----\nrun_df_cell(26)",
    "# ---- disk_fraction.ipynb cell 28: constant dQ from the F140M index ----\nrun_df_cell(28)",
]


def code_cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(keepends=True)}


nb['cells'] += [{'cell_type': 'markdown', 'metadata': {}, 'source': MASS_LIM_MD.splitlines(keepends=True)},
                code_cell(MASS_LIM_SETUP)] + [code_cell(s) for s in MASS_LIM_CELLS]

json.dump(nb, open(f'{NBDIR}/paper_figures_v5.ipynb', 'w'), indent=1, ensure_ascii=False)
print('wrote paper_figures_v5.ipynb')
