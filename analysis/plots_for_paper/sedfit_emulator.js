// node sedfit_emulator.js EMU_DIR IN.json OUT.json
// Fits each source of IN ({opts, sources: {name: {bands, distance_kpc, aperture_au, av_max, model_err}}}) with the R24 spubsmi
// SED emulator of https://data.rc.ufl.edu/pub/adamginsburg/sedfitter/ (EmuFit in EMU_DIR, same fit as the web page) and writes
// the best fit, the other L-BFGS starts, the MCMC samples and the best-fit model SED (log10 mJy at the emulator wavelengths).
const fs = require('fs'), [dir, inp, out] = process.argv.slice(2);
const E = require(dir + '/emufit.js'), meta = JSON.parse(fs.readFileSync(dir + '/meta.json'));
const b = fs.readFileSync(dir + '/emu0.f16'), m = new E.Model(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const src = JSON.parse(fs.readFileSync(inp)), res = {};
for (const [name, d] of Object.entries(src.sources)) {
  const r = E.fit(m, d, src.opts);
  res[name] = { best: r.best, starts: r.starts, samples: r.samples, accept: r.accept, ndet: r.ndet, nlim: r.nlim,
                sed: E.sed(m, d, r.best), ms: r.ms };
}
fs.writeFileSync(out, JSON.stringify({ fit_names: meta.fit_names, fit_log: meta.fit_log, results: res }));
