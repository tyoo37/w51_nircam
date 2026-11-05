// node sedfit_emulator.js EMU_DIR IN.json OUT.json
// Fits each source of IN ({opts, sources: {name: {bands, distance_kpc, aperture_au, av_max, model_err}}}) with the R24 spubsmi
// SED emulator of https://data.rc.ufl.edu/pub/adamginsburg/sedfitter/ (EmuFit in EMU_DIR, same fit as the web page) and writes
// the best fit, the other L-BFGS starts, the MCMC samples and the best-fit model SED (log10 mJy at the emulator wavelengths).
// Optional d.bounds {parameter index: [lo, hi]} (fit space, within the emulator's lo/hi) narrows the prior of that parameter.
// Optional d.ext: A_lambda/A_V at the emulator wavelengths (meta.wav), replaces the emulator's Draine 2003 law.
const fs = require('fs'), [dir, inp, out] = process.argv.slice(2);
const E = require(dir + '/emufit.js'), meta = JSON.parse(fs.readFileSync(dir + '/meta.json'));
const b = fs.readFileSync(dir + '/emu0.f16'), m = new E.Model(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const src = JSON.parse(fs.readFileSync(inp)), res = {}, lo0 = meta.lo.slice(), hi0 = meta.hi.slice(), ext0 = meta.ext;
for (const [name, d] of Object.entries(src.sources)) {
  meta.lo = lo0.slice(); meta.hi = hi0.slice(); meta.ext = ext0;
  if (d.ext) {
    if (d.ext.length !== ext0.length || !d.ext.every(Number.isFinite)) throw new Error(name + ': ext must be finite, one value per meta.wav');
    meta.ext = d.ext;
  }
  for (const [j, [lo, hi]] of Object.entries(d.bounds || {})) {
    if (!(lo >= lo0[j] && hi <= hi0[j] && lo < hi)) throw new Error(name + ': bounds of parameter ' + j + ' outside the emulator range');
    meta.lo[j] = lo; meta.hi[j] = hi;
  }
  const r = E.fit(m, d, src.opts);
  res[name] = { best: r.best, starts: r.starts, samples: r.samples, accept: r.accept, ndet: r.ndet, nlim: r.nlim,
                sed: E.sed(m, d, r.best), ext: meta.ext, ms: r.ms };
}
fs.writeFileSync(out, JSON.stringify({ fit_names: meta.fit_names, fit_log: meta.fit_log, results: res }));
