const fs = require('fs');
const path = require('path');
const dir = __dirname;
const summary = JSON.parse(fs.readFileSync(path.join(dir, 'benchmark-summary.json'), 'utf8'));
const names = [...new Set([...summary.suspects, ...summary.allocationChanges])];
const median = values => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const read = file => {
  const line = fs.readFileSync(file, 'utf8').split('\n').find(l => /^Benchmark.*ns\/op/.test(l));
  if (!line) throw Error('Missing sample in ' + file);
  const match = line.match(/^(Benchmark\S+)\s+(\d+)\s+([\d.e+]+)\s+ns\/op\s+([\d.e+]+)\s+B\/op\s+([\d.e+]+)\s+allocs\/op/);
  if (!match) throw Error('Unrecognized sample in ' + file);
  return {iterations: Number(match[2]), ns: Number(match[3]), bytes: Number(match[4]), allocs: Number(match[5])};
};
const rows = [];
for (let index = 0; index < names.length; index++) {
  const pairs = [];
  for (let pair = 0; pair < 5; pair++) {
    const base = path.join(dir, `paired-${index}-${pair}-baseline.txt`);
    const cand = path.join(dir, `paired-${index}-${pair}-candidate.txt`);
    if (!fs.existsSync(base) || !fs.existsSync(cand)) continue;
    pairs.push({pair, baseline: read(base), candidate: read(cand)});
  }
  if (pairs.length !== 5) continue;
  const ratios = pairs.map(p => p.candidate.ns / p.baseline.ns);
  rows.push({name: names[index], pairs, ratio: median(ratios), minRatio: Math.min(...ratios), maxRatio: Math.max(...ratios),
    baselineNs: median(pairs.map(p => p.baseline.ns)), candidateNs: median(pairs.map(p => p.candidate.ns)),
    baselineBytes: median(pairs.map(p => p.baseline.bytes)), candidateBytes: median(pairs.map(p => p.candidate.bytes)),
    baselineAllocs: median(pairs.map(p => p.baseline.allocs)), candidateAllocs: median(pairs.map(p => p.candidate.allocs))});
}
fs.writeFileSync(path.join(dir, 'paired-summary.json'), JSON.stringify({cases: rows.length, rows}, null, 2) + '\n');
console.log(JSON.stringify({cases: rows.length, aboveTenPercent: rows.filter(r => r.ratio > 1.10).map(r => ({name: r.name, ratio: r.ratio})),
  largestRatios: [...rows].sort((a, b) => b.ratio - a.ratio).slice(0,8).map(r => ({name:r.name, ratio:r.ratio, min:r.minRatio, max:r.maxRatio}))}, null, 2));
