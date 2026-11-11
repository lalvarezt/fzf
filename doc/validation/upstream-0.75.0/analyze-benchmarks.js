const fs = require('fs');
const path = require('path');

const dir = __dirname;
function parse(file) {
  const groups = new Map();
  for (const line of fs.readFileSync(path.join(dir, file), 'utf8').split('\n')) {
    const match = line.match(/^(Benchmark\S+)\s+(\d+)\s+([\d.e+]+)\s+ns\/op\s+([\d.e+]+)\s+B\/op\s+([\d.e+]+)\s+allocs\/op/);
    if (!match) continue;
    const [, name, iterations, ns, bytes, allocs] = match;
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push({iterations: Number(iterations), ns: Number(ns), bytes: Number(bytes), allocs: Number(allocs)});
  }
  return groups;
}
function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
function stats(samples) {
  return {
    count: samples.length,
    ns: median(samples.map(s => s.ns)),
    minNs: Math.min(...samples.map(s => s.ns)),
    maxNs: Math.max(...samples.map(s => s.ns)),
    bytes: median(samples.map(s => s.bytes)),
    allocs: median(samples.map(s => s.allocs))
  };
}
const baseline = parse('baseline-bench.txt');
const candidate = parse('candidate-bench.txt');
const rows = [];
for (const [name, before] of baseline) {
  const after = candidate.get(name);
  if (!after || before.length !== 5 || after.length !== 5) throw Error('Incomplete samples: ' + name);
  const base = stats(before), cand = stats(after);
  rows.push({name, baseline: base, candidate: cand, ratio: cand.ns / base.ns, deltaNs: cand.ns - base.ns});
}
if (baseline.size !== candidate.size) throw Error('Benchmark case sets differ');
const suspects = rows.filter(r => r.ratio > 1.10);
const allocationChanges = rows.filter(r => r.candidate.allocs > r.baseline.allocs || r.candidate.bytes > r.baseline.bytes * 1.01 + 64);
fs.writeFileSync(path.join(dir, 'benchmark-summary.json'), JSON.stringify({
  statistic: 'Median of five samples per case and GOMAXPROCS setting. Bounds are observed sample minimum and maximum.',
  cases: rows.length, rows, suspects: suspects.map(r => r.name), allocationChanges: allocationChanges.map(r => r.name)
}, null, 2) + '\n');
console.log(JSON.stringify({
  cases: rows.length,
  suspects: suspects.sort((a, b) => b.ratio - a.ratio).map(r => ({name: r.name, percent: (r.ratio - 1) * 100, deltaNs: r.deltaNs})),
  allocationChanges: allocationChanges.map(r => ({name: r.name, before: r.baseline, after: r.candidate}))
}, null, 2));
