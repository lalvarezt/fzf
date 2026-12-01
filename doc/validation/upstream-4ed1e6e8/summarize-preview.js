const fs = require('node:fs');

const median = values => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const rows = new Map();
for (const filename of process.argv.slice(2)) {
  const [controls, ...runs] = fs.readFileSync(filename, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  console.log(filename, controls.pairs + ' pairs', controls.iterations + ' iterations');
  if (runs.length !== controls.pairs * 2) throw new Error('incomplete benchmark run');
  const counts = new Map();
  for (const { pair, revision, status, stdout } of runs) {
    if (status !== 0) throw new Error(revision + ' failed in pair ' + pair);
    for (const line of stdout.split('\n')) {
      const m = line.match(/^BenchmarkPreviewRenderArea\/(\S+)\s+(\d+)\s+(\S+) ns\/op\s+(\S+) cpu-ns\/op\s+(\d+) B\/op\s+(\d+) allocs\/op/);
      if (!m) continue;
      const [, name, iterations, ns, cpu, bytes, allocs] = m;
      if (+iterations !== controls.iterations) throw new Error('unexpected number of iterations');
      counts.set(name, (counts.get(name) ?? 0) + 1);
      if (!rows.has(name)) rows.set(name, new Map());
      const key = filename + '/' + pair;
      const pairs = rows.get(name);
      const values = pairs.get(key) ?? {};
      if (values[revision]) throw new Error('duplicate benchmark run');
      values[revision] = {ns: +ns, cpu: +cpu, bytes: +bytes, allocs: +allocs};
      pairs.set(key, values);
    }
  }
  if (!counts.size || [...counts.values()].some(count => count !== runs.length)) {
    throw new Error('missing benchmark results');
  }
}

for (const [name, paired] of rows) {
  const runs = [...paired.values()];
  if (runs.some(p => !(p.baseline && p.candidate))) throw new Error('missing paired sample');
  const before = median(runs.map(p => p.baseline.ns));
  const after = median(runs.map(p => p.candidate.ns));
  const ratios = runs.map(p => p.candidate.ns / p.baseline.ns - 1);
  const cpuBefore = median(runs.map(p => p.baseline.cpu));
  const cpuAfter = median(runs.map(p => p.candidate.cpu));
  const cpuRatios = runs.map(p => p.candidate.cpu / p.baseline.cpu - 1);
  const pct = value => (value * 100).toFixed(1) + '%';
  const allocations = new Set(runs.map(p =>
    [p.baseline.bytes, p.baseline.allocs].join('/') + ' -> ' +
    [p.candidate.bytes, p.candidate.allocs].join('/')));
  console.log(name.padEnd(27), before, '->', after, 'ns', pct(median(ratios)),
    '[' + pct(Math.min(...ratios)) + ', ' + pct(Math.max(...ratios)) + ']',
    cpuBefore, '->', cpuAfter, 'cpu-ns', pct(median(cpuRatios)),
    '[' + pct(Math.min(...cpuRatios)) + ', ' + pct(Math.max(...cpuRatios)) + ']',
    [...allocations].join(', '));
}
