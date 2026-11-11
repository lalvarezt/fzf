const fs = require('fs');
const path = require('path');
const cp = require('child_process');

const dir = __dirname;
const controls = JSON.parse(fs.readFileSync(path.join(dir, 'benchmark-controls.json'), 'utf8'));
const samples = [];
const configurations = [];
for (const workers of [1, 4]) {
  for (const mode of ['ascii', 'unicode', 'no-frecency']) {
    const inputMode = mode === 'no-frecency' ? 'ascii' : mode;
    const input = fs.readFileSync(path.join(dir, inputMode + '-input.txt'));
    const args = ['--sync', '--filter=file', '--threads=' + workers];
    if (mode !== 'no-frecency') {
      args.push('--frecency', '--frecency-file=' + path.join(dir, mode + '-history.gob'));
    }
    const environment = {
      ...process.env, GOMAXPROCS: String(workers), GOGC: '100',
      FZF_DEFAULT_OPTS: '', FZF_DEFAULT_COMMAND: ''
    };
    let expected;
    for (const label of ['baseline', 'candidate']) {
      for (let warmup = 0; warmup < 3; warmup++) {
        const output = cp.execFileSync('taskset', ['-c', controls.affinity, path.join(dir, label + '-cli'), ...args], {
          input, env: environment, maxBuffer: 10e6
        });
        if (expected && !output.equals(expected)) throw Error('Output mismatch for ' + mode);
        expected = output;
      }
    }
    if (expected.toString().trimEnd().split('\n').length !== 8000) throw Error('Missing results');
    const outputHash = cp.execFileSync('git', ['hash-object', '--stdin'], {input: expected, encoding: 'utf8'}).trim();
    configurations.push({mode, workers, items: 8000, args, inputBytes: input.length, outputBytes: expected.length, outputHash});
    for (let pair = 0; pair < 16; pair++) {
      const order = pair % 2 ? ['candidate', 'baseline'] : ['baseline', 'candidate'];
      for (const label of order) {
        const usagePath = path.join(dir, 'cli-usage.txt');
        const start = process.hrtime.bigint();
        const output = cp.execFileSync('taskset', [
          '-c', controls.affinity, path.join(dir, 'rusage-wrapper'), usagePath,
          path.join(dir, label + '-cli'), ...args
        ], {input, env: environment, maxBuffer: 10e6});
        const nanoseconds = Number(process.hrtime.bigint() - start);
        if (!output.equals(expected)) throw Error('Output mismatch in measured sample');
        const [maxRssKiB, userSeconds, systemSeconds] = fs.readFileSync(usagePath, 'utf8').trim().split(/\s+/).map(Number);
        samples.push({mode, workers, pair, label, nanoseconds, maxRssKiB, userSeconds, systemSeconds});
      }
    }
  }
}
fs.writeFileSync(path.join(dir, 'cli-samples.json'), JSON.stringify({
  timing: 'Fresh process, spawn and wait, gob load, score rebuild, scan, full ordered output, capture, and clean exit. Filesystem cache warm. Fixture generation and three warmups per binary excluded.',
  clock: 'process.hrtime.bigint', configurations, samples
}, null, 2) + '\n');
console.log('CLI samples: ' + samples.length + ', configurations: ' + configurations.length + ', all 8000-item outputs identical.');
