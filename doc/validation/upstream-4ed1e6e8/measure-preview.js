const fs = require('node:fs');
const path = require('node:path');
const { spawnSync, execFileSync } = require('node:child_process');
const { createHash } = require('node:crypto');
const os = require('node:os');

const root = path.resolve(process.argv[2]);
const cpu = process.argv[3] ?? '18';
const pairs = Number(process.argv[4] ?? '8');
const iterations = Number(process.argv[5] ?? '1000');
const filter = process.argv[6] ?? '^BenchmarkPreviewRenderArea$';
const tag = process.argv[7] ?? 'preview-bench';
const args = ['-test.run=^$', '-test.bench=' + filter,
  '-test.benchtime=' + iterations + 'x', '-test.benchmem', '-test.cpu=1'];
const env = { ...process.env, GOMAXPROCS: '1' };
const log = (command, args, cwd = root) => execFileSync(command, args, {cwd, encoding: 'utf8'}).trim();
const read = file => fs.existsSync(file) ? fs.readFileSync(file, 'utf8').trim() : null;
const hash = file => createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const file = path.join(root, tag + '.jsonl');
const append = value => fs.appendFileSync(file, JSON.stringify(value) + '\n');
const cpuPath = '/sys/devices/system/cpu/cpu' + cpu;
const versions = ['baseline', 'candidate'];
fs.writeFileSync(file, '');
append({
  go: log('go', ['version']),
  tmux: log('tmux', ['-V']),
  ruby: log('/usr/bin/ruby', ['--version']),
  os: os.release(),
  cpu: {id: cpu, model: os.cpus()[Number(cpu)]?.model,
    threads: read(cpuPath + '/topology/thread_siblings_list'),
    governor: read(cpuPath + '/cpufreq/scaling_governor'),
    driver: read(cpuPath + '/cpufreq/scaling_driver')},
  env: {GOMAXPROCS: env.GOMAXPROCS, inTmux: Boolean(env.TMUX)},
  identities: Object.fromEntries(versions.map(revision => {
    const cwd = path.join(root, revision);
    return [revision, {
      head: log('git', ['rev-parse', 'HEAD'], cwd),
      tree: log('git', ['write-tree'], cwd),
      testBinary: hash(path.join(root, revision + '.test')),
      fzfBinary: hash(path.join(cwd, 'bin', 'fzf')),
    }];
  })),
  fixtures: Object.fromEntries(['preview-render_test.go', 'kitty.preview'].map(name => [name, hash(path.join(root, name))])),
  pairs, iterations,
});
for (let pair = 0; pair < pairs; ++pair) {
  const order = pair % 2 === 0 ? versions : [...versions].reverse();
  for (const revision of order) {
    const cwd = path.join(root, revision);
    const command = ['taskset', '-c', cpu, path.join(root, revision + '.test'), ...args];
    const before = {load: read('/proc/loadavg'), frequency: read(cpuPath + '/cpufreq/scaling_cur_freq')};
    const started = process.hrtime.bigint();
    const result = spawnSync(command[0], command.slice(1), {cwd, env, encoding: 'utf8', timeout: 80000});
    const durationMs = Number(process.hrtime.bigint() - started) / 1e6;
    append({pair, revision, cwd, command, before, durationMs, status: result.status, signal: result.signal,
      stdout: result.stdout, stderr: result.stderr});
    if (result.status !== 0) {
      throw new Error(result.error?.message || result.stderr || result.signal || 'benchmark failed');
    }
  }
  console.log('Finished pair', pair + 1);
}
