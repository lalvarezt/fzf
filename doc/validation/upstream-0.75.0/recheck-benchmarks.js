const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const dir = __dirname;
const controls = JSON.parse(fs.readFileSync(path.join(dir, 'benchmark-controls.json'), 'utf8'));
const summary = JSON.parse(fs.readFileSync(path.join(dir, 'benchmark-summary.json'), 'utf8'));
const names = [...new Set([...summary.suspects, ...summary.allocationChanges])];
const startAt = Number(process.argv[2] || 0);
const endAt = Number(process.argv[3] || names.length);
const escape = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
for (let index = startAt; index < Math.min(endAt, names.length); index++) {
  const name = names[index];
  const cpu = name.endsWith('-4') ? 4 : 1;
  const pattern = name.replace(/-4$/, '').split('/').map(part => '^' + escape(part) + '$').join('/');
  for (let pair = 0; pair < 5; pair++) {
    for (const label of pair % 2 ? ['candidate', 'baseline'] : ['baseline', 'candidate']) {
      const file = path.join(dir, `paired-${index}-${pair}-${label}.txt`);
      const args = ['-c', controls.affinity, path.join(dir, label + '.test'),
        '-test.run=^$', '-test.bench=' + pattern, '-test.benchmem',
        '-test.count=1', '-test.benchtime=500ms', '-test.cpu=' + cpu];
      const began = new Date().toISOString();
      const output = cp.execFileSync('taskset', args, {
        encoding: 'utf8', timeout: 30000, maxBuffer: 10e6,
        env: {...process.env, GOGC: '100', FZF_DEFAULT_OPTS: ''}
      });
      if (!output.split('\n').some(line => line.startsWith(name + '\t') || line.startsWith(name + ' '))) {
        throw Error('Missing exact benchmark case ' + name);
      }
      fs.writeFileSync(file, output);
      fs.appendFileSync(path.join(dir, 'paired-runs.jsonl'), JSON.stringify({index, name, pair, label, began, ended: new Date().toISOString(), command: ['taskset', ...args]}) + '\n');
    }
  }
  fs.writeFileSync(path.join(dir, 'paired-state.json'), JSON.stringify({completed: index + 1, total: names.length, last: name}));
}
console.log('Paired cases completed: ' + startAt + ' through ' + Math.min(endAt, names.length) + ' of ' + names.length);
