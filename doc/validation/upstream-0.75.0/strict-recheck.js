const fs = require('fs'), path = require('path'), cp = require('child_process');
const dir = __dirname;
const controls = JSON.parse(fs.readFileSync(path.join(dir, 'benchmark-controls.json'), 'utf8'));
const rows = JSON.parse(fs.readFileSync(path.join(dir, 'paired-summary.json'), 'utf8')).rows.filter(r => r.ratio > 1.05);
const escape = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
for (let index = 0; index < rows.length; index++) {
  const name = rows[index].name;
  const pattern = name.replace(/-4$/, '').split('/').map(s => '^' + escape(s) + '$').join('/');
  for (let pair = 0; pair < 8; pair++) {
    for (const label of pair % 2 ? ['candidate', 'baseline'] : ['baseline', 'candidate']) {
      const args = ['-c', controls.affinity, path.join(dir, label + '.test'), '-test.run=^$',
        '-test.bench=' + pattern, '-test.benchmem', '-test.count=1', '-test.benchtime=2s', '-test.cpu=4'];
      const began = new Date().toISOString();
      const output = cp.execFileSync('taskset', args, {encoding:'utf8', timeout:30000, maxBuffer:10e6,
        env:{...process.env, GOGC:'100', FZF_DEFAULT_OPTS:''}});
      fs.writeFileSync(path.join(dir, `strict-${index}-${pair}-${label}.txt`), output);
      fs.appendFileSync(path.join(dir, 'strict-runs.jsonl'), JSON.stringify({index, name, pair, label, began,
        ended:new Date().toISOString(), command:['taskset',...args]})+'\n');
    }
  }
}
console.log('Completed eight balanced pairs at two seconds for ' + rows.length + ' remaining cases.');
