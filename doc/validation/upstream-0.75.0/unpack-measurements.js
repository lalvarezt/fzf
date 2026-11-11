const fs = require('fs'), path = require('path');
const output = process.argv[2];
if (!output) throw Error('Usage: node unpack-measurements.js OUTPUT_DIRECTORY');
fs.mkdirSync(output,{recursive:true});
for (const archive of ['paired-raw.jsonl','strict-raw.jsonl']) {
  for (const line of fs.readFileSync(path.join(__dirname,archive),'utf8').trim().split('\n')) {
    const item=JSON.parse(line);
    fs.writeFileSync(path.join(output,item.file),item.output);
  }
}
