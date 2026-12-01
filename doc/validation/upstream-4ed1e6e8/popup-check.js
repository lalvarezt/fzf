const fs = require('node:fs');
const path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const { setTimeout: delay } = require('node:timers/promises');

const root = path.resolve(process.argv[2]);
const env = { ...process.env, TERM: 'xterm-256color' };
delete env.TMUX;
delete env.TMUX_PANE;
delete env.FZF_DEFAULT_OPTS_FILE;
env.FZF_DEFAULT_OPTS = '';

const quote = value => "'" + value.replaceAll("'", "'\\''") + "'";
const kittyCommand = '\x1b_Ga=T,U=1,f=32;AAAA\x1b\\';
const sequence = '\x1bPtmux;' + kittyCommand.replaceAll('\x1b', '\x1b\x1b') + '\x1b\\';
const fixture = path.join(root, 'kitty.preview');
const marker = 'PREVIEW_PLACEHOLDER_4972';
fs.writeFileSync(fixture, sequence + '\n' + marker + '\n');

async function until(predicate, description) {
  for (let attempt = 0; attempt < 30; ++attempt) {
    if (predicate()) return;
    await delay(100);
  }
  throw new Error(description + ' did not appear');
}

async function probe(revision, expected) {
  const socket = 'fzf-4972-' + process.pid + '-' + revision;
  const tmux = (...args) => execFileSync('tmux', ['-L', socket, ...args], {env, encoding: 'utf8'});
  const result = path.join(root, revision + '-popup-result.txt');
  const binary = path.join(root, revision, 'bin', 'fzf');
  if (fs.existsSync(result)) fs.unlinkSync(result);
  tmux('-f', '/dev/null', 'new-session', '-d', '-s', 'validation', '-x', '80', '-y', '24', 'exec sh');
  tmux('set-option', '-g', 'allow-passthrough', 'on');
  const pane = tmux('display-message', '-p', '-t', 'validation', '#{pane_id}').trim();
  const attached = spawn('script', ['-qefc',
    'stty rows 24 cols 80 && exec tmux -L ' + socket + ' attach -t validation', '/dev/null'], {env});
  const closed = new Promise((resolve, reject) => {
    attached.on('error', reject);
    attached.on('close', resolve);
  });
  let output = '';
  attached.stdout.on('data', chunk => { output += chunk.toString('latin1'); });
  attached.stderr.on('data', chunk => { output += chunk.toString('latin1'); });
  let hasMarker;
  try {
    await until(() => tmux('list-clients', '-F', '#{client_width}x#{client_height}').trim() === '80x24',
      '80x24 attached client');
    const command = "printf '%s\\n' popup-entry | " + quote(binary) +
      ' --popup center,72,18 --border rounded --no-scrollbar --no-mouse --no-color --preview ' +
      quote('cat ' + quote(fixture)) + ' > ' + quote(result);
    tmux('send-keys', '-l', '-t', pane, command);
    tmux('send-keys', '-t', pane, 'Enter');
    await until(() => output.includes(kittyCommand), 'forwarded Kitty command');
    if (expected) await until(() => output.includes(marker), 'Kitty placeholder');
    else await delay(1000);
    hasMarker = output.includes(marker);
    attached.stdin.write('\r');
    await until(() => fs.existsSync(result) && fs.readFileSync(result, 'utf8') === 'popup-entry\n',
      'selected result');
  } finally {
    tmux('kill-server');
    await closed;
    fs.writeFileSync(path.join(root, revision + '-popup.tty'), output, 'latin1');
  }
  console.log(revision, JSON.stringify({
    placeholder: hasMarker,
    kittyPayload: output.includes(kittyCommand),
    selected: fs.readFileSync(result, 'utf8').trim(),
  }));
  if (hasMarker !== expected) throw new Error('unexpected placeholder visibility');
}

async function main() {
  await probe('baseline', false);
  await probe('candidate', true);
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
