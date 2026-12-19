# Merge upstream 9438a918

| Source | Revision |
| --- | --- |
| Clean task start and pre-merge fork | `721bdf48886cb53d9a66d2d0a7983cdb8e0d0d6d` |
| Upstream master | `9438a918fbdefe05b1ead1fcfe598d906c3011f1` |
| Merge base | `4ed1e6e8ce1d92845c2639cd7a6c7d8246f46238` |
| General matcher comparison tree | `3480658d92b2fa36de7a5d1fc5c928f2ce5728f5` |
| Merge commit | `91a8aa36b59c122bf249b46fcbcc7dc848c2ca32` |
| Tested merge tree | `26347008b417c67e9b6829021c00ec6b40d7cdb1` |

## Integration decisions

The two ranges contain 61 fork commits and 39 upstream commits. Of the 80
fork paths and 53 upstream paths, ten overlap. All 43 upstream-only files
match upstream. Of 70 fork-only files, 69 match the fork. The remaining file
adds a frecency integration test.

- Keep both sets of options, including the fork's ranking criteria, history
  parameters and actions. Regenerate action names with `go generate src/terminal.go`
  to include zoom and all three frecency actions. Keep both manuals' additions
  and the fork disclosure.
- Preserve the fork's acceptance and persistence hooks. Upstream holds the
  displayed list while tracking or waiting and constrains the new cursor
  before pending actions. Use upstream's Sixel width expression and NUL-safe
  proxy records. The fork's permission mode stays `0o600`.
- Use upstream NFC-first matching and retry NFD only after a miss. For a
  single positive fuzzy term without field selection or exclusions, retry
  directly and pass the winning bounds to the fork's ranked result builder.
  The general path handles other terms. Both paths use the same normalized
  cache keys. Literal mode keeps the forms distinct.
- Preserve caller-owned result buffers, the two-row score algorithm, bitmap
  reuse, input and score invalidation, worker scheduling, and the score table.
  The changes leave database identity, session time, locking and saves intact.
- Keep upstream's preview safeguards and layout, cursor queries, resume and
  zoom handling, spinner, proxy and shell quoting, installer, Fish widgets,
  walker and Vim updates. Keep the fork's terminal, core and preview tests
  alongside the incoming cases.

## Correctness

Both snapshots passed normal builds, install, `make test` and `go vet ./...`.
The merge passed the race suite, all three 30-second fuzz targets with four
workers, the Windows amd64 cross-build and the real Nushell quoting test.
The optional `make test TAGS=tcell` panics at `TestGetCharEventKey` on both
trees. Focused tagged matcher and preview cases pass.

Selected Ruby tests used isolated tmux servers, locked gems and seed 9438.
The fork passed 133 of 138 cases and the merge passed 162 of 167, with the
same five Fish skips on both. The baseline batch timed out in the tool.
The remaining 15 tests ran separately, including the interrupted case.
Counts include each test once. The new case reloads a decomposed spelling,
accepts it after `wait` and checks its priority over the composed spelling
in a new process. The suite also covers streams, cancellation, tracking,
multi-selection, manual score changes, previews, zoom, mouse and shell input.

All 264 CLI comparisons agreed with the general matcher on complete ordered
output. Of those, 136 differ from the fork for normalized Unicode queries.
All literal and unaffected query comparisons matched the fork. The matrix
uses 32 and 2,500 rows, one and four workers, 12 queries and 11 option sets.
Go tests compare scores and bounds with position tracking on and off, exercise
incremental bitmap reuse and check selection history and cache transitions.

## Checks and limits

Go formatting and Git whitespace checks passed. Bash, Fish and PowerShell
syntax and Vim sourcing passed. ShellCheck reported the same 68 findings by
rule count on both trees. The installed shfmt and fish_indent disagree with
repository formatting on both sides, including a new single equals sign in
the preview script. RuboCop reported 982 findings on the fork and 1,044 on
the merge. The 62 additional findings concern blank lines before assertions
in incoming tests. No bulk corrections were applied.

The selected integration runs omit the rest of the full interactive suite.
Windows and MSYS2 behavior, Zellij, native Neovim on Windows and real terminal
image output remain unverified. Preview measurements use a mock window.

## Performance

The profile's five 200 ms samples per case and the six alternating 50 ms
runs varied widely, even on unchanged score arithmetic. Use the closer
pairs for comparisons. Six alternating runs on CPUs 12–15 timed each
baseline and merge case consecutively with fixed iteration counts.
Of 50 median ratios, 46 fell within 5% of the fork. The range was 0.931
to 1.090. Two slower cases exceeded 5%. Eight longer paired rechecks gave
the following wall times.

| Case | Fork | Merge | Merge / fork |
| --- | ---: | ---: | ---: |
| 8,000 items, no match | 181.4 µs | 184.6 µs | 1.018 |
| Four workers, cold scores | 620.7 µs | 618.0 µs | 0.996 |
| 64,000 items, cached | 982 ns | 975 ns | 0.993 |
| 64,000 items, cached without frecency | 1,071 ns | 1,048 ns | 0.979 |

The table below gives median process CPU time per complete search on CPU 4
over six alternating runs. Each search builds a pattern, bumps the input
revision, submits a request to the matcher loop, waits for publication and
consumes the entire ordered result. It includes bitmap invalidation. The
8,000-row corpus, score rebuild and initial warm-up are outside timing.
The general column uses the merged fork with upstream's original decision
to route alternate forms through the general matcher.

| Search | Fork | General | Merge | Fork → merge result count |
| --- | ---: | ---: | ---: | ---: |
| ASCII | 1.57 ms | 1.56 ms | 1.62 ms | 8,000 → 8,000 |
| Composed | 1.67 ms | 2.00 ms | 1.72 ms | 8,000 → 8,000 |
| Decomposed | 6.44 ms | 8.49 ms | 8.08 ms | 8,000 → 8,000 |
| Mixed | 1.49 ms | 5.33 ms | 4.97 ms | 4,000 → 8,000 |
| Accented miss | 1.00 ms | 3.90 ms | 3.90 ms | 0 → 0 |

An accented miss pays for both searches. Mixed input also returns twice as
many items. The direct retry saves 8,000 allocations per mixed search
(8,066 to 66) and about 64 KB versus the general path. Against the fork,
mixed searches use 974 KB versus 491 KB. ASCII stays at 62 allocations and
adds 64 bytes. Four-worker mixed searches on 64,000 items consumed 43.8 ms
of CPU versus 12.7 ms on the fork and 49.9 ms on the general implementation.
The fork returned 32,000 items. Keep both forms and the direct retry.

Sampled heap, block and mutex profiles cover 100 ASCII and mixed searches.
On mixed input the sampled allocation total rose from 56 to 104 MB.
Channel receives dominated blocking. The merged four-worker mixed run
attributed 6.8 µs of mutex delay to chunk cache lookup across the run.

Preview checks timed first, repeated and replacement renders of 11 inputs.
Validation of terminal sequences and the extra image layout work have a
cost. Repeated iTerm frames rose from 0.23 to 0.41 µs, wrapped Sixel from
0.59 to 1.02 µs, and mixed frames from 9.84 to 12.46 µs in longer rechecks.
These measurements exclude terminal I/O. No end-to-end latency claim follows
from the matcher or renderer measurements.

## Evidence

[The validation archive](evidence.tar.gz) contains the fixtures, scripts,
raw samples, profiles, checks, source and binary hashes, and `summary.csv`.
Extract it into a scratch directory and run `node summarize.js` there to
recreate the medians, ranges, ratios and paired slowdown counts. The
unpaired initial binary predates the direct matcher test. Its raw run is
retained as `initial.bench` and excluded from comparisons.

For a replay, set `D` to the absolute scratch path. Export the fork and
merge commits via `git archive` into `base` and `merge`, then copy the merge
to `general` and apply `general.patch` there. Create `bin` and `logs`.
The scripts use Bash, Node, Go 1.27.5 and Linux taskset. See
`logs/environment` for machine and tool details. The Ruby checks use
system Ruby 3.4.13, Bundler with a shared local gem directory, and a
test-only wrapper for the shell built-in `command`.

- `check.sh` and `logs/commands` record builds and test selections.
  `compare.js` runs the CLI matrix against installed binaries.
- `profile.sh base`, `prepare.sh` and `final.sh` produce the standard
  samples and extended test binaries. Run `pairs.sh`, `strict.sh`,
  `focus.sh`, `locks.sh`, `node adjacent.js` and `recheck.sh` serially.
  Run the Node scripts from the scratch root. Use fresh output directories
  for new measurements.
- Standard scans time generation invalidation in cold cases. First scans
  clear the item table, bitmap cache, slabs and sort buffers outside the
  timer. Score rebuilds have separate benchmarks. Hot-path worker counts
  are fixed at one or four. Parallel frecency scans follow GOMAXPROCS.
  Matcher loop cases cover cached, stream-to-final and score-refresh paths
  with 64, 8,000 and 64,000 rows. Preview state resets are timed.
