# Upstream 0.75.0 validation

The integration retains upstream's info-command actions, preview snapshots,
cached-result race fix, version changes, and Windows release workflow. It keeps
the fork's frecency behavior and matcher optimizations. It also fixes an existing
fork race when the core reuses a cached query pattern.

## Source identities

| Role | Revision |
| --- | --- |
| Original assessment baseline | `1c23df0b0e34ba97c3a3fdbad797f349d6694ead` |
| Task start and pre-merge fork | `f5e14bdeacc001bd8dc2e99beacf174ec5fd207b` |
| Upstream 0.75.0 | `c7bf2b8eea25952dd257a466c0afa72faae206fb` |
| Merge base | `26ff936df038b6a62ec42cf18db27b2ea2bb8ec3` |
| Integrated merge | `1873c8e1` |
| Tested and measured candidate source tree | `db51d8a74c0fcea73ea4cf14747921e5cce22037` |

The two fork baselines have identical application and test code. The intervening
commit contains the [assessment](merge-upstream-assessment.md) only. The candidate
tree is the exact tree of the merge commit. It precedes this validation document
and its evidence files. Benchmark binaries
use the candidate tree and an archive of the pre-merge fork with identical added
caller test and benchmark fixtures.

## Behavior and fork preservation

The generated action names come from the combined `actionType` enum. All three
upstream info-command actions and all three fork frecency management actions
remain available. The four other overlapping files retain both sets of changes.
Formatting in `src/options.go` corrects existing alignment without changing
option behavior.

The frecency database format, scoring configuration, frozen session time,
original-item identity, bounded caches, process locks, save replay, reload
invalidation, and acceptance tracking remain. The append-based matcher, bitmap
reuse, two-row score-only algorithm, and full backtracking path remain too.
The assessment lists every original fork-modified file.

`Run` now assigns the frecency database pointer only when a pattern does not
already have that pointer. A run uses one database. Fresh patterns receive it
before publication, and cached patterns can remain in use by the matcher without
another write. This adds no per-item lock or atomic operation.

The new cancellation integration test reproduces the old race through the real
terminal and core caller. The captured baseline report identifies a write in
`Run` overlapping a read in `Matcher.scan`. After the guard, repeated query
cancellation works with frecency enabled, and the original cancellation test
works with frecency disabled. Two instrumented interactive runs contain no
further pattern-pointer race reports.

Upstream deliberately removes `make release`. Publication now goes through a
draft release, Windows MSI attachment, publication, and winget submission.
Winget's selected architectures are amd64 and arm64. Native Windows MSI
installation and hosted release execution were not tested here.

## Correctness checks

Checks ran on Linux amd64 with Go 1.27.4. Interactive checks used system Ruby
3.4.12, the unchanged locked gems in an isolated directory, and a separate
80 by 24 tmux server. The default Ruby 4.0 environment cannot install the locked
minitest version. No repository dependency or lockfile change was needed.

| Check | Result and limits |
| --- | --- |
| Normal build and installation | Passed. The executable reports `0.75.0`. The fetched version tag resolves to the pinned upstream commit. |
| `make test` | Passed on the final source. |
| `go test -race ./src/... -count=1` | Passed on the final source. |
| Added matcher caller tests under the race detector, repeated three times | Passed. Cover cached publication, streaming final state, query edits and clearing, complete result order, database replacement at the same score generation, input revisions, and cancelled-scan replacement. |
| Cached-publication regression test on baseline | Detects a race. The integrated result passes. |
| `make fuzz`, `GOMAXPROCS=4` | All three targets passed for the default 30 seconds each. The later core pointer guard does not alter the fuzzed matcher algorithms. |
| Normal interactive subset | 17 tests and 256 assertions passed, with no skips. Covers the new info-command actions, preview action and prompt snapshots, frecency updates and persistence, selection, reload, synchronization, and cancellation. |
| Race-instrumented interactive subset, seeds 1 and 2 | All 17 tests passed their assertions on each run. Existing renderer shutdown races remain in the race logs, so these runs do not establish a race-free TUI. |
| Go formatting and shell formatting and lint | Passed. |
| Release YAML syntax | All three changed YAML files parse successfully. Hosted workflow execution was not tested. |
| Ruby lint | 979 existing offenses on both baseline and final candidate, with no new offense signatures. `make lint` initially auto-corrected 1,000 offenses; corrections outside added methods were removed to keep the merge within scope. |
| `TAGS=tcell make test` | Fails in `TestGetCharEventKey` with a nil-pointer panic. The pinned fork reproduces the same failure. |
| Windows amd64 and arm64 cross-builds | Passed after the final core change. Native Windows execution was not tested. |

The remaining interactive race reports involve `LightRenderer` shutdown and
flushing. The baseline reproduces these paths, including `flush` and
`stderrInternal`; the renderer source is unchanged by this integration. These
are retained baseline failures, not a clean race verdict. The full interactive
suite, native Windows locks, MSI installation, goreleaser snapshots, and hosted
release jobs remain outside the executed checks.

## Performance

The large initial slowdowns did not persist in the controlled rechecks. No
material regression was reproduced in the measured scan, matcher-loop, or CLI
callers. The preview race fix has a measured allocation cost described below.
These results do not establish an interactive latency improvement or equivalence
on other machines.

Native measurements used an Intel Core i7-1370P, CPU affinity `0,2,4,6`, Go
1.27.4, `GOGC=100`, equivalent build settings, and common fixtures. The initial
profile contains 98 cases, five 200 ms samples per case and snapshot, and
`GOMAXPROCS` values one and four. It includes the repository's requested profile
and added matcher-loop callers at 64, 8,000, and 64,000 items. The original scan
fixtures contain 8,000 items; result-construction fixtures contain 4,096.

All 22 timing cases initially above a 10% slowdown, plus allocation outliers,
received five alternating pairs of 500 ms samples. Three remaining timing cases
then received eight balanced pairs of two-second samples:

| Final recheck, `GOMAXPROCS=4` | Median change within pairs |
| --- | --- |
| ASCII cold scan, one worker | -1.3% |
| ASCII scan, four workers | +0.5% |
| Unicode scan, four workers | +1.2% |

The final Unicode parallel scan costs about 0.6 ms on this host. Individual
samples remain variable. CPU frequency and unrelated host load were not fixed.
All initial samples, including slower cases, are retained with the rechecks.

At a fixed 128 iterations, all eight Unicode scan variants have equal median
allocation counts between snapshots. Median byte differences are at most
477 bytes per scan, below 0.12%. This check holds the amortization of first-scan
setup constant instead of comparing allocation counts at different calibrated
iteration counts.

The complete CLI comparison contains 16 alternating pairs per configuration,
192 measured processes in total. Every process produces the same complete
ordered output of 8,000 items between snapshots. Timings include process launch
and waiting, database loading and score rebuilding when enabled, matching,
sorting, output capture, and exit. Fixture generation and warmup are excluded;
the filesystem cache is warm.

| CLI input and frecency | Workers | Fork median, ms | Merge median, ms | Median change within pairs |
| --- | --- | --- | --- | --- |
| ASCII, enabled | 1 | 12.374 | 12.192 | -2.8% |
| Unicode, enabled | 1 | 16.867 | 16.861 | -1.3% |
| ASCII, disabled | 1 | 8.684 | 8.684 | +0.1% |
| ASCII, enabled | 4 | 12.294 | 12.077 | +0.4% |
| Unicode, enabled | 4 | 17.119 | 16.700 | -2.5% |
| ASCII, disabled | 4 | 9.603 | 9.447 | -1.8% |

The last column uses the median of within-pair ratios, rather than the ratio
of the two independent medians. Peak child RSS is also recorded. The largest
increase in median RSS is 50 KiB, about 0.3%; these samples do not show a
consistent memory increase for CLI filtering. No memory reduction is claimed.

The preview request grows from 136 to 160 bytes. At the actual `EventBox.Set`
boundary, a changing request costs 144 bytes per operation on the fork and
160 bytes after integration, with one allocation in both versions. The required
snapshots therefore add 16 allocated bytes per enqueue on this toolchain. The
measurement covers request boxing and queuing, not command execution or preview
rendering. The additional fields reference existing action and prompt values.

The matcher-loop benchmarks include request dispatch, matching or cache reuse,
publication, and result receipt. They warm the caller before timing and consume
the result length. The CLI measurements separately consume the full merged
ordering. Requested worker limits are one or four; actual scan workers are
capped by the number of chunks. Existing first-query scan benchmarks exclude
cache clearing from their timer, and cold cases include score-generation
invalidation. Score rebuilding is measured separately and is included in the
fresh CLI callers. No new per-item lock or atomic operation was added.

The [CLI chart](validation/upstream-0.75.0/cli-comparison.html) shows the complete
process measurements. Raw samples, identities, timing boundaries, and commands
are in the [evidence directory](validation/upstream-0.75.0/README.md).

## Evidence and reproduction

The working evidence directory is `/tmp/fzf-merge-validation-20261111`. It
contains pinned archives, binaries, fixtures, commands, raw logs, and race
reports. The committed evidence directory retains the raw measurements and
commands used for this verdict, binary and fixture hashes, selected check logs,
and the small measurement fixtures and tools needed to repeat the comparison.
