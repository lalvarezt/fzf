# Upstream merge assessment

The approved integration is complete. See the
[0.75.0 validation report](merge-upstream-validation.md) for the result.

Assessed on 2026-11-11. Recommendation: merge the pinned upstream 0.75.0
revision after approval, preserve the fork implementation, and regenerate the
action names from the combined enum. No functional tradeoff requiring removal
of a fork improvement was found during static review.

This document records the pre-merge assessment of the revisions below. Executed
checks and the final integration are covered by the validation report.

## Pinned revisions

| Role | Revision |
| --- | --- |
| Task-start and pre-merge fork, `frecency` | `1c23df0b0e34ba97c3a3fdbad797f349d6694ead` |
| Upstream, `upstream/master`, 0.75.0 | `c7bf2b8eea25952dd257a466c0afa72faae206fb` |
| Merge base | `26ff936df038b6a62ec42cf18db27b2ea2bb8ec3` |

The working tree was clean at task start. The fork was one commit ahead of
`origin/frecency`. Upstream refs were refreshed through the configured HTTPS
remote. These pins, rather than a later moving branch tip, define this assessment.

The upstream range contains four commits and changes 19 files. The fork range
contains 53 commits, including historical merges, and changes 27 files relative
to the base. Both complete net change sets were reviewed, including tests,
documentation, generated code, and release configuration.

## Upstream changes

| Commit | Behavior and integration consequence |
| --- | --- |
| `99bfd5aa` | Adds `change-info-command`, `transform-info-command`, and `bg-transform-info-command`, with parsing, execution classification, terminal dispatch, documentation, and three interactive tests. Preserve all three alongside frecency actions. |
| `96028e2a` | Adds Windows amd64 and arm64 MSI installers using WiX 5.0.2. Changes GitHub release publication to draft creation, MSI attachment, publication, then winget submission. Removes `make release`. |
| `69114661` | Fixes races by avoiding writes to cached `merger.final` and by snapshotting the action and prompt for preview placeholder expansion. Adds a preview environment test. |
| `c7bf2b8e` | Updates version identifiers, installation scripts, manual headers, release instructions, and the changelog for 0.75.0. Several changelog fixes already belong to the shared base. |

The new winget installer selection includes amd64 and arm64 ZIP and MSI files.
It drops ARMv7 from that selection. Existing portable installations retain their
installation type on upgrade. Switching them to MSI requires reinstalling.

## Merge conflicts and semantic checks

`git merge-tree --write-tree` reports one conflict, in
`src/actiontype_string.go`. Both histories change the action enum. Resolve this
by running the existing `stringer` generation for `actionType` after combining
`src/terminal.go`, rather than selecting either generated file wholesale.
The combined enum must contain the three new info-command actions and the three
existing frecency management actions. Check their string names as well as the
generated index assertions.

Four other files overlap and merge cleanly: `src/matcher.go`, `src/options.go`,
`src/terminal.go`, and `man/man1/fzf.1`. Clean application does not establish
correctness. These interactions need checks on the integrated candidate:

- The matcher must retain invalidation when the frecency database or score
  generation changes. Upstream must set `merger.final` only on a newly scanned
  result, before publication. Cached results already have the requested final
  state and must remain immutable to readers. Test repeated queries, streamed
  input becoming final, cancellation, input revisions, database replacement,
  and frecency adjustments through `Matcher.Loop`.
- Preview requests must snapshot `lastAction` and `promptString` at both enqueue
  sites. The preview worker must use those snapshots in the standalone
  placeholder function. Test prompt and query edits while previews run, and
  verify frecency action names in `FZF_ACTION` after regeneration.
- Info-command parsing, transform classification, and dispatch must all survive.
  The direct action retains its command template for later info updates.
  Foreground and background transforms first produce that template. Test these
  updates with frecency enabled and disabled.
- The manual must retain frecency options and actions while gaining the new
  upstream action documentation and version header.

The simulated tree preserves all 22 fork-modified files outside the upstream
file set byte for byte. For all 18 upstream files without a conflict, its added
and removed patch lines relative to the fork exactly match the upstream patch
relative to the base. No unexpected clean-merge delta was found. This comparison
does not resolve the generated-file conflict or replace runtime checks.

## Fork customizations to preserve

| Customization and files | Assessment |
| --- | --- |
| Scoring, score caches, identity, and persistence: `src/frecency.go`, `src/frecency_lock_posix.go`, `src/frecency_lock_unix.go`, `src/frecency_lock_windows.go` | Unchanged in the simulated tree. Retain frozen session time, bounded caches, generation invalidation, original item keys, operation replay, process locks, temporary-file cleanup, and atomic replacement. No database migration is proposed. |
| Initialization and acceptance: `src/core.go` | Unchanged. Retain option-driven database loading, debug output, reload invalidation, exit saves, and recording original items for automatic selection. |
| Ranking: `src/result.go` | Unchanged. Retain frecency as a sort criterion and its existing priority relative to match score and length. |
| Matcher and bitmap reuse: `src/matcher.go`, `src/pattern.go` | Keep `matchInto`, per-chunk match counts, item-score table preparation, and score-generation-aware merger invalidation. The simulated matcher retains them alongside upstream's race fix. |
| Score-only fuzzy matching: `src/algo/algo.go` | Unchanged. Keep two matrix rows when positions are unnecessary, full matrices for backtracking, and the final-row score scan. |
| Options, actions, and selection: `src/options.go`, `src/terminal.go`, `src/actiontype_string.go` | Keep frecency flags, parameter validation, tiebreak parsing, all three management actions, and original-item single and multi-selection tracking. Regenerate action strings. |
| Regression tests: `src/algo/hotpath_test.go`, `src/frecency_cache_test.go`, `src/frecency_scoring_test.go`, `src/frecency_test.go`, `src/matcher_test.go`, `src/pattern_test.go`, `src/result_test.go`, `test/test_frecency.rb` | Unchanged. Existing assertions cover score equivalence, cache replacement and invalidation, ranking refresh, result lifetime, save failures, recovery, concurrent sessions and processes, and interactive selection. Retain these and add missing merge-specific cases. |
| Benchmarks: `src/frecency_bench_test.go`, `src/hotpath_bench_test.go` | Unchanged. Retain scan, score rebuild, result construction, first-query, cold, warm, and worker variants. Their timing limits are described below. |
| Fork documentation and tooling: `README.md`, `man/man1/fzf.1`, `REGRESSION-VALIDATION.md`, `.gitignore`, `.rubocop.yml` | Retain the personal-fork disclosure, frecency documentation, validation profile, ignore rules, and lint configuration. The manual merges cleanly. |

## Correctness evidence

Checks ran against the pinned pre-merge fork on Linux amd64 with Go 1.27.4 and
Git 2.56.0. No integrated candidate has been built or tested.

| Check | Result |
| --- | --- |
| `make test` | Passed for `src`, `src/algo`, `src/tui`, and `src/util`. |
| `go test -race ./src/...` | Passed for all tested packages. `src/protector` has no tests. |
| Merge simulation and preservation comparison | One generated-file conflict. All 22 independent fork files preserved, all 18 clean upstream patches accounted for. |
| `gofmt -l src` | Reports `src/options.go` on the unmodified fork. Formatting is an existing issue. |
| Ruby dependency loading | Fails because the locked gems, including minitest and Rubocop, are missing. The `bundle` executable also fails to load its installed entry point. |

Passing race-enabled unit tests does not establish that interactive races are
absent. The upstream fixes concern paths that need interactive exercise.
Full lint, fuzzing, interactive tests, native builds, Windows installation, and
performance comparisons have not been run in this assessment.

## Performance assessment

No performance measurements were taken. Preservation of optimized code is
supported by the tree comparison, but a performance verdict remains open.

Upstream changes `Matcher.Loop`, while existing scan benchmarks call
`matcher.scan` directly. Those benchmarks cannot measure the changed cached-result
publication path. Add a caller measurement or controlled interaction sequence
for repeated queries and streamed-input finalization. Keep score refresh,
invalidations, and publication costs visible.

Existing matcher fixtures contain 8,000 items. `BenchmarkMatcherHotPath` fixes
workers at one or four. The frecency scan benchmarks default to one worker,
while their parallel variants use `GOMAXPROCS`. Cold cases time score-generation
invalidation with each scan. The hot-path first-query cases clear item scores,
bitmap caches, slabs, and sort buffers outside the timer. Fixture construction
and initial score building are also outside the scan timers. Measure these
costs separately, including save-triggered score rebuilding and reload setup.

Preview requests gain two string fields. Info-command actions can introduce
external command execution during info updates when configured. Measure affected
interaction latency rather than inferring it from scan throughput. The added
Windows release job also adds packaging work, without changing matcher timing.
No quantitative cost or improvement is claimed for any of these changes.

## Validation required after approval

1. Merge the pinned upstream revision, regenerate `actionType` strings, and
   inspect the entire resulting diff. Keep code changes limited to integration
   and demonstrated correctness needs. Address formatting in the affected
   options file without unrelated cleanup.
2. Run `make`, `make test`, `go test -race ./src/...`, and `TAGS=tcell make test`.
   Run `make fuzz` for the matcher shortcuts. Check changed-language formatting
   and lint. Restore Ruby tooling and locked dependencies before claiming lint
   or interactive coverage.
3. Run the three upstream info-command tests,
   `test_preview_action_and_prompt`, and both tests in `test/test_frecency.rb`
   through the documented isolated tmux test setup. Cover live preview updates,
   selection, cancellation, reloads, and streaming with frecency both enabled
   and disabled. Use the `tmux-tui` skill if interactive debugging is needed.
4. Extend caller fixtures for the matcher transitions listed above. Cover first,
   repeated, edited, and cleared queries, complete ordering and ties, small and
   large input sets, dense, sparse, and absent matches, ASCII and Unicode,
   case modes, and one and multiple workers. Compare optimized scoring with the
   general algorithm and retain prior-result ownership checks.
5. Compare the final candidate with the pinned fork using the profile's benchmark
   command below. The task-start and pre-merge code baselines are identical.
   Keep toolchain, fixtures, optimization, worker counts, and runtime controls
   equivalent. Save raw samples and identities. Measure setup, score rebuilding,
   memory, allocations, locks, and complete caller costs separately. Recheck
   material losses with alternating paired runs and retain slower cases.
6. Validate Windows cross-builds for amd64 and arm64. Native Windows lock and MSI
   installation behavior remain separate coverage gaps until exercised.
   Preserve upstream's release workflow change, including removal of
   `make release`, and verify packaging through its documented test path if
   release readiness is required. Machine access requires the permission
   specified in the repository instructions before any SSH connection.

```sh
go test ./src -run='^$' -bench='Benchmark(MatcherHotPath|MatcherScanFrecency|FrecencyScore|BuildResultFrecency)' -benchmem -count=5 -benchtime=200ms -cpu=1,4
```

Correctness, performance, and coverage must receive separate final verdicts.
Current approval would authorize integration and validation of this pinned
revision. It would not establish a clean regression verdict or release readiness.

## Reproduce the assessment

The following commands identify the exact ranges and simulate their merge
without changing the index or working tree. The simulation exits with status
one because the generated action file conflicts.

```sh
git merge-base 1c23df0b0e34ba97c3a3fdbad797f349d6694ead c7bf2b8eea25952dd257a466c0afa72faae206fb
git log --reverse --oneline 26ff936df038b6a62ec42cf18db27b2ea2bb8ec3..c7bf2b8eea25952dd257a466c0afa72faae206fb
git log --reverse --oneline 26ff936df038b6a62ec42cf18db27b2ea2bb8ec3..1c23df0b0e34ba97c3a3fdbad797f349d6694ead
git diff --stat 26ff936df038b6a62ec42cf18db27b2ea2bb8ec3 1c23df0b0e34ba97c3a3fdbad797f349d6694ead
git diff --stat 26ff936df038b6a62ec42cf18db27b2ea2bb8ec3 c7bf2b8eea25952dd257a466c0afa72faae206fb
git merge-tree --write-tree 1c23df0b0e34ba97c3a3fdbad797f349d6694ead c7bf2b8eea25952dd257a466c0afa72faae206fb
```

Local evidence is retained in `/tmp/fzf-merge-assessment-1c23df0b`: revision
pins, both complete patches and commit lists, merge-tree output, the preservation
comparison, raw Go test logs, and the Ruby dependency failure. These temporary
files are not committed and are not needed to identify the assessed source.
