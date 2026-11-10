# Validate fzf changes

For local edits and upstream integration, use the shared protocol at
`~/.agents/skills/merge-upstream/references/regression-validation.md`.

## Caller coverage

- Matching: query lengths; dense, sparse, and no matches; ASCII, Unicode,
  and case modes. Compare optimized paths with the general algorithm.
- Ranking: frecency enabled and disabled, score rebuilds, ties, entry updates,
  and session-time changes; preserve complete result ordering.
- Reuse: first, repeated, edited, and cleared queries; input and score
  invalidation.
- Scheduling: single and parallel workers, small and large candidate sets,
  preserving result order and limits.
- Interactive behavior: query-to-results, streamed input, selection,
  cancellation, and previews when affected.

## Checks and measurements

Use [BUILD.md](BUILD.md) and the `Makefile`. Run `make test`, `make fuzz` for
matcher shortcuts, and relevant integration cases with `make itest` or
`ruby test/runner.rb --name <test>`. Use `make` for normal builds;
`make build` creates goreleaser snapshots.

Check changed languages' formatting and lint. `make lint` runs Rubocop with
automatic correction; keep resulting edits within scope.

Start with the affected benchmarks on both pinned snapshots:

```sh
go test ./src -run='^$' -bench='Benchmark(MatcherHotPath|MatcherScanFrecency|FrecencyScore|BuildResultFrecency)' -benchmem -count=5 -benchtime=200ms -cpu=1,4
```

Matcher fixtures use 8,000 items; add other sizes when relevant. Some variants
fix worker counts while others use `GOMAXPROCS`; record both. State which
preparation, cache clearing, and score rebuilding is timed, and measure moved
work separately from scans. A scan gain alone is not an interactive gain.
