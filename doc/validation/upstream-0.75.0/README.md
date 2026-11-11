# Evidence for the upstream 0.75.0 merge

The [validation report](../../merge-upstream-validation.md) states the verdict
and coverage limits. `source-identities.json` pins both snapshots and the merge.
`binary-sha256.txt` identifies the measured executables. No executable is stored
in this directory.

## Measurement records

| Files | Contents |
| --- | --- |
| `benchmark-controls.json`, `benchmark-runs.json` | Hardware, compiler and runtime controls, worker and fixture sizes, commands, and run times. |
| `baseline-bench.txt`, `candidate-bench.txt`, `benchmark-summary.json` | All 980 initial samples, with observed bounds and medians for 98 cases. |
| `paired-raw.jsonl`, `paired-runs.jsonl`, `paired-summary.json` | Complete raw output, commands, and five alternating pairs for each of 28 flagged cases. |
| `strict-raw.jsonl`, `strict-runs.jsonl`, `strict-summary.json` | Eight balanced two-second pairs for each of three remaining timing cases. |
| `*-fixed-iterations.txt`, `fixed-iteration-summary.json` | Allocation comparison at 128 iterations, with three samples for each case. |
| `*-preview-snapshot.txt`, `preview-summary.json` | Struct sizes and the changing-request queue benchmark. These use the separate saved preview benchmark binaries. |
| `cli-samples.json`, `cli-summary.json`, `cli-comparison.html` | All 192 process samples, child peak RSS and CPU usage, complete output checks, medians, and the chart. |
| `cli-fixtures.tar.gz`, `cli-fixture.json`, `fixture-sha256.txt` | Exact CLI inputs and databases, their logical parameters and hashes, plus shared benchmark fixture hashes. |
| `check-logs.tar.gz`, `checks-summary.json`, `final-rubocop-comparison.json` | Check logs and baseline failure reproductions. The archive also retains the excluded constant-request probe and the interrupted collection record. |

The constant-request queue probe is excluded from the cost verdict because its
unchanging payload can be boxed once. The retained changing-request fixture
measures a new snapshot on each iteration. Native profile binaries were built
before adding this separate preview fixture to the temporary snapshots.

## Read or repeat the measurements

The JavaScript scripts use Node.js built-ins only. Raw paired output is stored
in JSON Lines records with `file` and `output` fields. For example, the following
commands copy the evidence to a disposable directory and restore individual
paired-output files for the analysis scripts:

```sh
validation=$(mktemp -d /tmp/fzf-075-validation.XXXXXX)
cp -R doc/validation/upstream-0.75.0/. "$validation"
node "$validation/unpack-measurements.js" "$validation"
node "$validation/analyze-benchmarks.js"
node "$validation/analyze-pairs.js"
node "$validation/generate-chart.js"
```

The native benchmark binaries come from these snapshots. The two added caller
fixtures are copied to the baseline before compilation, so both versions use
the same measurement code. These commands assume the recorded toolchain and
host CPU set; a different host requires matching valid affinity on both sides.

```sh
mkdir -p "$validation/baseline" "$validation/candidate"
git archive f5e14bdeacc001bd8dc2e99beacf174ec5fd207b | tar -x -C "$validation/baseline"
git archive 1873c8e161ff8525983a738eb7722d9dfdbd6d00 | tar -x -C "$validation/candidate"
cp "$validation/candidate/src/matcher_transition_test.go" "$validation/candidate/src/matcher_loop_bench_test.go" "$validation/baseline/src/"
(cd "$validation/baseline" && go test -c -trimpath -o ../baseline.test ./src)
(cd "$validation/candidate" && go test -c -trimpath -o ../candidate.test ./src)
```

The initial command for each binary uses the following flags. Run snapshots
sequentially and keep builds and other checks idle during measurement:

```sh
GOGC=100 FZF_DEFAULT_OPTS= taskset -c 0,2,4,6 "$validation/baseline.test" -test.run='^$' '-test.bench=Benchmark(MatcherHotPath|MatcherScanFrecency|FrecencyScore|BuildResultFrecency|MatcherLoop)' -test.benchmem -test.count=5 -test.benchtime=200ms -test.cpu=1,4
```

`recheck-benchmarks.js` accepts start and end case indices for bounded batches.
`strict-recheck.js` repeats the remaining flagged cases with eight balanced
pairs. Both scripts use the controls and binary paths in their own directory.

The CLI comparison uses stripped normal builds, the archived fixtures, and a
small `wait4` wrapper to capture child resource usage:

```sh
(cd "$validation/baseline" && go build -trimpath -ldflags '-s -w -X main.version=0.74.5 -X main.revision=1c23df0b' -o ../baseline-cli .)
(cd "$validation/candidate" && go build -trimpath -tags '' -ldflags '-s -w -X main.version=0.75.0 -X main.revision=c7bf2b8e+frecency' -o ../candidate-cli .)
tar -xzf "$validation/cli-fixtures.tar.gz" -C "$validation"
cc -O2 -Wall -Wextra -Werror -o "$validation/rusage-wrapper" "$validation/rusage-wrapper.c"
taskset -c 0,2,4,6 node "$validation/measure-cli.js"
node "$validation/generate-chart.js"
```

`generate-cli-fixtures.go.txt` records fixture generation. The archived files
are the exact measured fixtures. The mutable preview fixture is
`preview_snapshot_bench_test.go.txt`; copying it into each snapshot's `src`
directory permits a separate benchmark build. Its recorded flags are
`-test.run=^TestPreviewRequestSize$ -test.v -test.bench=^BenchmarkPreviewRequestSnapshot$ -test.benchmem -test.count=3 -test.benchtime=200ms -test.cpu=1,4`.

The original working directory, including binaries and complete uncompressed
logs, is `/tmp/fzf-merge-validation-20261111`. Native Windows execution, MSI
installation, hosted release jobs, the full interactive suite, and interactive
query-to-screen latency remain unmeasured.
