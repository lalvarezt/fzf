# Validate the Kitty tmux preview merge

| Revision | SHA |
| --- | --- |
| Task start and pre-merge fork | `d81e21065ab6953ab13d7f59a5a5d9f354dc4f2d` |
| Upstream `master` | `4ed1e6e8ce1d92845c2639cd7a6c7d8246f46238` |
| Merge base | `ed173e71e44b2a5fa6264ecf232a153dee6994d0` |
| Merge commit | `b9178425` |
| Tested merge tree | `277baf65dd032aaebf243186f677b556e1e21123` |

The task started with a clean worktree. The upstream range contains one commit.
Its three changed paths are `CHANGELOG.md`, `src/terminal.go`, and
`src/terminal_test.go`. The two sides overlap only in `src/terminal.go`.
The merge keeps the fork's edits there, including its action IDs and handlers,
acceptance updates, persistence, reranking, and formatting. The 71 other
fork-modified paths retain their contents. The complete patch on each side
matches its patch after the merge when you normalize blob IDs and hunk offsets.

## Correctness

The renderer classifies the inner sequence of a tmux wrapper before reserving
preview rows. A Kitty graphics command leaves room for its placeholders.
Wrapped Sixel preserves its height calculation. Wrapped iTerm uses the same
full-window reservation as unwrapped iTerm. The renderer forwards the original
sequence. The header and body calls in `renderPreviewArea` use the same path
as before.

| Check | Result |
| --- | --- |
| Normal build, install, and `make test` | Passed on both trees. |
| Upstream preview tests on both trees | The baseline fails the wrapped Kitty placeholder case. The merge passes Kitty, wrapped and bare Sixel, and wrapped and bare iTerm. |
| Attached tmux 3.8 popup | The baseline forwards the Kitty command and hides the text. The merge forwards the command and shows the placeholder. Both accept the selected item. |
| Preview, frecency, and selected core integration cases | 50 passed on each tree with no skips. |
| Floating pane and popup integration cases | Seven passed on each tree with no skips after adding a test-only shell-command shim. |
| `go test -race ./src/... -count=1` | Passed on the merge. |
| `make fuzz` | Each of the three targets passed for the default 30 seconds. |
| `gofmt -s -l` on changed Go files and Git whitespace checks | Passed. |
| `make test TAGS=tcell` | Both trees panic in `TestGetCharEventKey`. The focused tagged preview tests pass on the merge. |

Ruby 3.4.13 used the locked gems and seed 4972. The tmux suite calls
`command -v tmux` through Ruby, which tried to find a `command` executable
on this host. Both trees reproduced the same error. A temporary executable
that calls the shell built-in allowed the suite to run on both trees.

## Review follow-up

GPT-6.2 Sol approved `1e67d3bc` in round two.

- S1 resolved. The popup probe waits for the full forwarded Kitty command.
  Five paired runs and the reviewer’s replay confirmed command forwarding
  and selection on both builds, with the placeholder visible on the merge.
- S2 resolved. The preview test covers bare and wrapped iTerm at a known
  pixel height. The baseline fails the wrapped case, and the merge passes
  both cases. `make test` and the focused `tcell` preview tests passed.

## Performance

The main run used eight alternating baseline and merge pairs across 33 cases.
Both binaries used Go 1.27.4 on Linux amd64. Each benchmark process ran on
one pinned CPU with `GOMAXPROCS=1`. The table uses process CPU time per frame.
The benchmark archive also records wall time, which varied under host load.

| Case | CPU time and allocations |
| --- | --- |
| Kitty popup, 12 placeholder rows now visible | The medians rose from 4.3–4.5 µs to 200–207 µs per frame. Rendering those rows adds 1,248 B and 60 allocations. |
| Wrapped iTerm, known pixel height | Full-window reservation now skips the trailing rows. Median CPU time fell by about 98%, and allocations fell from 68 to 8. |
| Sixel popup and iTerm paths with equivalent output | The longer recheck measured increases of 0.07–0.17 µs. Allocation counts matched. |
| Repeat redraw with eight mixed sequences | Across three runs, the CPU medians rose by 1.1–2.8 µs. Pair results varied in both directions. Allocation counts matched. |
| Plain text, bare Kitty, bare Sixel, and mixed replacement redraws | The longer run on CPU 18 reported slower medians. CPU 19 did not reproduce the increases. Allocation counts matched. |

Matcher and frecency performance code is identical to the task-start tree.

## Coverage

The preview measurements cover the complete `renderPreviewArea` call with
and without header lines, zero and known pixel heights, first paint, repeat
redraw, replacement, plain text, the three image protocols, and several
sequences on one line. The benchmark includes escape scanning, image row
allocation, and dispatch to an in-memory window and renderer. It excludes
preview command startup, terminal writes, and emulator rendering. The popup
run captures the attached client's bytes and verifies the visible placeholder
and selection. A Kitty emulator and the full interactive suite were outside
these checks.

## Reproduce the preview checks

Run these commands from the repository. The Go overlay adds the same benchmark
and upstream preview tests to both trees. The build uses the same flags and
embedded version for both executables.

```sh
	evidence=$(pwd)/doc/validation/upstream-4ed1e6e8
	work=$(mktemp -d)
	start=d81e21065ab6953ab13d7f59a5a5d9f354dc4f2d
	upstream=4ed1e6e8ce1d92845c2639cd7a6c7d8246f46238
	git worktree add --detach "$work/baseline" "$start"
	git worktree add --detach "$work/candidate" "$start"
	git -C "$work/candidate" merge --no-ff --no-commit "$upstream"
	cp "$evidence/preview-render_test.go.txt" "$work/preview-render_test.go"

	for revision in baseline candidate; do
	  tree="$work/$revision"
	  printf '{"Replace":{"%s/src/validation_preview_bench_test.go":"%s/preview-render_test.go","%s/src/terminal_test.go":"%s/candidate/src/terminal_test.go"}}\n' \
	    "$tree" "$work" "$tree" "$work" > "$work/$revision-overlay.json"
	  (cd "$tree" && go test -c -overlay "$work/$revision-overlay.json" -o "$work/$revision.test" ./src)
	  make -C "$tree" install FZF_VERSION=0.75.0 FZF_REVISION=preview-validation
	done

	node "$evidence/popup-check.js" "$work"
	node "$evidence/measure-preview.js" "$work" 18 8 1000
	node "$evidence/measure-preview.js" "$work" 18 8 10000 \
	  '^BenchmarkPreviewRenderArea$/^(SixelPopup|ITermNative|ITermPopup)$' preview-recheck-images
	redraw='^BenchmarkPreviewRenderArea$/^(PlainHeader|KittyNative|SixelNative|MixedKnownHeight)$/^(Repeat|Replace)$'
	node "$evidence/measure-preview.js" "$work" 18 6 2500 "$redraw" preview-recheck-redraw
	node "$evidence/measure-preview.js" "$work" 19 8 1500 "$redraw" preview-recheck-cpu19
	node "$evidence/summarize-preview.js" "$work/preview-bench.jsonl"
	for result in "$work"/preview-recheck-*.jsonl; do
	  node "$evidence/summarize-preview.js" "$result"
	done
```

The [benchmark archive](benchmarks.tar.gz) contains all samples and summaries,
plus the interrupted calibration. Samples include the commands, CPU controls,
test and fzf binary hashes, fixture hashes, and source tree hashes.
The [check logs](checks.tar.gz) include unit output, the popup capture, and
the integration and tagged-test results.
