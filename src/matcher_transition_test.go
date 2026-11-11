package fzf

import (
	"fmt"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/junegunn/fzf/src/util"
)

func startMatcherLoop(tb testing.TB, matcher *Matcher) <-chan MatchResult {
	tb.Helper()
	results := make(chan MatchResult, 1)
	stopped := make(chan struct{})
	relayDone := make(chan struct{})
	loopDone := make(chan struct{})
	go func() {
		defer close(loopDone)
		matcher.Loop()
	}()
	go func() {
		defer close(relayDone)
		for {
			var result MatchResult
			var found, quit bool
			matcher.eventBox.Wait(func(events *util.Events) {
				if value, ok := (*events)[EvtSearchFin]; ok {
					if value == nil {
						quit = true
					} else {
						result, found = value.(MatchResult), true
					}
				}
				events.Clear()
			})
			if quit {
				return
			}
			if found {
				select {
				case results <- result:
				case <-stopped:
					return
				}
			}
		}
	}()
	tb.Cleanup(func() {
		close(stopped)
		matcher.Stop()
		<-loopDone
		matcher.eventBox.Set(EvtSearchFin, nil)
		<-relayDone
	})
	return results
}

func TestMatcherCachedResultPublication(t *testing.T) {
	original := sortCriteria
	sortCriteria = []criterion{byScore, byLength}
	t.Cleanup(func() { sortCriteria = original })
	for _, workers := range []int{1, 4} {
		t.Run(fmt.Sprintf("workers=%d", workers), func(t *testing.T) {
			matcher, request, _ := prepareFrecencyMatcherBenchmarkData(2500, false, workers)
			request.pattern.frecencyDB = nil
			results := startMatcherLoop(t, matcher)
			search := func(final bool) *Merger {
				t.Helper()
				request.final = final
				matcher.reqBox.Set(reqRetry, request)
				select {
				case result := <-results:
					if result.cancelled || result.merger == nil || result.final() != final {
						t.Fatalf("unexpected publication: %+v", result)
					}
					return result.merger
				case <-time.After(5 * time.Second):
					t.Fatal("matcher did not publish a result")
					return nil
				}
			}
			streaming := search(false)
			published := search(true)
			if streaming == published || streaming.final {
				t.Fatal("finalization changed the previously published streaming result")
			}
			if search(true) != published {
				t.Fatal("repeated final query did not reuse its cached merger")
			}
			stopReading, readerDone := make(chan struct{}), make(chan struct{})
			go func() {
				defer close(readerDone)
				for {
					select {
					case <-stopReading:
						return
					default:
						if !published.final {
							t.Error("published final state changed")
							return
						}
						runtime.Gosched()
					}
				}
			}()
			defer func() { close(stopReading); <-readerDone }()
			for range 100 {
				if search(true) != published {
					t.Fatal("cached merger was replaced")
				}
			}
			if search(false) == published || !published.final {
				t.Fatal("new streaming request changed an existing final result")
			}
		})
	}
}

func TestMatcherFrecencyTransitions(t *testing.T) {
	original := sortCriteria
	sortCriteria = []criterion{byFrecency, byScore, byLength}
	t.Cleanup(func() { sortCriteria = original })
	for _, workers := range []int{1, 4} {
		for _, size := range []int{3, 2500} {
			for _, suffix := range []string{"", "漢"} {
				t.Run(fmt.Sprintf("workers=%d/size=%d/suffix=%s", workers, size, suffix), func(t *testing.T) {
					matcher, request, db := prepareFrecencyMatcherBenchmarkData(size, suffix != "", workers)
					results := startMatcherLoop(t, matcher)
					first := request.chunks[0].items[0].AsString(false)
					second := request.chunks[0].items[1].AsString(false)
					pairQuery := "'" + first + " | '" + second
					search := func(query string, final bool) *Merger {
						t.Helper()
						request.pattern = buildPatternWith(matcher.cache, []rune(query))
						request.pattern.frecencyDB = db
						request.final = final
						matcher.reqBox.Set(reqRetry, request)
						select {
						case result := <-results:
							if result.final() != final || result.merger.Revision() != request.revision {
								t.Fatal("published wrong final state or input revision")
							}
							return result.merger
						case <-time.After(5 * time.Second):
							t.Fatal("matcher did not publish a result")
							return nil
						}
					}
					order := func(merger *Merger) []string {
						items := make([]string, merger.Length())
						for i := range items {
							items[i] = merger.Get(i).item.AsString(false)
						}
						return items
					}
					want := order(search("file", false))
					if len(want) != size || !slices.Equal(order(search("file", true)), want) || !slices.Equal(order(search("file", true)), want) {
						t.Fatal("streaming, final, and cached ordering differ")
					}
					db.Remove(first)
					db.Remove(second)
					db.Buff(second)
					if got := order(search(pairQuery, true)); !slices.Equal(got, []string{second, first}) {
						t.Fatalf("adjusted query order: %v", got)
					}
					if search("missing", true).Length() != 0 || search("FILE", true).Length() != 0 {
						t.Fatal("nonmatching or case-sensitive query matched")
					}
					cleared := search("", true)
					for i := range size {
						if cleared.Get(i).item.Index() != int32(i) {
							t.Fatal("clearing the query changed input order")
						}
					}
					generation := db.scoreGen.Load()
					db = NewFrecencyDB("", 3150, 30*24*time.Hour, 6*time.Hour, 0)
					db.Buff(first)
					for db.scoreGen.Load() < generation {
						db.invalidateScoreGeneration()
					}
					replacement := search(pairQuery, true)
					if got := order(replacement); !slices.Equal(got, []string{first, second}) {
						t.Fatalf("database replacement retained old ranking: %v", got)
					}
					request.revision.bumpMajor()
					if refreshed := search(pairQuery, true); refreshed == replacement || !slices.Equal(order(refreshed), []string{first, second}) {
						t.Fatal("input revision did not invalidate the cached merger")
					}
					db.Remove(first)
					db.Buff(second)
					if got := order(search(pairQuery, true)); !slices.Equal(got, []string{second, first}) {
						t.Fatalf("replacement database update retained stale ranking: %v", got)
					}
				})
			}
		}
	}
}

func TestMatcherCancelledScanPublishesReplacement(t *testing.T) {
	original := sortCriteria
	sortCriteria = []criterion{byScore, byLength}
	t.Cleanup(func() { sortCriteria = original })
	matcher, request, _ := prepareFrecencyMatcherBenchmarkData(2500, false, 4)
	request.pattern.frecencyDB = nil
	request.final = true
	results := startMatcherLoop(t, matcher)
	func() {
		matcher.scanMutex.Lock()
		defer matcher.scanMutex.Unlock()
		matcher.reqBox.Set(reqRetry, request)
		deadline := time.Now().Add(5 * time.Second)
		for matcher.reqBox.Peek(reqRetry) {
			if time.Now().After(deadline) {
				t.Fatal("matcher did not consume the initial request")
			}
			runtime.Gosched()
		}
		request.pattern = buildPatternWith(matcher.cache, []rune("missing"))
		matcher.reqBox.Set(reqReset, request)
	}()
	select {
	case result := <-results:
		if result.cancelled || !result.final() || result.merger.Length() != 0 {
			t.Fatalf("published cancelled search instead of replacement: %+v", result)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("matcher did not publish the replacement search")
	}
}
