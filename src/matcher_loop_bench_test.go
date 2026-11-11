package fzf

import (
	"fmt"
	"testing"
)

func BenchmarkMatcherLoop(b *testing.B) {
	original := sortCriteria
	b.Cleanup(func() { sortCriteria = original })
	for _, workers := range []int{1, 4} {
		for _, size := range []int{64, 8000, 64000} {
			for _, mode := range []string{"Cached", "StreamFinal", "ScoreRefresh", "NoFrecency"} {
				b.Run(fmt.Sprintf("%s/Items=%d/Workers=%d", mode, size, workers), func(b *testing.B) {
					sortCriteria = []criterion{byFrecency, byScore, byLength}
					matcher, request, db := prepareFrecencyMatcherBenchmarkData(size, true, workers)
					if mode == "NoFrecency" {
						sortCriteria = []criterion{byScore, byLength}
						request.pattern.frecencyDB = nil
					}
					request.final = true
					results := startMatcherLoop(b, matcher)
					for range 3 {
						matcher.reqBox.Set(reqRetry, request)
						<-results
					}
					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if mode == "StreamFinal" {
							request.final = i%2 == 0
						}
						if mode == "ScoreRefresh" {
							db.invalidateScoreGeneration()
						}
						matcher.reqBox.Set(reqRetry, request)
						result := <-results
						benchmarkFrecencyMatchCountSink = result.merger.Length()
					}
				})
			}
		}
	}
}
