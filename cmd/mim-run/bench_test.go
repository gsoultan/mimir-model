// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0
//
// This file is part of mim, created and owned by Gembit Soultan Shirazi.
// It is licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License in the LICENSE file at the root
// of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

package main

import (
	"fmt"
	"testing"
)

// BenchmarkDecodeStep times one generated token of the llama fixture, the
// loop mim-run spends its time in once the prompt is read: one token in,
// the logits out, with the tensors reused as mim-run reuses them. The
// session is reset whenever the context fills.
func BenchmarkDecodeStep(b *testing.B) {
	e := loadExpected(b, "llama")
	m, err := load(importFixture(b, e), false)
	if err != nil {
		b.Fatal(err)
	}
	defer m.f.Close()
	r := &runner{s: m.prog.NewSession()}
	ids := e.PromptIDs
	if _, err := r.step(ids, 0); err != nil {
		b.Fatal(err)
	}
	pos := len(ids)
	one := []int32{1}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if pos >= m.context {
			b.StopTimer()
			r = &runner{s: m.prog.NewSession()}
			if _, err := r.step(ids, 0); err != nil {
				b.Fatal(err)
			}
			pos = len(ids)
			b.StartTimer()
		}
		if _, err := r.step(one, pos); err != nil {
			b.Fatal(err)
		}
		pos++
	}
}

// BenchmarkPrompt times reading the llama fixture's prompt in one pass.
func BenchmarkPrompt(b *testing.B) {
	e := loadExpected(b, "llama")
	m, err := load(importFixture(b, e), false)
	if err != nil {
		b.Fatal(err)
	}
	defer m.f.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		s := m.prog.NewSession()
		if _, err := step(s, e.PromptIDs, 0); err != nil {
			b.Fatal(err)
		}
	}
}

// TestDecodeAllocs checks that a generated token, run through a runner
// that reuses its tensors, allocates next to nothing: the interpreter
// takes its buffers, tensor headers and scratch space from memory it
// keeps from step to step.
func TestDecodeAllocs(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("imports a fixture, and the race detector makes pools drop what they keep")
	}
	e := loadExpected(t, "llama")
	m, err := load(importFixture(t, e), false)
	if err != nil {
		t.Fatal(err)
	}
	defer m.f.Close()
	r := &runner{s: m.prog.NewSession()}
	if _, err := r.step(e.PromptIDs, 0); err != nil {
		t.Fatal(err)
	}
	pos := len(e.PromptIDs)
	one := []int32{1}
	for range 2 { // warm up the arena at this shape
		if _, err := r.step(one, pos); err != nil {
			t.Fatal(err)
		}
		pos++
	}
	allocs := testing.AllocsPerRun(20, func() {
		if _, err := r.step(one, pos); err != nil {
			t.Fatal(err)
		}
		pos++
	})
	t.Logf("%.1f allocations per token", allocs)
	if allocs > 16 {
		t.Fatalf("%.1f allocations per generated token, want at most 16", allocs)
	}
}

// TestConcurrentSessions runs the oracle's greedy continuation in several
// sessions of one program at once, each step checked against the oracle,
// so that the arenas, pools and task structs the runs share or reuse are
// exercised together (run it with -race).
func TestConcurrentSessions(t *testing.T) {
	e := loadExpected(t, "llama")
	m, err := load(importFixture(t, e), false)
	if err != nil {
		t.Fatal(err)
	}
	defer m.f.Close()
	errs := make(chan error, 6)
	for range cap(errs) {
		go func() {
			errs <- func() error {
				r := &runner{s: m.prog.NewSession()}
				for round := 0; round < 3; round++ {
					logits, err := r.step(e.PromptIDs, 0)
					if err != nil {
						return err
					}
					pos := len(e.PromptIDs)
					for i, want := range e.Greedy {
						if got := argmax(logits); got != want {
							return fmt.Errorf("round %d step %d: picked %d, oracle picks %d", round, i, got, want)
						}
						if logits, err = r.step([]int32{want}, pos); err != nil {
							return err
						}
						pos++
					}
					r = &runner{s: m.prog.NewSession()}
				}
				return nil
			}()
		}()
	}
	for range cap(errs) {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
}
