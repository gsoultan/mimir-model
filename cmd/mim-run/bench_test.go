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
	"testing"
)

// BenchmarkDecodeStep times one generated token of the llama fixture, the
// loop mim-run spends its time in once the prompt is read: one token in,
// the logits out. The session is reset whenever the context fills.
func BenchmarkDecodeStep(b *testing.B) {
	e := loadExpected(b, "llama")
	m, err := load(importFixture(b, e), false)
	if err != nil {
		b.Fatal(err)
	}
	defer m.f.Close()
	s := m.prog.NewSession()
	ids := e.PromptIDs
	if _, err := step(s, ids, 0); err != nil {
		b.Fatal(err)
	}
	pos := len(ids)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if pos >= m.context {
			b.StopTimer()
			s = m.prog.NewSession()
			if _, err := step(s, ids, 0); err != nil {
				b.Fatal(err)
			}
			pos = len(ids)
			b.StartTimer()
		}
		if _, err := step(s, []int32{1}, pos); err != nil {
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
