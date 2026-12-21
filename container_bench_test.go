// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

package mim

import (
	"os"
	"testing"
)

// The container benchmarks time the same operations as the Rust crate's
// rust/benches/container.rs, on the same file, so the two readers can be
// compared: go test -bench Container -run xxx .
func containerBenchFile(b *testing.B) (*File, []byte) {
	data, err := os.ReadFile("testdata/compat/0.2-0.1/tiny-llama.mim")
	if err != nil {
		b.Fatal(err)
	}
	f, err := Parse(data)
	if err != nil {
		b.Fatal(err)
	}
	return f, data
}

func BenchmarkContainerParse(b *testing.B) {
	_, data := containerBenchFile(b)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := Parse(data); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkContainerTensorLookup(b *testing.B) {
	f, _ := containerBenchFile(b)
	names := make([]string, f.NumTensors())
	for i := range names {
		names[i] = f.TensorAt(i).Name
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		for _, n := range names {
			if _, ok := f.Tensor(n); !ok {
				b.Fatal(n)
			}
		}
	}
}

func BenchmarkContainerTensorData(b *testing.B) {
	f, _ := containerBenchFile(b)
	b.ReportAllocs()
	b.ResetTimer()
	n := 0
	for range b.N {
		for i := 0; i < f.NumTensors(); i++ {
			n += len(f.TensorData(f.TensorAt(i)))
		}
	}
	_ = n
}

func BenchmarkContainerMetadata(b *testing.B) {
	f, _ := containerBenchFile(b)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := f.Metadata(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkContainerGraph(b *testing.B) {
	f, _ := containerBenchFile(b)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := f.Graph(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkContainerVerifyHashes(b *testing.B) {
	f, _ := containerBenchFile(b)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if err := f.VerifyHashes(); err != nil {
			b.Fatal(err)
		}
	}
}
