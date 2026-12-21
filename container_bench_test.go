// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

package mim

import (
	"fmt"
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

// benchState names 288 tensors as a 32-layer model does, for the training
// and adapter benchmarks. rust/benches/state.rs builds the same files.
func benchState() []string {
	var names []string
	for i := range 32 {
		for _, n := range []string{"attn_k", "attn_norm", "attn_output", "attn_q", "attn_v", "ffn_down", "ffn_gate", "ffn_norm", "ffn_up"} {
			names = append(names, fmt.Sprintf("blk.%d.%s.weight", i, n))
		}
	}
	return names
}

func BenchmarkStateTraining(b *testing.B) {
	w := NewWriter()
	tr := &Training{Optimizer: "adamw", Counters: []TrainCounter{{"step", 1}}, Hyper: []TrainHyper{{"lr", 0, 1e-4}}}
	for _, n := range benchState() {
		for _, s := range []string{"", "@m", "@v"} {
			must(b, w.AddTensor(n+s, F32, []uint64{1, 1}, make([]byte, 4)))
		}
		tr.Params = append(tr.Params, TrainParam{Tensor: n, States: []TrainState{{"m", n + "@m"}, {"v", n + "@v"}}})
	}
	sec, err := tr.Encode()
	must(b, err)
	must(b, w.AddSection(SectionTraining, false, sec))
	f, err := Parse(encode(b, w))
	must(b, err)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := f.Training(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkStateLoRA(b *testing.B) {
	w := NewWriter()
	for _, n := range benchState() {
		must(b, w.AddTensor(n+LoRASuffixA, F32, []uint64{1, 1}, make([]byte, 4)))
		must(b, w.AddTensor(n+LoRASuffixB, F32, []uint64{1, 1}, make([]byte, 4)))
	}
	md, err := LoRAMetadata(8, "").Encode()
	must(b, err)
	must(b, w.AddSection(SectionMetadata, false, md))
	f, err := Parse(encode(b, w))
	must(b, err)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := f.LoRA(); err != nil {
			b.Fatal(err)
		}
	}
}
