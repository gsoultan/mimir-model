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

package interp

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/ref"
)

// BenchmarkTinyCNN runs testdata/onnx/tiny-cnn.mim, about 170 ops on
// tensors of a few thousand elements, where the interpreter's cost per op
// is most of the time.
func BenchmarkTinyCNN(b *testing.B) {
	f, err := mim.Open(filepath.Join("..", "testdata", "onnx", "tiny-cnn.mim"))
	if err != nil {
		b.Fatal(err)
	}
	p, err := Load(f)
	if err != nil {
		b.Fatal(err)
	}
	p.FastPaths = true
	for _, batch := range []int{1, 8} {
		b.Run(fmt.Sprintf("batch%d", batch), func(b *testing.B) {
			x := make([]float32, batch*3*16*16)
			for i := range x {
				x[i] = float32(i%13)/13 - 0.5
			}
			in := map[string]*ref.Tensor{"x": f32t([]int{batch, 3, 16, 16}, x...)}
			s := p.NewSession()
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				if _, err := s.Run(in); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkModels runs the PyTorch exports of testdata, on the canonical
// bodies and on the fast paths. The Rust side is rust/benches/interp.rs.
func BenchmarkModels(b *testing.B) {
	for _, name := range []string{"tiny-cnn", "tiny-gpt", "tiny-llama", "tiny-llama-kv", "audio"} {
		f, err := mim.Open(filepath.Join("..", "testdata", "pytorch", name+".mim"))
		if err != nil {
			b.Fatal(err)
		}
		for _, fast := range []bool{false, true} {
			p, err := Load(f)
			if err != nil {
				b.Fatal(err)
			}
			p.FastPaths = fast
			in := map[string]*ref.Tensor{}
			for _, id := range p.g.Subgraphs[0].Inputs {
				in[p.g.Values[id].Name] = benchInput(b, p.g.Values[id])
			}
			s := p.NewSession()
			b.Run(fmt.Sprintf("%s/fast=%v", name, fast), func(b *testing.B) {
				b.ReportAllocs()
				for range b.N {
					if _, err := s.Run(in); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
		f.Close()
	}
}

// BenchmarkGenerate runs the language model in the file MIM_MODEL names,
// which rust/benches/generate.rs writes: a prompt of 32 tokens, and one
// token after that.
func BenchmarkGenerate(b *testing.B) {
	path := os.Getenv("MIM_MODEL")
	if path == "" {
		b.Skip("no MIM_MODEL")
	}
	f, err := mim.Open(path)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	p, err := Load(f)
	if err != nil {
		b.Fatal(err)
	}
	p.FastPaths = true
	for _, n := range []int{32, 1} {
		b.Run(fmt.Sprintf("tokens=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			s, pos := p.NewSession(), 0
			run := func(n int) {
				ids, _ := ref.New(mim.I32, []int{1, n})
				at, _ := ref.New(mim.I64, []int{1, n})
				for i := range n {
					ids.SetBits(i, uint64(i*7%1000))
					at.SetBits(i, uint64(pos%480+i))
				}
				pos += n
				if _, err := s.Run(map[string]*ref.Tensor{"tokens": ids, "positions": at}); err != nil {
					b.Fatal(err)
				}
			}
			run(32)
			run(n)
			b.ResetTimer()
			for range b.N {
				run(n)
			}
		})
	}
}

// benchInput is an input of the declared shape, 4 for a symbolic size:
// integers are zero.
func benchInput(b *testing.B, v mim.Value) *ref.Tensor {
	shape := make([]int, len(v.Shape))
	for i, d := range v.Shape {
		if shape[i] = int(d); d < 0 {
			shape[i] = 4
		}
	}
	x, err := ref.New(v.DType, shape)
	if err != nil {
		b.Fatal(err)
	}
	if v.DType == mim.F32 {
		for i := range x.NumElems() {
			x.SetBits(i, uint64(math.Float32bits(float32(i%13)/13-0.5)))
		}
	}
	return x
}

// TestRunsReuseBuffers runs tiny-cnn again and again, as a server does,
// and checks that each run's outputs are its own: reusing the buffers of
// dropped values must neither change a result the caller holds nor give
// a later run a different answer for the same input.
func TestRunsReuseBuffers(t *testing.T) {
	f, err := mim.Open(filepath.Join("..", "testdata", "onnx", "tiny-cnn.mim"))
	if err != nil {
		t.Fatal(err)
	}
	p, err := Load(f)
	if err != nil {
		t.Fatal(err)
	}
	p.FastPaths = true
	input := func(batch int, seed float32) map[string]*ref.Tensor {
		x := make([]float32, batch*3*16*16)
		for i := range x {
			x[i] = float32(i%11)/11*seed - 0.5
		}
		return map[string]*ref.Tensor{"x": f32t([]int{batch, 3, 16, 16}, x...)}
	}
	s := p.NewSession()
	var held []map[string]*ref.Tensor // every run's outputs, and their bytes when made
	var copies []map[string][]byte
	for i := range 6 {
		out, err := s.Run(input(1+i%3, float32(i+1)))
		if err != nil {
			t.Fatal(err)
		}
		c := map[string][]byte{}
		for k, v := range out {
			c[k] = append([]byte{}, v.Data...)
		}
		held, copies = append(held, out), append(copies, c)
	}
	for i := range held {
		for k, v := range held[i] {
			if string(v.Data) != string(copies[i][k]) {
				t.Fatalf("run %d output %s changed under a later run", i, k)
			}
		}
		again, err := p.NewSession().Run(input(1+i%3, float32(i+1)))
		if err != nil {
			t.Fatal(err)
		}
		for k, v := range again {
			if string(v.Data) != string(copies[i][k]) {
				t.Fatalf("run %d output %s differs when run again", i, k)
			}
		}
	}
}

// TestParallelOutput runs tiny-cnn on a batch large enough for its last
// steps to run on the workers, and checks the outputs against runs of
// eight images at a time, which run on the calling goroutine: an
// output's buffer is made once per run, before the workers start on it.
func TestParallelOutput(t *testing.T) {
	f, err := mim.Open(filepath.Join("..", "testdata", "onnx", "tiny-cnn.mim"))
	if err != nil {
		t.Fatal(err)
	}
	p, err := Load(f)
	if err != nil {
		t.Fatal(err)
	}
	p.FastPaths = true
	const batch, small = 128, 8
	x := make([]float32, batch*3*16*16)
	for i := range x {
		x[i] = float32(i%13)/13 - 0.5
	}
	var want []float32
	s := p.NewSession()
	for i := 0; i < batch; i += small {
		out, err := s.Run(map[string]*ref.Tensor{"x": f32t([]int{small, 3, 16, 16}, x[i*3*16*16:(i+small)*3*16*16]...)})
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, f32View(out["probs"])...)
	}
	in := map[string]*ref.Tensor{"x": f32t([]int{batch, 3, 16, 16}, x...)}
	s = p.NewSession()
	for run := range 3 {
		out, err := s.Run(in)
		if err != nil {
			t.Fatal(err)
		}
		got := f32View(out["probs"])
		if len(got) != len(want) {
			t.Fatalf("run %d: %d outputs, want %d", run, len(got), len(want))
		}
		for i := range want {
			if d := math.Abs(float64(got[i] - want[i])); !(d <= 1e-6) {
				t.Fatalf("run %d: probs[%d] = %g, in a batch of %d %g", run, i, got[i], small, want[i])
			}
		}
	}
}

// TestTinyCNNAllocs bounds the allocations of a planned run of tiny-cnn:
// the outputs the caller keeps and little else. Kernels that run on the
// calling goroutine must not allocate on every op.
func TestTinyCNNAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("the race detector makes sync.Pool drop buffers at random")
	}
	f, err := mim.Open(filepath.Join("..", "testdata", "onnx", "tiny-cnn.mim"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	p, err := Load(f)
	if err != nil {
		t.Fatal(err)
	}
	p.FastPaths = true
	in := map[string]*ref.Tensor{"x": f32t([]int{1, 3, 16, 16}, make([]float32, 3*16*16)...)}
	s := p.NewSession()
	if _, err := s.Run(in); err != nil { // compiles the plan
		t.Fatal(err)
	}
	if n := testing.AllocsPerRun(20, func() {
		if _, err := s.Run(in); err != nil {
			t.Fatal(err)
		}
	}); n > 16 {
		t.Fatalf("a run allocates %v times, want at most 16", n)
	}
}

// TestGatherUnaligned gathers 4-byte elements from and into byte slices
// that do not start on a 4-byte boundary, which the word-wise path must
// leave to the byte-wise one, and checks the result.
func TestGatherUnaligned(t *testing.T) {
	srcMem, dstMem := make([]byte, 4*8+1), make([]byte, 4*3+1)
	src, dst := srcMem[1:], dstMem[1:]
	for i := range src {
		src[i] = byte(i)
	}
	idx := []int32{7, 0, 3}
	gatherPieces(dst, src, idx, 4, 0, 1)
	for i, j := range idx {
		if got, want := dst[4*i:4*i+4], src[4*j:4*j+4]; string(got) != string(want) {
			t.Fatalf("element %d: %v, want %v", i, got, want)
		}
	}
}
