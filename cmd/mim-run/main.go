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

// Command mim-run generates text with a language model stored as a mim
// file with a graph, such as one written by `mim-import -graph`.
//
//	mim-run -m tinyllama.mim -p "Once upon a time" [-n 64] [-temp 0] [-seed 1] [-ref] [-cpuprofile f]
//
// The prompt is tokenized with the tokenizer in the file's metadata and run
// through the graph in one step; each new token is then one step with the
// key-value cache held in the graph's variables. With -temp 0 (the
// default) the most likely token is chosen; otherwise tokens are sampled
// from the 40 most likely at the given temperature. -ref runs every
// standard-library composite through its canonical body on the reference
// kernels instead of the executor's fast paths: exact to the spec, and
// very slow. -m may also be an http(s):// or s3://bucket/key URL: the file
// is then read by range, its index first and then the tensors the graph
// uses, in parallel straight into memory, without downloading it to disk.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"runtime/pprof"
	"time"
	"unicode/utf8"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/interp"
	"github.com/gsoultan/mimir-model/ref"
	"github.com/gsoultan/mimir-model/remote"
	"github.com/gsoultan/mimir-model/tokenizer"
)

func main() {
	model := flag.String("m", "", "model file (.mim with a graph)")
	prompt := flag.String("p", "", "prompt")
	n := flag.Int("n", 64, "number of tokens to generate")
	temp := flag.Float64("temp", 0, "sampling temperature; 0 picks the most likely token")
	seed := flag.Int64("seed", 1, "random seed for sampling")
	useRef := flag.Bool("ref", false, "run composites through their canonical bodies (slow)")
	cpuProfile := flag.String("cpuprofile", "", "write a CPU profile to this file")
	flag.Parse()
	if *model == "" {
		fmt.Fprintln(os.Stderr, "usage: mim-run -m model.mim -p prompt [-n 64] [-temp 0] [-seed 1] [-ref]")
		os.Exit(2)
	}
	if *cpuProfile != "" {
		pf, err := os.Create(*cpuProfile)
		if err == nil {
			err = pprof.StartCPUProfile(pf)
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, "mim-run:", err)
			os.Exit(1)
		}
		defer pprof.StopCPUProfile()
	}
	cfg := config{prompt: *prompt, tokens: *n, temp: *temp, seed: *seed, ref: *useRef}
	if err := run(os.Stdout, os.Stderr, *model, cfg); err != nil {
		pprof.StopCPUProfile()
		fmt.Fprintln(os.Stderr, "mim-run:", err)
		os.Exit(1)
	}
}

type config struct {
	prompt string
	tokens int
	temp   float64
	seed   int64
	ref    bool
}

// model is a loaded language model.
type model struct {
	f       *mim.File
	prog    *interp.Program
	tok     tokenizer.Tokenizer
	context int
}

func load(path string, useRef bool) (*model, error) {
	if remote.IsURL(path) {
		// Read by range: the index first, then the graph's tensors in
		// parallel, straight into memory.
		rm, err := remote.OpenURL(context.Background(), path, remote.Options{})
		if err != nil {
			return nil, err
		}
		if err := rm.FetchGraph(context.Background()); err != nil {
			return nil, err
		}
		return newModel(rm.File, useRef)
	}
	f, err := mim.Open(path)
	if err != nil {
		return nil, err
	}
	m, err := newModel(f, useRef)
	if err != nil {
		f.Close()
		return nil, err
	}
	return m, nil
}

func newModel(f *mim.File, useRef bool) (*model, error) {
	md, err := f.Metadata()
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.New(md)
	if err != nil {
		return nil, err
	}
	p, err := interp.Load(f)
	if err != nil {
		return nil, err
	}
	p.FastPaths = !useRef
	g := p.Graph()
	main := g.Main()
	if len(main.Inputs) != 2 || len(main.Outputs) != 1 || g.Values[main.Inputs[0]].Name != "tokens" ||
		g.Values[main.Inputs[1]].Name != "positions" || len(g.SymDims) == 0 {
		return nil, fmt.Errorf("the graph does not have the tokens and positions inputs of a language model")
	}
	return &model{f: f, prog: p, tok: tok, context: int(g.SymDims[0].Bound)}, nil
}

// step runs ids at positions pos, pos+1, ... and returns the logits of the
// last one.
func step(s *interp.Session, ids []int32, pos int) ([]float32, error) {
	logits, err := forward(s, ids, pos)
	if err != nil {
		return nil, err
	}
	v := logits.Shape[2]
	return f32s(logits, (len(ids)-1)*v, v), nil
}

// stepAll runs ids at positions pos, pos+1, ... and returns the logits of
// every position, row after row.
func stepAll(s *interp.Session, ids []int32, pos int) ([]float32, error) {
	logits, err := forward(s, ids, pos)
	if err != nil {
		return nil, err
	}
	return f32s(logits, 0, logits.NumElems()), nil
}

// forward runs ids at positions pos, pos+1, ... and returns the logits, a
// float32 tensor of shape [1, len(ids), V].
func forward(s *interp.Session, ids []int32, pos int) (*ref.Tensor, error) {
	tokens, _ := ref.New(mim.I32, []int{1, len(ids)})
	positions, _ := ref.New(mim.I64, []int{1, len(ids)})
	for i, id := range ids {
		tokens.SetBits(i, uint64(uint32(id)))
		positions.SetBits(i, uint64(pos+i))
	}
	out, err := s.Run(map[string]*ref.Tensor{"tokens": tokens, "positions": positions})
	if err != nil {
		return nil, err
	}
	var logits *ref.Tensor
	for _, t := range out {
		logits = t
	}
	if logits.DType != mim.F32 || len(logits.Shape) != 3 || logits.Shape[1] != len(ids) {
		return nil, fmt.Errorf("logits are %s%v, want f32 [1, %d, V]", logits.DType, logits.Shape, len(ids))
	}
	return logits, nil
}

// A runner runs one session step by step, reusing its input and output
// tensors and its logits from step to step, so that generating a token
// allocates nothing.
type runner struct {
	s      *interp.Session
	in     [2]*ref.Tensor // tokens and positions
	out    [1]*ref.Tensor
	logits []float32
}

// step is the package's step, with the logits in r's buffer, which the
// next step overwrites.
func (r *runner) step(ids []int32, pos int) ([]float32, error) {
	n := len(ids)
	if r.in[0] == nil || r.in[0].Shape[1] != n {
		r.in[0], _ = ref.New(mim.I32, []int{1, n})
		r.in[1], _ = ref.New(mim.I64, []int{1, n})
	}
	for i, id := range ids {
		r.in[0].SetBits(i, uint64(uint32(id)))
		r.in[1].SetBits(i, uint64(pos+i))
	}
	if err := r.s.RunInto(context.Background(), r.in[:], r.out[:]); err != nil {
		return nil, err
	}
	logits := r.out[0]
	if logits.DType != mim.F32 || len(logits.Shape) != 3 || logits.Shape[1] != n {
		return nil, fmt.Errorf("logits are %s%v, want f32 [1, %d, V]", logits.DType, logits.Shape, n)
	}
	v := logits.Shape[2]
	if cap(r.logits) < v {
		r.logits = make([]float32, v)
	}
	r.logits = r.logits[:v]
	for j := range r.logits {
		r.logits[j] = math.Float32frombits(uint32(logits.Bits((n-1)*v + j)))
	}
	return r.logits, nil
}

// f32s returns n elements of the float32 tensor t from element i.
func f32s(t *ref.Tensor, i, n int) []float32 {
	v := make([]float32, n)
	for j := range v {
		v[j] = math.Float32frombits(uint32(t.Bits(i + j)))
	}
	return v
}

func argmax(v []float32) int32 {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return int32(best)
}

// sample draws from the topK most likely tokens at temperature temp.
func sample(v []float32, temp float64, topK int, rng *rand.Rand) int32 {
	var buf [64]int
	idx := topIndices(buf[:0], v, topK)
	if len(idx) == 0 {
		return 0
	}
	var sum float64
	for _, j := range idx {
		sum += math.Exp((float64(v[j]) - float64(v[idx[0]])) / temp)
	}
	r := rng.Float64() * sum
	for _, j := range idx {
		if r -= math.Exp((float64(v[j]) - float64(v[idx[0]])) / temp); r <= 0 {
			return int32(j)
		}
	}
	return int32(idx[len(idx)-1])
}

// topIndices appends to dst the indices of the k largest elements of v,
// largest first, a tie going to the lower index. It reads v once and
// keeps k candidates in order, rather than sorting all of v.
func topIndices(dst []int, v []float32, k int) []int {
	k = min(k, len(v))
	if k <= 0 {
		return dst
	}
	top := dst[len(dst):len(dst)]
	better := func(a, b int) bool { return v[a] > v[b] || v[a] == v[b] && a < b }
	for i := range v {
		if len(top) == k && !better(i, top[k-1]) {
			continue
		}
		if len(top) < k {
			top = append(top, i)
		}
		at := len(top) - 1
		for at > 0 && better(i, top[at-1]) {
			top[at] = top[at-1]
			at--
		}
		top[at] = i
	}
	return append(dst, top...)
}

// generate runs the prompt and up to n new tokens, calling emit with each
// new token. It stops early at the end-of-sequence token or a full cache.
func (m *model) generate(prompt string, n int, temp float64, seed int64, emit func(id int32)) (promptTokens int, promptTime, genTime time.Duration, err error) {
	ids := m.tok.Encode(prompt, true)
	if len(ids) == 0 {
		return 0, 0, 0, fmt.Errorf("empty prompt")
	}
	if len(ids) >= m.context {
		return 0, 0, 0, fmt.Errorf("the prompt has %d tokens; the context holds %d", len(ids), m.context)
	}
	r := &runner{s: m.prog.NewSession()}
	rng := rand.New(rand.NewSource(seed))
	start := time.Now()
	logits, err := r.step(ids, 0)
	if err != nil {
		return 0, 0, 0, err
	}
	promptTime = time.Since(start)
	start = time.Now()
	pos := len(ids)
	for i := 0; i < n; i++ {
		var next int32
		if temp <= 0 {
			next = argmax(logits)
		} else {
			next = sample(logits, temp, 40, rng)
		}
		if next == m.tok.EOS() {
			break
		}
		emit(next)
		if pos >= m.context || i == n-1 {
			break
		}
		if logits, err = r.step([]int32{next}, pos); err != nil {
			return 0, 0, 0, err
		}
		pos++
	}
	return len(ids), promptTime, time.Since(start), nil
}

func run(stdout, stderr io.Writer, path string, c config) error {
	start := time.Now()
	m, err := load(path, c.ref)
	if err != nil {
		return err
	}
	defer m.f.Close()
	loadTime := time.Since(start)

	fmt.Fprint(stdout, c.prompt)
	var pending []byte // bytes of a UTF-8 character split across tokens
	generated := 0
	np, pt, gt, err := m.generate(c.prompt, c.tokens, c.temp, c.seed, func(id int32) {
		generated++
		pending = append(pending, m.tok.Piece(id)...)
		n := 0
		for n < len(pending) {
			r, size := utf8.DecodeRune(pending[n:])
			if r == utf8.RuneError && !utf8.FullRune(pending[n:]) {
				break
			}
			n += size
		}
		stdout.Write(pending[:n])
		pending = pending[n:]
	})
	stdout.Write(pending)
	fmt.Fprintln(stdout)
	if err != nil {
		return err
	}
	rate := func(n int, d time.Duration) float64 {
		if d <= 0 {
			return 0
		}
		return float64(n) / d.Seconds()
	}
	fmt.Fprintf(stderr, "load %s; prompt %d tokens in %s (%.1f tok/s); generated %d tokens in %s (%.2f tok/s)\n",
		loadTime.Round(time.Millisecond), np, pt.Round(time.Millisecond), rate(np, pt),
		generated, gt.Round(time.Millisecond), rate(max(generated-1, 0), gt))
	return nil
}
