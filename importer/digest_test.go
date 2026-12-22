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

package importer

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/interp"
	"github.com/gsoultan/mimir-model/ref"
)

// digestFamilies are the GGUF models of testdata, by architecture.
var digestFamilies = []string{"llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"}

func familyPath(arch string) string { return filepath.Join(arch, "tiny-q4km.gguf") }

// importDigest is the digest of the file s converts to, or "error".
func importDigest(s *Source, err error) string {
	if err != nil {
		return "error"
	}
	w := mim.NewWriter()
	if err := s.AddTo(w); err != nil {
		return "error"
	}
	var out bytes.Buffer
	if _, err := w.WriteTo(&out); err != nil {
		return "error"
	}
	return fmt.Sprintf("%x", sha256.Sum256(out.Bytes()))
}

// checkDigests compares lines with a file of testdata, or writes it when
// MIM_UPDATE is set. The Rust reader's tests make the same lines.
func checkDigests(t *testing.T, path, lines string) {
	t.Helper()
	path = filepath.Join("..", "testdata", path)
	if os.Getenv("MIM_UPDATE") != "" {
		if err := os.WriteFile(path, []byte(lines), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	got, all := strings.Split(lines, "\n"), strings.Split(string(want), "\n")
	for i := range max(len(got), len(all)) {
		if i >= len(got) || i >= len(all) || got[i] != all[i] {
			t.Fatalf("%s: line %d differs", path, i+1)
		}
	}
}

// damage changes 1 to 3 bytes of b, or cuts it short.
func damage(r *uint64, b []byte) []byte {
	next := func(n int) int {
		*r ^= *r << 13
		*r ^= *r >> 7
		*r ^= *r << 17
		return int(*r >> 20 % uint64(n))
	}
	b = bytes.Clone(b)
	if next(16) == 0 {
		return b[:next(len(b))]
	}
	for range 1 + next(3) {
		i := next(len(b))
		switch next(3) {
		case 0:
			b[i] = byte(next(256))
		case 1:
			b[i] ^= 1 << next(8)
		case 2:
			b[i] = b[next(len(b))]
		}
	}
	return b
}

// strictHeader reports whether the header of a safetensors file that Parse
// takes is one that the Rust reader takes too: encoding/json also allows
// strings that are not UTF-8, keys in another case and text after the
// header, and Parse allows a tensor without a shape.
func strictHeader(b []byte) bool {
	head := b[8 : 8+binary.LittleEndian.Uint64(b)]
	var all map[string]map[string]any
	if !utf8.Valid(head) || !json.Valid(head) || json.Unmarshal(head, &all) != nil {
		return false
	}
	for name, t := range all {
		if name != "__metadata__" && (t["dtype"] == nil || t["shape"] == nil || t["data_offsets"] == nil) {
			return false
		}
	}
	return true
}

// TestImportDigests keeps the files that sources convert to, with many
// variants of their graphs, and what becomes of damaged sources.
func TestImportDigests(t *testing.T) {
	var out strings.Builder
	read := func(path string) []byte {
		b, err := os.ReadFile(filepath.Join("..", "testdata", path))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	for _, path := range []string{"import/tiny.gguf", "import/tiny.safetensors"} {
		b := read(path)
		fmt.Fprintf(&out, "%s %s\n", path, importDigest(Parse(b)))
		r := uint64(0x9e3779b97f4a7c15)
		for i := range 40 {
			h := sha256.New()
			for range 100 {
				b := damage(&r, b)
				s, err := Parse(b)
				if err == nil && s.Format == "safetensors" && !strictHeader(b) {
					err = errors.New("lenient")
				}
				h.Write([]byte(importDigest(s, err)))
			}
			fmt.Fprintf(&out, "%s damaged %d %x\n", path, i, h.Sum(nil))
		}
	}
	for _, arch := range digestFamilies {
		b := read(familyPath(arch))
		for _, v := range []struct {
			name string
			o    LlamaOptions
			edit func(s *Source)
		}{
			{name: "default"},
			{name: "context-9", o: LlamaOptions{Context: 9}},
			{name: "context-70000", o: LlamaOptions{Context: 70000}},
			{name: "a8", o: LlamaOptions{A8: true, Context: 32}},
			{name: "f16", o: LlamaOptions{Cache: mim.F16, Context: 32}},
			{name: "slots", o: LlamaOptions{A8: true, Cache: mim.F16, Context: 32, Slots: 3}},
			{name: "linear", o: LlamaOptions{Context: 32}, edit: func(s *Source) {
				s.Metadata[arch+".rope.scaling.type"] = "linear"
				s.Metadata[arch+".rope.scaling.factor"] = 2.5
				s.Metadata[arch+".rope.scaling.attn_factor"] = 1.25
			}},
			{name: "zero-f16", o: LlamaOptions{A8: true, Context: 32}, edit: func(s *Source) {
				for i := range s.Tensors {
					t := &s.Tensors[i]
					if strings.HasPrefix(t.Name, "rope_") {
						continue
					}
					n, _ := mim.ByteSize(mim.F16, t.Shape)
					t.DType, t.Data = mim.F16, make([]byte, n)
				}
			}},
			{name: "tied-window", o: LlamaOptions{Context: 32}, edit: func(s *Source) {
				var keep []Tensor
				for _, t := range s.Tensors {
					if t.Name != "output.weight" {
						keep = append(keep, t)
					}
				}
				s.Tensors = keep
				s.Metadata[arch+".attention.sliding_window"] = int64(5)
				s.Metadata[arch+".attention.sliding_window_pattern"] = uint64(3)
				s.Metadata[arch+".rope.freq_base_swa"] = 1234.5
				s.Metadata[arch+".final_logit_softcapping"] = int64(30)
			}},
			{name: "no-rope-scaling", edit: func(s *Source) {
				s.Metadata[arch+".rope.scaling.type"] = "none"
				s.Metadata[arch+".rope.scaling.original_context_length"] = int64(1 << 30)
			}},
		} {
			s, err := ParseGGUF(b)
			if err != nil {
				t.Fatal(err)
			}
			if v.edit != nil {
				v.edit(s)
			}
			_, err = BuildLlama(s, v.o)
			fmt.Fprintf(&out, "%s %s %s\n", arch, v.name, importDigest(s, err))
		}
	}
	checkDigests(t, "import/digests.txt", out.String())
}

// TestHuggingFaceDigests keeps the files that the checkpoints of
// testdata/import/huggingface.json convert to: side files as text, or null
// for none, over those of dir, and tensors as name, dtype and shape, filled
// with a pattern.
func TestHuggingFaceDigests(t *testing.T) {
	var cases []struct {
		Name    string
		Dir     string
		Files   map[string]*string
		Tensors [][3]any
	}
	b, err := os.ReadFile(filepath.Join("..", "testdata", "import", "huggingface.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	for _, c := range cases {
		src := &Source{Format: "safetensors", Metadata: mim.Metadata{}}
		var f HFFiles
		if c.Dir != "" {
			src, f = hfCheckpoint(t, c.Dir)
		}
		for _, x := range c.Tensors {
			tt := Tensor{Name: x[0].(string), DType: safetensorsTypes[x[1].(string)]}
			for _, d := range x[2].([]any) {
				tt.Shape = append(tt.Shape, uint64(d.(float64)))
			}
			n, _ := mim.ByteSize(tt.DType, tt.Shape)
			tt.Data = make([]byte, n)
			for i := range tt.Data {
				tt.Data[i] = byte((i*37 + 13) % 120)
			}
			src.Tensors = append(src.Tensors, tt)
		}
		for name, dst := range map[string]*[]byte{
			"config": &f.Config, "tokenizer": &f.Tokenizer, "tokenizer_config": &f.TokenizerConfig,
			"generation_config": &f.GenerationConfig, "preprocessor": &f.Preprocessor,
			"sentence_transformers": &f.SentenceTransformers, "pooling": &f.Pooling,
		} {
			if text, ok := c.Files[name]; ok {
				*dst = nil
				if text != nil {
					*dst = []byte(*text)
				}
			}
		}
		arch, err := FromHuggingFace(src, f)
		if err == nil && slices.Contains(LlamaArchitectures, arch) {
			_, err = BuildLlama(src, LlamaOptions{Context: 32})
		}
		if err != nil {
			t.Logf("%s: %v", c.Name, err)
		}
		fmt.Fprintf(&out, "%s: %s\n", c.Name, importDigest(src, err))
	}
	checkDigests(t, "import/huggingface.txt", out.String())
}

// TestONNXDigests keeps the files that the models of testdata/onnx/cases.json
// convert to, and those that damage to them leaves. The models run as
// onnxruntime runs them, but for those without an output, which are refused.
func TestONNXDigests(t *testing.T) {
	var cases []struct {
		Name          string
		Model         []byte
		Input, Output *onnxArray
	}
	b, err := os.ReadFile(filepath.Join(onnxDir(), "cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	r := uint64(0x9e3779b97f4a7c15)
	for _, c := range cases {
		s, err := ParseONNX(c.Model)
		if (err == nil) != (c.Output != nil) {
			t.Errorf("%s: %v", c.Name, err)
		}
		if err == nil {
			runONNX(t, c.Name, s, c.Input, c.Output)
		}
		h := sha256.New()
		for range 100 {
			s, err := ParseONNX(damage(&r, c.Model))
			h.Write([]byte(importDigest(s, err)))
		}
		fmt.Fprintf(&out, "%s: %s, damaged %x\n", c.Name, importDigest(s, err), h.Sum(nil))
	}
	checkDigests(t, "onnx/cases.txt", out.String())
}

// runONNX checks what the graph of s computes from x.
func runONNX(t *testing.T, name string, s *Source, x, y *onnxArray) {
	t.Helper()
	w := mim.NewWriter()
	if err := s.AddTo(w); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if _, err := w.WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	f, err := mim.Parse(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	p, err := interp.Load(f)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	outs, err := p.NewSession().Run(map[string]*ref.Tensor{"x": x.tensor(t)})
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	got, want := outs["y"], y.tensor(t)
	if got == nil || !sameDims(got.Shape, want.Shape) {
		t.Fatalf("%s: the output is %v, want %v", name, got, want.Shape)
	}
	for i := 0; i < want.NumElems(); i++ {
		a := math.Float32frombits(binary.LittleEndian.Uint32(got.Data[4*i:]))
		b := math.Float32frombits(binary.LittleEndian.Uint32(want.Data[4*i:]))
		if d := math.Abs(float64(a - b)); !(d <= 1e-5*max(1, math.Abs(float64(b)))) {
			t.Fatalf("%s: element %d is %g, onnxruntime has %g", name, i, a, b)
		}
	}
}
