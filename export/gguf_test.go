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

package export

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/importer"
)

// toMim imports src into a mim file.
func toMim(t *testing.T, src *importer.Source) *mim.File {
	t.Helper()
	w := mim.NewWriter()
	if err := src.AddTo(w); err != nil {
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
	return f
}

// TestGGUFRoundTrip imports each GGUF fixture, exports it again and checks
// that the export parses to the same tensors and metadata.
func TestGGUFRoundTrip(t *testing.T) {
	paths, _ := filepath.Glob("../testdata/*/*.gguf")
	if len(paths) == 0 {
		t.Fatal("no GGUF fixtures")
	}
	for _, path := range paths {
		t.Run(filepath.Base(filepath.Dir(path)), func(t *testing.T) {
			b, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			want, err := importer.ParseGGUF(b)
			if err != nil {
				t.Fatal(err)
			}
			f := toMim(t, want)
			var out bytes.Buffer
			n, err := GGUF(&out, f)
			if err != nil {
				t.Fatal(err)
			}
			if n != int64(out.Len()) || n%ggufAlignment != 0 {
				t.Fatalf("wrote %d bytes, reported %d", out.Len(), n)
			}
			got, err := importer.ParseGGUF(out.Bytes())
			if err != nil {
				t.Fatal(err)
			}
			if len(got.Tensors) != len(want.Tensors) {
				t.Fatalf("%d tensors, want %d", len(got.Tensors), len(want.Tensors))
			}
			byName := map[string]importer.Tensor{}
			for _, x := range want.Tensors {
				byName[x.Name] = x
			}
			for _, g := range got.Tensors {
				w := byName[g.Name]
				if g.DType != w.DType || !reflect.DeepEqual(g.Shape, w.Shape) || !bytes.Equal(g.Data, w.Data) {
					t.Fatalf("tensor %q: %s%v, want %s%v (data equal %v)", g.Name, g.DType, g.Shape, w.DType, w.Shape, bytes.Equal(g.Data, w.Data))
				}
			}
			for k, v := range want.Metadata {
				if strings.HasPrefix(k, "import.") || k == "general.alignment" {
					continue
				}
				if !reflect.DeepEqual(got.Metadata[k], v) {
					t.Fatalf("metadata %q: %#v, want %#v", k, got.Metadata[k], v)
				}
			}
			for k := range got.Metadata {
				if _, ok := want.Metadata[k]; !ok && !strings.HasPrefix(k, "import.") {
					t.Fatalf("extra metadata %q", k)
				}
			}
		})
	}
}

// TestGGUFLeavesTheGraphOut exports files that carry a graph, as the ones
// mimir-server stores do. The graph's own constants once came along, and
// llama.cpp refuses a file with a tensor it doesn't know.
func TestGGUFLeavesTheGraphOut(t *testing.T) {
	for _, family := range []string{"llama", "qwen2"} {
		for _, slots := range []int{0, 2} {
			paths, _ := filepath.Glob("../testdata/" + family + "/*.gguf")
			if len(paths) == 0 {
				t.Fatalf("no %s fixture", family)
			}
			b, err := os.ReadFile(paths[0])
			if err != nil {
				t.Fatal(err)
			}
			want, err := importer.ParseGGUF(b)
			if err != nil {
				t.Fatal(err)
			}
			src, err := importer.ParseGGUF(b)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := importer.BuildLlama(src, importer.LlamaOptions{Context: 32, Slots: slots}); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			if _, err := GGUF(&out, toMim(t, src)); err != nil {
				t.Fatal(err)
			}
			got, err := importer.ParseGGUF(out.Bytes())
			if err != nil {
				t.Fatal(err)
			}
			if len(got.Tensors) != len(want.Tensors) {
				t.Errorf("%s, %d slots: %d tensors, want %d", family, slots, len(got.Tensors), len(want.Tensors))
			}
			for k := range got.Metadata {
				if strings.HasPrefix(k, "mim.") {
					t.Errorf("%s, %d slots: exported %q", family, slots, k)
				}
			}
		}
	}
}

func TestGGUFRejects(t *testing.T) {
	w := mim.NewWriter()
	if err := w.AddTensor("mask", mim.Bool, []uint64{4}, make([]byte, 4)); err != nil {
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
	if _, err := GGUF(&bytes.Buffer{}, f); err == nil || !strings.Contains(err.Error(), "no type for") {
		t.Fatalf("got %v", err)
	}
}

// BenchmarkExport times what rust/benches/import.rs does.
func BenchmarkExport(b *testing.B) {
	read := func(name string) []byte {
		data, err := os.ReadFile(filepath.Join("..", "testdata", filepath.FromSlash(name)))
		if err != nil {
			b.Fatal(err)
		}
		return data
	}
	src, err := importer.ParseGGUF(read("llama/tiny-q4km.gguf"))
	if err != nil {
		b.Fatal(err)
	}
	w := mim.NewWriter()
	if err := src.AddTo(w); err != nil {
		b.Fatal(err)
	}
	var llama bytes.Buffer
	if _, err := w.WriteTo(&llama); err != nil {
		b.Fatal(err)
	}
	for _, c := range []struct {
		name  string
		file  []byte
		write func(io.Writer, *mim.File) (int64, error)
	}{{"gguf", llama.Bytes(), GGUF}, {"onnx", read("onnx/tiny-cnn.mim"), ONNX}} {
		f, err := mim.Parse(c.file)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				var out bytes.Buffer
				if _, err := c.write(&out, f); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
