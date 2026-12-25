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
	"os"
	"path/filepath"
	"testing"

	mim "github.com/gsoultan/mimir-model"
)

// BenchmarkImport times what rust/benches/import.rs does: describing a
// source, and then converting it to a file in memory too.
func BenchmarkImport(b *testing.B) {
	read := func(parts ...string) []byte {
		data, err := os.ReadFile(filepath.Join(append([]string{"..", "testdata"}, parts...)...))
		if err != nil {
			b.Fatal(err)
		}
		return data
	}
	llama := read("llama", "tiny-q4km.gguf")
	whisper := read("import", "hf-whisper", "model.safetensors")
	files := HFFiles{
		Config:           read("import", "hf-whisper", "config.json"),
		GenerationConfig: read("import", "hf-whisper", "generation_config.json"),
		Tokenizer:        read("import", "hf-whisper", "tokenizer.json"),
	}
	cnn := read("onnx", "tiny-cnn.onnx")
	for _, c := range []struct {
		name   string
		source func() (*Source, error)
	}{
		{"llama", func() (*Source, error) {
			s, err := Parse(llama)
			if err == nil {
				_, err = BuildLlama(s, LlamaOptions{})
			}
			return s, err
		}},
		{"whisper", func() (*Source, error) {
			s, err := Parse(whisper)
			if err == nil {
				_, err = FromHuggingFace(s, files)
			}
			return s, err
		}},
		{"cnn", func() (*Source, error) { return ParseONNX(cnn) }},
	} {
		b.Run(c.name+"/describe", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := c.source(); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(c.name+"/convert", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				s, err := c.source()
				if err != nil {
					b.Fatal(err)
				}
				w := mim.NewWriter()
				if err := s.AddTo(w); err != nil {
					b.Fatal(err)
				}
				var out bytes.Buffer
				if _, err := w.WriteTo(&out); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
