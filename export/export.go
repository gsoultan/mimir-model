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

// Package export writes a mim file as GGUF or ONNX, so a model kept as mim
// can still be run by llama.cpp, Ollama, ONNX Runtime and the other tools
// built on those formats.
//
// GGUF holds weights and metadata only. It suits language models whose
// tensors and keys already follow llama.cpp's names: files imported from
// GGUF, and the Hugging Face language models the importer converts. Every
// block dtype is written byte for byte (both formats share the layout), so
// a GGUF export never re-quantizes.
//
// ONNX holds a graph. The graph is written op for op: each primitive
// becomes its ONNX operator and each standard-library composite the
// operator, or the few operators, that compute it. Graphs with state
// (variables, as in a language model's key-value cache), loops or
// conditionals have no ONNX form here and are refused; export those
// models to GGUF.
package export

import (
	"bufio"
	"io"
)

// countingWriter counts the bytes written through a bufio.Writer.
type countingWriter struct {
	w *bufio.Writer
	n int64
}

func newWriter(w io.Writer) *countingWriter { return &countingWriter{w: bufio.NewWriterSize(w, 1<<20)} }

func (c *countingWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += int64(n)
	return n, err
}

func (c *countingWriter) zeros(n int64) error {
	var z [64]byte
	for n > 0 {
		k := min(n, int64(len(z)))
		if _, err := c.Write(z[:k]); err != nil {
			return err
		}
		n -= k
	}
	return nil
}
