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
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/gsoultan/mimir-model/importer"
)

func TestExport(t *testing.T) {
	dir := t.TempDir()
	var log bytes.Buffer
	onnx := filepath.Join(dir, "cnn.onnx")
	if err := run(&log, "", onnx, []string{"../../testdata/onnx/tiny-cnn.mim"}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(onnx)
	if err != nil || len(b) == 0 {
		t.Fatalf("%d bytes, %v", len(b), err)
	}
	// The GGUF form of the CNN holds its weights.
	gguf := filepath.Join(dir, "cnn.bin")
	if err := run(&log, "gguf", gguf, []string{"../../testdata/onnx/tiny-cnn.mim"}); err != nil {
		t.Fatal(err)
	}
	b, err = os.ReadFile(gguf)
	if err != nil {
		t.Fatal(err)
	}
	src, err := importer.ParseGGUF(b)
	if err != nil {
		t.Fatal(err)
	}
	if len(src.Tensors) != 16 {
		t.Fatalf("%d tensors", len(src.Tensors))
	}
	var u usageError
	if err := run(&log, "", filepath.Join(dir, "x.txt"), []string{"m.mim"}); !errors.As(err, &u) {
		t.Fatalf("unknown extension: %v", err)
	}
	if err := run(&log, "", "", []string{"m.mim"}); !errors.As(err, &u) {
		t.Fatalf("no output: %v", err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 2 {
		t.Fatalf("left %d files behind", len(entries))
	}
}
