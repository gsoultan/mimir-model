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
	"crypto/sha256"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
)

func TestInspectRuns(t *testing.T) {
	dir := t.TempDir()
	w := mim.NewWriter()
	if err := w.AddTensor("a", mim.F32, []uint64{2}, make([]byte, 8)); err != nil {
		t.Fatal(err)
	}
	mb, _ := mim.Metadata{mim.KeyName: "t"}.Encode()
	if err := w.AddSection(mim.SectionMetadata, false, mb); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "t.mim")
	if err := w.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := inspect(&out, path, true, false, true); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "hashes ok") || !strings.Contains(out.String(), "general.name = t") {
		t.Fatalf("unexpected output:\n%s", out.String())
	}
}

// TestInspectDigests inspects every file of testdata, with all flags.
// testdata/inspect.txt has the digests of the output, "path digest";
// rust/tests/inspect.rs checks the same of the Rust tool. MIM_UPDATE=1
// writes the list.
func TestInspectDigests(t *testing.T) {
	root := filepath.Join("..", "..", "testdata")
	list := filepath.Join(root, "inspect.txt")
	signed := filepath.Join(root, "signed.mim")
	update := os.Getenv("MIM_UPDATE") != ""
	if _, err := os.Stat(signed); update && err != nil {
		_, key, err := mim.GenerateSigningKey()
		if err != nil {
			t.Fatal(err)
		}
		if err := mim.SignFile(filepath.Join(root, "compat", "0.2-0.1", "graph.mim"), signed, key, "a \"test\" key"); err != nil {
			t.Fatal(err)
		}
	}
	var got strings.Builder
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || filepath.Ext(path) != ".mim" {
			return err
		}
		f, err := mim.Open(path)
		if err != nil {
			return err
		}
		_, metaErr := f.Metadata()
		_, graphErr := f.Graph()
		f.Close()
		var out bytes.Buffer
		if err := inspect(&out, path, path != signed, graphErr == nil, metaErr == nil); err != nil {
			return err
		}
		rel, err := filepath.Rel(root, path)
		sum := sha256.Sum256(out.Bytes())
		fmt.Fprintf(&got, "%s %x\n", filepath.ToSlash(rel), sum[:8])
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	if update {
		if err := os.WriteFile(list, []byte(got.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(list)
	if err != nil {
		t.Fatal(err)
	}
	if strings.ReplaceAll(string(want), "\r\n", "\n") != got.String() {
		t.Errorf("digests:\n%s\nwant:\n%s", got.String(), want)
	}
}
