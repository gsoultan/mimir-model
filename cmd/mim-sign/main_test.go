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
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
)

func TestSignAndVerify(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m.mim")
	w := mim.NewWriter()
	if err := w.AddTensor("a", mim.F32, []uint64{2}, make([]byte, 8)); err != nil {
		t.Fatal(err)
	}
	if err := w.WriteFile(model); err != nil {
		t.Fatal(err)
	}
	name := filepath.Join(dir, "team")
	var out bytes.Buffer
	ok := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatalf("%v\n%s", err, out.String())
		}
	}
	ok(run(&out, name, "", "", "", false, "", nil))
	// Windows has no Unix permission bits: only check the file exists there.
	if st, err := os.Stat(name + ".key"); err != nil || runtime.GOOS != "windows" && st.Mode().Perm() != 0o600 {
		t.Fatalf("private key file: %v %v", st, err)
	}
	if err := run(&out, name, "", "", "", false, "", nil); err == nil {
		t.Error("-keygen overwrote an existing key")
	}
	if err := run(&out, "", "", "", "", true, "", []string{model}); mim.CodeOf(err) != mim.CodeUnsigned {
		t.Errorf("verify unsigned: %v", err)
	}
	signed := filepath.Join(dir, "s.mim")
	ok(run(&out, "", name+".key", "Team A", signed, false, "", []string{model}))
	out.Reset()
	ok(run(&out, "", "", "", "", true, name+".pub", []string{signed}))
	if !strings.Contains(out.String(), "signature ok") || !strings.Contains(out.String(), `"Team A"`) {
		t.Errorf("output %q", out.String())
	}
	other := filepath.Join(dir, "other")
	ok(run(&out, other, "", "", "", false, "", nil))
	if err := run(&out, "", "", "", "", true, other+".pub", []string{signed}); mim.CodeOf(err) != mim.CodeUntrustedSignature {
		t.Errorf("verify with another key: %v", err)
	}
}
