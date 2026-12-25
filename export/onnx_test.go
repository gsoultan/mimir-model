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
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	mim "github.com/gsoultan/mimir-model"
)

// runONNX runs models with ONNX Runtime and checks their outputs: files are
// pairs of a model and its expected.json. It skips the test when Python, NumPy or ONNX Runtime is
// missing.
func runONNX(t *testing.T, files ...string) {
	t.Helper()
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is not installed")
	}
	// Any failure here (no NumPy or ONNX Runtime, or a python3 that is
	// only an installer stub) means there is nothing to run the model.
	if out, err := exec.Command(py, "-I", "-c", "import numpy, onnxruntime").CombinedOutput(); err != nil {
		t.Skipf("ONNX Runtime is not available: %s", bytes.TrimSpace(out))
	}
	out, err := exec.Command(py, append([]string{"-I", "testdata/run_onnx.py"}, files...)...).CombinedOutput()
	var ee *exec.ExitError
	if errors.As(err, &ee) && ee.ExitCode() == 3 {
		t.Skipf("ONNX Runtime is not installed: %s", out)
	}
	if err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	t.Logf("%s", bytes.TrimSpace(out))
}

func exportONNX(t *testing.T, f *mim.File) string {
	t.Helper()
	var buf bytes.Buffer
	n, err := ONNX(&buf, f)
	if err != nil {
		t.Fatal(err)
	}
	if n != int64(buf.Len()) {
		t.Fatalf("wrote %d bytes, reported %d", buf.Len(), n)
	}
	path := filepath.Join(t.TempDir(), "model.onnx")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestONNXTinyCNN exports the CNN the ONNX importer converted, whose graph
// holds conv2d, linear, matmul and softmax calls and the pad, reduce,
// permute and arithmetic primitives of its pooling and batch norm, and
// runs it with ONNX Runtime against the outputs of the original model.
func TestONNXTinyCNN(t *testing.T) {
	f, err := mim.Open("../testdata/onnx/tiny-cnn.mim")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	runONNX(t, exportONNX(t, f), "../testdata/onnx/expected.json")
}
