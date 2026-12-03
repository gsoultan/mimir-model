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

// Command mim-export writes a mim file as GGUF or ONNX, for llama.cpp,
// Ollama, ONNX Runtime and the other tools built on those formats.
//
//	mim-export -o model.gguf model.mim
//	mim-export -o model.onnx model.mim
//	mim-export -format onnx -o model.bin model.mim
//
// The format follows the output's extension unless -format names it. GGUF
// holds the tensors and metadata, so it suits language models; ONNX holds
// the graph and the weights it reads, and refuses graphs with state, loops
// or composites ONNX has no form for (see package export). The input's
// hashes, and its signature when it is signed, are checked first.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/export"
)

func main() {
	format := flag.String("format", "", "gguf or onnx (default: from the output's extension)")
	out := flag.String("o", "", "output `file`")
	flag.Parse()
	if err := run(os.Stderr, *format, *out, flag.Args()); err != nil {
		fmt.Fprintln(os.Stderr, "mim-export:", err)
		var u usageError
		if errors.As(err, &u) {
			os.Exit(2)
		}
		os.Exit(1)
	}
}

type usageError string

func (u usageError) Error() string { return string(u) }

func run(log io.Writer, format, out string, args []string) error {
	if len(args) != 1 || out == "" {
		return usageError("usage: mim-export [-format gguf|onnx] -o out model.mim")
	}
	if format == "" {
		format = strings.TrimPrefix(strings.ToLower(filepath.Ext(out)), ".")
	}
	var write func(io.Writer, *mim.File) (int64, error)
	switch format {
	case "gguf":
		write = export.GGUF
	case "onnx":
		write = export.ONNX
	default:
		return usageError(fmt.Sprintf("unknown format %q: name it with -format gguf or -format onnx", format))
	}
	f, err := mim.Open(args[0])
	if err != nil {
		return err
	}
	defer f.Close()
	if err := f.VerifyHashes(); err != nil {
		return err
	}
	if _, ok := f.Section(mim.SectionSignature); ok {
		if _, err := f.VerifySignature(); err != nil {
			return err
		}
	}
	tmp, err := os.CreateTemp(filepath.Dir(out), ".mim-export-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	n, err := write(tmp, f)
	if err == nil {
		err = tmp.Close()
	} else {
		tmp.Close()
	}
	if err != nil {
		return err
	}
	if err := os.Rename(tmp.Name(), out); err != nil {
		return err
	}
	fmt.Fprintf(log, "wrote %s (%s, %d bytes)\n", out, format, n)
	return nil
}
