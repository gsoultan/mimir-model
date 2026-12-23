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
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"

	mim "github.com/gsoultan/mimir-model"
)

// ggmlTypes maps mim dtypes to the ggml tensor types with the same layout.
var ggmlTypes = map[mim.DType]uint32{
	mim.F32: 0, mim.F16: 1, mim.Q4_0: 2, mim.Q8_0: 8, mim.Q4_K: 12, mim.Q6_K: 14,
	mim.I8: 24, mim.I16: 25, mim.I32: 26, mim.I64: 27, mim.F64: 28, mim.BF16: 30,
	mim.MXFP4: 39,
}

// GGUF value types.
const (
	gUint8   = 0
	gUint32  = 4
	gInt32   = 5
	gFloat32 = 6
	gBool    = 7
	gString  = 8
	gArray   = 9
	gUint64  = 10
	gInt64   = 11
)

const (
	ggufAlignment = 32
	// ggmlMaxName is the longest tensor name llama.cpp accepts (GGML_MAX_NAME
	// less its terminating zero).
	ggmlMaxName = 63
	// graphPrefix starts the names of the metadata and constants the
	// importer adds for its graph alone.
	graphPrefix = "mim."
)

// GGUF writes the tensors and metadata of f as a GGUF v3 file and returns
// the number of bytes written. Dimensions are reversed (GGUF lists the
// innermost first) and tensors are aligned to 32 bytes.
//
// Metadata keys are written with the narrowest GGUF type llama.cpp reads
// for them: integers that fit 32 bits as int32 or uint32, floats as
// float32, integer arrays as int32 arrays when every element fits. Keys
// the importer added (import.*) and general.alignment are left out. The
// graph, if any, is not written: GGUF has no place for it, and neither are
// the keys and constants that serve only the graph (mim.*), as llama.cpp
// refuses a file with a tensor it doesn't know. A tensor whose
// dtype has no ggml type (u8, bool, f8, affine4_g64, ...) is an error.
func GGUF(w io.Writer, f *mim.File) (int64, error) {
	md, err := f.Metadata()
	if err != nil {
		return 0, err
	}
	keys := make([]string, 0, len(md))
	for k := range md {
		if strings.HasPrefix(k, "import.") || strings.HasPrefix(k, graphPrefix) || k == "general.alignment" {
			continue
		}
		keys = append(keys, k)
	}
	sort.Strings(keys)

	var hdr bytes.Buffer
	put := func(v any) { binary.Write(&hdr, binary.LittleEndian, v) }
	str := func(s string) {
		put(uint64(len(s)))
		hdr.WriteString(s)
	}
	hdr.WriteString("GGUF")
	put(uint32(3))
	tensors := make([]int, 0, f.NumTensors())
	for i := range f.NumTensors() {
		if !strings.HasPrefix(f.TensorAt(i).Name, graphPrefix) {
			tensors = append(tensors, i)
		}
	}
	put(uint64(len(tensors)))
	put(uint64(len(keys)))
	for _, k := range keys {
		str(k)
		if err := ggufValue(&hdr, md[k]); err != nil {
			return 0, fmt.Errorf("gguf: metadata %q: %w", k, err)
		}
	}
	offsets := make([]uint64, len(tensors))
	var off uint64
	for i, ti := range tensors {
		t := f.TensorAt(ti)
		gt, ok := ggmlTypes[t.DType]
		if !ok {
			return 0, fmt.Errorf("gguf: tensor %q has dtype %s, which GGUF has no type for", t.Name, t.DType)
		}
		if len(t.Name) > ggmlMaxName {
			return 0, fmt.Errorf("gguf: tensor name %q is longer than %d bytes", t.Name, ggmlMaxName)
		}
		str(t.Name)
		put(uint32(len(t.Shape)))
		for k := len(t.Shape) - 1; k >= 0; k-- {
			put(t.Shape[k])
		}
		put(gt)
		put(off)
		offsets[i] = off
		off = align(off+t.Length, ggufAlignment)
	}

	cw := newWriter(w)
	if _, err := cw.Write(hdr.Bytes()); err != nil {
		return cw.n, err
	}
	if err := cw.zeros(int64(align(uint64(hdr.Len()), ggufAlignment)) - int64(hdr.Len())); err != nil {
		return cw.n, err
	}
	start := cw.n
	for i, o := range offsets {
		if err := cw.zeros(start + int64(o) - cw.n); err != nil {
			return cw.n, err
		}
		if _, err := cw.Write(f.TensorData(f.TensorAt(tensors[i]))); err != nil {
			return cw.n, err
		}
	}
	if err := cw.zeros(start + int64(off) - cw.n); err != nil {
		return cw.n, err
	}
	return cw.n, cw.w.Flush()
}

func align(n, a uint64) uint64 { return (n + a - 1) / a * a }

// ggufValue writes a metadata value's GGUF type and payload.
func ggufValue(b *bytes.Buffer, v any) error {
	put := func(x any) { binary.Write(b, binary.LittleEndian, x) }
	str := func(s string) {
		put(uint64(len(s)))
		b.WriteString(s)
	}
	switch x := v.(type) {
	case int64:
		if x >= math.MinInt32 && x <= math.MaxInt32 {
			put(uint32(gInt32))
			put(int32(x))
		} else {
			put(uint32(gInt64))
			put(x)
		}
	case uint64:
		if x <= math.MaxUint32 {
			put(uint32(gUint32))
			put(uint32(x))
		} else {
			put(uint32(gUint64))
			put(x)
		}
	case float64:
		put(uint32(gFloat32))
		put(float32(x))
	case bool:
		put(uint32(gBool))
		if x {
			b.WriteByte(1)
		} else {
			b.WriteByte(0)
		}
	case string:
		put(uint32(gString))
		str(x)
	case []byte:
		put(uint32(gArray))
		put(uint32(gUint8))
		put(uint64(len(x)))
		b.Write(x)
	case []int64:
		narrow := true
		for _, e := range x {
			if e < math.MinInt32 || e > math.MaxInt32 {
				narrow = false
				break
			}
		}
		put(uint32(gArray))
		if narrow {
			put(uint32(gInt32))
			put(uint64(len(x)))
			for _, e := range x {
				put(int32(e))
			}
		} else {
			put(uint32(gInt64))
			put(uint64(len(x)))
			put(x)
		}
	case []float64:
		put(uint32(gArray))
		put(uint32(gFloat32))
		put(uint64(len(x)))
		for _, e := range x {
			put(float32(e))
		}
	case []string:
		put(uint32(gArray))
		put(uint32(gString))
		put(uint64(len(x)))
		for _, s := range x {
			str(s)
		}
	default:
		return fmt.Errorf("unsupported value type %T", v)
	}
	return nil
}
