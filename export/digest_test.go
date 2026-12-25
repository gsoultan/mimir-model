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
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/importer"
	"github.com/gsoultan/mimir-model/interp"
	"github.com/gsoultan/mimir-model/ref"
)

// onnxCases are graphs of one op, or one call of a composite where the name
// has a version: the op, its attributes, inputs, and outputs. A weight is an
// input that starts with "!". Integer inputs hold values in the range after
// the "@". The name of a case that cannot run, for one because ONNX Runtime
// has no CPU kernels for it, starts with "~".
const onnxCases = `
neg | | f32:2,3 | f32:2,3
neg | | i32:2,3@-9,9 | i32:2,3
recip | | f32:2,3 | f32:2,3
~sqrt | | bf16:2,3 | bf16:2,3
sqrt | | f64:2,3@1,9 | f64:2,3
sin | | f32:2,3 | f32:2,3
exp2 | | f32:2,3 | f32:2,3
exp2 | | f64:2,3 | f64:2,3
~exp2 | | f16:2,3 | f16:2,3
log2 | | f64:2,3@1,9 | f64:2,3
~log2 | | bf16:2,3@1,9 | bf16:2,3
trunc | | f64:2,3 | f64:2,3
trunc | | i64:2,3@-9,9 | i64:2,3
~trunc | | f16:2,3 | f16:2,3
cast | to=d:i64 | f32:2,3 | i64:2,3
cast | to=d:bool | f32:2,3 | bool:2,3
~cast | to=d:f8_e4m3 | f32:2,3 | f8_e4m3:2,3
~cast | to=d:f8_e5m2 | f32:2,3 | f8_e5m2:2,3
~cast | to=d:bf16 | f32:2,3 | bf16:2,3
bitcast | to=d:i32 | f32:2,3 | i32:2,3
add | | f32:2,3 f32:2,1 | f32:2,3
add | | i64:2,3@-9,9 i64:2,3@-9,9 | i64:2,3
mul | | f64:2,3 !f64:2,3 | f64:2,3
max | | f32:2,3 f32:2,3 | f32:2,3
max | | i32:2,3@-9,9 i32:2,3@-9,9 | i32:2,3
pow | | f32:2,3@1,4 f32:2,3 | f32:2,3
idiv | | i32:2,3@-9,9 i32:2,3@1,4 | i32:2,3
imod | | i64:2,3@-9,9 i64:2,3@1,4 | i64:2,3
shl | | u32:2,3@0,9 u32:2,3@0,9 | u32:2,3
shr | | u64:2,3@0,999 u64:2,3@0,9 | u64:2,3
shr | | i32:2,3@0,999 i32:2,3@0,9 | i32:2,3
and | | i32:2,3@-99,99 i32:2,3@-99,99 | i32:2,3
or | | u8:2,3@0,99 u8:2,3@0,99 | u8:2,3
xor | | i64:2,3@-99,99 i64:2,3@-99,99 | i64:2,3
and | | bool:2,3 bool:2,3 | bool:2,3
or | | bool:2,3 bool:2,3 | bool:2,3
xor | | bool:2,3 bool:2,3 | bool:2,3
cmplt | | f32:2,3 f32:2,3 | bool:2,3
cmpeq | | i32:2,3@0,2 i32:2,3@0,2 | bool:2,3
where | | bool:2,3 f32:2,3 f32:2,3 | f32:2,3
where | | bool:2,1 i64:2,3@-9,9 i64:2,3@-9,9 | i64:2,3
reduce | mode=s:add axes=l:1 | f32:2,3,4 | f32:2,1,4
reduce | mode=s:mul axes=l:0,2 | f32:2,3,4 | f32:1,3,1
reduce | mode=s:max axes=l:0,1,2 | i32:2,3,4@-9,9 | i32:1,1,1
reduce | mode=s:add axes=l: | f32:2,3 | f32:2,3
reduce | mode=s:mean axes=l:1 | f32:2,3 | f32:2,1
reshape | shape=l:3,2 | f32:2,3 | f32:3,2
reshape | shape=l:0,7 | f32:0,3 | f32:0,7
expand | | f32:2,1 | f32:2,3
permute | perm=l:2,0,1 | f32:2,3,4 | f32:4,2,3
pad | pads=l:1,0,0,2 | f32:2,3 | f32:3,5
pad | pads=l:1,0,0,2 value=f:0.1 | f32:2,3 | f32:3,5
pad | pads=l:0,1,1,0 value=i:-7 | i32:2,3@0,9 | i32:3,4
pad | pads=l:0,1,1,0 value=i:9007199254740993 | i64:2,3@0,9 | i64:3,4
pad | pads=l:0,1,1,0 value=i:300 | u8:2,3@0,9 | u8:3,4
shrink | begin=l:0,1 end=l:2,-1 | f32:3,4 | f32:2,3
gather | axis=i:1 | f32:2,3 i64:2,2@0,2 | f32:2,2,2
gather | axis=i:0 | !f32:3,2 i32:4@0,2 | f32:4,2
scatter | axis=i:0 | f32:3,2 i32:2@0,2 f32:2,2 | f32:3,2
const | value=f:1.5 | | f32:2,3
const | value=i:9007199254740993 | | i64:2,3
const | value=i:-9007199254740993 | | i64:80,80
~const | value=f:0.1 | | f16:70,70
const | value=f:1.0004885196685791 | | f16:2,3
const | value=i:1 | | bool:3
const | value=f:2.5 | | i32:3
const | value=i:-1 | | u8:3
const | value=f:7 | | f32:0,3
const | value=f:7 | | f32:9999999999,0
~const | value=f:7 | | f32:4611686018427387904,4
const | value=f:7 | | f8_e4m3:3
dequantize | | !q8_0:2,32 | f32:2,32
dequantize | | !q4_k:2,256 | f32:2,256
~dequantize | | !affine4_g64:2,64 | bf16:2,64
~dequantize | | !f16:2,3 | f32:2,3
~dequantize | | f16:2,3 | f32:2,3
dequantize | | q8_0:2,32 | f32:2,32
matmul.1 | | f32:2,3,4 f32:2,4,5 | f32:2,3,5
matmul.1 | | i32:2,3@-9,9 !i32:3,2 | i32:2,2
matmul.2 | | f32:2,3,4 f32:2,4,5 | f32:2,3,5
matmul.1 | | f32:2,3 | f32:2,3
linear.1 | | f32:2,3,4 !f32:5,4 | f32:2,3,5
linear.1 | | f32:2,4 !f32:5,4 !f32:5 | f32:2,5
linear.1 | | f32:2,4 f32:5,4 f32:5 | f32:2,5
~linear.1 | | bf16:2,4 !bf16:5,4 | bf16:2,5
dequant_matmul.1 | | f32:2,32 !q4_0:5,32 | f32:2,5
dequant_matmul.1 | | f32:2,256 !q6_k:5,256 !f32:5 | f32:2,5
~dequant_matmul.1 | | bf16:2,32 !q8_0:5,32 !bf16:5 | bf16:2,5
dequant_matmul.1 | | f32:2,32 q8_0:5,32 | f32:2,5
dequant_matmul_a8.1 | | f32:2,32 !q8_0:5,32 | f32:2,5
conv2d.1 | | f32:1,4,7,8 !f32:2,4,3,2 | f32:1,2,5,7
conv2d.1 | strides=l:2,1 dilations=l:1,2 pads=l:1,0,2,3 groups=i:2 | f32:1,4,7,8 !f32:6,2,3,2 !f32:6 | f32:1,6,3,11
conv2d.1 | pads=l:1,1 | f32:1,4,7,8 !f32:2,4,3,2 | f32:1,2,5,7
softmax.1 | | f32:2,3,4 | f32:2,3,4
softmax.1 | axis=i:1 | f64:2,3,4 | f64:2,3,4
log_softmax.1 | axis=i:0 | f32:2,3 | f32:2,3
exp.1 | | f64:2,3 | f64:2,3
log.1 | | f32:2,3@1,9 | f32:2,3
~cos.1 | | f16:2,3 | f16:2,3
cos.1 | | i32:2,3@0,9 | i32:2,3
rsqrt.1 | | f32:2,3@1,9 | f32:2,3
sigmoid.1 | | f32:2,3 | f32:2,3
tanh.1 | | f64:2,3 | f64:2,3
erf.1 | | f32:2,3 | f32:2,3
silu.1 | | f32:2,3 | f32:2,3
gelu_erf.1 | | f32:2,3 | f32:2,3
gelu_tanh.1 | | f64:2,3 | f64:2,3
~gelu_tanh.1 | | bf16:2,3 | bf16:2,3
swiglu.1 | | f32:2,3 f32:2,3 | f32:2,3
geglu.1 | | f32:2,3 f32:2,3 | f32:2,3
geglu.1 | approximate=s:tanh | f64:2,3 f64:2,3 | f64:2,3
geglu.1 | approximate=s:fast | f32:2,3 f32:2,3 | f32:2,3
rms_norm.1 | | f32:2,3,8 | f32:2,3,8
rms_norm.1 | axis=i:1 epsilon=f:0.25 | f64:2,3,4 !f64:3,4 | f64:2,3,4
~rms_norm.1 | | bf16:2,8 !bf16:8 | bf16:2,8
rms_norm.1 | axis=i:5 | f32:2,8 | f32:2,8
layer_norm.1 | | f32:2,8 !f32:8 | f32:2,8
layer_norm.1 | axis=i:1 epsilon=f:0.5 | f32:2,3,4 !f32:3,4 !f32:3,4 | f32:2,3,4
embedding.1 | | !f32:6,4 i64:2,3@0,5 | f32:2,3,4
embedding.1 | | !q8_0:6,32 i32:3@0,5 | f32:3,32
~embedding.1 | | !bf16:6,4 i32:3@0,5 | bf16:3,4
~embedding.1 | | !f8_e5m2:6,4 i32:3@0,5 | f32:3,4
rope.1 | | f32:1,2,3,4 i64:1,3@0,9 | f32:1,2,3,4
`

func caseType(t *testing.T, spec string) (mim.DType, []mim.Dim) {
	t.Helper()
	name, sizes, _ := strings.Cut(spec, ":")
	dt, ok := mim.ParseDType(name)
	if !ok {
		t.Fatalf("dtype %q", name)
	}
	var shape []mim.Dim
	for _, n := range caseInts(t, sizes) {
		shape = append(shape, mim.Dim(n))
	}
	return dt, shape
}

func caseInts(t *testing.T, s string) []int64 {
	t.Helper()
	var v []int64
	for _, f := range strings.FieldsFunc(s, func(c rune) bool { return c == ',' }) {
		n, err := strconv.ParseInt(f, 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		v = append(v, n)
	}
	return v
}

// caseGraph builds the graph of a line of onnxCases, and its inputs.
func caseGraph(t *testing.T, line string) (*importer.Source, map[string]*ref.Tensor) {
	t.Helper()
	b := newGB()
	part := strings.Split(line, "|")
	if len(part) != 4 {
		t.Fatalf("case %q", line)
	}
	var attrs []mim.Attr
	for _, f := range strings.Fields(part[1]) {
		key, v, _ := strings.Cut(f, "=")
		kind, v, _ := strings.Cut(v, ":")
		switch kind {
		case "i":
			attrs = append(attrs, aI(key, caseInts(t, v)[0]))
		case "f":
			x, err := strconv.ParseFloat(v, 64)
			if err != nil {
				t.Fatal(err)
			}
			attrs = append(attrs, aF(key, x))
		case "l":
			attrs = append(attrs, aIs(key, caseInts(t, v)...))
		case "s":
			attrs = append(attrs, aS(key, v))
		case "d":
			dt, _ := mim.ParseDType(v)
			attrs = append(attrs, aD(key, dt))
		}
	}
	var in []uint32
	feeds := map[string]*ref.Tensor{}
	for i, spec := range strings.Fields(part[2]) {
		name := fmt.Sprintf("in%d", i)
		weight := strings.HasPrefix(spec, "!")
		spec, limits, bounded := strings.Cut(strings.TrimPrefix(spec, "!"), "@")
		dt, shape := caseType(t, spec)
		if weight {
			var s []uint64
			for _, d := range shape {
				s = append(s, uint64(d))
			}
			in = append(in, b.weight(name, dt, s...))
			continue
		}
		in = append(in, b.input(0, name, dt, shape...))
		if dt.IsBlock() {
			continue
		}
		dims := make([]int, len(shape))
		for i, d := range shape {
			dims[i] = int(d)
		}
		x, err := ref.New(dt, dims)
		if err != nil {
			t.Fatal(err)
		}
		lo, hi := -2.0, 2.0
		if bounded {
			r := caseInts(t, limits)
			lo, hi = float64(r[0]), float64(r[1])
		}
		for i := range x.NumElems() {
			v := lo + b.rng.Float64()*(hi-lo)
			switch {
			case dt == mim.Bool:
				x.SetBits(i, uint64(b.rng.Intn(2)))
			case ref.IsFloat(dt):
				x.SetBits(i, ref.RoundFloat(dt, v, false))
			default:
				x.SetBits(i, uint64(int64(math.Round(v))))
			}
		}
		feeds[name] = x
	}
	dt, shape := caseType(t, strings.TrimSpace(part[3]))
	op := strings.TrimPrefix(strings.TrimSpace(part[0]), "~")
	var out uint32
	if name, version, ok := strings.Cut(op, "."); ok {
		n, _ := strconv.ParseInt(version, 10, 64)
		out = b.op(0, mim.OpCall, dt, shape, in, append([]mim.Attr{aS("name", name), aI("version", n)}, attrs...)...)
	} else {
		code := mim.OpNeg
		for ; code.String() != op; code++ {
			if code > mim.OpDequantize {
				t.Fatalf("op %q", op)
			}
		}
		out = b.op(0, code, dt, shape, in, attrs...)
	}
	b.output(0, "y", out)
	return b.src, feeds
}

// nestedGraph calls composites of its own that call one another levels
// deep, twice each, on a weight and an input of a symbolic size.
func nestedGraph(levels int) *importer.Source {
	b := newGB()
	n := b.sym("n", 64)
	F32 := mim.F32
	x := b.input(0, "x", F32, n, 3)
	b.g.Values[b.weight("w", F32, 1, 3)].Name = "in"
	w := uint32(len(b.g.Values) - 1)
	for i := range levels {
		b.g.Subgraphs = append(b.g.Subgraphs, mim.Subgraph{})
		b.g.Composites = append(b.g.Composites, mim.Composite{Name: fmt.Sprintf("level%d", i), Version: 1, Subgraph: uint32(i + 1)})
	}
	for i := range levels {
		si := i + 1
		a, c := b.input(si, "a", F32, n, 3), b.input(si, "in", F32, 1, 3)
		b.g.Values[a].Kind, b.g.Values[c].Kind = mim.KindIntermediate, mim.KindIntermediate
		y := a
		for range 2 {
			if i+1 < levels {
				y = b.call(si, fmt.Sprintf("level%d", i+1), F32, dims(n, 3), []uint32{y, c})
			} else {
				y = b.op(si, mim.OpAdd, F32, dims(n, 3), []uint32{y, c})
			}
		}
		b.output(si, "", y)
	}
	y := b.call(0, "level0", F32, dims(n, 3), []uint32{x, w})
	r := b.op(0, mim.OpReshape, F32, dims(3, n), []uint32{y}, aIs("shape", 3, -1))
	one := b.op(0, mim.OpConst, F32, dims(3, n), nil, aF("value", 1))
	b.output(0, "y", b.op(0, mim.OpAdd, F32, dims(3, n), []uint32{r, one}))
	return b.src
}

// variableGraph has state, which ONNX cannot hold.
func variableGraph() *importer.Source {
	b := newGB()
	x := b.input(0, "x", mim.F32, 2)
	v := b.val(mim.F32, mim.KindVariable, 2)
	b.g.Values[v].Name, b.g.Values[v].Zero = "state", true
	y := b.op(0, mim.OpAdd, mim.F32, dims(2), []uint32{x, v})
	b.output(0, "y", y)
	b.g.Updates = append(b.g.Updates, mim.Update{Variable: v, Value: y})
	return b.src
}

func exportDigest(f *mim.File, err error, write func(io.Writer, *mim.File) (int64, error)) string {
	if err != nil {
		return "error"
	}
	h := sha256.New()
	n, err := write(h, f)
	if err != nil {
		return "error"
	}
	return fmt.Sprintf("%d %x", n, h.Sum(nil))
}

// TestExportDigests writes, or with MIM_UPDATE unset checks, the digests of
// what the exporters make of every model in testdata and of the graphs in
// testdata/export/cases.json, which it writes too. The Rust exporters are
// checked against the same digests.
func TestExportDigests(t *testing.T) {
	root := filepath.Join("..", "testdata")
	update := os.Getenv("MIM_UPDATE") != ""
	var out strings.Builder
	add := func(name string, f *mim.File, err error) {
		fmt.Fprintf(&out, "%s: gguf %s, onnx %s\n", name, exportDigest(f, err, GGUF), exportDigest(f, err, ONNX))
	}

	type file struct {
		Name string `json:"name"`
		File []byte `json:"file"`
	}
	var cases []file
	encode := func(name string, src *importer.Source) {
		w := mim.NewWriter()
		w.DataAlignment = 4096
		if err := src.AddTo(w); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		var buf bytes.Buffer
		if _, err := w.WriteTo(&buf); err != nil {
			t.Fatal(err)
		}
		cases = append(cases, file{name, buf.Bytes()})
	}
	for _, line := range strings.Split(strings.TrimSpace(onnxCases), "\n") {
		src, _ := caseGraph(t, line)
		encode(line, src)
	}
	encode("coverage", coverageSource(t))
	encode("nested", nestedGraph(3))
	encode("nested far", nestedGraph(30))
	encode("nested deep", nestedGraph(70))
	encode("variable", variableGraph())
	encode("metadata", metadataSource())
	path := filepath.Join(root, "export", "cases.json")
	got, err := json.Marshal(cases)
	if err != nil {
		t.Fatal(err)
	}
	got = bytes.ReplaceAll(append(got, '\n'), []byte("},{"), []byte("},\n{"))
	if update {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, got, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Quantizing the weights may round differently where the CPU fuses
	// multiply-adds, so other CPUs take the files as they are.
	want = bytes.ReplaceAll(want, []byte("\r\n"), []byte("\n"))
	if runtime.GOARCH == "amd64" && !bytes.Equal(got, want) {
		t.Fatalf("%s is not what this test makes: run it with MIM_UPDATE=1", path)
	}
	cases = nil
	if err := json.Unmarshal(want, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		f, err := mim.Parse(c.File)
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		add(c.Name, f, nil)
	}

	models := []string{
		"onnx/tiny-cnn.mim", "signed.mim", "pytorch/audio.mim", "pytorch/tiny-cnn.mim",
		"pytorch/tiny-gpt.mim", "pytorch/tiny-llama.mim", "pytorch/tiny-llama-kv.mim",
		"tokenizer/llama.mim", "tokenizer/qwen2.mim",
	}
	for _, name := range models {
		b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(name)))
		if err != nil {
			t.Fatal(err)
		}
		f, err := mim.Parse(b)
		if err != nil {
			t.Fatal(err)
		}
		add(name, f, nil)
	}
	for _, arch := range []string{"import", "llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"} {
		name := "tiny-q4km.gguf"
		if arch == "import" {
			name = "tiny.gguf"
		}
		b, err := os.ReadFile(filepath.Join(root, arch, name))
		if err != nil {
			t.Fatal(err)
		}
		src, err := importer.ParseGGUF(b)
		if err != nil {
			t.Fatal(err)
		}
		add(arch+"/"+name, toMim(t, src), nil)
		if arch == "import" {
			continue
		}
		if _, err := importer.BuildLlama(src, importer.LlamaOptions{Context: 32, Slots: 2}); err != nil {
			t.Fatal(err)
		}
		add(arch+"/"+name+" with a graph", toMim(t, src), nil)
	}

	path = filepath.Join(root, "export", "digests.txt")
	if update {
		if err := os.WriteFile(path, []byte(out.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err = os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	a, b := strings.Split(out.String(), "\n"), strings.Split(strings.ReplaceAll(string(want), "\r\n", "\n"), "\n")
	if len(a) != len(b) {
		t.Fatalf("%d lines, want %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Errorf("got  %s\nwant %s", a[i], b[i])
		}
	}
}

// metadataSource has a metadata value of every type and width.
func metadataSource() *importer.Source {
	return &importer.Source{Format: "test", Metadata: mim.Metadata{
		"a.int": int64(-5), "a.long": int64(-5_000_000_000), "a.uint": uint64(4_000_000_000), "a.ulong": uint64(math.MaxUint64),
		"a.float": 0.1, "a.true": true, "a.false": false, "a.string": "caf\u00e9", "a.bytes": []byte{1, 2, 255},
		"a.ints": []int64{1, -2, math.MaxInt32}, "a.longs": []int64{1, math.MaxInt32 + 1}, "a.none": []int64{},
		"a.floats": []float64{0.1, math.Inf(1)}, "a.strings": []string{"", "x", "yz"},
		"general.name": "every type", "general.architecture": "none", "general.license": "", "general.alignment": uint64(64),
	}, Tensors: []importer.Tensor{
		{Name: "f8", DType: mim.F32, Shape: []uint64{2, 3}, Data: make([]byte, 24)},
		{Name: "empty", DType: mim.F64, Shape: []uint64{0, 3}, Data: nil},
		{Name: "scalar", DType: mim.I8, Shape: []uint64{}, Data: []byte{7}},
	}}
}

// TestONNXCases runs every graph of onnxCases that the exporter takes in
// the reference executor and in ONNX Runtime, and compares.
func TestONNXCases(t *testing.T) {
	dir := t.TempDir()
	var files []string
	for i, line := range strings.Split(strings.TrimSpace(onnxCases), "\n") {
		src, in := caseGraph(t, line)
		f := toMim(t, src)
		var model bytes.Buffer
		if _, err := ONNX(&model, f); err != nil || strings.HasPrefix(line, "~") {
			continue
		}
		p, err := interp.Load(f)
		if err != nil {
			t.Fatalf("%s: %v", line, err)
		}
		out, err := p.NewSession().Run(in)
		if err != nil && strings.Contains(err.Error(), "not supported by this executor") {
			continue // TestONNXComposites has these
		}
		if err != nil {
			t.Errorf("exported, but %s: %v", line, err)
			continue
		}
		enc := func(m map[string]*ref.Tensor) map[string]jsonTensor {
			names := map[mim.DType]string{
				mim.F64: "float64", mim.F32: "float32", mim.F16: "float16", mim.I64: "int64", mim.I32: "int32",
				mim.U8: "uint8", mim.U32: "uint32", mim.U64: "uint64", mim.Bool: "bool",
			}
			all := map[string]jsonTensor{}
			for k, v := range m {
				if names[v.DType] == "" {
					t.Fatalf("%s: dtype %s", line, v.DType)
				}
				all[k] = jsonTensor{Shape: v.Shape, DType: names[v.DType], Data: base64.StdEncoding.EncodeToString(v.Data)}
			}
			return all
		}
		run := map[string]any{"inputs": enc(in), "outputs": enc(out)}
		exp, _ := json.Marshal(map[string]any{"name": line, "tolerance": 1e-6, "runs": []any{run}})
		path := filepath.Join(dir, fmt.Sprint(i))
		if err := os.WriteFile(path+".onnx", model.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path+".json", exp, 0o644); err != nil {
			t.Fatal(err)
		}
		files = append(files, path+".onnx", path+".json")
	}
	runONNX(t, files...)
}
