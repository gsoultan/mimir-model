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
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/importer"
	"github.com/gsoultan/mimir-model/interp"
	"github.com/gsoultan/mimir-model/ref"
)

// gb builds a graph and its tensors as an importer source.
type gb struct {
	src *importer.Source
	g   *mim.Graph
	rng *rand.Rand
}

func newGB() *gb {
	g := &mim.Graph{PrimitiveVersion: mim.CurrentPrimitive, StdlibVersion: mim.CurrentStdlib, Subgraphs: []mim.Subgraph{{}}}
	return &gb{src: &importer.Source{Format: "test", Metadata: mim.Metadata{}, Graph: g}, g: g, rng: rand.New(rand.NewSource(1))}
}

func (b *gb) sym(name string, bound int64) mim.Dim {
	b.g.SymDims = append(b.g.SymDims, mim.SymDim{Name: name, Bound: bound})
	return mim.Dim(-len(b.g.SymDims))
}

func (b *gb) val(dt mim.DType, kind mim.ValueKind, shape ...mim.Dim) uint32 {
	b.g.Values = append(b.g.Values, mim.Value{DType: dt, Shape: shape, Kind: kind})
	return uint32(len(b.g.Values) - 1)
}

func (b *gb) input(si int, name string, dt mim.DType, shape ...mim.Dim) uint32 {
	id := b.val(dt, mim.KindInput, shape...)
	b.g.Values[id].Name = name
	b.g.Subgraphs[si].Inputs = append(b.g.Subgraphs[si].Inputs, id)
	return id
}

// weight adds a weight of random values in [-1, 1), stored as dt.
func (b *gb) weight(name string, dt mim.DType, shape ...uint64) uint32 {
	n := uint64(1)
	dims := make([]mim.Dim, len(shape))
	for i, s := range shape {
		n *= s
		dims[i] = mim.Dim(s)
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = b.rng.Float32()*2 - 1
	}
	var data []byte
	switch dt {
	case mim.F32:
		data = make([]byte, 4*n)
		for i, x := range v {
			binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(x))
		}
	case mim.I32:
		data = make([]byte, 4*n)
		for i := range v {
			binary.LittleEndian.PutUint32(data[4*i:], uint32(i*3%int(shape[0]+1)))
		}
	case mim.F64, mim.F8E5M2:
		x, err := ref.New(dt, ints(shape))
		if err != nil {
			panic(err)
		}
		for i := range v {
			x.SetBits(i, ref.RoundFloat(dt, float64(v[i]), false))
		}
		data = x.Data
	default:
		size, _ := mim.ByteSize(dt, shape)
		data = make([]byte, size)
		if err := mim.Quantize(dt, v, data); err != nil {
			// There is no encoder. No scale made of such bytes is large.
			for i := range data {
				data[i] = byte(b.rng.Intn(0x40))
			}
		}
	}
	id := b.val(dt, mim.KindWeight, dims...)
	b.g.Values[id].Name = name
	b.g.Values[id].Ref = uint32(len(b.src.Tensors))
	b.src.Tensors = append(b.src.Tensors, importer.Tensor{Name: name, DType: dt, Shape: shape, Data: data})
	return id
}

func (b *gb) op(si int, opc mim.Opcode, dt mim.DType, shape []mim.Dim, in []uint32, attrs ...mim.Attr) uint32 {
	out := b.val(dt, mim.KindIntermediate, shape...)
	b.g.Subgraphs[si].Ops = append(b.g.Subgraphs[si].Ops, mim.Op{Opcode: opc, Inputs: in, Outputs: []uint32{out}, Attrs: attrs})
	return out
}

func (b *gb) call(si int, name string, dt mim.DType, shape []mim.Dim, in []uint32, attrs ...mim.Attr) uint32 {
	a := append([]mim.Attr{{Key: "name", Type: mim.AttrString, String: name}, {Key: "version", Type: mim.AttrInt, Int: 1}}, attrs...)
	return b.op(si, mim.OpCall, dt, shape, in, a...)
}

func (b *gb) output(si int, name string, id uint32) {
	if si == 0 {
		b.g.Values[id].Kind = mim.KindOutput
		b.g.Values[id].Name = name
	}
	b.g.Subgraphs[si].Outputs = append(b.g.Subgraphs[si].Outputs, id)
}

func aI(k string, v int64) mim.Attr   { return mim.Attr{Key: k, Type: mim.AttrInt, Int: v} }
func aF(k string, v float64) mim.Attr { return mim.Attr{Key: k, Type: mim.AttrFloat, Float: v} }
func aS(k, v string) mim.Attr         { return mim.Attr{Key: k, Type: mim.AttrString, String: v} }
func aD(k string, v mim.DType) mim.Attr {
	return mim.Attr{Key: k, Type: mim.AttrDType, DType: v}
}
func aIs(k string, v ...int64) mim.Attr { return mim.Attr{Key: k, Type: mim.AttrInts, Ints: v} }

func ints(shape []uint64) []int {
	v := make([]int, len(shape))
	for i, d := range shape {
		v[i] = int(d)
	}
	return v
}

func dims(d ...mim.Dim) []mim.Dim { return d }

// coverageGraph builds a graph that reaches every primitive the exporter
// maps and the composites the executor runs, except conv2d, which
// TestONNXTinyCNN covers. TestONNXComposites covers the rest.
func coverageGraph(t *testing.T) *mim.File { return toMim(t, coverageSource(t)) }

func coverageSource(t *testing.T) *importer.Source {
	b := newGB()
	B := b.sym("batch", 8)
	F32, I32 := mim.F32, mim.I32
	x := b.input(0, "x", F32, B, 32)
	ids := b.input(0, "ids", mim.I64, 3)

	// A model-local composite: y = a + a*a.
	b.g.Subgraphs = append(b.g.Subgraphs, mim.Subgraph{})
	ca := b.input(1, "", F32, B, 8, 3)
	b.g.Values[ca].Kind = mim.KindIntermediate
	cy := b.op(1, mim.OpAdd, F32, dims(B, 8, 3), []uint32{ca, b.op(1, mim.OpMul, F32, dims(B, 8, 3), []uint32{ca, ca})})
	b.output(1, "", cy)
	b.g.Composites = append(b.g.Composites, mim.Composite{Name: "sq_plus", Version: 1, Subgraph: 1})

	row := dims(B, 32)
	h := b.call(0, "linear", F32, row, []uint32{x, b.weight("w", F32, 32, 32), b.weight("b", F32, 32)})
	dq := b.call(0, "dequant_matmul", F32, dims(B, 16), []uint32{x, b.weight("wq", mim.Q8_0, 16, 32)})
	r := b.call(0, "rms_norm", F32, row, []uint32{h, b.weight("rms.scale", F32, 32)}, aF("epsilon", 1e-5))
	a1 := b.call(0, "swiglu", F32, row, []uint32{r, h})
	a2 := b.call(0, "silu", F32, row, []uint32{a1})
	a3 := b.call(0, "tanh", F32, row, []uint32{a2})
	a4 := b.call(0, "sigmoid", F32, row, []uint32{a3})
	a11 := b.call(0, "exp", F32, row, []uint32{a4})
	emb := b.call(0, "embedding", F32, dims(3, 32), []uint32{b.weight("table", mim.Q4_0, 6, 32), ids})
	embs := b.op(0, mim.OpReduce, F32, dims(1, 32), []uint32{emb}, aS("mode", "add"), aIs("axes", 0))
	y := b.op(0, mim.OpAdd, F32, row, []uint32{a11, embs})

	p := b.op(0, mim.OpPad, F32, dims(B, 34), []uint32{y}, aIs("pads", 0, 0, 1, 1), aF("value", 0.5))
	s := b.op(0, mim.OpShrink, F32, row, []uint32{p}, aIs("begin", 0, 1), aIs("end", -1, 33))
	rs := b.op(0, mim.OpReshape, F32, dims(B, 4, 8), []uint32{s}, aIs("shape", -1, 4, 8))
	pm := b.op(0, mim.OpPermute, F32, dims(B, 8, 4), []uint32{rs}, aIs("perm", 0, 2, 1))
	mx := b.op(0, mim.OpReduce, F32, dims(B, 8, 1), []uint32{pm}, aS("mode", "max"), aIs("axes", 2))
	pr := b.op(0, mim.OpReduce, F32, dims(B, 1, 1), []uint32{mx}, aS("mode", "mul"), aIs("axes", 1))
	same := b.op(0, mim.OpReduce, F32, dims(B, 1, 1), []uint32{pr}, aS("mode", "add"), aIs("axes"))
	ex := b.op(0, mim.OpExpand, F32, dims(B, 8, 4), []uint32{same})
	two := b.op(0, mim.OpConst, F32, dims(B, 8, 4), nil, aF("value", 2))
	m := b.op(0, mim.OpMul, F32, dims(B, 8, 4), []uint32{pm, b.op(0, mim.OpAdd, F32, dims(B, 8, 4), []uint32{ex, two})})
	mm := b.call(0, "matmul", F32, dims(B, 8, 3), []uint32{m, b.weight("w2", F32, 1, 4, 3)})
	sm := b.call(0, "softmax", F32, dims(B, 8, 3), []uint32{mm})
	b.output(0, "probs", b.call(0, "sq_plus", F32, dims(B, 8, 3), []uint32{sm}))
	b.output(0, "picked", b.op(0, mim.OpGather, F32, dims(B, 2, 4), []uint32{pm, b.weight("idx", I32, 2)}, aI("axis", 1)))
	b.output(0, "dq", dq)

	// Primitives on x itself, so both runtimes see the same bits at the
	// discontinuities of trunc, the comparisons and integer division.
	ax := b.op(0, mim.OpSqrt, F32, row, []uint32{b.op(0, mim.OpMul, F32, row, []uint32{x, x})})
	one := b.op(0, mim.OpConst, F32, dims(1, 1), nil, aF("value", 1))
	l2 := b.op(0, mim.OpLog2, F32, row, []uint32{b.op(0, mim.OpAdd, F32, row, []uint32{ax, one})})
	e2 := b.op(0, mim.OpExp2, F32, row, []uint32{b.op(0, mim.OpNeg, F32, row, []uint32{ax})})
	sn := b.op(0, mim.OpSin, F32, row, []uint32{x})
	pw := b.op(0, mim.OpPow, F32, row, []uint32{b.op(0, mim.OpAdd, F32, row, []uint32{ax, one}), x})
	rc := b.op(0, mim.OpRecip, F32, row, []uint32{b.op(0, mim.OpAdd, F32, row, []uint32{ax, one})})
	five := b.op(0, mim.OpConst, F32, dims(1, 1), nil, aF("value", 5))
	tr := b.op(0, mim.OpTrunc, F32, row, []uint32{b.op(0, mim.OpMul, F32, row, []uint32{x, five})})
	ii := b.op(0, mim.OpCast, I32, row, []uint32{tr}, aD("to", I32))
	three := b.op(0, mim.OpConst, I32, dims(1, 1), nil, aI("value", 3))
	q := b.op(0, mim.OpIdiv, I32, row, []uint32{ii, three})
	md := b.op(0, mim.OpImod, I32, row, []uint32{ii, three})
	mask := b.op(0, mim.OpConst, I32, dims(1, 1), nil, aI("value", 6))
	bits := b.op(0, mim.OpXor, I32, row, []uint32{b.op(0, mim.OpAnd, I32, row, []uint32{ii, mask}), b.op(0, mim.OpOr, I32, row, []uint32{q, md})})
	lt := b.op(0, mim.OpCmplt, mim.Bool, row, []uint32{x, b.op(0, mim.OpNeg, F32, row, []uint32{x})})
	eq := b.op(0, mim.OpCmpeq, mim.Bool, row, []uint32{q, md})
	tru := b.op(0, mim.OpConst, mim.Bool, dims(1, 1), nil, aI("value", 1))
	cond := b.op(0, mim.OpXor, mim.Bool, row, []uint32{b.op(0, mim.OpOr, mim.Bool, row, []uint32{lt, eq}), tru})
	sel := b.op(0, mim.OpWhere, F32, row, []uint32{cond, l2, e2})
	sum := b.op(0, mim.OpAdd, F32, row, []uint32{sel, b.op(0, mim.OpCast, F32, row, []uint32{bits}, aD("to", F32))})
	sum = b.op(0, mim.OpAdd, F32, row, []uint32{sum, b.op(0, mim.OpMax, F32, row, []uint32{sn, pw})})
	sum = b.op(0, mim.OpAdd, F32, row, []uint32{sum, rc})
	b.output(0, "mixed", sum)

	if err := b.g.Validate(); err != nil {
		t.Fatal(err)
	}
	return b.src
}

type jsonTensor struct {
	Shape []int  `json:"shape"`
	DType string `json:"dtype"`
	Data  string `json:"data"`
}

func jsonOf(t *ref.Tensor) jsonTensor {
	dt := map[mim.DType]string{mim.F32: "float32", mim.I64: "int64"}[t.DType]
	return jsonTensor{Shape: t.Shape, DType: dt, Data: base64.StdEncoding.EncodeToString(t.Data)}
}

// TestONNXCoverage runs a graph of every mapped operation in the reference
// executor and in ONNX Runtime, from the exported model, and compares.
func TestONNXCoverage(t *testing.T) {
	f := coverageGraph(t)
	p, err := interp.Load(f)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := ref.New(mim.F32, []int{3, 32})
	rng := rand.New(rand.NewSource(2))
	for i := range x.NumElems() {
		x.SetBits(i, uint64(math.Float32bits(rng.Float32()*4-2)))
	}
	ids, _ := ref.New(mim.I64, []int{3})
	for i, v := range []uint64{5, 0, 2} {
		ids.SetBits(i, v)
	}
	in := map[string]*ref.Tensor{"x": x, "ids": ids}
	out, err := p.NewSession().Run(in)
	if err != nil {
		t.Fatal(err)
	}
	run := map[string]map[string]jsonTensor{"inputs": {}, "outputs": {}}
	for k, v := range in {
		run["inputs"][k] = jsonOf(v)
	}
	for k, v := range out {
		run["outputs"][k] = jsonOf(v)
	}
	exp, _ := json.Marshal(map[string]any{"tolerance": 1e-4, "runs": []any{run}})
	path := filepath.Join(t.TempDir(), "expected.json")
	if err := os.WriteFile(path, exp, 0o644); err != nil {
		t.Fatal(err)
	}
	runONNX(t, exportONNX(t, f), path)
}

func TestONNXRejects(t *testing.T) {
	b := newGB()
	x := b.input(0, "x", mim.F32, 4)
	b.output(0, "y", b.op(0, mim.OpBitcast, mim.I32, dims(4), []uint32{x}, aD("to", mim.I32)))
	if _, err := ONNX(&strings.Builder{}, toMim(t, b.src)); err == nil || !strings.Contains(err.Error(), "bitcast") {
		t.Fatalf("bitcast: %v", err)
	}

	b = newGB()
	x = b.input(0, "x", mim.F32, 1, 4, 8)
	b.output(0, "y", b.call(0, "rope", mim.F32, dims(1, 4, 8), []uint32{x}))
	if _, err := ONNX(&strings.Builder{}, toMim(t, b.src)); err == nil || !strings.Contains(err.Error(), "rope.v1 has no ONNX form") {
		t.Fatalf("rope: %v", err)
	}

	w := mim.NewWriter()
	if err := w.AddTensor("w", mim.F32, []uint64{1}, make([]byte, 4)); err != nil {
		t.Fatal(err)
	}
	var buf strings.Builder
	if _, err := w.WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	f, err := mim.Parse([]byte(buf.String()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ONNX(&strings.Builder{}, f); err == nil || !strings.Contains(err.Error(), "no graph") {
		t.Fatalf("no graph: %v", err)
	}
}

// TestONNXComposites checks the composites the executor does not run
// against their definitions, computed here in float64.
func TestONNXComposites(t *testing.T) {
	b := newGB()
	F32 := mim.F32
	row := dims(2, 8)
	x := b.input(0, "x", F32, 2, 8)
	half := b.op(0, mim.OpConst, F32, dims(1, 1), nil, aF("value", 0.5))
	xp := b.op(0, mim.OpAdd, F32, row, []uint32{b.op(0, mim.OpMul, F32, row, []uint32{x, x}), half})
	scale := b.weight("ln.scale", F32, 8)
	bias := b.weight("ln.bias", F32, 8)
	b.output(0, "log", b.call(0, "log", F32, row, []uint32{xp}))
	b.output(0, "cos", b.call(0, "cos", F32, row, []uint32{x}))
	b.output(0, "rsqrt", b.call(0, "rsqrt", F32, row, []uint32{xp}))
	b.output(0, "erf", b.call(0, "erf", F32, row, []uint32{x}))
	b.output(0, "gelu_erf", b.call(0, "gelu_erf", F32, row, []uint32{x}))
	b.output(0, "gelu_tanh", b.call(0, "gelu_tanh", F32, row, []uint32{x}))
	b.output(0, "geglu", b.call(0, "geglu", F32, row, []uint32{x, xp}))
	b.output(0, "layer_norm", b.call(0, "layer_norm", F32, row, []uint32{x, scale, bias}))
	b.output(0, "log_softmax", b.call(0, "log_softmax", F32, row, []uint32{x}, aI("axis", 1)))
	f := toMim(t, b.src)

	f32s := func(id uint32) []float64 {
		t := b.src.Tensors[b.g.Values[id].Ref]
		v := make([]float64, len(t.Data)/4)
		for i := range v {
			v[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(t.Data[4*i:])))
		}
		return v
	}
	sc, bi := f32s(scale), f32s(bias)
	rng := rand.New(rand.NewSource(3))
	xs := make([]float64, 16)
	for i := range xs {
		xs[i] = float64(rng.Float32()*4 - 2)
	}
	gelu := func(v float64) float64 { return 0.5 * v * (1 + math.Erf(v/math.Sqrt2)) }
	geluTanh := func(v float64) float64 {
		return 0.5 * v * (1 + math.Tanh(0.7978845608028654*(v+0.044715*v*v*v)))
	}
	want := map[string][]float64{}
	for i, v := range xs {
		p := float64(float32(float32(v)*float32(v)) + 0.5)
		want["log"] = append(want["log"], math.Log(p))
		want["cos"] = append(want["cos"], math.Cos(v))
		want["rsqrt"] = append(want["rsqrt"], 1/math.Sqrt(p))
		want["erf"] = append(want["erf"], math.Erf(v))
		want["gelu_erf"] = append(want["gelu_erf"], gelu(v))
		want["gelu_tanh"] = append(want["gelu_tanh"], geluTanh(v))
		want["geglu"] = append(want["geglu"], gelu(v)*p)
		if i%8 == 0 {
			r := xs[i : i+8]
			var mu, vr, mx, se float64
			for _, e := range r {
				mu += e / 8
			}
			mx = math.Inf(-1)
			for _, e := range r {
				vr += (e - mu) * (e - mu) / 8
				mx = math.Max(mx, e)
			}
			for _, e := range r {
				se += math.Exp(e - mx)
			}
			for j, e := range r {
				want["layer_norm"] = append(want["layer_norm"], (e-mu)/math.Sqrt(vr+1e-5)*sc[j]+bi[j])
				want["log_softmax"] = append(want["log_softmax"], e-mx-math.Log(se))
			}
		}
	}
	enc := func(v []float64) jsonTensor {
		raw := make([]byte, 4*len(v))
		for i, e := range v {
			binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(float32(e)))
		}
		return jsonTensor{Shape: []int{2, 8}, DType: "float32", Data: base64.StdEncoding.EncodeToString(raw)}
	}
	run := map[string]map[string]jsonTensor{"inputs": {"x": enc(xs)}, "outputs": {}}
	for k, v := range want {
		run["outputs"][k] = enc(v)
	}
	exp, _ := json.Marshal(map[string]any{"tolerance": 1e-5, "runs": []any{run}})
	path := filepath.Join(t.TempDir(), "expected.json")
	if err := os.WriteFile(path, exp, 0o644); err != nil {
		t.Fatal(err)
	}
	runONNX(t, exportONNX(t, f), path)
}
