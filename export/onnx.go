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
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"strings"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/ref"
)

// The ONNX version written: opset 18 of the default domain, the first that
// takes the axes of every reduction as an input, in IR version 8.
const (
	onnxOpset     = 18
	onnxIRVersion = 8
	// onnxMaxModel is protobuf's 2 GiB limit on a message.
	onnxMaxModel = 1<<31 - 1
	// maxInline is the most elements a const op is written out in full;
	// larger ones are a scalar expanded at run time.
	maxInline = 4096
	// maxInlineDepth bounds the nesting of model-local composites.
	maxInlineDepth = 64
	// maxOps bounds the ops written, since composites that call one another
	// can stand for far more of them than the file holds.
	maxOps = 1 << 20
)

// onnxTypes maps mim dtypes to ONNX TensorProto data types.
var onnxTypes = map[mim.DType]int64{
	mim.F32: 1, mim.U8: 2, mim.I8: 3, mim.U16: 4, mim.I16: 5, mim.I32: 6, mim.I64: 7,
	mim.Bool: 9, mim.F16: 10, mim.F64: 11, mim.U32: 12, mim.U64: 13, mim.BF16: 16,
	mim.F8E4M3: 17, mim.F8E5M2: 19,
}

// ONNX writes the graph of f, with the weights it reads as initializers,
// as an ONNX model (opset 18) and returns the number of bytes written.
//
// Primitives map to single operators (exp2 and log2 to two, trunc to four)
// and standard-library composites to the operators that compute them:
// matmul, linear and conv2d to MatMul and Conv, softmax and layer_norm to
// their operators, the activations to theirs or a short formula, rms_norm
// to its body. Block-quantized weights read by dequantize, embedding or
// dequant_matmul are decoded to f32 initializers, since ONNX has no block
// types. Model-local composites are inlined. Symbolic dimensions become
// dim_params of the same name, and shapes that depend on them are computed
// at run time from the graph inputs.
//
// Graphs with variables, while or if, and the bitcast and scatter
// primitives, have no ONNX form here and return an error, as do composites
// without one (rope, attention, top_k, ...). Language models belong in
// GGUF.
func ONNX(w io.Writer, f *mim.File) (int64, error) {
	g, err := f.Graph()
	if err != nil {
		return 0, err
	}
	if g == nil {
		return 0, fmt.Errorf("onnx: the file has no graph")
	}
	if len(g.Updates) > 0 {
		return 0, fmt.Errorf("onnx: the graph has variables (state kept between runs, such as a key-value cache), which ONNX cannot hold; export language models to GGUF")
	}
	md, err := f.Metadata()
	if err != nil {
		return 0, err
	}
	e := &onnxExporter{
		f: f, g: g,
		used: map[string]bool{},
		refs: map[uint32]string{},
		deq:  map[uint32]string{},
		ks:   map[string]string{},
		syms: map[int]symSource{},
		next: map[string]int{},
	}
	main := g.Main()
	top := &scope{env: map[uint32]string{}}
	var inputs, outputs []*pb
	for _, id := range main.Inputs {
		name := e.name(top, id)
		v := g.Values[id]
		for ax, d := range v.Shape {
			if _, ok := e.syms[d.SymIndex()]; d.Symbolic() && !ok {
				e.syms[d.SymIndex()] = symSource{name, ax}
			}
		}
		vi, err := e.valueInfo(name, v)
		if err != nil {
			return 0, err
		}
		inputs = append(inputs, vi)
	}
	if err := e.subgraph(top, main.Ops, 0); err != nil {
		return 0, err
	}
	for _, id := range main.Outputs {
		vi, err := e.valueInfo(e.name(top, id), g.Values[id])
		if err != nil {
			return 0, err
		}
		outputs = append(outputs, vi)
	}

	var gp pb
	for _, n := range e.nodes {
		gp.msg(1, n)
	}
	title, _ := md[mim.KeyName].(string)
	if title == "" {
		title = "mim"
	}
	gp.str(2, title)
	for _, t := range e.inits {
		gp.msg(5, t)
	}
	for _, vi := range inputs {
		gp.msg(11, vi)
	}
	for _, vi := range outputs {
		gp.msg(12, vi)
	}
	var m pb
	m.int(1, onnxIRVersion)
	m.str(2, "mimir-model")
	m.msg(7, &gp)
	var opset pb
	opset.str(1, "")
	opset.int(2, onnxOpset)
	m.msg(8, &opset)
	for _, k := range []string{mim.KeyName, mim.KeyArchitecture, mim.KeyLicense} {
		if s, ok := md[k].(string); ok && s != "" {
			var p pb
			p.str(1, k)
			p.str(2, s)
			m.msg(14, &p)
		}
	}
	if len(m.b) > onnxMaxModel {
		return 0, fmt.Errorf("onnx: the model takes %d bytes, more than protobuf's 2 GiB limit", len(m.b))
	}
	n, err := w.Write(m.b)
	return int64(n), err
}

type symSource struct {
	input string
	axis  int
}

// scope names the values of one subgraph, or of one inlined composite.
type scope struct {
	env    map[uint32]string
	prefix string
}

type onnxExporter struct {
	f     *mim.File
	g     *mim.Graph
	nodes []*pb
	inits []*pb
	used  map[string]bool   // ONNX names taken
	refs  map[uint32]string // tensor index to its initializer
	deq   map[uint32]string // tensor index to its f32 initializer
	ks    map[string]string // scalar constants by dtype and value
	syms  map[int]symSource // where each symbolic dimension can be read
	calls int               // inlined composites, for name prefixes
	ops   int               // ops written
	next  map[string]int    // the suffix to try next for a name taken
}

// fresh returns base, or base with a suffix if that name is taken.
func (e *onnxExporter) fresh(base string) string {
	name := base
	i := max(e.next[base], 2)
	for ; e.used[name]; i++ {
		name = fmt.Sprintf("%s_%d", base, i)
	}
	e.next[base] = i
	e.used[name] = true
	return name
}

func (e *onnxExporter) tmp() string { return e.fresh("_t") }

// name returns the ONNX name of value id in scope s. Stored tensors become
// initializers on first use.
func (e *onnxExporter) name(s *scope, id uint32) string {
	if n, ok := s.env[id]; ok {
		return n
	}
	v := e.g.Values[id]
	base := v.Name
	if base == "" {
		base = fmt.Sprintf("v%d", id)
	}
	n := e.fresh(s.prefix + base)
	s.env[id] = n
	return n
}

// stored returns the initializer of a weight or constant value, or "" if
// id is not one. Block-dtype tensors cannot be initializers; plain is false
// for them.
func (e *onnxExporter) stored(id uint32) (name string, err error) {
	v := e.g.Values[id]
	switch v.Kind {
	case mim.KindWeight, mim.KindConst:
	case mim.KindVariable:
		return "", fmt.Errorf("onnx: value %q is a variable; ONNX models hold no state", v.Name)
	default:
		return "", nil
	}
	if n, ok := e.refs[v.Ref]; ok {
		return n, nil
	}
	t := e.f.TensorAt(int(v.Ref))
	if _, ok := onnxTypes[t.DType]; !ok {
		return "", fmt.Errorf("onnx: tensor %q is %s, which ONNX can only take decoded; only dequantize, embedding and dequant_matmul may read it", t.Name, t.DType)
	}
	n := e.fresh(t.Name)
	e.refs[v.Ref] = n
	e.initializer(n, t.DType, t.Shape, e.f.TensorData(t))
	return n, nil
}

// decoded returns an f32 initializer holding the decoded values of the
// stored tensor of value id.
func (e *onnxExporter) decoded(id uint32) (string, error) {
	v := e.g.Values[id]
	if n, ok := e.deq[v.Ref]; ok {
		return n, nil
	}
	t := e.f.TensorAt(int(v.Ref))
	var elems uint64 = 1
	for _, d := range t.Shape {
		elems *= d
	}
	vals := make([]float32, elems)
	if err := mim.Dequantize(t.DType, e.f.TensorData(t), vals); err != nil {
		return "", fmt.Errorf("onnx: tensor %q: %w", t.Name, err)
	}
	raw := make([]byte, 4*len(vals))
	for i, x := range vals {
		binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(x))
	}
	n := e.fresh(t.Name)
	e.deq[v.Ref] = n
	e.initializer(n, mim.F32, t.Shape, raw)
	return n, nil
}

func (e *onnxExporter) initializer(name string, dt mim.DType, shape []uint64, raw []byte) {
	var t pb
	dims := make([]int64, len(shape))
	for i, d := range shape {
		dims[i] = int64(d)
	}
	if len(dims) > 0 {
		t.ints(1, dims)
	}
	t.int(2, onnxTypes[dt])
	t.str(8, name)
	t.bytes(9, raw)
	e.inits = append(e.inits, &t)
}

// k returns a scalar initializer holding v in dtype dt.
func (e *onnxExporter) k(v float64, dt mim.DType) (string, error) {
	return e.scalar(mim.Attr{Type: mim.AttrFloat, Float: v}, dt)
}

// scalar returns a scalar initializer holding the value attribute v of a
// const or pad op in dtype dt.
func (e *onnxExporter) scalar(v mim.Attr, dt mim.DType) (string, error) {
	raw, err := scalarBytes(dt, v)
	if err != nil {
		return "", err
	}
	key := fmt.Sprintf("%s:%x", dt, raw)
	if n, ok := e.ks[key]; ok {
		return n, nil
	}
	n := e.fresh("_k")
	e.ks[key] = n
	e.initializer(n, dt, nil, raw)
	return n, nil
}

// int64s returns a 1-D int64 initializer.
func (e *onnxExporter) int64s(v []int64) string {
	raw := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(raw[8*i:], uint64(x))
	}
	n := e.fresh("_shape")
	e.initializer(n, mim.I64, []uint64{uint64(len(v))}, raw)
	return n
}

// scalarBytes encodes v in dtype dt, as const and pad do (spec/primitives.md
// section 5.32): rounded once to a float dtype, and refused if an integer
// dtype does not hold it.
func scalarBytes(dt mim.DType, v mim.Attr) ([]byte, error) {
	v.Key = "value"
	t, err := ref.Eval(mim.OpConst, []mim.Attr{v}, nil, dt, []int{})
	if err != nil {
		return nil, err
	}
	return t.Data, nil
}

// value returns the value attribute of a const or pad op, 0 if it has none.
func value(op *mim.Op) mim.Attr {
	if a := attr(op, "value"); a != nil {
		return *a
	}
	return mim.Attr{Type: mim.AttrFloat}
}

// shapeTensor returns an int64 tensor holding shape, computed at run time
// from the graph inputs where it has symbolic dimensions.
func (e *onnxExporter) shapeTensor(shape []mim.Dim) (string, error) {
	var parts []string
	var lit []int64
	symbolic := false
	for _, d := range shape {
		if !d.Symbolic() {
			lit = append(lit, int64(d))
			continue
		}
		symbolic = true
		src, ok := e.syms[d.SymIndex()]
		if !ok {
			return "", fmt.Errorf("onnx: symbolic dimension %d is not a dimension of any graph input", d.SymIndex())
		}
		if len(lit) > 0 {
			parts = append(parts, e.int64s(lit))
			lit = nil
		}
		out := e.tmp()
		e.node("Shape", []string{src.input}, []string{out}, aInt("start", int64(src.axis)), aInt("end", int64(src.axis+1)))
		parts = append(parts, out)
	}
	if !symbolic {
		return e.int64s(lit), nil
	}
	if len(lit) > 0 {
		parts = append(parts, e.int64s(lit))
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	out := e.tmp()
	e.node("Concat", parts, []string{out}, aInt("axis", 0))
	return out, nil
}

func (e *onnxExporter) node(op string, in, out []string, attrs ...*pb) {
	var n pb
	for _, s := range in {
		n.str(1, s)
	}
	for _, s := range out {
		n.str(2, s)
	}
	n.str(4, op)
	for _, a := range attrs {
		n.msg(5, a)
	}
	e.nodes = append(e.nodes, &n)
}

// op1 adds a node with one output, a new temporary, and returns its name.
func (e *onnxExporter) op1(op string, in []string, attrs ...*pb) string {
	out := e.tmp()
	e.node(op, in, []string{out}, attrs...)
	return out
}

func aInt(name string, v int64) *pb {
	var a pb
	a.str(1, name)
	a.int(3, v)
	a.int(20, 2)
	return &a
}

func aFloat(name string, v float64) *pb {
	var a pb
	a.str(1, name)
	a.float(2, float32(v))
	a.int(20, 1)
	return &a
}

func aInts(name string, v []int64) *pb {
	var a pb
	a.str(1, name)
	a.ints(8, v)
	a.int(20, 7)
	return &a
}

func aString(name, v string) *pb {
	var a pb
	a.str(1, name)
	a.str(4, v)
	a.int(20, 3)
	return &a
}

func (e *onnxExporter) valueInfo(name string, v mim.Value) (*pb, error) {
	et, ok := onnxTypes[v.DType]
	if !ok {
		return nil, fmt.Errorf("onnx: graph value %q is %s, which ONNX has no type for", name, v.DType)
	}
	var shape pb
	for _, d := range v.Shape {
		var dim pb
		if d.Symbolic() {
			dim.str(2, e.g.SymDims[d.SymIndex()].Name)
		} else {
			dim.int(1, int64(d))
		}
		shape.msg(1, &dim)
	}
	var tt pb
	tt.int(1, et)
	tt.msg(2, &shape)
	var tp pb
	tp.msg(1, &tt)
	var vi pb
	vi.str(1, name)
	vi.msg(2, &tp)
	return &vi, nil
}

// subgraph writes ops in scope s.
func (e *onnxExporter) subgraph(s *scope, ops []mim.Op, depth int) error {
	for i := range ops {
		if e.ops++; e.ops > maxOps {
			return fmt.Errorf("onnx: the graph takes more than %d ops with its composites inlined", maxOps)
		}
		if err := e.op(s, &ops[i], depth); err != nil {
			name := ops[i].Opcode.String()
			if ops[i].Opcode == mim.OpCall {
				name = "call " + callName(&ops[i])
			}
			if strings.HasPrefix(err.Error(), "onnx:") {
				return err
			}
			return fmt.Errorf("onnx: op %d (%s): %w", i, name, err)
		}
	}
	return nil
}

func attr(op *mim.Op, key string) *mim.Attr {
	for i := range op.Attrs {
		if op.Attrs[i].Key == key {
			return &op.Attrs[i]
		}
	}
	return nil
}

func attrInt(op *mim.Op, key string, def int64) int64 {
	if a := attr(op, key); a != nil {
		return a.Int
	}
	return def
}

func attrInts(op *mim.Op, key string, def []int64) []int64 {
	if a := attr(op, key); a != nil {
		return a.Ints
	}
	return def
}

func attrFloat(op *mim.Op, key string, def float64) float64 {
	if a := attr(op, key); a != nil {
		if a.Type == mim.AttrInt {
			return float64(a.Int)
		}
		return a.Float
	}
	return def
}

func callName(op *mim.Op) string {
	name := ""
	if a := attr(op, "name"); a != nil {
		name = a.String
	}
	return fmt.Sprintf("%s.v%d", name, attrInt(op, "version", 0))
}

// output names value id, the output of an op, as name if the value is
// not a graph output; otherwise it copies name to the output's own name.
func (e *onnxExporter) output(s *scope, id uint32, name string) {
	if _, ok := s.env[id]; !ok && e.g.Values[id].Kind != mim.KindOutput {
		s.env[id] = name
		return
	}
	e.node("Identity", []string{name}, []string{e.name(s, id)})
}

var unaryOps = map[mim.Opcode]string{
	mim.OpNeg: "Neg", mim.OpRecip: "Reciprocal", mim.OpSqrt: "Sqrt", mim.OpSin: "Sin",
}

var binaryOps = map[mim.Opcode]string{
	mim.OpAdd: "Add", mim.OpMul: "Mul", mim.OpMax: "Max", mim.OpPow: "Pow", mim.OpIdiv: "Div",
	mim.OpCmplt: "Less", mim.OpCmpeq: "Equal",
}

func isFloat(dt mim.DType) bool {
	switch dt {
	case mim.F32, mim.F16, mim.BF16, mim.F64:
		return true
	}
	return false
}

func isUnsigned(dt mim.DType) bool {
	switch dt {
	case mim.U8, mim.U16, mim.U32, mim.U64:
		return true
	}
	return false
}

func (e *onnxExporter) op(s *scope, op *mim.Op, depth int) error {
	in := make([]string, len(op.Inputs))
	// Inputs are named lazily: dequantize, embedding and dequant_matmul
	// read block-dtype weights that have no initializer of their own.
	input := func(i int) (string, error) {
		if in[i] != "" {
			return in[i], nil
		}
		id := op.Inputs[i]
		n, err := e.stored(id)
		if err != nil {
			return "", err
		}
		if n == "" {
			n = e.name(s, id)
		}
		in[i] = n
		return n, nil
	}
	all := func() error {
		for i := range in {
			if _, err := input(i); err != nil {
				return err
			}
		}
		return nil
	}
	if op.Opcode == mim.OpCall {
		return e.call(s, op, input, depth)
	}
	if len(op.Outputs) != 1 {
		return fmt.Errorf("%d outputs", len(op.Outputs))
	}
	if op.Opcode >= mim.OpNeg && op.Opcode <= mim.OpDequantize && len(op.Inputs) != ref.NumInputs(op.Opcode) {
		return fmt.Errorf("%d inputs, want %d", len(op.Inputs), ref.NumInputs(op.Opcode))
	}
	outID := op.Outputs[0]
	ov := e.g.Values[outID]
	if op.Opcode != mim.OpDequantize {
		if err := all(); err != nil {
			return err
		}
	}
	var dt mim.DType
	if len(op.Inputs) > 0 {
		dt = e.g.Values[op.Inputs[0]].DType
	}
	out := func() []string { return []string{e.name(s, outID)} }

	if name, ok := unaryOps[op.Opcode]; ok {
		e.node(name, in, out())
		return nil
	}
	if name, ok := binaryOps[op.Opcode]; ok {
		e.node(name, in, out())
		return nil
	}
	switch op.Opcode {
	case mim.OpExp2:
		two, err := e.k(2, dt)
		if err != nil {
			return err
		}
		e.node("Pow", []string{two, in[0]}, out())
	case mim.OpLog2:
		k, err := e.k(1/math.Ln2, dt)
		if err != nil {
			return err
		}
		e.node("Mul", []string{e.op1("Log", in), k}, out())
	case mim.OpTrunc:
		if !isFloat(dt) {
			e.output(s, outID, in[0])
			return nil
		}
		zero, err := e.k(0, dt)
		if err != nil {
			return err
		}
		neg := e.op1("Less", []string{in[0], zero})
		e.node("Where", []string{neg, e.op1("Ceil", in), e.op1("Floor", in)}, out())
	case mim.OpCast:
		to, ok := onnxTypes[ov.DType]
		if !ok {
			return fmt.Errorf("cast to %s", ov.DType)
		}
		e.node("Cast", in, out(), aInt("to", to))
	case mim.OpImod:
		e.node("Mod", in, out(), aInt("fmod", 1))
	case mim.OpShl, mim.OpShr:
		if !isUnsigned(dt) {
			return fmt.Errorf("ONNX shifts only unsigned integers, not %s", dt)
		}
		dir := "LEFT"
		if op.Opcode == mim.OpShr {
			dir = "RIGHT"
		}
		e.node("BitShift", in, out(), aString("direction", dir))
	case mim.OpAnd, mim.OpOr, mim.OpXor:
		name := map[mim.Opcode]string{mim.OpAnd: "And", mim.OpOr: "Or", mim.OpXor: "Xor"}[op.Opcode]
		if dt != mim.Bool {
			name = "Bitwise" + name
		}
		e.node(name, in, out())
	case mim.OpWhere:
		e.node("Where", in, out())
	case mim.OpReduce:
		mode := ""
		if a := attr(op, "mode"); a != nil {
			mode = a.String
		}
		axes := attrInts(op, "axes", nil)
		if len(axes) == 0 {
			e.output(s, outID, in[0])
			return nil
		}
		name := map[string]string{"add": "ReduceSum", "mul": "ReduceProd", "max": "ReduceMax"}[mode]
		if name == "" {
			return fmt.Errorf("reduce mode %q", mode)
		}
		e.node(name, []string{in[0], e.int64s(axes)}, out(), aInt("keepdims", 1))
	case mim.OpReshape:
		shape, err := e.shapeTensor(ov.Shape)
		if err != nil {
			return err
		}
		e.node("Reshape", []string{in[0], shape}, out(), aInt("allowzero", 1))
	case mim.OpExpand:
		shape, err := e.shapeTensor(ov.Shape)
		if err != nil {
			return err
		}
		e.node("Expand", []string{in[0], shape}, out())
	case mim.OpPermute:
		e.node("Transpose", in, out(), aInts("perm", attrInts(op, "perm", nil)))
	case mim.OpPad:
		p := attrInts(op, "pads", nil)
		r := len(p) / 2
		pads := make([]int64, 2*r)
		for i := 0; i < r; i++ {
			pads[i], pads[r+i] = p[2*i], p[2*i+1]
		}
		v, err := e.scalar(value(op), dt)
		if err != nil {
			return err
		}
		e.node("Pad", []string{in[0], e.int64s(pads), v}, out(), aString("mode", "constant"))
	case mim.OpShrink:
		begin := attrInts(op, "begin", nil)
		end := append([]int64(nil), attrInts(op, "end", nil)...)
		if len(begin) != len(end) {
			return fmt.Errorf("%d begins and %d ends", len(begin), len(end))
		}
		axes := make([]int64, len(begin))
		for i := range end {
			if end[i] == -1 {
				end[i] = math.MaxInt64
			}
			axes[i] = int64(i)
		}
		e.node("Slice", []string{in[0], e.int64s(begin), e.int64s(end), e.int64s(axes)}, out())
	case mim.OpGather:
		e.node("Gather", in, out(), aInt("axis", attrInt(op, "axis", 0)))
	case mim.OpConst:
		v := value(op)
		var elems int64 = 1
		lit := true
		dims := make([]uint64, len(ov.Shape))
		for i, d := range ov.Shape {
			if d.Symbolic() {
				lit = false
				break
			}
			if d > 0 && elems > maxInline {
				elems = maxInline + 1 // enough to know, and no overflow
			} else {
				elems *= int64(min(d, maxInline+1))
			}
			dims[i] = uint64(d)
		}
		if lit && elems <= maxInline {
			one, err := scalarBytes(ov.DType, v)
			if err != nil {
				return err
			}
			raw := make([]byte, 0, int(elems)*len(one))
			for range elems {
				raw = append(raw, one...)
			}
			e.initializer(e.name(s, outID), ov.DType, dims, raw)
			return nil
		}
		k, err := e.scalar(v, ov.DType)
		if err != nil {
			return err
		}
		shape, err := e.shapeTensor(ov.Shape)
		if err != nil {
			return err
		}
		e.node("Expand", []string{k, shape}, out())
	case mim.OpDequantize:
		x := op.Inputs[0]
		var src string
		if k := e.g.Values[x].Kind; (k == mim.KindWeight || k == mim.KindConst) && !e.g.Values[x].Zero {
			n, err := e.decoded(x)
			if err != nil {
				return err
			}
			src = n
		} else {
			if e.g.Values[x].DType.IsBlock() {
				return fmt.Errorf("dequantize of a computed %s tensor", e.g.Values[x].DType)
			}
			n, err := input(0)
			if err != nil {
				return err
			}
			src = e.op1("Cast", []string{n}, aInt("to", onnxTypes[mim.F32]))
		}
		if ov.DType == mim.F32 {
			e.output(s, outID, src)
		} else {
			e.node("Cast", []string{src}, out(), aInt("to", onnxTypes[ov.DType]))
		}
	default:
		return fmt.Errorf("%s has no ONNX form here", op.Opcode)
	}
	return nil
}
