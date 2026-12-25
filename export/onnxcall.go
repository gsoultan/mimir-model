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
	"fmt"

	mim "github.com/gsoultan/mimir-model"
)

// callInputs holds the composites with an ONNX form and the fewest and most
// inputs of each.
var callInputs = map[string][2]int{
	"matmul": {2, 2}, "linear": {2, 3}, "dequant_matmul": {2, 3}, "conv2d": {2, 3},
	"softmax": {1, 1}, "log_softmax": {1, 1}, "exp": {1, 1}, "log": {1, 1}, "cos": {1, 1},
	"sigmoid": {1, 1}, "tanh": {1, 1}, "erf": {1, 1}, "rsqrt": {1, 1}, "silu": {1, 1},
	"gelu_erf": {1, 1}, "gelu_tanh": {1, 1}, "swiglu": {2, 2}, "geglu": {2, 2},
	"rms_norm": {1, 2}, "layer_norm": {2, 3}, "embedding": {2, 2},
}

// call writes a composite call: a model-local composite is inlined, a
// standard-library one becomes the operators that compute it.
func (e *onnxExporter) call(s *scope, op *mim.Op, input func(int) (string, error), depth int) error {
	name := ""
	if a := attr(op, "name"); a != nil {
		name = a.String
	}
	version := attrInt(op, "version", 0)
	for _, c := range e.g.Composites {
		if c.Name == name && int64(c.Version) == version {
			return e.inline(s, op, input, c, depth)
		}
	}
	if len(op.Outputs) != 1 {
		return fmt.Errorf("%d outputs", len(op.Outputs))
	}
	outID := op.Outputs[0]
	ov := e.g.Values[outID]
	out := func() []string { return []string{e.name(s, outID)} }
	n := len(op.Inputs)
	if a, ok := callInputs[name]; !ok || version != 1 {
		return fmt.Errorf("composite %s.v%d has no ONNX form here", name, version)
	} else if n < a[0] || n > a[1] {
		return fmt.Errorf("composite %s.v1 takes %d to %d inputs, not %d", name, a[0], a[1], n)
	}
	// Weights that need decoding are named by the cases that read them.
	switch name {
	case "dequant_matmul", "embedding":
	default:
		for i := range n {
			if _, err := input(i); err != nil {
				return err
			}
		}
	}
	in := func(i int) string { v, _ := input(i); return v }
	dt := e.g.Values[op.Inputs[0]].DType
	k := func(v float64) string {
		name, err := e.k(v, dt)
		if err != nil {
			panic(err) // dt is a float dtype, checked below
		}
		return name
	}
	switch name {
	case "matmul", "softmax", "log_softmax", "exp", "log", "cos", "rsqrt", "sigmoid", "tanh",
		"erf", "silu", "gelu_erf", "gelu_tanh", "swiglu", "geglu", "rms_norm", "layer_norm", "linear", "conv2d", "dequant_matmul":
		if !isFloat(dt) && name != "matmul" {
			return fmt.Errorf("composite %s.v1 on %s", name, dt)
		}
	}
	switch name {
	case "matmul":
		e.node("MatMul", []string{in(0), in(1)}, out())
	case "linear", "dequant_matmul":
		w := ""
		if name == "linear" {
			w = in(1)
		} else {
			wid := op.Inputs[1]
			if k := e.g.Values[wid].Kind; k != mim.KindWeight && k != mim.KindConst {
				return fmt.Errorf("dequant_matmul.v1 of a computed weight")
			}
			d, err := e.decoded(wid)
			if err != nil {
				return err
			}
			w = d
			if dt != mim.F32 {
				w = e.op1("Cast", []string{w}, aInt("to", onnxTypes[dt]))
			}
			for i := 0; i < n; i++ {
				if i != 1 {
					if _, err := input(i); err != nil {
						return err
					}
				}
			}
		}
		wt := e.op1("Transpose", []string{w}, aInts("perm", []int64{1, 0}))
		if n < 3 {
			e.node("MatMul", []string{in(0), wt}, out())
			return nil
		}
		e.node("Add", []string{e.op1("MatMul", []string{in(0), wt}), in(2)}, out())
	case "conv2d":
		p := attrInts(op, "pads", []int64{0, 0, 0, 0})
		if len(p) != 4 {
			return fmt.Errorf("conv2d.v1 pads %v", p)
		}
		ins := []string{in(0), in(1)}
		if n > 2 {
			ins = append(ins, in(2))
		}
		e.node("Conv", ins, out(),
			aInts("strides", attrInts(op, "strides", []int64{1, 1})),
			aInts("dilations", attrInts(op, "dilations", []int64{1, 1})),
			aInts("pads", []int64{p[0], p[2], p[1], p[3]}),
			aInt("group", attrInt(op, "groups", 1)))
	case "softmax":
		e.node("Softmax", []string{in(0)}, out(), aInt("axis", attrInt(op, "axis", -1)))
	case "log_softmax":
		e.node("LogSoftmax", []string{in(0)}, out(), aInt("axis", attrInt(op, "axis", -1)))
	case "exp", "log", "cos", "sigmoid", "tanh", "erf":
		ops := map[string]string{"exp": "Exp", "log": "Log", "cos": "Cos", "sigmoid": "Sigmoid", "tanh": "Tanh", "erf": "Erf"}
		e.node(ops[name], []string{in(0)}, out())
	case "rsqrt":
		e.node("Reciprocal", []string{e.op1("Sqrt", []string{in(0)})}, out())
	case "silu":
		e.node("Mul", []string{in(0), e.op1("Sigmoid", []string{in(0)})}, out())
	case "gelu_erf", "gelu_tanh":
		e.node("Mul", []string{e.gelu(in(0), name == "gelu_tanh", k), in(0)}, out())
	case "swiglu":
		silu := e.op1("Mul", []string{in(0), e.op1("Sigmoid", []string{in(0)})})
		e.node("Mul", []string{silu, in(1)}, out())
	case "geglu":
		approx := "none"
		if a := attr(op, "approximate"); a != nil {
			approx = a.String
		}
		if approx != "none" && approx != "tanh" {
			return fmt.Errorf("geglu.v1 approximate %q", approx)
		}
		g := e.op1("Mul", []string{e.gelu(in(0), approx == "tanh", k), in(0)})
		e.node("Mul", []string{g, in(1)}, out())
	case "rms_norm":
		return e.rmsNorm(op, in, out(), dt, len(ov.Shape))
	case "layer_norm":
		ins := []string{in(0), in(1)}
		if n > 2 {
			ins = append(ins, in(2))
		}
		e.node("LayerNormalization", ins, out(),
			aInt("axis", attrInt(op, "axis", -1)),
			aFloat("epsilon", attrFloat(op, "epsilon", 1e-5)),
			aInt("stash_type", 1))
	case "embedding":
		tid := op.Inputs[0]
		tv := e.g.Values[tid]
		table := ""
		stored := (tv.Kind == mim.KindWeight || tv.Kind == mim.KindConst) && !tv.Zero
		if stored && (tv.DType.IsBlock() || tv.DType == mim.F8E4M3 || tv.DType == mim.F8E5M2) {
			d, err := e.decoded(tid)
			if err != nil {
				return err
			}
			table = d
		} else {
			t, err := input(0)
			if err != nil {
				return err
			}
			table = t
		}
		ids, err := input(1)
		if err != nil {
			return err
		}
		e.node("Gather", []string{table, ids}, out(), aInt("axis", 0))
	}
	return nil
}

// gelu returns 0.5·(1 + erf(x/√2)), or its tanh form, which times x is
// GELU (spec/stdlib.md sections 4.5 and 4.6).
func (e *onnxExporter) gelu(x string, approx bool, k func(float64) string) string {
	var inner string
	if approx {
		cube := e.op1("Mul", []string{x, e.op1("Mul", []string{x, x})})
		poly := e.op1("Add", []string{x, e.op1("Mul", []string{k(0.044715), cube})})
		inner = e.op1("Tanh", []string{e.op1("Mul", []string{k(0.7978845608028654), poly})})
	} else {
		inner = e.op1("Erf", []string{e.op1("Mul", []string{x, k(0.7071067811865476)})})
	}
	return e.op1("Mul", []string{k(0.5), e.op1("Add", []string{k(1), inner})})
}

// rmsNorm writes rms_norm.v1: computed in f32 (f64 for f64 inputs), its
// result cast back to the input dtype.
func (e *onnxExporter) rmsNorm(op *mim.Op, in func(int) string, out []string, dt mim.DType, rank int) error {
	ax := attrInt(op, "axis", -1)
	if ax < 0 {
		ax += int64(rank)
	}
	if ax < 0 || ax >= int64(rank) {
		return fmt.Errorf("rms_norm.v1 axis %d of rank %d", attrInt(op, "axis", -1), rank)
	}
	axes := make([]int64, 0, rank)
	for a := ax; a < int64(rank); a++ {
		axes = append(axes, a)
	}
	cdt := mim.F32
	if dt == mim.F64 {
		cdt = mim.F64
	}
	cast := func(x string) string {
		if dt == cdt {
			return x
		}
		return e.op1("Cast", []string{x}, aInt("to", onnxTypes[cdt]))
	}
	eps, err := e.k(attrFloat(op, "epsilon", 1e-6), cdt)
	if err != nil {
		return err
	}
	x := cast(in(0))
	ms := e.op1("ReduceMean", []string{e.op1("Mul", []string{x, x}), e.int64s(axes)}, aInt("keepdims", 1))
	inv := e.op1("Reciprocal", []string{e.op1("Sqrt", []string{e.op1("Add", []string{ms, eps})})})
	y := e.op1("Mul", []string{x, inv})
	if len(op.Inputs) > 1 {
		y = e.op1("Mul", []string{y, cast(in(1))})
	}
	if dt == cdt {
		e.node("Identity", []string{y}, out)
	} else {
		e.node("Cast", []string{y}, out, aInt("to", onnxTypes[dt]))
	}
	return nil
}

// inline writes the body of model-local composite c in a scope of its own.
func (e *onnxExporter) inline(s *scope, op *mim.Op, input func(int) (string, error), c mim.Composite, depth int) error {
	if depth >= maxInlineDepth {
		return fmt.Errorf("composites nested more than %d deep", maxInlineDepth)
	}
	sub := e.g.Subgraphs[c.Subgraph]
	if len(sub.Inputs) != len(op.Inputs) || len(sub.Outputs) != len(op.Outputs) {
		return fmt.Errorf("composite %s takes %d inputs and gives %d outputs, called with %d and %d",
			c.Name, len(sub.Inputs), len(sub.Outputs), len(op.Inputs), len(op.Outputs))
	}
	e.calls++
	inner := &scope{env: map[uint32]string{}, prefix: fmt.Sprintf("%s%s.%d/", s.prefix, c.Name, e.calls)}
	for i, id := range sub.Inputs {
		n, err := input(i)
		if err != nil {
			return err
		}
		inner.env[id] = n
	}
	if err := e.subgraph(inner, sub.Ops, depth+1); err != nil {
		return err
	}
	for i, id := range sub.Outputs {
		n, err := e.innerName(inner, id)
		if err != nil {
			return err
		}
		e.output(s, op.Outputs[i], n)
	}
	return nil
}

// innerName names an output of an inlined composite, which may be one of
// its inputs or a stored tensor rather than the result of one of its ops.
func (e *onnxExporter) innerName(s *scope, id uint32) (string, error) {
	if n, ok := s.env[id]; ok {
		return n, nil
	}
	n, err := e.stored(id)
	if err != nil || n != "" {
		return n, err
	}
	return e.name(s, id), nil
}
