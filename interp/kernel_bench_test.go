// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

package interp

import (
	"testing"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/ref"
)

// BenchmarkPrimitives runs graphs of one primitive over 1024x1024 elements
// with the fast paths on, and the same operation on the reference kernels
// alone. The Rust side is `cargo bench --bench kernels`.
func BenchmarkPrimitives(b *testing.B) {
	const n = 1024
	ints := func(k string, v ...int64) mim.Attr { return mim.Attr{Key: k, Type: mim.AttrInts, Ints: v} }
	mode := mim.Attr{Key: "mode", Type: mim.AttrString, String: "add"}
	to := func(dt mim.DType) []mim.Attr { return []mim.Attr{{Key: "to", Type: mim.AttrDType, DType: dt}} }
	for _, c := range []struct {
		name  string
		op    mim.Opcode
		in    mim.DType
		out   mim.DType
		shape []int
		attrs []mim.Attr
	}{
		{"add/f32", mim.OpAdd, mim.F32, mim.F32, []int{n, n}, nil},
		{"mul/bf16", mim.OpMul, mim.BF16, mim.BF16, []int{n, n}, nil},
		{"add/i32", mim.OpAdd, mim.I32, mim.I32, []int{n, n}, nil},
		{"cmplt/f32", mim.OpCmplt, mim.F32, mim.Bool, []int{n, n}, nil},
		{"sqrt/f32", mim.OpSqrt, mim.F32, mim.F32, []int{n, n}, nil},
		{"exp2/f32", mim.OpExp2, mim.F32, mim.F32, []int{n, n}, nil},
		{"sin/f32", mim.OpSin, mim.F32, mim.F32, []int{n, n}, nil},
		{"cast/f32/bf16", mim.OpCast, mim.F32, mim.BF16, []int{n, n}, to(mim.BF16)},
		{"cast/i32/f32", mim.OpCast, mim.I32, mim.F32, []int{n, n}, to(mim.F32)},
		{"permute/f32", mim.OpPermute, mim.F32, mim.F32, []int{n, n}, []mim.Attr{ints("perm", 1, 0)}},
		{"reduce/rows/f32", mim.OpReduce, mim.F32, mim.F32, []int{n, 1}, []mim.Attr{mode, ints("axes", 1)}},
		{"reduce/cols/f32", mim.OpReduce, mim.F32, mim.F32, []int{1, n}, []mim.Attr{mode, ints("axes", 0)}},
	} {
		in := map[string]*ref.Tensor{}
		var operands []*ref.Tensor
		g := newGB()
		var ids []uint32
		arity := ref.NumInputs(c.op)
		for i := range arity {
			t, _ := ref.New(c.in, []int{n, n})
			for k := range n * n {
				v := float64((k*7+i)%1000+1) / 8
				if ref.IsFloat(c.in) {
					t.SetBits(k, ref.RoundFloat(c.in, v, false))
				} else {
					t.SetBits(k, uint64(v*8))
				}
			}
			name := string(rune('a' + i))
			in[name] = t
			operands = append(operands, t)
			ids = append(ids, g.input(0, name, c.in, n, n))
		}
		dims := make([]mim.Dim, len(c.shape))
		for i, d := range c.shape {
			dims[i] = mim.Dim(d)
		}
		y := g.val("y", c.out, 0, dims...)
		g.op(0, c.op, ids, []uint32{y}, c.attrs...)
		g.output(0, y)
		b.Run("interp/"+c.name, func(b *testing.B) {
			p := g.load(b)
			p.FastPaths = true
			s := p.NewSession()
			b.ReportAllocs()
			for range b.N {
				if _, err := s.Run(in); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run("ref/"+c.name, func(b *testing.B) {
			b.ReportAllocs()
			for range b.N {
				if _, err := ref.Eval(c.op, c.attrs, operands, c.out, c.shape); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
