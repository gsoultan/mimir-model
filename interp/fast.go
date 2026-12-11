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

package interp

import (
	"encoding/binary"
	"math"
	"slices"
	"sync"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/internal/kernels"
	"github.com/gsoultan/mimir-model/ref"
)

// Fast paths (spec/stdlib.md section 1.2). Each one computes a composite
// directly in float32 instead of evaluating its canonical body element by
// element, and must stay within the composite's tolerance; the tests check
// each against its body. A fast path that does not handle its inputs (an
// unusual dtype or broadcast) returns handled = false and the executor
// falls back to the canonical body.
//
// They are parallelised over output rows. The inner loops are in package
// internal/kernels: AVX2 assembly on amd64, which decodes block weights
// inside the dot product, and plain Go elsewhere. Weights are always
// decoded exactly and activations are never quantized, so the
// dequant_matmul.v1 tolerance holds.

type fastFunc func(al *arena, attrs []mim.Attr, in []*ref.Tensor, dts []mim.DType, shapes [][]int) (out []*ref.Tensor, handled bool, err error)

var fastPaths = map[string]fastFunc{
	"linear.v1":            fastLinear,
	"dequant_matmul.v1":    fastDequantMatmul,
	"dequant_matmul_a8.v1": fastDequantMatmulA8,
	"dequant_matmul_a8.v2": fastDequantMatmulA8V2,
	"rms_norm.v1":          fastRMSNorm,
	"swiglu.v1":            fastSwiglu,
	"rope.v1":              fastRope,
	"rope.v2":              fastRopeV2,
	"attention.v1":         fastAttention,
	"attention.v2":         fastAttentionV2,
	"embedding.v1":         fastEmbedding,
	"conv2d.v1":            fastConv2d,
	"sigmoid.v1":           fastSigmoid,
	"tanh.v1":              fastTanh,
	"silu.v1":              fastSilu,
	"matmul.v1":            fastMatmul,
	"softmax.v1":           fastSoftmax,
}

// fastSigmoid and fastTanh compute sigmoid.v1 and tanh.v1 of f32 tensors
// with the kernels of package kernels: in float32 within a few units in
// the last place where there is a vector kernel, else in float64 rounded
// once; both inside the spec's tolerances, rel (16 + 2 abs(x)) u and abs
// 16 u. A NaN gives the reference's NaN, and infinities the limits, as
// the bodies do.
func fastSigmoid(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	return fastUnaryF32(al, list, in, kernels.SigmoidF32)
}

func fastTanh(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	return fastUnaryF32(al, list, in, kernels.TanhF32)
}

// fastSilu computes silu.v1 of f32 tensors: x times the sigmoid of
// fastSigmoid, multiplied in float32, within the spec's rel (20 + 2
// abs(x)) u. A NaN, and the NaN of -inf times 0, give the reference's
// NaN, as the body does.
func fastSilu(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	return fastUnaryF32(al, list, in, siluF32)
}

// siluF32 sets y = x * sigmoid(x) for the elements of y. Far below zero
// the sigmoid is about to underflow, and a float32 product with it would
// lose what the body keeps, so the few such elements are computed in
// float64 and rounded once.
func siluF32(y, x []float32, nan float32) {
	kernels.SigmoidF32(y, x, nan)
	for i, s := range y {
		r := x[i] * s
		if x[i] < -80 {
			r = float32(float64(x[i]) / (1 + math.Exp(-float64(x[i]))))
		}
		if r != r {
			r = nan
		}
		y[i] = r
	}
}

func fastUnaryF32(al *arena, list []mim.Attr, in []*ref.Tensor, f func(y, x []float32, nan float32)) ([]*ref.Tensor, bool, error) {
	if len(list) != 0 || len(in) != 1 || in[0].DType != mim.F32 {
		return nil, false, nil
	}
	y := al.f32(in[0].NumElems(), false)
	unaryF32(y, f32View(in[0]), f)
	return al.one(al.f32Tensor(in[0].Shape, y)), true, nil
}

// unaryF32 sets y = f(x), in pieces across the workers when y is long.
func unaryF32(y, x []float32, f func(y, x []float32, nan float32)) {
	parallelWork(pieces(len(y), unaryPiece), len(y), func(lo, hi int) {
		unaryF32Piece(y, x, f, lo, hi)
	})
}

// unaryPiece is the elements of a piece of a unary op's work.
const unaryPiece = 4096

// pieces is the number of pieces of n elements, per pieces each.
func pieces(n, per int) int { return (n + per - 1) / per }

// unaryF32Piece sets pieces lo to hi-1 of y = f(x).
func unaryF32Piece(y, x []float32, f func(y, x []float32, nan float32), lo, hi int) {
	lo, hi = lo*unaryPiece, min(hi*unaryPiece, len(y))
	f(y[lo:hi], x[lo:hi], nanF32)
}

// nanF32 is the reference's NaN.
var nanF32 = math.Float32frombits(uint32(ref.RoundFloat(mim.F32, math.NaN(), false)))

// matrixRows decodes rows of a [N, K] matrix of any decodable dtype.
type matrixRows struct {
	t        *ref.Tensor
	k        int
	rowBytes int
}

func newMatrixRows(t *ref.Tensor) (matrixRows, bool) {
	if len(t.Shape) != 2 || (t.DType.IsBlock() && uint64(t.Shape[1])%t.DType.BlockElems() != 0) {
		return matrixRows{}, false
	}
	k := [1]int{t.Shape[1]}
	n, err := ref.ByteSize(t.DType, k[:])
	if err != nil {
		return matrixRows{}, false
	}
	return matrixRows{t: t, k: t.Shape[1], rowBytes: n}, true
}

func (m *matrixRows) rowBytesOf(i int) []byte {
	return m.t.Data[i*m.rowBytes : (i+1)*m.rowBytes]
}

func (m *matrixRows) row(i int, dst []float32) {
	// The length checks of Dequantize cannot fail: the row size was
	// computed from the dtype and K.
	_ = mim.Dequantize(m.t.DType, m.rowBytesOf(i), dst)
}

// linearF32 computes x [rows, K] times w^T for w [N, K], plus bias.
func linearF32(al *arena, x []float32, rows int, w matrixRows, bias []float32) []float32 {
	n, k := w.t.Shape[0], w.k
	y := al.f32(rows*n, false)
	if rows*n*k/16 < minParallelWork {
		linearCols(y, x, rows, &w, bias, 0, n)
		return y
	}
	t := linearTasks.get()
	defer linearTasks.put(t)
	*t = linearTask{y: y, x: x, rows: rows, w: w, bias: bias}
	parallelTask(n, t)
	return y
}

// linearTask is linearF32's work over the weight rows, held in a reused
// struct.
type linearTask struct {
	y, x, bias []float32
	rows       int
	w          matrixRows
}

var linearTasks taskPool[linearTask]

func (t *linearTask) piece(lo, hi int) { linearCols(t.y, t.x, t.rows, &t.w, t.bias, lo, hi) }

// linearCols computes columns lo to hi-1 of y = x w^T + bias, y of
// rows rows of the n rows of w.
func linearCols(y, x []float32, rows int, w *matrixRows, bias []float32, lo, hi int) {
	n, k := w.t.Shape[0], w.k
	rd := getRowDot(w.t.DType, k)
	defer rowDots.Put(rd)
	for j := lo; j < hi; j++ {
		rd.Load(w.rowBytesOf(j), rows)
		for i := 0; i < rows; i++ {
			s := rd.Dot(x[i*k : (i+1)*k])
			if bias != nil {
				s += bias[j]
			}
			y[i*n+j] = s
		}
	}
}

func linearFast(al *arena, in []*ref.Tensor) ([]*ref.Tensor, bool) {
	x, w := in[0], in[1]
	if x.DType != mim.F32 || len(x.Shape) < 2 {
		return nil, false
	}
	m, ok := newMatrixRows(w)
	if !ok || x.Shape[len(x.Shape)-1] != m.k {
		return nil, false
	}
	var bias []float32
	if len(in) == 3 {
		if in[2].DType != mim.F32 || len(in[2].Shape) != 1 || in[2].Shape[0] != w.Shape[0] {
			return nil, false
		}
		bias = f32View(in[2])
	}
	rows := x.NumElems() / m.k
	y := linearF32(al, f32View(x), rows, m, bias)
	return al.one(al.f32Tensor(rowsShape(x.Shape, w.Shape[0]), y)), true
}

// rowsShape returns xs with its last dimension replaced by n, in a buffer
// of its own for up to 8 dimensions, which the caller copies.
func rowsShape(xs []int, n int) []int {
	var buf [8]int
	s := append(buf[:0], xs[:len(xs)-1]...)
	return append(s, n)
}

// rowDots keeps the scratch space of kernels.RowDot between calls.
var rowDots sync.Pool

// getRowDot returns a RowDot for rows of dtype dt and length k from
// rowDots, to be put back once done.
func getRowDot(dt mim.DType, k int) *kernels.RowDot {
	if rd, _ := rowDots.Get().(*kernels.RowDot); rd != nil {
		rd.Reset(dt, k)
		return rd
	}
	return kernels.NewRowDot(dt, k)
}

func fastLinear(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	if len(list) != 0 || len(in) < 2 || len(in) > 3 || in[1].DType != mim.F32 {
		return nil, false, nil
	}
	out, ok := linearFast(al, in)
	return out, ok, nil
}

func fastDequantMatmul(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	if len(list) != 0 || len(in) < 2 || len(in) > 3 {
		return nil, false, nil
	}
	if err := checkDequantMatmul(in); err != nil {
		return nil, false, err
	}
	out, ok := linearFast(al, in)
	return out, ok, nil
}

// fastDequantMatmulA8 runs dequant_matmul_a8.v1 with the activations
// quantized to 8-bit blocks where the kernels allow (spec/stdlib.md section
// 3.4), and as dequant_matmul.v1 otherwise.
func fastDequantMatmulA8(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	if len(list) != 0 {
		return nil, false, nil
	}
	return dequantMatmulA8(al, in, 32)
}

// fastDequantMatmulA8V2 runs dequant_matmul_a8.v2 as fastDequantMatmulA8
// does, with activation blocks of the call's block attribute.
func fastDequantMatmulA8V2(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	block, err := a8Block(list)
	if err != nil {
		return nil, false, err
	}
	return dequantMatmulA8(al, in, block)
}

func dequantMatmulA8(al *arena, in []*ref.Tensor, block int) ([]*ref.Tensor, bool, error) {
	if len(in) < 2 || len(in) > 3 {
		return nil, false, nil
	}
	if err := checkDequantMatmul(in); err != nil {
		return nil, false, err
	}
	x, w := in[0], in[1]
	if !kernels.FusedQ8Blocks(w.DType, block) {
		out, ok := linearFast(al, in)
		return out, ok, nil
	}
	m, ok := newMatrixRows(w)
	if !ok || x.DType != mim.F32 || x.Shape[len(x.Shape)-1] != m.k {
		return nil, false, nil
	}
	var bias []float32
	if len(in) == 3 {
		if in[2].DType != mim.F32 {
			return nil, false, nil
		}
		bias = f32View(in[2])
	}
	rows := x.NumElems() / m.k
	y := linearA8(al, f32View(x), rows, m, bias, block)
	return al.one(al.f32Tensor(rowsShape(x.Shape, w.Shape[0]), y)), true, nil
}

// linearA8 is linearF32 with each row of x quantized to 8-bit blocks. Rows
// of x or w that the 8-bit kernels refuse (values that are not finite or
// very large) use the float32 kernels. Where the weights' dtype has a
// four-row kernel, rows of x go through it four at a time; its results are
// those of the one-row kernel, bit for bit, so the output does not depend
// on how many rows are multiplied together. The activation blocks are block
// long, and kernels.FusedQ8Blocks must accept the weights' dtype for it.
func linearA8(al *arena, x []float32, rows int, w matrixRows, bias []float32, block int) []float32 {
	n, k := w.t.Shape[0], w.k
	acts := q8Batches.Get().(*kernels.Q8Batch)
	defer q8Batches.Put(acts)
	acts.Reset(k, rows)
	qb := bools.get(2 * rows)
	defer bools.put(qb)
	quantized, four := qb.v[:rows], qb.v[rows:]
	clear(four)
	if rows == 1 {
		quantized[0] = acts.Row(0).QuantizeBlocks(x[:k], block)
	} else {
		parallel(rows, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				quantized[i] = acts.Row(i).QuantizeBlocks(x[i*k:(i+1)*k], block)
			}
		})
	}
	y := al.f32(rows*n, false)
	// tiled[j/16] reports whether the tile kernels (AMX or VNNI) computed
	// weight rows j to j+15 for the quantized rows of x. A last group of
	// fewer than 16 rows goes with the others: running the four-row
	// kernels for it would read every weight row once more.
	var tiled []bool
	if block == 256 && kernels.TileQ8(w.t.DType) && rows >= kernels.TileMinRows() {
		tiled = linearA8Tiles(acts, quantized, w, bias, y)
	}
	// four[i] reports whether rows i to i+3 are all quantized.
	x4 := kernels.FusedQ8x4(w.t.DType) || block == 256
	for i := 0; x4 && i+4 <= rows; i++ {
		four[i] = quantized[i] && quantized[i+1] && quantized[i+2] && quantized[i+3]
	}
	// The rows of x go through in blocks of rb, and each piece of weight
	// rows runs over one block before the next, so that the block's quants
	// stay in the core's cache while every weight row of the piece reads
	// them. Without blocks, each weight row would read all of x, which for
	// a long prompt does not fit in the cache.
	rb := a8RowBlock(k, w.t.DType)
	allQuantized := true
	for _, q := range quantized {
		allQuantized = allQuantized && q
	}
	if allQuantized && n%kernels.TileRows == 0 && len(tiled) == n/kernels.TileRows && !slices.Contains(tiled, false) {
		return y
	}
	t := linearA8Tasks.get()
	defer linearA8Tasks.put(t)
	*t = linearA8Task{x: x, rows: rows, w: w, bias: bias, y: y, acts: acts, quantized: quantized,
		four: four, tiled: tiled, allQuantized: allQuantized, rb: rb}
	parallelTask(n, t)
	return y
}

// linearA8Task is the work of linearA8 over the weight rows, held in a
// reused struct so that a call allocates nothing.
type linearA8Task struct {
	x               []float32
	rows            int
	w               matrixRows
	bias, y         []float32
	acts            *kernels.Q8Batch
	quantized, four []bool
	tiled           []bool
	allQuantized    bool
	rb              int
}

var linearA8Tasks taskPool[linearA8Task]

// tileDone reports whether the tile kernels computed weight rows j's run
// of 16 for every quantized row of x.
func (t *linearA8Task) tileDone(j int) bool {
	return j/kernels.TileRows < len(t.tiled) && t.tiled[j/kernels.TileRows]
}

// piece computes weight rows lo to hi-1 for every row of x.
func (t *linearA8Task) piece(lo, hi int) {
	w, x, y, bias, acts := &t.w, t.x, t.y, t.bias, t.acts
	quantized, four, rows, rb := t.quantized, t.four, t.rows, t.rb
	n, k := w.t.Shape[0], w.k
	rd := getRowDot(w.t.DType, k)
	defer rowDots.Put(rd)
	var out [4]float32
	// refused[j-lo] reports that a block scale of weight row j is not
	// finite, so the 8-bit kernels refuse the row.
	rf := bools.get(hi - lo)
	defer bools.put(rf)
	refused := rf.v
	clear(refused)
	for r0 := 0; r0 < rows; r0 += rb {
		r1 := min(rows, r0+rb)
		for j := lo; j < hi; j++ {
			done := t.tileDone(j)
			if done && t.allQuantized {
				continue
			}
			row := w.rowBytesOf(j)
			rd.LoadQ8(row)
			q8, loaded := !refused[j-lo], false
			for i := r0; i < r1; {
				if done && quantized[i] {
					i++
					continue
				}
				if q8 && four[i] && i+4 <= r1 {
					if q8 = rd.DotQ8x4(acts, i, &out); q8 {
						for r, s := range out {
							if bias != nil {
								s += bias[j]
							}
							y[(i+r)*n+j] = s
						}
						i += 4
						continue
					}
				}
				var s float32
				if q8 && quantized[i] {
					s, q8 = rd.DotQ8(acts.Row(i))
				}
				if !q8 || !quantized[i] {
					if !loaded {
						rd.Load(row, rows)
						loaded = true
					}
					s = rd.Dot(x[i*k : (i+1)*k])
				}
				if bias != nil {
					s += bias[j]
				}
				y[i*n+j] = s
				i++
			}
			refused[j-lo] = !q8
		}
	}
}

// A taskPool keeps task structs between calls. put clears the struct, so
// that a kept one holds no buffer.
type taskPool[T any] struct{ p sync.Pool }

func (tp *taskPool[T]) get() *T {
	if t, _ := tp.p.Get().(*T); t != nil {
		return t
	}
	return new(T)
}

func (tp *taskPool[T]) put(t *T) {
	var zero T
	*t = zero
	tp.p.Put(t)
}

// A bufPool keeps scratch slices between calls. get returns one of n
// elements, not cleared; put gives it back.
type bufPool[T any] struct{ p sync.Pool }

type buf[T any] struct{ v []T }

func (bp *bufPool[T]) get(n int) *buf[T] {
	b, _ := bp.p.Get().(*buf[T])
	if b == nil {
		b = &buf[T]{}
	}
	if cap(b.v) < n {
		b.v = make([]T, n)
	}
	b.v = b.v[:n]
	return b
}

func (bp *bufPool[T]) put(b *buf[T]) { bp.p.Put(b) }

var (
	bools   bufPool[bool]
	f32Bufs bufPool[float32]
	intBufs bufPool[int]
)

// a8RowBlock returns the number of rows of activations of length k that
// linearA8 multiplies by each piece of weight rows at a time: as many as
// fit in a budget of the core's cache, in multiples of 4, at least 4.
func a8RowBlock(k int, dt mim.DType) int {
	per := k // the quants
	if dt == mim.Q6_K {
		per += k // and the pair sums
	}
	return max(4, a8CacheBytes/per&^3)
}

// a8CacheBytes is the cache budget of a8RowBlock.
const a8CacheBytes = 32 << 10

// q8Batches keeps the quantized activations of linearA8 between calls.
var q8Batches = sync.Pool{New: func() any { return new(kernels.Q8Batch) }}

// tileActs keeps the activation layouts of linearA8Tiles between calls,
// which would otherwise allocate and clear a few hundred KiB each.
var tileActs = sync.Pool{New: func() any { return new(kernels.TileActs) }}

// tileDots keeps the scratch space of the tile kernels between calls.
var tileDots = sync.Pool{New: func() any { return new(kernels.TileDot) }}

// linearA8Tiles computes y for the rows i of x for which quantized[i] is
// true with the AMX or VNNI kernels, 16 weight rows at a time, and reports for each run of 16 weight
// rows whether it did. Its results are those of the other 8-bit kernels,
// bit for bit; a run with a block scale that is not finite, and the weight
// rows after the last whole run, are left to the caller.
func linearA8Tiles(acts *kernels.Q8Batch, quantized []bool, w matrixRows, bias, y []float32) []bool {
	n, k := w.t.Shape[0], w.k
	ta := tileActs.Get().(*kernels.TileActs)
	defer tileActs.Put(ta)
	ta.Reset(acts, quantized)
	parallel(ta.Groups(), ta.SetGroups)
	tiled := make([]bool, n/kernels.TileRows) // only for prompts: rows >= kernels.TileMinRows
	parallel(len(tiled), func(lo, hi int) {
		td := tileDots.Get().(*kernels.TileDot)
		defer tileDots.Put(td)
		td.Reset(w.t.DType, k)
		for t := lo; t < hi; t++ {
			j0 := t * kernels.TileRows
			wt := w.t.Data[j0*w.rowBytes : (j0+kernels.TileRows)*w.rowBytes]
			var b []float32
			if bias != nil {
				b = bias[j0 : j0+kernels.TileRows]
			}
			tiled[t] = td.Dot(wt, ta, y[j0:], n, b)
		}
	})
	return tiled
}

func fastRMSNorm(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	a, err := readAttrs(list, "axis", "epsilon")
	if err != nil {
		return nil, false, err
	}
	if len(in) < 1 || len(in) > 2 || in[0].DType != mim.F32 || len(in[0].Shape) == 0 {
		return nil, false, nil
	}
	x := in[0]
	r := len(x.Shape)
	ax, err := a.int("axis", -1)
	if err != nil {
		return nil, false, err
	}
	if ax != -1 && ax != int64(r-1) {
		return nil, false, nil
	}
	eps, err := a.float("epsilon", 1e-6)
	if err != nil {
		return nil, false, err
	}
	n := x.Shape[r-1]
	var scale []float32
	if len(in) == 2 {
		if in[1].DType != mim.F32 || len(in[1].Shape) != 1 || in[1].Shape[0] != n {
			return nil, false, nil
		}
		scale = f32View(in[1])
	}
	if n == 0 {
		return al.one(x), true, nil
	}
	xv := f32View(x)
	v := al.f32(len(xv), false)
	t := rmsTask{x: xv, y: v, scale: scale, n: n, eps: eps}
	if 2*len(v) < minParallelWork {
		t.piece(0, len(v)/n)
	} else {
		pt := rmsTasks.get()
		defer rmsTasks.put(pt)
		*pt = t
		parallelTask(len(v)/n, pt)
	}
	return al.one(al.f32Tensor(x.Shape, v)), true, nil
}

// rmsTask is fastRMSNorm's work over rows of n, held in a reused struct.
type rmsTask struct {
	x, y, scale []float32
	n           int
	eps         float64
}

var rmsTasks taskPool[rmsTask]

func (t *rmsTask) piece(lo, hi int) {
	n, xv, v, scale, eps := t.n, t.x, t.y, t.scale, t.eps
	for i := lo * n; i < hi*n; i += n {
		src, row := xv[i:i+n], v[i:i+n]
		var ss float64
		for _, e := range src {
			ss += float64(e) * float64(e)
		}
		inv := float32(1 / math.Sqrt(float64(float32(ss/float64(n)))+float64(float32(eps))))
		for j, e := range src {
			row[j] = e * inv
			if scale != nil {
				row[j] *= scale[j]
			}
		}
	}
}

func fastSwiglu(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	if len(list) != 0 || len(in) != 2 || in[0].DType != mim.F32 || in[1].DType != mim.F32 ||
		!sameInts(in[0].Shape, in[1].Shape) {
		return nil, false, nil
	}
	x, b := f32View(in[0]), f32View(in[1])
	a := al.f32(len(x), false)
	if 4*len(a) < minParallelWork {
		kernels.SiluMulF32(x, b, a)
	} else {
		t := swigluTasks.get()
		defer swigluTasks.put(t)
		*t = swigluTask{x: x, b: b, y: a}
		parallelTask(len(a), t)
	}
	return al.one(al.f32Tensor(in[0].Shape, a)), true, nil
}

// swigluTask is fastSwiglu's work, held in a reused struct.
type swigluTask struct{ x, b, y []float32 }

var swigluTasks taskPool[swigluTask]

func (t *swigluTask) piece(lo, hi int) {
	kernels.SiluMulF32(t.x[lo:hi], t.b[lo:hi], t.y[lo:hi])
}

func position(t *ref.Tensor, i int) float64 {
	if t.DType == mim.I32 {
		return float64(int32(binary.LittleEndian.Uint32(t.Data[4*i:])))
	}
	return float64(int64(binary.LittleEndian.Uint64(t.Data[8*i:])))
}

func fastRope(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	return ropeFast(al, list, in, false)
}

func fastRopeV2(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	return ropeFast(al, list, in, true)
}

// ropeFast computes rope.v1, or rope.v2 if v2 is set, for f32 x.
func ropeFast(al *arena, list []mim.Attr, in []*ref.Tensor, v2 bool) ([]*ref.Tensor, bool, error) {
	if err := checkRope(in, v2); err != nil {
		return nil, false, err
	}
	x, pos := in[0], in[1]
	if x.DType != mim.F32 {
		return nil, false, nil
	}
	B, H, T, D := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	var v2in []*ref.Tensor
	if v2 {
		v2in = in
	}
	p, err := al.rope(list, D, v2in)
	if err != nil {
		return nil, false, err
	}
	xv := f32View(x)
	v := al.f32(len(xv), false)
	// Each piece takes positions (b, t), computes their angles once and
	// rotates the rows of every head there.
	rt := ropeTasks.get()
	defer ropeTasks.put(rt)
	*rt = ropeTask{x: xv, y: v, pos: pos, p: p, H: H, T: T, D: D}
	if 4*len(v) < minParallelWork {
		rt.piece(0, B*T)
	} else {
		parallelTask(B*T, rt)
	}
	return al.one(al.f32Tensor(x.Shape, v)), true, nil
}

// ropeTask is ropeFast's work over positions, held in a reused struct.
type ropeTask struct {
	x, y    []float32
	pos     *ref.Tensor
	p       *ropeParams
	H, T, D int
}

var ropeTasks taskPool[ropeTask]

func (rt *ropeTask) piece(lo, hi int) {
	xv, v, pos, p, H, T, D := rt.x, rt.y, rt.pos, rt.p, rt.H, rt.T, rt.D
	h := p.rotary / 2
	cb := f32Bufs.get(2 * h)
	defer f32Bufs.put(cb)
	cs := cb.v
	for bt := lo; bt < hi; bt++ {
		b, t := bt/T, bt%T
		pb := 0
		if pos.Shape[0] != 1 {
			pb = b
		}
		pp := position(pos, pb*T+t)
		for i := 0; i < h; i++ {
			ang := pp * p.invFreq[i]
			cs[2*i] = float32(math.Cos(ang) * p.ms)
			cs[2*i+1] = float32(math.Sin(ang) * p.ms)
		}
		for hd := 0; hd < H; hd++ {
			at := ((b*H+hd)*T + t) * D
			src, row := xv[at:at+D], v[at:at+D]
			copy(row, src)
			for i := 0; i < h; i++ {
				i1, i2 := i, i+h
				if p.interleaved {
					i1, i2 = 2*i, 2*i+1
				}
				x1, x2 := src[i1], src[i2]
				c, s := cs[2*i], cs[2*i+1]
				row[i1] = x1*c - x2*s
				row[i2] = x2*c + x1*s
			}
		}
	}
}

func fastAttention(al *arena, list []mim.Attr, in []*ref.Tensor, dts []mim.DType, shapes [][]int) ([]*ref.Tensor, bool, error) {
	return attentionFast(al, "attention.v1", list, in)
}

func fastAttentionV2(al *arena, list []mim.Attr, in []*ref.Tensor, dts []mim.DType, shapes [][]int) ([]*ref.Tensor, bool, error) {
	return attentionFast(al, "attention.v2", list, in)
}

// attentionFast computes attention.v1 or v2 (name) for f32 queries, with
// keys and values in f32 or f16 (or, for v2, bf16, converted first).
func attentionFast(al *arena, name string, list []mim.Attr, in []*ref.Tensor) ([]*ref.Tensor, bool, error) {
	p, err := readAttention(name, list, in)
	if err != nil {
		return nil, false, err
	}
	q, k, v := in[0], in[1], in[2]
	if q.DType != mim.F32 || p.softcap > 0 {
		return nil, false, nil
	}
	kr, kok := newKVRows(k)
	vr, vok := newKVRows(v)
	if !kok || !vok {
		return nil, false, nil
	}
	var mask *ref.Tensor
	var mstBuf [4]int
	mst := mstBuf[:0]
	if len(in) == 4 {
		mask = in[3]
		if mask.DType != mim.Bool && mask.DType != mim.F32 {
			return nil, false, nil
		}
		// Broadcast strides: 0 on size-1 axes.
		mst = mstBuf[:]
		acc := 1
		for i := 3; i >= 0; i-- {
			if mask.Shape[i] != 1 {
				mst[i] = acc
			}
			acc *= mask.Shape[i]
		}
	}
	B, Hq, Tq, D := q.Shape[0], q.Shape[1], q.Shape[2], q.Shape[3]
	Hkv, Tk, Dv := k.Shape[1], k.Shape[2], v.Shape[3]
	G := Hq / Hkv
	qv := f32View(q)
	out := al.f32(B*Hq*Tq*Dv, false)
	scale := float32(p.scale)
	// ends holds, for each query row, the end of its visible keys: keys
	// past the last one a boolean mask allows, or past the causal limit,
	// get no weight, so the loops below stop there. With a cache sized for
	// the whole context, most keys are past the end. starts likewise holds
	// the first key a boolean mask allows: with a cache that holds several
	// sequences, the keys of the sequences before are hidden.
	var ends, starts []int
	if mask != nil && mask.DType == mim.Bool && mst[3] == 1 {
		eb := intBufs.get(2 * B * Hq * Tq)
		defer intBufs.put(eb)
		ends, starts = eb.v[:B*Hq*Tq], eb.v[B*Hq*Tq:]
		for b := 0; b < B; b++ {
			for h := 0; h < Hq; h++ {
				for i := 0; i < Tq; i++ {
					at := (b*Hq+h)*Tq + i
					if h > 0 && mst[1] == 0 {
						ends[at], starts[at] = ends[at-h*Tq], starts[at-h*Tq]
						continue
					}
					row := mask.Data[b*mst[0]+h*mst[1]+i*mst[2]:][:Tk]
					e := len(row)
					for e > 0 && row[e-1] == 0 {
						e--
					}
					st := 0
					for st < e && row[st] == 0 {
						st++
					}
					ends[at], starts[at] = e, st
				}
			}
		}
	}
	// vector reports whether rows can go through attendRow: with no mask
	// or a boolean one whose rows lie in order.
	vector := mask == nil || ends != nil
	t := attnTasks.get()
	defer attnTasks.put(t)
	*t = attnTask{qv: qv, out: out, kr: kr, vr: vr, mask: mask, mst: mstBuf, ends: ends, starts: starts,
		vector: vector, causal: p.causal, scale: scale, Hq: Hq, Tq: Tq, D: D, Hkv: Hkv, Tk: Tk, Dv: Dv, G: G}
	parallelTask(B*Hq, t)
	oshape := [4]int{B, Hq, Tq, Dv}
	return al.one(al.f32Tensor(oshape[:], out)), true, nil
}

// attnTask is the work of attentionFast over the query heads, held in a
// reused struct so that a call allocates nothing.
type attnTask struct {
	qv, out                   []float32
	kr, vr                    kvRows
	mask                      *ref.Tensor
	mst                       [4]int
	ends, starts              []int
	vector, causal            bool
	scale                     float32
	Hq, Tq, D, Hkv, Tk, Dv, G int
}

var attnTasks taskPool[attnTask]

// maskRow returns the first end entries of the mask row of query i of
// batch b and head h, or nil without a mask.
func (t *attnTask) maskRow(b, h, i, end int) []byte {
	if t.mask == nil {
		return nil
	}
	return t.mask.Data[b*t.mst[0]+h*t.mst[1]+i*t.mst[2]:][:end]
}

// piece computes the heads lo to hi-1, over the batch.
func (t *attnTask) piece(lo, hi int) {
	qv, out, kr, vr, mask, mst := t.qv, t.out, t.kr, t.vr, t.mask, t.mst
	ends, starts, vector, scale := t.ends, t.starts, t.vector, t.scale
	Hq, Tq, D, Tk, Dv, G := t.Hq, t.Tq, t.D, t.Tk, t.Dv, t.G
	Hkv := t.Hkv
	p := struct{ causal bool }{t.causal} // as attentionFast's p
	sb := f32Bufs.get(Tk + 2*Dv + D)
	defer f32Bufs.put(sb)
	sc, acc := sb.v[:Tk], sb.v[Tk:Tk+Dv]
	kbuf, vbuf := sb.v[Tk+Dv:Tk+Dv+D], sb.v[Tk+Dv+D:]
	for bh := lo; bh < hi; bh++ {
		b, h := bh/Hq, bh%Hq
		kvh := b*Hkv + h/G
		kb := kr.sub(kvh*Tk, Tk)
		vb := vr.sub(kvh*Tk, Tk)
		for i := 0; i < Tq; i++ {
			qi := qv[(bh*Tq+i)*D:][:D]
			end, st := Tk, 0
			if ends != nil {
				end, st = ends[bh*Tq+i], starts[bh*Tq+i]
			}
			if p.causal {
				end = max(0, min(end, i+(Tk-Tq)+1))
			}
			o := out[(bh*Tq+i)*Dv:][:Dv]
			if vector && st < end {
				var m []byte
				if mask != nil {
					m = t.maskRow(b, h, i, end)[st:]
				}
				if attendRow(qi, kb.sub(st, end-st), vb.sub(st, end-st), scale, m, sc[:end-st], acc, o) {
					continue
				}
			}
			sc := sc[:end]
			mx := float32(math.Inf(-1))
			for j := 0; j < end; j++ {
				s := float32(math.Inf(-1))
				allowed := !p.causal || j <= i+(Tk-Tq)
				var add float32
				if mask != nil {
					mi := b*mst[0] + h*mst[1] + i*mst[2] + j*mst[3]
					if mask.DType == mim.Bool {
						allowed = allowed && mask.Data[mi] != 0
					} else {
						add = math.Float32frombits(binary.LittleEndian.Uint32(mask.Data[4*mi:]))
					}
				}
				if allowed {
					s = kernels.DotF32(qi, kb.row(j, kbuf))*scale + add
				}
				sc[j] = s
				if s > mx || s != s {
					mx = s
				}
			}
			var sum float32
			for j := range sc {
				if math.IsInf(float64(sc[j]), -1) && !math.IsInf(float64(mx), -1) {
					sc[j] = 0 // exp(-inf) without the call; most of a cache is masked
					continue
				}
				e := float32(math.Exp(float64(sc[j] - mx)))
				sc[j] = e
				sum += e
			}
			clear(acc)
			for j, e := range sc {
				if e == 0 {
					continue
				}
				kernels.AxpyF32(e, vb.row(j, vbuf), acc)
			}
			for d := range o {
				o[d] = acc[d] / sum
			}
		}
	}
}

// attendRow computes one row of attention with the vector kernels: o gets
// the softmax of scale times the dot products of q with the rows of k,
// weighting the rows of v. Every key is visible unless mask, when not nil,
// holds a zero for it. It uses sc, one score per key, and acc, one float
// per element of o. It reports false, leaving o to the caller, when a key
// within the row is masked or the largest score is not finite.
func attendRow(q []float32, k, v kvRows, scale float32, mask []byte, sc, acc, o []float32) bool {
	for _, m := range mask {
		if m == 0 {
			return false
		}
	}
	k.scores(q, scale, sc)
	mx := float32(math.Inf(-1))
	for _, s := range sc {
		if s > mx || s != s {
			mx = s
		}
	}
	if math.IsInf(float64(mx), 0) || mx != mx {
		return false
	}
	sum := kernels.ExpSumF32(sc, mx)
	clear(acc)
	v.wsum(sc, acc)
	for d := range o {
		o[d] = acc[d] / sum
	}
	return true
}

// kvRows are the rows of the keys or values of attention, the last axis
// of the tensor, held as float32 or as f16.
type kvRows struct {
	f32 []float32
	f16 []byte
	d   int
}

// newKVRows returns the rows of t, which must be f32, f16 or bf16; bf16 is
// converted to float32, exactly.
func newKVRows(t *ref.Tensor) (kvRows, bool) {
	d := t.Shape[len(t.Shape)-1]
	switch t.DType {
	case mim.F32:
		return kvRows{f32: f32View(t), d: d}, true
	case mim.F16:
		return kvRows{f16: t.Data, d: d}, true
	case mim.BF16:
		v := make([]float32, t.NumElems())
		for i := range v {
			v[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(t.Data[2*i:])) << 16)
		}
		return kvRows{f32: v, d: d}, true
	}
	return kvRows{}, false
}

// sub returns rows from to from+n-1.
func (r kvRows) sub(from, n int) kvRows {
	if r.f16 != nil {
		return kvRows{f16: r.f16[2*from*r.d : 2*(from+n)*r.d], d: r.d}
	}
	return kvRows{f32: r.f32[from*r.d : (from+n)*r.d], d: r.d}
}

// row returns row j as float32, converted into buf if need be.
func (r kvRows) row(j int, buf []float32) []float32 {
	if r.f16 == nil {
		return r.f32[j*r.d : (j+1)*r.d]
	}
	b := r.f16[2*j*r.d:]
	for i := range buf {
		buf[i] = mim.F16ToF32(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return buf
}

// scores sets out[j] to scale times the dot product of q with row j.
func (r kvRows) scores(q []float32, scale float32, out []float32) {
	if r.f16 != nil {
		kernels.ScoresF16(q, r.f16, scale, out)
		return
	}
	kernels.ScoresF32(q, r.f32, scale, out)
}

// wsum adds p[j] times row j to acc.
func (r kvRows) wsum(p, acc []float32) {
	if r.f16 != nil {
		kernels.WeightedSumF16(p, r.f16, acc)
		return
	}
	kernels.WeightedSumF32(p, r.f32, acc)
}

func fastEmbedding(al *arena, list []mim.Attr, in []*ref.Tensor, dts []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	if len(list) != 0 || len(in) != 2 || len(dts) != 1 || dts[0] != mim.F32 {
		return nil, false, nil
	}
	table, ids := in[0], in[1]
	if ids.DType != mim.I32 && ids.DType != mim.I64 {
		return nil, false, nil
	}
	m, ok := newMatrixRows(table)
	if !ok {
		return nil, false, nil
	}
	n := ids.NumElems()
	y := al.f32(n*m.k, true)
	for i := 0; i < n; i++ {
		id := int64(position(ids, i))
		// Out-of-range rows are unspecified (spec/primitives.md 5.30); they
		// are left zero, as the reference gather does.
		if id >= 0 && id < int64(table.Shape[0]) {
			m.row(int(id), y[i*m.k:(i+1)*m.k])
		}
	}
	var sbuf [8]int
	shape := append(append(sbuf[:0], ids.Shape...), m.k)
	return al.one(al.f32Tensor(shape, y)), true, nil
}

// fastMatmul computes matmul.v1 of f32 matrices, batch dimensions
// broadcast, summing each output element in float64 and rounding once:
// within the composite's tolerance, K u sum |a b|. A NaN result is the
// reference's NaN.
func fastMatmul(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	if len(list) != 0 || len(in) != 2 || in[0].DType != mim.F32 || in[1].DType != mim.F32 {
		return nil, false, nil
	}
	mm, ok := newMatmul(in[0].Shape, in[1].Shape)
	if !ok {
		return nil, false, nil
	}
	av, bv := f32View(in[0]), f32View(in[1])
	y := al.f32(mm.batch*mm.m*mm.n, false)
	parallelWork(mm.batch*mm.m, mm.batch*mm.m*mm.n*mm.k/4, func(lo, hi int) { mm.rows(y, av, bv, lo, hi) })
	return al.one(al.f32Tensor(mm.shape, y)), true, nil
}

// A matmul is the shape of a matmul.v1 of f32 tensors.
type matmul struct {
	shape   []int
	sa, sb  []int // the strides of a and b over the output's batch index, 0 along a broadcast dimension
	batch   int
	m, k, n int
}

func newMatmul(aShape, bShape []int) (*matmul, bool) {
	r := len(aShape)
	if r < 2 || len(bShape) != r {
		return nil, false
	}
	mm := &matmul{m: aShape[r-2], k: aShape[r-1], n: bShape[r-1], batch: 1}
	if bShape[r-2] != mm.k {
		return nil, false
	}
	mm.shape = make([]int, r)
	mm.shape[r-2], mm.shape[r-1] = mm.m, mm.n
	mm.sa, mm.sb = make([]int, r-2), make([]int, r-2)
	for i, za, zb := r-3, mm.m*mm.k, mm.k*mm.n; i >= 0; i-- {
		da, db := aShape[i], bShape[i]
		if da != db && da != 1 && db != 1 {
			return nil, false
		}
		mm.shape[i] = max(da, db)
		if da != 1 {
			mm.sa[i] = za
		}
		if db != 1 {
			mm.sb[i] = zb
		}
		za, zb = za*da, zb*db
		mm.batch *= mm.shape[i]
	}
	return mm, true
}

// rows computes rows lo to hi-1 of y, over all batches, each element a
// float64 sum in order rounded once.
func (mm *matmul) rows(y, av, bv []float32, lo, hi int) {
	m, k, n, r := mm.m, mm.k, mm.n, len(mm.shape)
	acc := make([]float64, n)
	for bi := lo; bi < hi; bi++ {
		bt, i := bi/m, bi%m
		oa, ob := 0, 0
		for d, q := r-3, bt; d >= 0; d-- {
			oa += q % mm.shape[d] * mm.sa[d]
			ob += q % mm.shape[d] * mm.sb[d]
			q /= mm.shape[d]
		}
		clear(acc)
		arow := av[oa+i*k : oa+(i+1)*k]
		for kk, x := range arow {
			xf := float64(x)
			for j, w := range bv[ob+kk*n : ob+(kk+1)*n] {
				acc[j] += xf * float64(w)
			}
		}
		out := y[bi*n : (bi+1)*n]
		for j, v := range acc {
			f := float32(v)
			if f != f {
				f = nanF32
			}
			out[j] = f
		}
	}
}

func fastSoftmax(al *arena, list []mim.Attr, in []*ref.Tensor, _ []mim.DType, _ [][]int) ([]*ref.Tensor, bool, error) {
	if len(in) != 1 || in[0].DType != mim.F32 {
		return nil, false, nil
	}
	x := in[0]
	sm, err := newSoftmax(list, x.Shape)
	if err != nil {
		return nil, false, err
	}
	xv := f32View(x)
	y := al.f32(len(xv), false)
	parallelWork(sm.outer*sm.inner, len(xv)*8, func(lo, hi int) { sm.rows(y, xv, lo, hi) })
	return al.one(al.f32Tensor(x.Shape, y)), true, nil
}

// A softmax is the shape of a softmax.v1 of an f32 tensor: rows of l
// elements inner apart, outer*inner of them.
type softmax struct {
	l, inner, outer int
}

// newSoftmax reads the axis of a softmax.v1 over shape.
func newSoftmax(list []mim.Attr, shape []int) (*softmax, error) {
	a, err := readAttrs(list, "axis")
	if err != nil {
		return nil, err
	}
	ax64, err := a.int("axis", -1)
	if err != nil {
		return nil, err
	}
	ax, err := axis(ax64, len(shape))
	if err != nil {
		return nil, err
	}
	return &softmax{l: shape[ax], inner: ref.NumElems(shape[ax+1:]), outer: ref.NumElems(shape[:ax])}, nil
}

// rows computes rows lo to hi-1 of y = softmax(x), in float64 rounded
// once, with the body's NaN handling: a NaN anywhere in a row makes the
// row NaN.
func (sm *softmax) rows(y, xv []float32, lo, hi int) {
	l, inner := sm.l, sm.inner
	e := make([]float64, l)
	for oi := lo; oi < hi; oi++ {
		base := oi/inner*l*inner + oi%inner
		m := math.Inf(-1)
		for j := range l {
			v := float64(xv[base+j*inner])
			if v > m || v != v {
				m = v
			}
			if m != m {
				break
			}
		}
		var s float64
		for j := range l {
			e[j] = math.Exp(float64(xv[base+j*inner]) - m)
			s += e[j]
		}
		for j := range l {
			f := float32(e[j] / s)
			if f != f {
				f = nanF32
			}
			y[base+j*inner] = f
		}
	}
}
