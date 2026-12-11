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
	"slices"
	"unsafe"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/ref"
)

// An arena hands out the buffers of the values a run of the main graph
// computes on the fast paths, and takes back the buffer of each value the
// run drops (lastUses), so that a later value of the same size, in this
// run or the next, reuses its memory. A small model allocates and clears
// most of its time otherwise.
//
// A buffer goes back only once no value of the run refers to it: the
// arena counts the values whose data lie in each buffer it handed out,
// views such as a reshape included. Outputs, variable updates and values
// a subgraph reads are never dropped, so their buffers stay with them.
// Ops in subgraphs allocate as usual.
//
// An arena serves one run at a time; a program keeps a few in a pool, for
// runs of different sessions at once.
type arena struct {
	// free holds the buffers given back, by length; prev, those given
	// back in the previous run, which a buffer is taken from first. Those
	// left in prev when a run ends are let go, so the arena keeps no more
	// than one run's worth of memory when shapes change from run to run.
	free, prev map[int][][]byte
	held       []heldBuf // buffers handed out in this run and not given back

	// The tensor headers, shapes and one-element result lists of the
	// run's values come from slabs that the next run reuses, so that a
	// forward pass makes no garbage for them. A header that outlives the
	// run, an output or a variable's next value, is copied out by the
	// caller (keep) before the run ends.
	ropes map[ropeKey]ropeEntry // readRope's results, by call

	hdrs  slab[ref.Tensor]
	ints  slab[int]
	lists slab[*ref.Tensor]
}

// A slab hands out elements from chunks it keeps from run to run. reset
// makes every element available again; the caller must hold none.
type slab[T any] struct {
	chunks [][]T
	c, i   int // the next element: chunk c, index i
}

// slabChunk is the elements in each chunk of a slab.
const slabChunk = 256

// take returns n consecutive elements, not cleared.
func (s *slab[T]) take(n int) []T {
	if n > slabChunk {
		return make([]T, n)
	}
	for {
		if s.c == len(s.chunks) {
			s.chunks = append(s.chunks, make([]T, slabChunk))
		}
		if ch := s.chunks[s.c]; s.i+n <= len(ch) {
			out := ch[s.i : s.i+n : s.i+n]
			s.i += n
			return out
		}
		s.c, s.i = s.c+1, 0
	}
}

// reset makes the whole slab available again, clearing what was handed
// out so that it keeps no tensor's memory alive.
func (s *slab[T]) reset() {
	for c := 0; c <= s.c && c < len(s.chunks); c++ {
		clear(s.chunks[c])
	}
	s.c, s.i = 0, 0
}

// owns reports whether p points into one of the slab's chunks.
func (s *slab[T]) owns(p *T) bool {
	at := uintptr(unsafe.Pointer(p))
	var zero T
	size := unsafe.Sizeof(zero)
	for _, ch := range s.chunks {
		start := uintptr(unsafe.Pointer(&ch[0]))
		if at >= start && at < start+uintptr(len(ch))*size {
			return true
		}
	}
	return false
}

// tensor returns a header for a tensor of the run: dt, a copy of shape,
// and data. With a nil arena it allocates.
func (a *arena) tensor(dt mim.DType, shape []int, data []byte) *ref.Tensor {
	if a == nil {
		return &ref.Tensor{DType: dt, Shape: append([]int{}, shape...), Data: data}
	}
	t := &a.hdrs.take(1)[0]
	sh := a.ints.take(len(shape))
	copy(sh, shape)
	*t = ref.Tensor{DType: dt, Shape: sh, Data: data}
	return t
}

// f32Tensor is f32Tensor with the header from a.
func (a *arena) f32Tensor(shape []int, v []float32) *ref.Tensor {
	if a == nil || !littleEndian {
		return f32Tensor(shape, v)
	}
	var data []byte
	if len(v) > 0 {
		data = unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 4*len(v))
	} else {
		data = []byte{}
	}
	return a.tensor(mim.F32, shape, data)
}

// one returns the result list of an op with the single result t.
func (a *arena) one(t *ref.Tensor) []*ref.Tensor {
	if a == nil {
		return []*ref.Tensor{t}
	}
	l := a.lists.take(1)
	l[0] = t
	return l
}

// keep returns t, or a copy of its header when the header is one of a's,
// for a tensor that outlives the run.
func (a *arena) keep(t *ref.Tensor) *ref.Tensor {
	if a == nil || t == nil || !a.hdrs.owns(t) {
		return t
	}
	return &ref.Tensor{DType: t.DType, Shape: append([]int{}, t.Shape...), Data: t.Data}
}

// heldBuf is a buffer handed out and the number of values that refer to it.
// A run holds a few dozen at most, so a slice searched in order is quicker
// than a map.
type heldBuf struct {
	start, end uintptr // the buffer's addresses
	buf        []byte
	refs       int
}

// minArenaBytes is the smallest buffer an arena keeps track of; smaller
// ones cost less to allocate than to track.
const minArenaBytes = 256

func newArena() *arena {
	return &arena{free: map[int][][]byte{}, prev: map[int][][]byte{}}
}

// begin readies a for a run.
func (a *arena) begin() {
	a.hdrs.reset()
	a.ints.reset()
	a.lists.reset()
	a.prev, a.free = a.free, a.prev
	emptyLists(a.free)
	a.forget()
}

// maxFreeSizes bounds the buffer sizes a free list map keeps lists for,
// for runs whose shapes keep changing.
const maxFreeSizes = 256

// emptyLists empties every list of m, keeping the lists' memory for the
// next run but letting go of the buffers in them.
func emptyLists(m map[int][][]byte) {
	if len(m) > maxFreeSizes {
		clear(m)
		return
	}
	for n, l := range m {
		clear(l)
		m[n] = l[:0]
	}
}

// forget drops the buffers handed out, which no longer come back.
func (a *arena) forget() {
	clear(a.held) // let go of the buffers
	a.held = a.held[:0]
}

// end lets go of what a run left: the buffers it handed out that still
// back values, which are now the caller's, and those it did not reuse.
func (a *arena) end() {
	a.forget()
	emptyLists(a.prev)
	a.hdrs.reset()
	a.ints.reset()
	a.lists.reset()
}

// bytes returns a buffer of n bytes, all zero when zero is set. With a
// nil arena it allocates.
func (a *arena) bytes(n int, zero bool) []byte {
	if a == nil || n < minArenaBytes {
		return make([]byte, n)
	}
	b := a.take(a.free, n)
	if b == nil {
		b = a.take(a.prev, n)
	}
	if b == nil {
		b = make([]byte, n)
	} else if zero {
		clear(b)
	}
	start := uintptr(unsafe.Pointer(&b[0]))
	a.held = append(a.held, heldBuf{start: start, end: start + uintptr(n), buf: b})
	return b
}

func (a *arena) take(free map[int][][]byte, n int) []byte {
	l := free[n]
	if len(l) == 0 {
		return nil
	}
	b := l[len(l)-1]
	free[n] = l[:len(l)-1]
	return b
}

// f32 is bytes for n float32s.
func (a *arena) f32(n int, zero bool) []float32 {
	b := a.bytes(4*n, zero)
	if len(b) == 0 {
		return []float32{}
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), n)
}

// find returns the index in held of the buffer that t's data lie in, or
// -1.
func (a *arena) find(t *ref.Tensor) int {
	if a == nil || len(t.Data) == 0 {
		return -1
	}
	at := uintptr(unsafe.Pointer(&t.Data[0]))
	for i := range a.held {
		if h := &a.held[i]; at >= h.start && at < h.end {
			return i
		}
	}
	return -1
}

// retain counts a value of the run whose tensor is t.
func (a *arena) retain(t *ref.Tensor) {
	if i := a.find(t); i >= 0 {
		a.held[i].refs++
	}
}

// release uncounts a value the run drops, giving its buffer back when no
// other value refers to it.
func (a *arena) release(t *ref.Tensor) {
	i := a.find(t)
	if i < 0 {
		return
	}
	h := &a.held[i]
	if h.refs--; h.refs > 0 {
		return
	}
	a.free[len(h.buf)] = append(a.free[len(h.buf)], h.buf)
	last := len(a.held) - 1
	a.held[i] = a.held[last]
	a.held[last] = heldBuf{}
	a.held = a.held[:last]
}

// ropeKey identifies a call of rope: its attributes, which belong to the
// program's call site, its head size and its frequency factors' tensor.
type ropeKey struct {
	attrs *mim.Attr
	n, d  int
	v2    bool
	ff    *ref.Tensor
}

// ropeEntry is the parameters of a rope call, with a copy of the bytes of
// the frequency factors they were worked out from.
type ropeEntry struct {
	p  *ropeParams
	ff []byte
}

// maxRopes bounds the rope calls an arena keeps the parameters of.
const maxRopes = 1024

// rope is readRope, keeping the result for the next run: a language model
// calls rope with the same attributes in every layer of every step.
func (a *arena) rope(list []mim.Attr, d int, in []*ref.Tensor) (*ropeParams, error) {
	if a == nil {
		return readRope(list, d, in)
	}
	k := ropeKey{n: len(list), d: d, v2: in != nil}
	if len(list) > 0 {
		k.attrs = &list[0]
	}
	// Frequency factors are an input whose values may change from run to
	// run: parameters kept for them are used only while the factors'
	// bytes are those they were worked out from.
	var ff []byte
	if len(in) == 3 {
		k.ff = in[2]
		ff = in[2].Data
	}
	if c, ok := a.ropes[k]; ok && string(c.ff) == string(ff) {
		return c.p, nil
	}
	p, err := readRope(list, d, in)
	if err != nil {
		return nil, err
	}
	if a.ropes == nil {
		a.ropes = map[ropeKey]ropeEntry{}
	}
	if _, ok := a.ropes[k]; ok || len(a.ropes) < maxRopes {
		a.ropes[k] = ropeEntry{p: p, ff: slices.Clone(ff)}
	}
	return p, nil
}
