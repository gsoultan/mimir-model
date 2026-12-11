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

package mim

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"slices"
	"sort"
	"sync"
	"unicode/utf8"
)

var le = binary.LittleEndian

// Preamble is the decoded fixed 64-byte header.
type Preamble struct {
	Major, Minor  uint16
	DataAlignment uint32
	IndexOffset   uint64
	IndexLength   uint64
	DataOffset    uint64
	DataLength    uint64
	FileLength    uint64
}

// Section describes one entry of the section table.
type Section struct {
	Kind    SectionKind
	Flags   uint32
	Offset  uint64
	Length  uint64
	HashAlg HashAlg
	Hash    [32]byte
}

// TensorInfo describes one tensor. Offset is relative to the start of the
// weights section.
type TensorInfo struct {
	Name   string
	DType  DType
	Shape  []uint64
	Offset uint64
	Length uint64
}

// File is a validated, read-only view of a mim file. Accessors read the
// underlying bytes in place; nothing is copied at open time except the small
// section table.
type File struct {
	data     []byte
	release  func() error // unmaps data; run once, by Close
	closing  sync.Once
	pre      Preamble
	sections []Section
	tcount   uint32
	tensors  []byte // tensor table bytes
	pool     []byte // index string pool
}

// Parse validates b as a mim file and returns a view over it. b must stay
// alive and unmodified for as long as the File is used.
func Parse(b []byte) (*File, error) {
	f := &File{data: b}
	if err := f.parsePreamble(); err != nil {
		return nil, err
	}
	if err := f.parseIndex(); err != nil {
		return nil, err
	}
	if err := f.checkTensors(); err != nil {
		return nil, err
	}
	return f, nil
}

func (f *File) parsePreamble() error {
	p, err := ParsePreamble(f.data, uint64(len(f.data)))
	f.pre = p
	return err
}

// ParsePreamble decodes and checks the preamble at the start of b, for a
// file of size bytes, of which b may hold only the first PreambleSize. It
// makes the checks Parse makes of the preamble, against size, so that a
// reader of a file it does not hold whole, such as one read over the
// network, can find the index before reading it.
func ParsePreamble(b []byte, size uint64) (Preamble, error) {
	var pre Preamble
	if len(b) < PreambleSize || size < PreambleSize {
		return pre, errf(CodeTruncated, "file is %d bytes, preamble needs %d", size, PreambleSize)
	}
	if m := string(b[0:4]); m != Magic && m != LegacyMagic {
		return pre, errf(CodeBadMagic, "got %q", b[0:4])
	}
	p := &pre
	p.Major = le.Uint16(b[4:])
	p.Minor = le.Uint16(b[6:])
	switch bom := le.Uint32(b[8:]); bom {
	case ByteOrderMark:
	case 0x0D0C0B0A:
		return pre, errf(CodeBigEndian, "big-endian files are not supported")
	default:
		return pre, errf(CodeBadByteOrderMark, "got %#08x", bom)
	}
	if p.Major != FormatMajor {
		return pre, errf(CodeUnsupportedVersion, "format %d.%d, reader supports %d.x", p.Major, p.Minor, FormatMajor)
	}
	p.DataAlignment = le.Uint32(b[12:])
	p.IndexOffset = le.Uint64(b[16:])
	p.IndexLength = le.Uint64(b[24:])
	p.DataOffset = le.Uint64(b[32:])
	p.DataLength = le.Uint64(b[40:])
	p.FileLength = le.Uint64(b[48:])
	for _, c := range b[56:64] {
		if c != 0 {
			return pre, errf(CodeReservedNonZero, "preamble bytes 56..63")
		}
	}
	a := uint64(p.DataAlignment)
	if !isPow2(a) || a < MinDataAlignment || a > MaxDataAlignment {
		return pre, errf(CodeBadAlignment, "data alignment %d", a)
	}
	if p.FileLength != size {
		if p.FileLength > size {
			return pre, errf(CodeTruncated, "preamble says %d bytes, have %d", p.FileLength, size)
		}
		return pre, errf(CodeBadLength, "preamble says %d bytes, have %d", p.FileLength, size)
	}
	if p.IndexLength > MaxIndexLength {
		return pre, errf(CodeIndexTooLarge, "index is %d bytes, cap is %d", p.IndexLength, MaxIndexLength)
	}
	if p.IndexOffset < PreambleSize || p.IndexOffset%SectionAlignment != 0 {
		return pre, errf(CodeMisaligned, "index offset %d", p.IndexOffset)
	}
	if !inBounds(p.IndexOffset, p.IndexLength, p.FileLength) {
		return pre, errf(CodeOutOfBounds, "index [%d,+%d) outside file", p.IndexOffset, p.IndexLength)
	}
	if p.DataOffset%a != 0 {
		return pre, errf(CodeMisaligned, "data offset %d not a multiple of %d", p.DataOffset, a)
	}
	if !inBounds(p.DataOffset, p.DataLength, p.FileLength) {
		return pre, errf(CodeOutOfBounds, "weights [%d,+%d) outside file", p.DataOffset, p.DataLength)
	}
	return pre, nil
}

func inBounds(off, n, size uint64) bool { return off <= size && n <= size-off }

// ParseSections decodes the section table of an index, the bytes
// [index offset, +index length) of a file, checking only that the index's
// length agrees with its counts. It is for a reader that fetches a file's
// sections before it holds the whole file; Parse makes every other check
// once it does.
func ParseSections(idx []byte) ([]Section, error) {
	if len(idx) < IndexHeaderSize {
		return nil, errf(CodeTruncated, "index header")
	}
	nsec := uint64(le.Uint32(idx[0:]))
	ntens := uint64(le.Uint32(idx[4:]))
	poolLen := le.Uint64(idx[8:])
	want := uint64(IndexHeaderSize) + nsec*SectionEntrySize + ntens*TensorEntrySize
	if poolLen > MaxIndexLength || want+poolLen != uint64(len(idx)) {
		return nil, errf(CodeBadLength, "index length %d does not match %d sections, %d tensors, %d pool bytes", len(idx), nsec, ntens, poolLen)
	}
	secs := make([]Section, nsec)
	for i := range secs {
		e := idx[IndexHeaderSize+uint64(i)*SectionEntrySize:]
		secs[i] = Section{
			Kind:    SectionKind(le.Uint32(e[0:])),
			Flags:   le.Uint32(e[4:]),
			Offset:  le.Uint64(e[8:]),
			Length:  le.Uint64(e[16:]),
			HashAlg: HashAlg(e[24]),
		}
		copy(secs[i].Hash[:], e[32:64])
	}
	return secs, nil
}

func (f *File) parseIndex() error {
	p := f.pre
	idx := f.data[p.IndexOffset : p.IndexOffset+p.IndexLength]
	if len(idx) < IndexHeaderSize {
		return errf(CodeTruncated, "index header")
	}
	nsec := uint64(le.Uint32(idx[0:]))
	ntens := uint64(le.Uint32(idx[4:]))
	poolLen := le.Uint64(idx[8:])
	want := uint64(IndexHeaderSize) + nsec*SectionEntrySize + ntens*TensorEntrySize
	if poolLen > MaxIndexLength || want+poolLen != uint64(len(idx)) {
		return errf(CodeBadLength, "index length %d does not match %d sections, %d tensors, %d pool bytes", len(idx), nsec, ntens, poolLen)
	}
	secBytes := idx[IndexHeaderSize : IndexHeaderSize+nsec*SectionEntrySize]
	f.tensors = idx[IndexHeaderSize+nsec*SectionEntrySize : want]
	f.pool = idx[want:]
	f.tcount = uint32(ntens)

	// The preamble, the index and every section, to check that none
	// overlap. A file has a handful of sections, so the regions sit on the
	// stack unless it has more; seen is a bit per known kind.
	type region struct {
		off, n uint64
		what   string
	}
	var buf [10]region
	regions := append(buf[:0], region{0, PreambleSize, "preamble"}, region{p.IndexOffset, p.IndexLength, "index"})
	var seen uint32
	f.sections = make([]Section, nsec)
	for i := range f.sections {
		e := secBytes[i*SectionEntrySize:]
		s := Section{
			Kind:    SectionKind(le.Uint32(e[0:])),
			Flags:   le.Uint32(e[4:]),
			Offset:  le.Uint64(e[8:]),
			Length:  le.Uint64(e[16:]),
			HashAlg: HashAlg(e[24]),
		}
		copy(s.Hash[:], e[32:64])
		for _, c := range e[25:32] {
			if c != 0 {
				return errf(CodeReservedNonZero, "section %d reserved bytes", i)
			}
		}
		if s.Flags&^FlagRequired != 0 {
			return errf(CodeReservedNonZero, "section %d flags %#x", i, s.Flags)
		}
		switch s.HashAlg {
		case HashNone:
			if s.Hash != ([32]byte{}) {
				return errf(CodeReservedNonZero, "section %d has a hash but no algorithm", i)
			}
		case HashSHA256:
		default:
			return errf(CodeBadHashAlg, "section %d algorithm %d", i, s.HashAlg)
		}
		if !s.Kind.known() {
			if s.Flags&FlagRequired != 0 {
				return errf(CodeUnknownRequired, "section kind %d", s.Kind)
			}
		} else {
			if seen&(1<<s.Kind) != 0 {
				return errf(CodeDuplicate, "two %s sections", s.Kind)
			}
			seen |= 1 << s.Kind
		}
		if !inBounds(s.Offset, s.Length, p.FileLength) {
			return errf(CodeOutOfBounds, "section %d [%d,+%d)", i, s.Offset, s.Length)
		}
		if s.Kind == SectionWeights {
			if s.Offset != p.DataOffset || s.Length != p.DataLength {
				return errf(CodeBadLength, "weights section disagrees with preamble")
			}
		} else if s.Offset%SectionAlignment != 0 {
			return errf(CodeMisaligned, "section %d offset %d", i, s.Offset)
		}
		f.sections[i] = s
		regions = append(regions, region{s.Offset, s.Length, s.Kind.String()})
	}
	if seen&(1<<SectionWeights) == 0 {
		return errf(CodeMissingSection, "no weights section")
	}
	slices.SortFunc(regions, func(a, b region) int {
		if a.off != b.off {
			return cmp.Compare(a.off, b.off)
		}
		return cmp.Compare(a.n, b.n)
	})
	for i := 1; i < len(regions); i++ {
		prev := regions[i-1]
		if regions[i].off < prev.off+prev.n {
			return errf(CodeOverlap, "%s overlaps %s", regions[i].what, prev.what)
		}
	}
	return nil
}

func (f *File) tensorRow(i int) []byte {
	return f.tensors[i*TensorEntrySize : (i+1)*TensorEntrySize]
}

func (f *File) rowName(r []byte) ([]byte, error) {
	off, n := uint64(le.Uint32(r[0:])), uint64(le.Uint32(r[4:]))
	if !inBounds(off, n, uint64(len(f.pool))) {
		return nil, errf(CodeOutOfBounds, "tensor name outside string pool")
	}
	return f.pool[off : off+n], nil
}

// span is the data range of one tensor, for the packing check.
type span struct{ off, n uint64 }

func cmpSpan(a, b span) int {
	if a.off != b.off {
		return cmp.Compare(a.off, b.off)
	}
	return cmp.Compare(a.n, b.n)
}

func (f *File) checkTensors() error {
	n := int(f.tcount)
	var prev []byte
	var shape [MaxRank]uint64
	spans := make([]span, n)
	for i := 0; i < n; i++ {
		r := f.tensorRow(i)
		name, err := f.rowName(r)
		if err != nil {
			return err
		}
		if len(name) == 0 || len(name) > MaxNameLength || !utf8.Valid(name) {
			return errf(CodeBadName, "tensor %d name", i)
		}
		if i > 0 && bytes.Compare(prev, name) >= 0 {
			if bytes.Equal(prev, name) {
				return errf(CodeDuplicate, "tensor %q", name)
			}
			return errf(CodeUnsorted, "tensor %q after %q", name, prev)
		}
		prev = name
		_, _, off, size, err := checkRow(r, name, &shape)
		if err != nil {
			return err
		}
		if off%tensorAlignment(size) != 0 {
			return errf(CodeMisaligned, "tensor %q offset %d", name, off)
		}
		if !inBounds(off, size, f.pre.DataLength) {
			return errf(CodeOutOfBounds, "tensor %q data", name)
		}
		spans[i] = span{off, size}
	}
	// Canonical packing: ordered by offset, each tensor starts at the first
	// aligned position after the previous one, and the weights section ends
	// exactly at the last tensor. This rules out overlaps, holes and
	// polyglot files in one pass.
	// A writer packs tensors in the order they were added, so the spans
	// are often in order already and the sort is skipped.
	if !slices.IsSortedFunc(spans, cmpSpan) {
		slices.SortStableFunc(spans, cmpSpan)
	}
	end := uint64(0)
	for _, s := range spans {
		want, _ := alignUp(end, tensorAlignment(s.n))
		if s.off != want {
			if s.off < end {
				return errf(CodeOverlap, "tensor at %d overlaps previous tensor ending at %d", s.off, end)
			}
			return errf(CodeNonCanonical, "tensor at %d, expected %d", s.off, want)
		}
		end = s.off + s.n
	}
	if end != f.pre.DataLength {
		return errf(CodeNonCanonical, "weights section is %d bytes, tensors end at %d", f.pre.DataLength, end)
	}
	return nil
}

func (f *File) decodeRow(r []byte, name []byte) (TensorInfo, error) {
	var shape [MaxRank]uint64
	dt, rank, off, n, err := checkRow(r, name, &shape)
	ti := TensorInfo{Name: string(name), DType: dt, Offset: off, Length: n}
	if err != nil {
		return ti, err
	}
	ti.Shape = append(make([]uint64, 0, rank), shape[:rank]...)
	return ti, nil
}

// checkRow decodes and checks a tensor row's dtype, shape, data offset and
// length, writing the shape into shape. It allocates nothing unless the
// row is bad, so Parse checks every row of a large model without garbage.
func checkRow(r, name []byte, shape *[MaxRank]uint64) (dt DType, rank int, off, n uint64, err error) {
	dt = DType(le.Uint32(r[8:]))
	off, n = le.Uint64(r[80:]), le.Uint64(r[88:])
	rank = int(r[12])
	if r[13] != 0 || r[14] != 0 || r[15] != 0 {
		return dt, 0, off, n, errf(CodeReservedNonZero, "tensor %q reserved bytes", name)
	}
	if rank > MaxRank {
		return dt, 0, off, n, errf(CodeBadShape, "tensor %q rank %d", name, rank)
	}
	for d := 0; d < MaxRank; d++ {
		v := le.Uint64(r[16+8*d:])
		if d < rank {
			shape[d] = v
		} else if v != 0 {
			return dt, 0, off, n, errf(CodeReservedNonZero, "tensor %q unused dims", name)
		}
	}
	size, err := ByteSize(dt, shape[:rank])
	if err != nil {
		return dt, rank, off, n, &Error{Code: CodeOf(err), Detail: "tensor " + string(name) + ": " + err.(*Error).Detail}
	}
	if size != n {
		return dt, rank, off, n, errf(CodeSizeMismatch, "tensor %q: shape and dtype need %d bytes, entry says %d", name, size, n)
	}
	return dt, rank, off, n, nil
}

// Preamble returns the decoded preamble.
func (f *File) Preamble() Preamble { return f.pre }

// Sections returns the section table.
func (f *File) Sections() []Section { return f.sections }

// Section returns the section of the given kind.
func (f *File) Section(k SectionKind) (Section, bool) {
	for _, s := range f.sections {
		if s.Kind == k {
			return s, true
		}
	}
	return Section{}, false
}

// SectionBytes returns the bytes of a section, without copying.
func (f *File) SectionBytes(s Section) []byte { return f.data[s.Offset : s.Offset+s.Length] }

// NumTensors returns the number of tensors.
func (f *File) NumTensors() int { return int(f.tcount) }

// TensorAt returns the i-th tensor in name order.
func (f *File) TensorAt(i int) TensorInfo {
	r := f.tensorRow(i)
	name, _ := f.rowName(r)
	ti, _ := f.decodeRow(r, name)
	return ti
}

// Tensor looks a tensor up by name with a binary search over the sorted table.
func (f *File) Tensor(name string) (TensorInfo, bool) {
	if i, ok := f.TensorIndex(name); ok {
		return f.TensorAt(i), true
	}
	return TensorInfo{}, false
}

// TensorIndex returns the position in name order, as TensorAt takes it, of
// the tensor with the given name, found by a binary search that allocates
// nothing.
func (f *File) TensorIndex(name string) (int, bool) {
	n := int(f.tcount)
	i := sort.Search(n, func(i int) bool {
		rn, _ := f.rowName(f.tensorRow(i))
		return string(rn) >= name
	})
	if i < n {
		if rn, _ := f.rowName(f.tensorRow(i)); string(rn) == name {
			return i, true
		}
	}
	return 0, false
}

// TensorData returns the raw bytes of a tensor, without copying. With an
// mmap-backed File the slice points into the page cache.
func (f *File) TensorData(t TensorInfo) []byte {
	base := f.pre.DataOffset + t.Offset
	return f.data[base : base+t.Length]
}

// Weights returns the whole weights section as one aligned byte range, for
// runtimes that upload or prefetch it in one call.
func (f *File) Weights() []byte {
	return f.data[f.pre.DataOffset : f.pre.DataOffset+f.pre.DataLength]
}

// Bytes returns the underlying file bytes.
func (f *File) Bytes() []byte { return f.data }

// VerifyHashes checks every section that carries a hash. It reads every byte
// of those sections, so it is not done by Parse. The sections are hashed
// side by side; each one's SHA-256 is a single stream, so the largest
// section, usually the weights, sets how long it takes.
func (f *File) VerifyHashes() error {
	bad := make([]bool, len(f.sections))
	var wg sync.WaitGroup
	for i, s := range f.sections {
		if s.HashAlg != HashSHA256 {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			bad[i] = sha256.Sum256(f.SectionBytes(s)) != s.Hash
		}()
	}
	wg.Wait()
	for i, s := range f.sections {
		if bad[i] {
			return errf(CodeHashMismatch, "%s section", s.Kind)
		}
	}
	return nil
}

// Close releases the mapping when the File came from Open. It is safe to
// call more than once and from several goroutines at once: the mapping is
// released exactly once, so a second Close can never unmap memory the
// system has since handed to another mapping. Slices returned by
// TensorData, Weights, SectionBytes and Bytes point into the mapping and
// must not be used after Close.
//
// There is deliberately no finalizer: those slices do not keep the File
// reachable, so unmapping when the File is collected could pull memory out
// from under a caller still reading a tensor. A File from Open must be
// closed.
func (f *File) Close() error {
	var err error
	f.closing.Do(func() {
		if f.release != nil {
			err = f.release()
			f.release, f.data = nil, nil
		}
	})
	return err
}
