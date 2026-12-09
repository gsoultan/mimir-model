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

// Package remote opens mim files over the network, reading them by byte
// range instead of downloading them whole.
//
// Open reads the preamble, the index and every section but the weights,
// a few requests of a few kilobytes to megabytes, and validates them as
// mim.Parse does, so a model's tensors, metadata and graph can be looked at
// before any weight is fetched. Weights are then fetched only as needed:
// Program fetches the tensors the graph uses, Fetch the ones named, each in
// parallel ranges written straight into memory, never to disk, with
// neighbouring tensors joined into one request. Tensors nothing asks for,
// such as a training section's optimizer state, are never downloaded.
//
// Sources are a plain HTTP(S) URL, including a presigned S3 URL (HTTP),
// or an S3 object read with credentials (S3), signed with AWS Signature
// Version 4, which also works with S3-compatible stores such as MinIO and
// Cloudflare R2. Every request after the first carries the object's ETag
// in If-Match, so a file replaced while it is being read fails the load
// instead of mixing two files. OpenURL takes an http(s):// or
// s3://bucket/key URL, as the command-line tools do.
package remote

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"sync"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/interp"
)

// Source is a file read by byte range.
type Source interface {
	// ReadAt reads len(p) bytes from offset off; it fails unless it reads
	// them all.
	ReadAt(ctx context.Context, p []byte, off int64) error
	// Size is the file's length in bytes.
	Size() int64
}

// Options tune how weights are fetched.
type Options struct {
	// Concurrency is how many ranges are fetched at once; 0 means 8.
	Concurrency int
	// ChunkSize is the most bytes one request asks for; 0 means 16 MiB.
	ChunkSize int64
	// Gap joins two tensors into one request when at most this many bytes
	// lie between them; 0 means 1 MiB.
	Gap int64
	// MaxBytes refuses a file larger than this; 0 means no limit.
	MaxBytes int64
}

func (o Options) concurrency() int {
	if o.Concurrency > 0 {
		return o.Concurrency
	}
	return 8
}

func (o Options) chunk() int64 {
	if o.ChunkSize > 0 {
		return o.ChunkSize
	}
	return 16 << 20
}

func (o Options) gap() int64 {
	if o.Gap > 0 {
		return o.Gap
	}
	return 1 << 20
}

// Model is a mim file opened over the network. Its File's index,
// metadata and graph are ready at once; a tensor's bytes are only there
// once a Fetch or Program has fetched it, and read as zeros before.
type Model struct {
	File *mim.File

	src  Source
	opts Options
	buf  []byte

	// fetchMu lets one fetch of tensors run at a time, so that two callers
	// asking for the same tensor download it once and never write bytes
	// another caller is reading.
	fetchMu sync.Mutex

	mu      sync.Mutex
	fetched []bool // by tensor index in name order
	bytes   int64  // bytes fetched so far

	// byOffset holds the tensor indexes in the order of their bytes, and
	// starts their file offsets, so that a request may only be joined
	// across tensors that are not fetched yet.
	byOffset []int
	starts   []int64
}

// Open reads and validates the index and the small sections of the file
// src holds.
func Open(ctx context.Context, src Source, opts Options) (*Model, error) {
	size := src.Size()
	if size < mim.PreambleSize {
		return nil, &mim.Error{Code: mim.CodeTruncated, Detail: fmt.Sprintf("the file is %d bytes", size)}
	}
	if opts.MaxBytes > 0 && size > opts.MaxBytes {
		return nil, fmt.Errorf("remote: the file is %d bytes, more than the %d allowed", size, opts.MaxBytes)
	}
	// 2^48 bytes is past the address space of every 64-bit machine Go runs
	// on, so no check of the system's memory is needed to refuse it.
	if int64(int(size)) != size || size >= 1<<48 {
		return nil, &mim.Error{Code: mim.CodeOverflow, Detail: "file too large for memory"}
	}
	if err := canReserve(size); err != nil {
		return nil, err
	}
	// The buffer's pages are only given memory as bytes are written to
	// them, so a file whose weights are never fetched costs its index.
	m := &Model{src: src, opts: opts, buf: make([]byte, size)}
	if err := src.ReadAt(ctx, m.buf[:mim.PreambleSize], 0); err != nil {
		return nil, err
	}
	pre, err := mim.ParsePreamble(m.buf[:mim.PreambleSize], uint64(size))
	if err != nil {
		return nil, err
	}
	// The index, and with it the sections the reference writer puts right
	// after it, in one request when they come before the weights.
	head := int64(pre.IndexOffset + pre.IndexLength)
	if err := src.ReadAt(ctx, m.buf[pre.IndexOffset:head], int64(pre.IndexOffset)); err != nil {
		return nil, err
	}
	secs, err := mim.ParseSections(m.buf[pre.IndexOffset:head])
	if err != nil {
		return nil, err
	}
	var spans []span
	for _, s := range secs {
		if s.Kind == mim.SectionWeights || s.Length == 0 {
			continue
		}
		if s.Offset > uint64(size) || s.Length > uint64(size)-s.Offset {
			return nil, &mim.Error{Code: mim.CodeOutOfBounds, Detail: fmt.Sprintf("%s section", s.Kind)}
		}
		spans = append(spans, span{int64(s.Offset), int64(s.Length)})
	}
	if err := m.fetchSpans(ctx, spans, nil); err != nil {
		return nil, err
	}
	if m.File, err = mim.Parse(m.buf); err != nil {
		return nil, err
	}
	n := m.File.NumTensors()
	m.fetched = make([]bool, n)
	m.byOffset = make([]int, n)
	m.starts = make([]int64, n)
	base := int64(pre.DataOffset)
	for i := range m.byOffset {
		m.byOffset[i] = i
		m.starts[i] = base + int64(m.File.TensorAt(i).Offset)
	}
	sort.Slice(m.byOffset, func(a, b int) bool { return m.starts[m.byOffset[a]] < m.starts[m.byOffset[b]] })
	sorted := make([]int64, n)
	for k, i := range m.byOffset {
		sorted[k] = m.starts[i]
	}
	m.starts = sorted
	return m, nil
}

// joinable reports whether the bytes [from, to) hold no tensor that is
// already fetched, so that a request may read across them without
// writing over bytes a caller may be reading. m.mu must be held.
func (m *Model) joinable(from, to int64) bool {
	first := sort.Search(len(m.starts), func(k int) bool { return m.starts[k] >= from })
	// A tensor that starts before from and runs into the gap.
	if k := first - 1; k >= 0 {
		if i := m.byOffset[k]; m.fetched[i] && m.starts[k]+int64(m.File.TensorAt(i).Length) > from {
			return false
		}
	}
	for k := first; k < len(m.starts) && m.starts[k] < to; k++ {
		if m.fetched[m.byOffset[k]] {
			return false
		}
	}
	return true
}

// span is a byte range of the file.
type span struct{ off, n int64 }

// fetchSpans fetches the spans, joined where they nearly touch and cut into
// chunks, in parallel.
func (m *Model) fetchSpans(ctx context.Context, spans []span, join func(from, to int64) bool) error {
	if len(spans) == 0 {
		return nil
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].off < spans[j].off })
	var runs []span
	for _, s := range spans {
		if s.n == 0 {
			continue
		}
		if k := len(runs) - 1; k >= 0 && s.off <= runs[k].off+runs[k].n+m.opts.gap() &&
			(join == nil || s.off <= runs[k].off+runs[k].n || join(runs[k].off+runs[k].n, s.off)) {
			runs[k].n = max(runs[k].n, s.off+s.n-runs[k].off)
			continue
		}
		runs = append(runs, s)
	}
	var chunks []span
	for _, r := range runs {
		for off := r.off; off < r.off+r.n; off += m.opts.chunk() {
			chunks = append(chunks, span{off, min(m.opts.chunk(), r.off+r.n-off)})
		}
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	work := make(chan span)
	errs := make(chan error, 1)
	var wg sync.WaitGroup
	for w := 0; w < min(m.opts.concurrency(), len(chunks)); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for c := range work {
				if err := m.src.ReadAt(ctx, m.buf[c.off:c.off+c.n], c.off); err != nil {
					select {
					case errs <- err:
					default:
					}
					cancel()
					return
				}
				m.mu.Lock()
				m.bytes += c.n
				m.mu.Unlock()
			}
		}()
	}
feed:
	for _, c := range chunks {
		select {
		case work <- c:
		case <-ctx.Done():
			break feed
		}
	}
	close(work)
	wg.Wait()
	select {
	case err := <-errs:
		return err
	default:
	}
	return ctx.Err()
}

// Fetch fetches the named tensors, or every tensor when no name is given.
// A tensor fetched before is not fetched again.
func (m *Model) Fetch(ctx context.Context, names ...string) error {
	var idx []int
	if len(names) == 0 {
		for i := range m.fetched {
			idx = append(idx, i)
		}
	} else {
		for _, n := range names {
			i, ok := m.File.TensorIndex(n)
			if !ok {
				return &mim.Error{Code: mim.CodeNotFound, Detail: fmt.Sprintf("tensor %q", n)}
			}
			idx = append(idx, i)
		}
	}
	return m.fetchTensors(ctx, idx)
}

func (m *Model) fetchTensors(ctx context.Context, idx []int) error {
	m.fetchMu.Lock()
	defer m.fetchMu.Unlock()
	base := int64(m.File.Preamble().DataOffset)
	var spans []span
	var todo []int
	m.mu.Lock()
	for _, i := range idx {
		if m.fetched[i] {
			continue
		}
		t := m.File.TensorAt(i)
		spans = append(spans, span{base + int64(t.Offset), int64(t.Length)})
		todo = append(todo, i)
	}
	m.mu.Unlock()
	// Only fetchTensors marks tensors fetched, and fetchMu is held, so the
	// fetched flags joinable reads cannot change while the spans are joined.
	join := func(from, to int64) bool {
		m.mu.Lock()
		defer m.mu.Unlock()
		return m.joinable(from, to)
	}
	if err := m.fetchSpans(ctx, spans, join); err != nil {
		return err
	}
	m.mu.Lock()
	for _, i := range todo {
		m.fetched[i] = true
	}
	m.mu.Unlock()
	return nil
}

// Tensor returns a tensor's bytes, fetching them first if need be.
func (m *Model) Tensor(ctx context.Context, name string) (mim.TensorInfo, []byte, error) {
	t, ok := m.File.Tensor(name)
	if !ok {
		return t, nil, &mim.Error{Code: mim.CodeNotFound, Detail: fmt.Sprintf("tensor %q", name)}
	}
	if err := m.Fetch(ctx, name); err != nil {
		return t, nil, err
	}
	return t, m.File.TensorData(t), nil
}

// Program fetches every tensor the graph uses (FetchGraph) and loads it
// with interp.Load.
func (m *Model) Program(ctx context.Context) (*interp.Program, error) {
	if err := m.FetchGraph(ctx); err != nil {
		return nil, err
	}
	return interp.Load(m.File)
}

// FetchGraph fetches every tensor the graph uses: its weights, constants
// and stored variables.
func (m *Model) FetchGraph(ctx context.Context) error {
	g, err := m.File.Graph()
	if err != nil {
		return err
	}
	seen := map[int]bool{}
	var idx []int
	for _, v := range g.Values {
		if v.Kind != mim.KindWeight && v.Kind != mim.KindConst && v.Kind != mim.KindVariable || v.Zero {
			continue
		}
		if i := int(v.Ref); i < len(m.fetched) && !seen[i] {
			seen[i] = true
			idx = append(idx, i)
		}
	}
	return m.fetchTensors(ctx, idx)
}

// Complete reports whether every tensor has been fetched, so that the
// whole file is in memory and File.VerifyHashes and File.VerifySignature
// can check it.
func (m *Model) Complete() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, f := range m.fetched {
		if !f {
			return false
		}
	}
	return true
}

// Verify fetches whatever is still missing and checks the section hashes.
func (m *Model) Verify(ctx context.Context) error {
	if err := m.Fetch(ctx); err != nil {
		return err
	}
	return m.File.VerifyHashes()
}

// BytesFetched returns how many bytes of weights and sections have been
// fetched, the preamble and index not counted.
func (m *Model) BytesFetched() int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.bytes
}

// errShort is returned by a source that got fewer bytes than asked for.
var errShort = errors.New("remote: short read")

// readFull reads exactly len(p) bytes from r.
func readFull(r io.Reader, p []byte) error {
	if _, err := io.ReadFull(r, p); err != nil {
		if errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, io.EOF) {
			return errShort
		}
		return err
	}
	return nil
}

// IsURL reports whether name is a URL OpenURL opens rather than a path.
func IsURL(name string) bool {
	for _, p := range []string{"https://", "http://", "s3://"} {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

// OpenURL opens an http:// or https:// URL, or an s3://bucket/key object
// with the credentials, region and endpoint ($AWS_ENDPOINT_URL) of the
// environment.
func OpenURL(ctx context.Context, name string, opts Options) (*Model, error) {
	var src Source
	var err error
	if strings.HasPrefix(name, "s3://") {
		bucket, key, perr := ParseS3URL(name)
		if perr != nil {
			return nil, perr
		}
		src, err = S3(ctx, S3Config{Bucket: bucket, Key: key, Endpoint: os.Getenv("AWS_ENDPOINT_URL")})
	} else {
		src, err = HTTP(ctx, name, HTTPOptions{})
	}
	if err != nil {
		return nil, err
	}
	return Open(ctx, src, opts)
}
