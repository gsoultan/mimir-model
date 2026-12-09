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

package remote

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	mim "github.com/gsoultan/mimir-model"
)

// serve serves b with Range support and an ETag, counting requests and
// the bytes sent.
func serve(t *testing.T, b []byte) (*httptest.Server, *atomic.Int64, *atomic.Int64) {
	t.Helper()
	var reqs, sent atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqs.Add(1)
		w.Header().Set("ETag", `"v1"`)
		cw := &countingWriter{ResponseWriter: w, n: &sent}
		http.ServeContent(cw, r, "m.mim", time.Time{}, bytes.NewReader(b))
	}))
	t.Cleanup(srv.Close)
	return srv, &reqs, &sent
}

type countingWriter struct {
	http.ResponseWriter
	n *atomic.Int64
}

func (c *countingWriter) Write(p []byte) (int, error) {
	c.n.Add(int64(len(p)))
	return c.ResponseWriter.Write(p)
}

func fixture(t *testing.T) []byte {
	t.Helper()
	b, err := os.ReadFile("../testdata/onnx/tiny-cnn.mim")
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestOpenOverHTTP(t *testing.T) {
	ctx := context.Background()
	b := fixture(t)
	local, err := mim.Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	srv, reqs, sent := serve(t, b)
	src, err := HTTP(ctx, srv.URL+"/m.mim", HTTPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	m, err := Open(ctx, src, Options{ChunkSize: 4096, Concurrency: 4})
	if err != nil {
		t.Fatal(err)
	}
	// The index, metadata and graph are there without any weight.
	if m.File.NumTensors() != local.NumTensors() {
		t.Fatalf("%d tensors, want %d", m.File.NumTensors(), local.NumTensors())
	}
	if _, err := m.File.Graph(); err != nil {
		t.Fatal(err)
	}
	if got := sent.Load(); got >= int64(len(b))-int64(local.Preamble().DataLength) {
		t.Errorf("opening sent %d bytes of a file whose weights are %d of %d", got, local.Preamble().DataLength, len(b))
	}

	// One tensor alone.
	first := local.TensorAt(0)
	ti, data, err := m.Tensor(ctx, first.Name)
	if err != nil || ti.Name != first.Name || !bytes.Equal(data, local.TensorData(first)) {
		t.Fatalf("tensor %s: %v", first.Name, err)
	}
	if m.Complete() && local.NumTensors() > 1 {
		t.Error("complete after one tensor")
	}

	// The graph's tensors, then everything, byte for byte.
	before := reqs.Load()
	if _, err := m.Program(ctx); err != nil {
		t.Fatal(err)
	}
	if reqs.Load() == before {
		t.Error("Program fetched nothing")
	}
	if err := m.Verify(ctx); err != nil {
		t.Fatal(err)
	}
	if !m.Complete() {
		t.Error("not complete after Verify")
	}
	for i := 0; i < local.NumTensors(); i++ {
		a, c := local.TensorAt(i), m.File.TensorAt(i)
		if !bytes.Equal(local.TensorData(a), m.File.TensorData(c)) {
			t.Errorf("tensor %s differs", a.Name)
		}
	}
	if err := m.Fetch(ctx, "no such tensor"); mim.CodeOf(err) != mim.CodeNotFound {
		t.Errorf("missing tensor: %v", err)
	}
}

func TestRejects(t *testing.T) {
	ctx := context.Background()
	b := fixture(t)

	// A server that ignores Range.
	plain := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(b) }))
	defer plain.Close()
	if _, err := HTTP(ctx, plain.URL, HTTPOptions{}); err == nil || !strings.Contains(err.Error(), "range requests") {
		t.Errorf("no ranges: %v", err)
	}

	// A file replaced while it is read.
	var version atomic.Int64
	changing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		etag := `"v` + string(rune('0'+version.Add(1))) + `"`
		w.Header().Set("ETag", etag)
		if m := r.Header.Get("If-Match"); m != "" && m != etag {
			w.WriteHeader(http.StatusPreconditionFailed)
			return
		}
		http.ServeContent(w, r, "m.mim", time.Time{}, bytes.NewReader(b))
	}))
	defer changing.Close()
	src, err := HTTP(ctx, changing.URL, HTTPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Open(ctx, src, Options{}); err == nil || !strings.Contains(err.Error(), "changed") {
		t.Errorf("a changing file: %v", err)
	}

	// Not a mim file, and one over the size limit.
	srv, _, _ := serve(t, bytes.Repeat([]byte("x"), 100))
	src, err = HTTP(ctx, srv.URL, HTTPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Open(ctx, src, Options{}); mim.CodeOf(err) != mim.CodeBadMagic {
		t.Errorf("not a mim file: %v", err)
	}
	if _, err := Open(ctx, src, Options{MaxBytes: 10}); err == nil {
		t.Error("a file over MaxBytes was opened")
	}

	// Server errors are asked again for, then given up on.
	var calls atomic.Int64
	flaky := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1)%2 == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		http.ServeContent(w, r, "m.mim", time.Time{}, bytes.NewReader(b))
	}))
	defer flaky.Close()
	src, err = HTTP(ctx, flaky.URL, HTTPOptions{})
	if err != nil {
		t.Fatalf("a flaky server: %v", err)
	}
	if _, err := Open(ctx, src, Options{Concurrency: 1}); err != nil {
		t.Errorf("a flaky server: %v", err)
	}
}

// TestS3Signature checks the signer against the example in AWS's
// Signature Version 4 documentation for S3: a GET of test.txt with a
// Range header.
func TestS3Signature(t *testing.T) {
	c := &S3Config{Region: "us-east-1", AccessKeyID: "AKIAIOSFODNN7EXAMPLE",
		SecretAccessKey: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
		now:             func() time.Time { return time.Date(2013, 5, 24, 0, 0, 0, 0, time.UTC) }}
	r, _ := http.NewRequest(http.MethodGet, "https://examplebucket.s3.amazonaws.com/test.txt", nil)
	r.Header.Set("Range", "bytes=0-9")
	c.sign(r)
	auth := r.Header.Get("Authorization")
	for _, want := range []string{
		"Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request",
		"SignedHeaders=host;range;x-amz-content-sha256;x-amz-date",
		"Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41",
	} {
		if !strings.Contains(auth, want) {
			t.Errorf("Authorization %q lacks %q", auth, want)
		}
	}
}

// TestS3 reads an object from an S3-compatible endpoint, path-style, and
// checks every request is signed.
func TestS3(t *testing.T) {
	ctx := context.Background()
	b := fixture(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models/team%20a/m.mim" && r.URL.EscapedPath() != "/models/team%20a/m.mim" {
			http.NotFound(w, r)
			return
		}
		if !strings.HasPrefix(r.Header.Get("Authorization"), "AWS4-HMAC-SHA256 Credential=key/") || r.Header.Get("X-Amz-Security-Token") != "tok" {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		w.Header().Set("ETag", `"e"`)
		http.ServeContent(w, r, "m.mim", time.Time{}, bytes.NewReader(b))
	}))
	defer srv.Close()
	bucket, key, err := ParseS3URL("s3://models/team a/m.mim")
	if err != nil {
		t.Fatal(err)
	}
	src, err := S3(ctx, S3Config{Bucket: bucket, Key: key, Endpoint: srv.URL, Region: "auto",
		AccessKeyID: "key", SecretAccessKey: "secret", SessionToken: "tok"})
	if err != nil {
		t.Fatal(err)
	}
	m, err := Open(ctx, src, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Verify(ctx); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ParseS3URL("https://x/y"); err == nil {
		t.Error("parsed an https URL as s3")
	}
}

func TestContentRange(t *testing.T) {
	for _, h := range []string{"", "bytes 5-3/10", "bytes 0-9/9", "bytes */10", "items 0-1/2"} {
		if _, _, _, err := contentRange(h); err == nil {
			t.Errorf("%q parsed", h)
		}
	}
	if a, b, n, err := contentRange("bytes 0-9/100"); err != nil || a != 0 || b != 9 || n != 100 {
		t.Errorf("got %d %d %d %v", a, b, n, err)
	}
}

// A server that sends headers and then stops sending the body is given up
// on after the stall timeout instead of hanging the load.
func TestStalledBody(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Range", "bytes 0-0/100")
		w.Header().Set("Content-Length", "1")
		w.WriteHeader(http.StatusPartialContent)
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(release)
	start := time.Now()
	_, err := HTTP(context.Background(), srv.URL, HTTPOptions{StallTimeout: 50 * time.Millisecond, Retries: 1})
	if err == nil || !strings.Contains(err.Error(), "sent nothing") {
		t.Fatalf("stalled server: %v", err)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Fatalf("took %s", d)
	}
}

// sizeSource claims a size and has no bytes.
type sizeSource int64

func (s sizeSource) Size() int64                                 { return int64(s) }
func (s sizeSource) ReadAt(context.Context, []byte, int64) error { return nil }

// A source claiming far more bytes than any machine has is refused with an
// error, where allocating its buffer would end the program.
func TestHugeClaimedSize(t *testing.T) {
	for _, size := range []int64{1 << 62, 1 << 46} {
		if _, err := Open(context.Background(), sizeSource(size), Options{}); err == nil {
			t.Fatalf("opened a file of %d bytes", size)
		}
	}
}

// Callers fetching the same and neighbouring tensors at once, while others
// read tensors already fetched, download each byte once and do not race
// (run with -race).
func TestConcurrentFetch(t *testing.T) {
	ctx := context.Background()
	b := fixture(t)
	local, err := mim.Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	srv, _, _ := serve(t, b)
	src, err := HTTP(ctx, srv.URL, HTTPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	m, err := Open(ctx, src, Options{ChunkSize: 512, Concurrency: 4, Gap: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	n := local.NumTensors()
	done := make(chan error, 2*n)
	for i := 0; i < n; i++ {
		for k := 0; k < 2; k++ {
			go func(i int) {
				ti := local.TensorAt(i)
				_, data, err := m.Tensor(ctx, ti.Name)
				if err == nil && !bytes.Equal(data, local.TensorData(ti)) {
					err = &mim.Error{Code: mim.CodeHashMismatch, Detail: ti.Name}
				}
				done <- err
			}(i)
		}
	}
	for i := 0; i < 2*n; i++ {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	if err := m.Verify(ctx); err != nil {
		t.Fatal(err)
	}
}
