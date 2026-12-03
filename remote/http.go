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
	"context"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// HTTPOptions configure an HTTP source.
type HTTPOptions struct {
	// Client sends the requests; nil means http.DefaultClient.
	Client *http.Client
	// Header is added to every request, such as an Authorization header.
	Header http.Header
	// Retries is how many times a failed range is asked for again, with a
	// growing wait; 0 means 3.
	Retries int
	// sign, when set, signs each request (S3).
	sign func(*http.Request) error
}

// HTTPSource reads a file over HTTP or HTTPS with Range requests. The
// server must answer them with 206 Partial Content, as web servers, CDNs,
// S3 and Hugging Face do.
type HTTPSource struct {
	url  string
	opts HTTPOptions
	size int64
	etag string
}

// HTTP opens the file at url, learning its size and ETag from a request
// for its first byte.
func HTTP(ctx context.Context, url string, opts HTTPOptions) (*HTTPSource, error) {
	if !strings.HasPrefix(url, "https://") && !strings.HasPrefix(url, "http://") {
		return nil, fmt.Errorf("remote: %q is not an http or https URL", url)
	}
	if opts.Client == nil {
		opts.Client = http.DefaultClient
	}
	if opts.Retries <= 0 {
		opts.Retries = 3
	}
	s := &HTTPSource{url: url, opts: opts, size: -1}
	var one [1]byte
	if err := s.ReadAt(ctx, one[:], 0); err != nil {
		return nil, err
	}
	return s, nil
}

// Size returns the file's length.
func (s *HTTPSource) Size() int64 { return s.size }

// ReadAt fetches [off, off+len(p)) into p, asking again on network errors
// and 5xx answers.
func (s *HTTPSource) ReadAt(ctx context.Context, p []byte, off int64) error {
	if len(p) == 0 {
		return nil
	}
	var err error
	for try := 0; try <= s.opts.Retries; try++ {
		if try > 0 {
			select {
			case <-time.After(time.Duration(1<<try) * 100 * time.Millisecond):
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		var retry bool
		if retry, err = s.get(ctx, p, off); err == nil || !retry {
			return err
		}
	}
	return err
}

// get makes one range request and says whether a failure is worth asking
// again for.
func (s *HTTPSource) get(ctx context.Context, p []byte, off int64) (bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.url, nil)
	if err != nil {
		return false, err
	}
	for k, v := range s.opts.Header {
		req.Header[k] = v
	}
	end := off + int64(len(p)) - 1
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", off, end))
	if s.etag != "" {
		req.Header.Set("If-Match", s.etag)
	}
	if s.opts.sign != nil {
		if err := s.opts.sign(req); err != nil {
			return false, err
		}
	}
	res, err := s.opts.Client.Do(req)
	if err != nil {
		return ctx.Err() == nil, fmt.Errorf("remote: %w", err)
	}
	defer res.Body.Close()
	switch {
	case res.StatusCode == http.StatusPartialContent:
	case res.StatusCode == http.StatusPreconditionFailed:
		return false, fmt.Errorf("remote: %s changed while it was being read", s.url)
	case res.StatusCode == http.StatusOK:
		return false, fmt.Errorf("remote: %s does not answer range requests", s.url)
	case res.StatusCode >= 500 || res.StatusCode == http.StatusTooManyRequests:
		return true, fmt.Errorf("remote: %s answered %s", s.url, res.Status)
	default:
		return false, fmt.Errorf("remote: %s answered %s", s.url, res.Status)
	}
	start, last, total, err := contentRange(res.Header.Get("Content-Range"))
	if err != nil {
		return false, fmt.Errorf("remote: %s: %w", s.url, err)
	}
	if start != off || last != end {
		return false, fmt.Errorf("remote: %s sent bytes %d-%d for %d-%d", s.url, start, last, off, end)
	}
	if s.size < 0 {
		s.size = total
		s.etag = res.Header.Get("ETag")
	} else if total != s.size {
		return false, fmt.Errorf("remote: %s changed size while it was being read", s.url)
	}
	if err := readFull(res.Body, p); err != nil {
		return true, fmt.Errorf("remote: %s: %w", s.url, err)
	}
	return false, nil
}

// contentRange parses "bytes first-last/total".
func contentRange(h string) (first, last, total int64, err error) {
	rest, ok := strings.CutPrefix(h, "bytes ")
	rng, size, ok2 := strings.Cut(rest, "/")
	a, b, ok3 := strings.Cut(rng, "-")
	if !ok || !ok2 || !ok3 {
		return 0, 0, 0, fmt.Errorf("Content-Range %q", h)
	}
	if first, err = strconv.ParseInt(a, 10, 64); err == nil {
		if last, err = strconv.ParseInt(b, 10, 64); err == nil {
			total, err = strconv.ParseInt(size, 10, 64)
		}
	}
	if err != nil || first < 0 || last < first || total <= last {
		return 0, 0, 0, fmt.Errorf("Content-Range %q", h)
	}
	return first, last, total, nil
}
