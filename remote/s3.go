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
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"time"
)

// S3Config names an S3 object and the credentials to read it with.
type S3Config struct {
	Bucket, Key string
	// Region is the bucket's region, such as ap-southeast-3; "auto" for
	// Cloudflare R2. Empty means $AWS_REGION, then us-east-1.
	Region string
	// Endpoint is an S3-compatible store's address, such as
	// http://minio:9000, addressed path-style. Empty means AWS,
	// addressed by virtual host.
	Endpoint string
	// AccessKeyID, SecretAccessKey and SessionToken are the credentials;
	// empty means $AWS_ACCESS_KEY_ID, $AWS_SECRET_ACCESS_KEY and
	// $AWS_SESSION_TOKEN.
	AccessKeyID, SecretAccessKey, SessionToken string
	// HTTP is the client and retries; its Header is sent too.
	HTTP HTTPOptions

	now func() time.Time // for tests
}

// S3 opens an S3 object for reading by range, signing each request with
// AWS Signature Version 4.
func S3(ctx context.Context, c S3Config) (*HTTPSource, error) {
	if c.Bucket == "" || c.Key == "" {
		return nil, fmt.Errorf("remote: an S3 object needs a bucket and a key")
	}
	env := func(v *string, name string) {
		if *v == "" {
			*v = os.Getenv(name)
		}
	}
	env(&c.Region, "AWS_REGION")
	if c.Region == "" {
		c.Region = "us-east-1"
	}
	env(&c.AccessKeyID, "AWS_ACCESS_KEY_ID")
	env(&c.SecretAccessKey, "AWS_SECRET_ACCESS_KEY")
	env(&c.SessionToken, "AWS_SESSION_TOKEN")
	if c.AccessKeyID == "" || c.SecretAccessKey == "" {
		return nil, fmt.Errorf("remote: no S3 credentials: set an access key ID and secret access key")
	}
	if c.now == nil {
		c.now = time.Now
	}
	var u string
	if c.Endpoint != "" {
		u = strings.TrimSuffix(c.Endpoint, "/") + "/" + c.Bucket + "/" + escapePath(c.Key)
	} else {
		u = fmt.Sprintf("https://%s.s3.%s.amazonaws.com/%s", c.Bucket, c.Region, escapePath(c.Key))
	}
	opts := c.HTTP
	opts.sign = func(r *http.Request) error { c.sign(r); return nil }
	return HTTP(ctx, u, opts)
}

// ParseS3URL splits s3://bucket/key.
func ParseS3URL(s string) (bucket, key string, err error) {
	rest, ok := strings.CutPrefix(s, "s3://")
	bucket, key, ok2 := strings.Cut(rest, "/")
	if !ok || !ok2 || bucket == "" || key == "" {
		return "", "", fmt.Errorf("remote: %q is not an s3://bucket/key URL", s)
	}
	return bucket, key, nil
}

// escapePath URI-encodes each segment of an S3 key as Signature Version 4
// wants: everything but unreserved characters, keeping the slashes.
func escapePath(p string) string {
	segs := strings.Split(p, "/")
	for i, s := range segs {
		segs[i] = strings.ReplaceAll(url.PathEscape(s), "+", "%2B")
	}
	return strings.Join(segs, "/")
}

// emptySHA256 is the SHA-256 of an empty body, the payload hash of a GET.
const emptySHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

// sign adds Signature Version 4 headers to a GET request.
func (c *S3Config) sign(r *http.Request) {
	t := c.now().UTC()
	date := t.Format("20060102T150405Z")
	day := date[:8]
	r.Header.Set("X-Amz-Date", date)
	r.Header.Set("X-Amz-Content-Sha256", emptySHA256)
	if c.SessionToken != "" {
		r.Header.Set("X-Amz-Security-Token", c.SessionToken)
	}
	headers := map[string]string{"host": r.URL.Host}
	for k, v := range r.Header {
		lk := strings.ToLower(k)
		if lk == "range" || lk == "if-match" || strings.HasPrefix(lk, "x-amz-") {
			headers[lk] = strings.TrimSpace(strings.Join(v, ","))
		}
	}
	names := make([]string, 0, len(headers))
	for k := range headers {
		names = append(names, k)
	}
	sort.Strings(names)
	var canon strings.Builder
	for _, k := range names {
		canon.WriteString(k + ":" + headers[k] + "\n")
	}
	signed := strings.Join(names, ";")
	path := r.URL.EscapedPath()
	if path == "" {
		path = "/"
	}
	creq := strings.Join([]string{r.Method, path, r.URL.RawQuery, canon.String(), signed, emptySHA256}, "\n")
	scope := day + "/" + c.Region + "/s3/aws4_request"
	h := sha256.Sum256([]byte(creq))
	sts := "AWS4-HMAC-SHA256\n" + date + "\n" + scope + "\n" + hex.EncodeToString(h[:])
	mac := func(key []byte, s string) []byte {
		m := hmac.New(sha256.New, key)
		m.Write([]byte(s))
		return m.Sum(nil)
	}
	k := mac([]byte("AWS4"+c.SecretAccessKey), day)
	k = mac(k, c.Region)
	k = mac(k, "s3")
	k = mac(k, "aws4_request")
	sig := hex.EncodeToString(mac(k, sts))
	r.Header.Set("Authorization", fmt.Sprintf("AWS4-HMAC-SHA256 Credential=%s/%s, SignedHeaders=%s, Signature=%s", c.AccessKeyID, scope, signed, sig))
}
