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
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/pem"
	"fmt"
	"io"
	"sort"
	"strings"
	"sync"
	"time"
)

// Signatures (spec/signing.md). A signed file carries one signature section
// (kind 6): an Ed25519 signature over a digest of everything the file says,
// its tensor table and the SHA-256 of every other section, so that a
// changed byte of the weights, the graph, the metadata or the index makes
// the signature fail. Section placement, the data alignment and the stored
// hash fields are left out, so re-laying a file out does not unsign it.

// SignatureAlgorithm is the only signature algorithm of spec/signing.md.
const SignatureAlgorithm = "ed25519"

// signatureDomain starts every signed message, so a signature over a mim
// file can never be taken for a signature over anything else.
const signatureDomain = "mim-signature-v1\x00"

// FormatMinorSigned is the container minor version that defines the
// signature section. The reference writer writes it for signed files and
// FormatMinor for the others, so unsigned files stay byte for byte as
// before.
const FormatMinorSigned uint16 = 3

// Signature is a decoded signature section.
type Signature struct {
	Algorithm string            // SignatureAlgorithm
	PublicKey ed25519.PublicKey // the key that signed
	Signer    string            // who signed, as the signer named themselves; may be empty
	Time      time.Time         // when it was signed, to the second; zero when not recorded
	Value     []byte            // the 64-byte Ed25519 signature
}

// KeyID returns a short, stable name for the signature's key (see KeyID).
func (s *Signature) KeyID() string { return KeyID(s.PublicKey) }

// KeyID names a public key by the first 8 bytes of its SHA-256, in hex,
// for showing which key signed a file.
func KeyID(pub ed25519.PublicKey) string {
	h := sha256.Sum256(pub)
	return hex.EncodeToString(h[:8])
}

// signingKey is what a Writer signs with.
type signingKey struct {
	key    ed25519.PrivateKey
	signer string
	time   time.Time
}

// Sign makes WriteTo sign the file it writes with key, recording signer
// (who signed, free text, may be empty) and the current time. A file
// already holding a signature section loses it: AddSection refuses one.
func (w *Writer) Sign(key ed25519.PrivateKey, signer string) error {
	if len(key) != ed25519.PrivateKeySize {
		return errf(CodeBadSignature, "private key is %d bytes, want %d", len(key), ed25519.PrivateKeySize)
	}
	w.sign = &signingKey{key: key, signer: signer, time: time.Now().UTC().Truncate(time.Second)}
	return nil
}

// manifestSection is one section as the signed digest covers it.
type manifestSection struct {
	kind   SectionKind
	flags  uint32
	length uint64
	hash   [32]byte
}

// manifestDigest is the SHA-256 the signature covers: the tensor table in
// name order and every section other than the signature, by kind, each
// with the SHA-256 of its bytes (spec/signing.md section 3).
func manifestDigest(tensors []TensorInfo, sections []manifestSection) [32]byte {
	h := sha256.New()
	var b [8]byte
	u32 := func(v uint32) { le.PutUint32(b[:4], v); h.Write(b[:4]) }
	u64 := func(v uint64) { le.PutUint64(b[:], v); h.Write(b[:]) }
	io.WriteString(h, signatureDomain)
	u32(uint32(len(tensors)))
	for _, t := range tensors {
		u32(uint32(len(t.Name)))
		io.WriteString(h, t.Name)
		u32(uint32(t.DType))
		h.Write([]byte{byte(len(t.Shape))})
		for _, d := range t.Shape {
			u64(d)
		}
		u64(t.Offset)
		u64(t.Length)
	}
	sort.Slice(sections, func(i, j int) bool {
		if sections[i].kind != sections[j].kind {
			return sections[i].kind < sections[j].kind
		}
		return bytes.Compare(sections[i].hash[:], sections[j].hash[:]) < 0
	})
	u32(uint32(len(sections)))
	for _, s := range sections {
		u32(uint32(s.kind))
		u32(s.flags)
		u64(s.length)
		h.Write(s.hash[:])
	}
	var d [32]byte
	copy(d[:], h.Sum(nil))
	return d
}

// signedMessage is the message Ed25519 signs: the domain, the manifest
// digest, the signer and the time, so that neither can be changed without
// breaking the signature.
func signedMessage(digest [32]byte, signer string, t time.Time) []byte {
	m := make([]byte, 0, len(signatureDomain)+32+4+len(signer)+8)
	m = append(m, signatureDomain...)
	m = append(m, digest[:]...)
	m = le.AppendUint32(m, uint32(len(signer)))
	m = append(m, signer...)
	var unix int64
	if !t.IsZero() {
		unix = t.Unix()
	}
	return le.AppendUint64(m, uint64(unix))
}

// encodeSignature returns the signature section's bytes: a metadata
// section (spec/metadata.md) with the keys of spec/signing.md section 4.
func encodeSignature(s *Signature) ([]byte, error) {
	md := Metadata{
		"signature.algorithm":  s.Algorithm,
		"signature.public_key": []byte(s.PublicKey),
		"signature.value":      s.Value,
		"signature.signer":     s.Signer,
	}
	if !s.Time.IsZero() {
		md["signature.time"] = s.Time.Unix()
	}
	return md.Encode()
}

// decodeSignature parses a signature section.
func decodeSignature(b []byte) (*Signature, error) {
	md, err := DecodeMetadata(b)
	if err != nil {
		return nil, errf(CodeBadSignature, "signature section: %v", err)
	}
	s := &Signature{}
	s.Algorithm, _ = md["signature.algorithm"].(string)
	if s.Algorithm != SignatureAlgorithm {
		return nil, errf(CodeBadSignature, "algorithm %q, want %q", s.Algorithm, SignatureAlgorithm)
	}
	pub, _ := md["signature.public_key"].([]byte)
	if len(pub) != ed25519.PublicKeySize {
		return nil, errf(CodeBadSignature, "public key is %d bytes, want %d", len(pub), ed25519.PublicKeySize)
	}
	s.PublicKey = ed25519.PublicKey(pub)
	s.Value, _ = md["signature.value"].([]byte)
	if len(s.Value) != ed25519.SignatureSize {
		return nil, errf(CodeBadSignature, "signature is %d bytes, want %d", len(s.Value), ed25519.SignatureSize)
	}
	if v, ok := md["signature.signer"]; ok {
		if s.Signer, ok = v.(string); !ok {
			return nil, errf(CodeBadSignature, "signature.signer is not a string")
		}
	}
	if v, ok := md["signature.time"]; ok {
		unix, ok := v.(int64)
		if !ok || unix <= 0 {
			return nil, errf(CodeBadSignature, "signature.time is not a positive integer")
		}
		s.Time = time.Unix(unix, 0).UTC()
	}
	return s, nil
}

// Signature returns the file's signature, without checking it: use
// VerifySignature for that. It fails with CodeUnsigned when the file has
// no signature section and CodeBadSignature when the section is malformed.
func (f *File) Signature() (*Signature, error) {
	sec, ok := f.Section(SectionSignature)
	if !ok {
		return nil, errf(CodeUnsigned, "the file has no signature")
	}
	return decodeSignature(f.SectionBytes(sec))
}

// VerifySignature checks that the file is signed and that the signature
// covers exactly what the file holds now. With trusted keys given, the
// signing key must also be one of them. It reads every byte of the file,
// and also fails, with CodeHashMismatch, when a stored section hash is
// wrong. Errors carry CodeUnsigned, CodeBadSignature or
// CodeUntrustedSignature.
func (f *File) VerifySignature(trusted ...ed25519.PublicKey) (*Signature, error) {
	sig, err := f.Signature()
	if err != nil {
		return nil, err
	}
	digest, err := f.manifest()
	if err != nil {
		return nil, err
	}
	if !ed25519.Verify(sig.PublicKey, signedMessage(digest, sig.Signer, sig.Time), sig.Value) {
		return nil, errf(CodeBadSignature, "the signature does not match the file: it was changed after signing")
	}
	if len(trusted) > 0 {
		for _, k := range trusted {
			if sig.PublicKey.Equal(k) {
				return sig, nil
			}
		}
		return sig, errf(CodeUntrustedSignature, "signed by key %s, which is not trusted", sig.KeyID())
	}
	return sig, nil
}

// manifest hashes every section other than the signature, side by side,
// and returns the digest the signature covers.
func (f *File) manifest() ([32]byte, error) {
	var secs []manifestSection
	var idx []int
	for i, s := range f.sections {
		if s.Kind == SectionSignature {
			continue
		}
		secs = append(secs, manifestSection{kind: s.Kind, flags: s.Flags, length: s.Length})
		idx = append(idx, i)
	}
	var wg sync.WaitGroup
	for j := range secs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			secs[j].hash = sha256.Sum256(f.SectionBytes(f.sections[idx[j]]))
		}()
	}
	wg.Wait()
	for j, s := range secs {
		if st := f.sections[idx[j]]; st.HashAlg == HashSHA256 && st.Hash != s.hash {
			return [32]byte{}, errf(CodeHashMismatch, "%s section", st.Kind)
		}
	}
	tensors := make([]TensorInfo, f.NumTensors())
	for i := range tensors {
		tensors[i] = f.TensorAt(i)
	}
	return manifestDigest(tensors, secs), nil
}

// NewWriterFrom returns a writer holding everything f holds but its
// signature: its tensors, laid out at the same offsets, its other
// sections with their flags and its data alignment. Writing it gives the
// same file, re-signed with Sign or unsigned. The tensor data is f's, so f
// must stay open until the writer has written.
func NewWriterFrom(f *File) (*Writer, error) {
	w := NewWriter()
	w.DataAlignment = f.pre.DataAlignment
	tensors := make([]TensorInfo, f.NumTensors())
	for i := range tensors {
		tensors[i] = f.TensorAt(i)
	}
	// Adding them in data order makes canonical packing put each at its
	// offset again.
	sort.SliceStable(tensors, func(i, j int) bool {
		if tensors[i].Offset != tensors[j].Offset {
			return tensors[i].Offset < tensors[j].Offset
		}
		return tensors[i].Length < tensors[j].Length
	})
	for _, t := range tensors {
		if err := w.AddTensor(t.Name, t.DType, t.Shape, f.TensorData(t)); err != nil {
			return nil, err
		}
	}
	for _, s := range f.sections {
		if s.Kind == SectionWeights || s.Kind == SectionSignature {
			continue
		}
		w.sections = append(w.sections, wsection{s.Kind, s.Flags, f.SectionBytes(s)})
	}
	return w, nil
}

// SignFile writes to out the file at path signed with key, replacing any
// signature it had. out may be path.
func SignFile(path, out string, key ed25519.PrivateKey, signer string) error {
	f, err := Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w, err := NewWriterFrom(f)
	if err != nil {
		return err
	}
	if err := w.Sign(key, signer); err != nil {
		return err
	}
	return w.WriteFile(out)
}

// GenerateSigningKey returns a new Ed25519 key pair.
func GenerateSigningKey() (ed25519.PublicKey, ed25519.PrivateKey, error) {
	return ed25519.GenerateKey(rand.Reader)
}

// MarshalPrivateKey returns key as a PEM "PRIVATE KEY" block (PKCS #8).
func MarshalPrivateKey(key ed25519.PrivateKey) ([]byte, error) {
	der, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		return nil, err
	}
	return pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), nil
}

// MarshalPublicKey returns key as a PEM "PUBLIC KEY" block (PKIX).
func MarshalPublicKey(key ed25519.PublicKey) ([]byte, error) {
	der, err := x509.MarshalPKIXPublicKey(key)
	if err != nil {
		return nil, err
	}
	return pem.EncodeToMemory(&pem.Block{Type: "PUBLIC KEY", Bytes: der}), nil
}

// ParsePrivateKey reads an Ed25519 private key from a PEM "PRIVATE KEY"
// block (PKCS #8), as MarshalPrivateKey writes it.
func ParsePrivateKey(b []byte) (ed25519.PrivateKey, error) {
	blk, _ := pem.Decode(b)
	if blk == nil || blk.Type != "PRIVATE KEY" {
		return nil, fmt.Errorf("mim: not a PEM PRIVATE KEY block")
	}
	k, err := x509.ParsePKCS8PrivateKey(blk.Bytes)
	if err != nil {
		return nil, fmt.Errorf("mim: private key: %w", err)
	}
	ek, ok := k.(ed25519.PrivateKey)
	if !ok {
		return nil, fmt.Errorf("mim: a %T private key, want Ed25519", k)
	}
	return ek, nil
}

// ParsePublicKeys reads the Ed25519 public keys in b: PEM "PUBLIC KEY"
// blocks (PKIX), as MarshalPublicKey writes them, or lines of the
// standard base64 of the raw 32-byte key. Blank lines and lines starting
// with # are skipped.
func ParsePublicKeys(b []byte) ([]ed25519.PublicKey, error) {
	var keys []ed25519.PublicKey
	for {
		blk, rest := pem.Decode(b)
		if blk == nil {
			break
		}
		if blk.Type != "PUBLIC KEY" {
			return nil, fmt.Errorf("mim: a PEM %s block, want PUBLIC KEY", blk.Type)
		}
		k, err := x509.ParsePKIXPublicKey(blk.Bytes)
		if err != nil {
			return nil, fmt.Errorf("mim: public key: %w", err)
		}
		ek, ok := k.(ed25519.PublicKey)
		if !ok {
			return nil, fmt.Errorf("mim: a %T public key, want Ed25519", k)
		}
		keys = append(keys, ek)
		b = rest
	}
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		raw, err := base64.StdEncoding.DecodeString(line)
		if err != nil || len(raw) != ed25519.PublicKeySize {
			return nil, fmt.Errorf("mim: %q is neither a PEM public key nor the base64 of a 32-byte Ed25519 key", line)
		}
		keys = append(keys, ed25519.PublicKey(raw))
	}
	return keys, nil
}
