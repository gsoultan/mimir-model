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
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"
)

func signedSample(t *testing.T) ([]byte, ed25519.PublicKey, ed25519.PrivateKey) {
	t.Helper()
	pub, priv, err := GenerateSigningKey()
	must(t, err)
	w := sampleWriter(t)
	md, err := Metadata{"general.name": "sample"}.Encode()
	must(t, err)
	must(t, w.AddSection(SectionMetadata, false, md))
	must(t, w.Sign(priv, "tests"))
	return encode(t, w), pub, priv
}

func TestSignAndVerify(t *testing.T) {
	b, pub, _ := signedSample(t)
	f, err := Parse(b)
	must(t, err)
	if f.Preamble().Minor != FormatMinorSigned {
		t.Errorf("minor %d, want %d", f.Preamble().Minor, FormatMinorSigned)
	}
	must(t, f.VerifyHashes())
	sig, err := f.VerifySignature()
	must(t, err)
	if sig.Signer != "tests" || !sig.PublicKey.Equal(pub) || sig.Time.IsZero() {
		t.Errorf("signature %+v", sig)
	}
	if _, err := f.VerifySignature(pub); err != nil {
		t.Errorf("trusted key: %v", err)
	}
	other, _, _ := GenerateSigningKey()
	if _, err := f.VerifySignature(other); CodeOf(err) != CodeUntrustedSignature {
		t.Errorf("untrusted key: %v", err)
	}
}

func TestUnsigned(t *testing.T) {
	f, err := Parse(encode(t, sampleWriter(t)))
	must(t, err)
	if f.Preamble().Minor != FormatMinor {
		t.Errorf("an unsigned file has minor %d, want %d", f.Preamble().Minor, FormatMinor)
	}
	if _, err := f.VerifySignature(); CodeOf(err) != CodeUnsigned {
		t.Errorf("got %v, want %s", err, CodeUnsigned)
	}
}

// Every byte the signature covers is checked: a change to the weights, the
// metadata or the tensor table breaks it, even with the stored hashes
// rewritten to match.
func TestSignatureDetectsChanges(t *testing.T) {
	b, _, _ := signedSample(t)
	f, err := Parse(b)
	must(t, err)
	md, _ := f.Section(SectionMetadata)
	for _, c := range []struct {
		name string
		edit func(b []byte, f *File)
	}{
		{"weights", func(b []byte, f *File) { b[f.Preamble().DataOffset+f.Preamble().DataLength-1] ^= 1 }},
		{"metadata", func(b []byte, f *File) { b[md.Offset+md.Length-1] ^= 1 }},
		{"tensor shape", func(b []byte, f *File) {
			// Swap the shape of layer.1.w from [2, 3] to [3, 2].
			r := f.tensorRow(indexOf(f, "layer.1.w"))
			le.PutUint64(r[16:], 3)
			le.PutUint64(r[24:], 2)
		}},
		{"tensor dtype", func(b []byte, f *File) {
			r := f.tensorRow(indexOf(f, "scalar"))
			le.PutUint32(r[8:], uint32(U32))
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			bb := bytes.Clone(b)
			g, err := Parse(bb)
			must(t, err)
			c.edit(bb, g)
			rehash(bb, g)
			g, err = Parse(bb)
			must(t, err)
			must(t, g.VerifyHashes())
			if _, err := g.VerifySignature(); CodeOf(err) != CodeBadSignature {
				t.Errorf("got %v, want %s", err, CodeBadSignature)
			}
		})
	}
}

func indexOf(f *File, name string) int {
	for i := 0; i < f.NumTensors(); i++ {
		if f.TensorAt(i).Name == name {
			return i
		}
	}
	panic(name)
}

// rehash rewrites the stored section hashes of b to match its bytes, as an
// attacker who edits a file would.
func rehash(b []byte, f *File) {
	secs := b[f.Preamble().IndexOffset+IndexHeaderSize:]
	for i, s := range f.Sections() {
		h := sha256Sum(b[s.Offset : s.Offset+s.Length])
		copy(secs[i*SectionEntrySize+32:], h[:])
	}
}

// A file re-signed by someone else is refused when only the first signer
// is trusted, and the signature cannot be moved to another file.
func TestResignAndTransplant(t *testing.T) {
	b, pub, _ := signedSample(t)
	f, err := Parse(b)
	must(t, err)
	_, mallory, _ := GenerateSigningKey()
	w, err := NewWriterFrom(f)
	must(t, err)
	must(t, w.Sign(mallory, "tests"))
	g, err := Parse(encode(t, w))
	must(t, err)
	if _, err := g.VerifySignature(); err != nil {
		t.Errorf("re-signed: %v", err)
	}
	if _, err := g.VerifySignature(pub); CodeOf(err) != CodeUntrustedSignature {
		t.Errorf("re-signed by another key: got %v", err)
	}

	// The same signature section on a different file.
	sig, _ := f.Section(SectionSignature)
	other := sampleWriter(t)
	must(t, other.AddTensor("extra", F32, []uint64{1}, f32bytes(1)))
	other.sections = append(other.sections, wsection{SectionSignature, 0, f.SectionBytes(sig)})
	h, err := Parse(encode(t, other))
	must(t, err)
	if _, err := h.VerifySignature(pub); CodeOf(err) != CodeBadSignature {
		t.Errorf("transplanted signature: got %v", err)
	}
}

// NewWriterFrom keeps every tensor at its offset, so re-signing changes
// nothing the signature covers but the signature itself.
func TestNewWriterFromKeepsLayout(t *testing.T) {
	b := encode(t, sampleWriter(t))
	f, err := Parse(b)
	must(t, err)
	w, err := NewWriterFrom(f)
	must(t, err)
	b2 := encode(t, w)
	if !bytes.Equal(b, b2) {
		t.Fatal("an unsigned copy differs from the original")
	}
	_, priv, _ := GenerateSigningKey()
	must(t, w.Sign(priv, ""))
	g, err := Parse(encode(t, w))
	must(t, err)
	for i := 0; i < f.NumTensors(); i++ {
		a, c := f.TensorAt(i), g.TensorAt(i)
		if a.Offset != c.Offset || !bytes.Equal(f.TensorData(a), g.TensorData(c)) {
			t.Errorf("tensor %s moved or changed", a.Name)
		}
	}
	sig, err := g.VerifySignature()
	must(t, err)
	if sig.Signer != "" {
		t.Errorf("signer %q", sig.Signer)
	}
}

func TestSignFileAndKeys(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "m.mim")
	must(t, sampleWriter(t).WriteFile(in))
	pub, priv, err := GenerateSigningKey()
	must(t, err)
	pemPriv, err := MarshalPrivateKey(priv)
	must(t, err)
	pemPub, err := MarshalPublicKey(pub)
	must(t, err)
	priv2, err := ParsePrivateKey(pemPriv)
	must(t, err)
	must(t, SignFile(in, in, priv2, "me"))
	keys, err := ParsePublicKeys(append(append([]byte("# trusted\n"), pemPub...), "\n"+b64(pub)+"\n"...))
	must(t, err)
	if len(keys) != 2 || !keys[0].Equal(pub) || !keys[1].Equal(pub) {
		t.Fatalf("keys %v", keys)
	}
	f, err := Open(in)
	must(t, err)
	defer f.Close()
	if _, err := f.VerifySignature(keys...); err != nil {
		t.Error(err)
	}
	if _, err := ParsePublicKeys([]byte("not a key")); err == nil {
		t.Error("garbage parsed as a key")
	}
	if _, err := os.Stat(in); err != nil {
		t.Error(err)
	}
}

func TestBadSignatureSection(t *testing.T) {
	w := sampleWriter(t)
	junk, err := Metadata{"signature.algorithm": "rsa"}.Encode()
	must(t, err)
	w.sections = append(w.sections, wsection{SectionSignature, 0, junk})
	f, err := Parse(encode(t, w))
	must(t, err)
	if _, err := f.VerifySignature(); CodeOf(err) != CodeBadSignature {
		t.Errorf("got %v", err)
	}
	if err := w.AddSection(SectionSignature, false, junk); CodeOf(err) != CodeDuplicate {
		t.Errorf("AddSection(signature): %v", err)
	}
}

func sha256Sum(b []byte) [32]byte { return sha256.Sum256(b) }

func b64(k ed25519.PublicKey) string { return base64.StdEncoding.EncodeToString(k) }

// TestSignedMessage pins the message that testdata/signed.mim's signature is
// of; rust/tests/sign.rs checks that it reads the same one.
func TestSignedMessage(t *testing.T) {
	f, err := Open(filepath.Join("testdata", "signed.mim"))
	must(t, err)
	defer f.Close()
	sig, err := f.VerifySignature()
	must(t, err)
	digest, err := f.manifest()
	must(t, err)
	got := sha256Sum(signedMessage(digest, sig.Signer, sig.Time))
	want := "0a16e2404f9ad0dfa7d662da7e31618ea9cd8d7e5a44860132a33b12bbfff6d4"
	if hex.EncodeToString(got[:]) != want {
		t.Errorf("message digest %x, want %s", got, want)
	}
}
