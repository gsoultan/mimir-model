// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

package mim

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"testing"
)

// dequantizeDigests holds, for every dtype, the SHA-256 of what Dequantize
// makes of 4096 blocks of pseudo-random bytes, with every NaN written as
// 0x7FC00000 (the bits of a NaN that arithmetic produced differ between
// CPUs). The Rust crate's tests (rust/tests/quant.rs) hold the same table,
// so the two decoders are checked against each other on far more input
// than the golden vectors cover.
var dequantizeDigests = map[DType]string{
	F32:     "16e01c74299ac063123cee6bf4db492c9e9bb153a044381cc166a65505f1bb13",
	F16:     "29030b504959395dc3ad1dc84aff6879a4e4fad1db1f17f9e283cba26ce954c7",
	BF16:    "d6a269d02d01e7d7f83a706a6a7aa8f01c5c9deb4cbb9a33611bae264464abd5",
	F64:     "03b73dff45c7d367cd3636877ca542dff1c0868062fdbdfd5fca7eadee355e42",
	I8:      "a56e450d921ad51de3e13c75b45f10e4501a7f8f1b0d38e4d220db4dcb3f513f",
	U8:      "569b6fbbce7590819859aff26cbf55ec5fdf43e15f00d915a8bdaf66b70b841b",
	I16:     "e1fc9714226dde805a76e71b81d09dc74ef609f32c5ded3e483423779768b986",
	U16:     "18568d2f839fc8e2ed62b2a60db2963cbc2c6e0138a27dad5175998a11cecd9c",
	I32:     "309aa0ef26000e88130c8c4a1beb3a9e78d1ee2bf0104c97e3ef3b677d39e80d",
	U32:     "4bc34fa99b846469bd93b2bb1c4d162fe3c0255d8eb4cebabb5c73d895b8349d",
	I64:     "bd2ba0ad0c53867272894e54590b4785e72322c7665330d0544bad871fab8b11",
	U64:     "2eb987e6554736556b96be6fb5fbc1330dafc980fc37048fe3b0bbc4bbaf4ffd",
	Bool:    "198e0c10af6596772f89f2aade38b15dfcc7d9a0f947019a95484f97c1bfcdfb",
	F8E4M3:  "61c5ec82dcb1e0531d4f23ed26be6d076375a6716965216f6777cda6444a8a53",
	F8E5M2:  "529bbfaf5aab785e1f4248fc032cb380bbae68c670fef4543280145fd8fb1ca7",
	Q8_0:    "5c654420b9b46e70b3dbc825a64090cc7610cf3918710a0b550c84a2a3ae38b8",
	Q4_0:    "84f5d169daa839ab77b4affee457ce0853f8f3d9f1527e7b7e83a0ad52adb689",
	Q4_K:    "d72da750760b7a3531f23f97b711037c1ee5812d4b3dd18e8d5bb742ceae010b",
	Q6_K:    "b7e879850955b1e1b177f23745ae47acdb2f6906bcb7378e96f627a9b5fa674c",
	MXFP4:   "826ccd6b598eb955696636e190faf5e91a48f2e038a450dd1b1f2fa156f1d794",
	Affine4: "a1b0784a344612095c3dd573d436fd058af08218054268174671a5c0bc59282c",
}

// digestInput is the input of dequantizeDigests for one dtype: xorshift64
// seeded with the dtype id, one byte per step.
func digestInput(dt DType) []byte {
	x := uint64(dt) + 0x9E3779B97F4A7C15
	b := make([]byte, 4096*dt.BlockBytes())
	for i := range b {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		b[i] = byte(x)
	}
	return b
}

func TestDequantizeDigests(t *testing.T) {
	for dt, want := range dequantizeDigests {
		src := digestInput(dt)
		dst := make([]float32, 4096*dt.BlockElems())
		if err := Dequantize(dt, src, dst); err != nil {
			t.Fatal(err)
		}
		out := make([]byte, 4*len(dst))
		for i, v := range dst {
			bits := math.Float32bits(v)
			if v != v {
				bits = 0x7FC00000
			}
			binary.LittleEndian.PutUint32(out[4*i:], bits)
		}
		sum := sha256.Sum256(out)
		if got := hex.EncodeToString(sum[:]); got != want {
			t.Errorf("%s: digest %s, want %s", dt, got, want)
		}
	}
}

// BenchmarkDequantizeAll decodes 2^22 elements of every block dtype and of
// f16, from the bytes of digestInput repeated. rust/benches/quant.rs times
// the same work; run this one with -cpu 1 for the single-thread figures.
func BenchmarkDequantizeAll(b *testing.B) {
	const n = 1 << 22
	for _, dt := range []DType{F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K, MXFP4, Affine4} {
		unit := digestInput(dt)
		src := make([]byte, n/dt.BlockElems()*dt.BlockBytes())
		for i := 0; i < len(src); i += len(unit) {
			copy(src[i:], unit)
		}
		dst := make([]float32, n)
		b.Run(dt.String(), func(b *testing.B) {
			b.SetBytes(4 * n)
			for range b.N {
				if err := Dequantize(dt, src, dst); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
