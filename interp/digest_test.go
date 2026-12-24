// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

package interp

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/ref"
)

type digestRand uint64

func (r *digestRand) next() uint64 {
	*r ^= *r << 13
	*r ^= *r >> 7
	*r ^= *r << 17
	return uint64(*r)
}

// digestOperand makes the operand spec describes, dtype:shape or
// dtype:shape@n: floats in [-4, 4), other integers of any value.
func digestOperand(t *testing.T, r *digestRand, spec string) *ref.Tensor {
	t.Helper()
	dt, shape := digestType(t, spec)
	n := ref.NumElems(shape)
	if dt.IsBlock() {
		src := make([]float32, n)
		for i := range src {
			src[i] = float32((float64(r.next()>>44) - 1<<19) / (1 << 17))
		}
		x, err := ref.New(dt, shape)
		if err != nil {
			t.Fatal(err)
		}
		if err := mim.Quantize(dt, src, x.Data); err != nil {
			t.Fatal(err)
		}
		return x
	}
	x, err := ref.New(dt, shape)
	if err != nil {
		t.Fatal(err)
	}
	_, below, bounded := strings.Cut(spec, "@")
	limit, _ := strconv.ParseUint(below, 10, 64)
	for i := range n {
		v := r.next()
		switch {
		case dt == mim.Bool:
			v >>= 63
		case bounded:
			v = v >> 32 % limit
		case ref.IsFloat(dt):
			v = ref.RoundFloat(dt, (float64(v>>44)-1<<19)/(1<<17), false)
		}
		x.SetBits(i, v)
	}
	return x
}

func digestType(t *testing.T, spec string) (mim.DType, []int) {
	t.Helper()
	spec, _, _ = strings.Cut(spec, "@")
	name, dims, _ := strings.Cut(spec, ":")
	var dt mim.DType
	for d := mim.DType(1); d < 128; d++ {
		if d.String() == name {
			dt = d
		}
	}
	if dt == 0 {
		t.Fatalf("dtype %q", name)
	}
	return dt, digestInts(t, dims)
}

func digestInts(t *testing.T, s string) []int {
	t.Helper()
	var v []int
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		v = append(v, n)
	}
	return v
}

func digestAttrs(t *testing.T, spec string) []mim.Attr {
	t.Helper()
	var list []mim.Attr
	for _, f := range strings.Fields(spec) {
		key, v, _ := strings.Cut(f, "=")
		kind, v, _ := strings.Cut(v, ":")
		switch kind {
		case "i":
			list = append(list, iAttr(key, int64(digestInts(t, v)[0])))
		case "f":
			x, err := strconv.ParseFloat(v, 64)
			if err != nil {
				t.Fatal(err)
			}
			list = append(list, fAttr(key, x))
		case "s":
			list = append(list, sAttr(key, v))
		case "l":
			list = append(list, mim.Attr{Key: key, Type: mim.AttrInts, Ints: ints(digestInts(t, v))})
		default:
			t.Fatalf("attribute %q", f)
		}
	}
	return list
}

func digest(t *ref.Tensor) string {
	h := sha256.New()
	var b [8]byte
	for i := range t.NumElems() {
		v := t.Bits(i)
		if ref.IsFloat(t.DType) && math.IsNaN(ref.DecodeFloat(t.DType, v)) {
			v = math.MaxUint64
		}
		binary.LittleEndian.PutUint64(b[:], v)
		h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil)[:8])
}

// TestCompositeDigests runs every line of testdata/composites.txt on the
// canonical bodies, whose results the Rust crate reproduces bit for bit.
func TestCompositeDigests(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		// Elsewhere Go fuses multiplications and additions, which changes
		// the last bits of the transcendental functions.
		t.Skip("the digests are of amd64")
	}
	path := filepath.Join("..", "testdata", "composites.txt")
	text, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	update := os.Getenv("MIM_UPDATE") != ""
	lines := strings.Split(strings.ReplaceAll(string(text), "\r\n", "\n"), "\n")
	r := digestRand(0x9e3779b97f4a7c15)
	for li, line := range lines {
		if line == "" || line[0] == '#' {
			continue
		}
		f := strings.Split(line, "|")
		for i := range f {
			f[i] = strings.TrimSpace(f[i])
		}
		var in []*ref.Tensor
		for _, s := range strings.Fields(f[2]) {
			in = append(in, digestOperand(t, &r, s))
		}
		var dts []mim.DType
		var shapes [][]int
		for _, s := range strings.Fields(f[3]) {
			dt, shape := digestType(t, s)
			dts, shapes = append(dts, dt), append(shapes, shape)
		}
		out, err := stdlib[f[0]](digestAttrs(t, f[1]), in, dts, shapes)
		if err != nil {
			t.Errorf("line %d: %s: %v", li+1, line, err)
			continue
		}
		var got []string
		for i, o := range out {
			if o.DType != dts[i] || !sameInts(o.Shape, shapes[i]) {
				t.Errorf("line %d: %s: output is %s%v", li+1, line, o.DType, o.Shape)
			}
			got = append(got, digest(o))
		}
		want := strings.Join(got, " ")
		if update {
			lines[li] = strings.Join(append(f[:4], want), " | ")
		} else if len(f) < 5 || f[4] != want {
			t.Errorf("line %d: %s: digests %s", li+1, line, want)
		}
	}
	if update {
		if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
