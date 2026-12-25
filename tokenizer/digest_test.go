// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

package tokenizer_test

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/importer"
	"github.com/gsoultan/mimir-model/tokenizer"
)

type rng uint64

func (r *rng) next(n int) int {
	*r ^= *r << 13
	*r ^= *r >> 7
	*r ^= *r << 17
	return int(uint64(*r) >> 20 % uint64(n))
}

// digestVocabs makes the tokenizers of testdata/tokenizer: those of the
// GGUF models of testdata, and vocabularies made at random, where many
// merges compete, tie or lead to strings that are no token.
func digestVocabs(t *testing.T) map[string]mim.Metadata {
	all := map[string]mim.Metadata{}
	ggufs, err := filepath.Glob(filepath.Join("..", "testdata", "*", "*.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range ggufs {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		src, err := importer.ParseGGUF(b)
		if err != nil {
			t.Fatal(err)
		}
		md := mim.Metadata{}
		for k, v := range src.Metadata {
			if strings.HasPrefix(k, "tokenizer.ggml.") {
				md[k] = v
			}
		}
		if _, err := tokenizer.New(md); err != nil {
			t.Logf("%s: %v", path, err)
			continue
		}
		all[filepath.Base(filepath.Dir(path))] = md
	}
	r := rng(0x9e3779b97f4a7c15)
	const mark = "\u2581"
	for i, name := range []string{"spm-words", "spm-inner-marks"} {
		tokens := []string{"<unk>", "<s>", "</s>", "<0x41>", "<0x62>", mark, "a", "b", "c", "é", "日"}
		types := []int64{2, 3, 3, 6, 6, 1, 1, 1, 1, 4, 1}
		scores := make([]float64, len(tokens))
		for len(tokens) < 400 {
			s := tokens[5+r.next(len(tokens)-5)] + tokens[5+r.next(min(len(tokens)-5, 40))]
			if len(s) > 24 || i == 0 && strings.Contains(strings.TrimLeft(s, mark), mark) {
				continue
			}
			tokens = append(tokens, s)
			types = append(types, 1)
			scores = append(scores, -float64(r.next(30)))
		}
		all[name] = mim.Metadata{
			"tokenizer.ggml.model":            "llama",
			"tokenizer.ggml.tokens":           tokens,
			"tokenizer.ggml.token_type":       types,
			"tokenizer.ggml.scores":           scores,
			"tokenizer.ggml.add_space_prefix": i == 0,
		}
	}
	for _, pre := range []string{"llama-bpe", "smaug-bpe", "qwen2"} {
		// Ġ and Ċ stand for the space and the line end. "d" is no token,
		// nor are some of the merged strings.
		pieces := strings.Split("a b c Ġ Ċ d ' s 1 2 Ã © . é", " ")
		tokens := append([]string{"<|begin|>", "<|end|>"}, strings.Split("a b c Ġ Ċ ' s 1 2 Ã © .", " ")...)
		types := make([]int64, len(tokens))
		for i := range types {
			types[i] = 1
		}
		types[0], types[1] = 3, 3
		var merges []string
		for len(merges) < 500 {
			l, m := pieces[r.next(len(pieces))], pieces[r.next(min(len(pieces), 40))]
			if len(l)+len(m) > 16 {
				continue
			}
			merges = append(merges, l+" "+m)
			pieces = append(pieces, l+m)
			if r.next(8) != 0 {
				tokens = append(tokens, l+m)
				types = append(types, int64(1+r.next(40)/39*3))
			}
		}
		all["bpe-"+pre] = mim.Metadata{
			"tokenizer.ggml.model":        "gpt2",
			"tokenizer.ggml.pre":          pre,
			"tokenizer.ggml.tokens":       tokens,
			"tokenizer.ggml.token_type":   types,
			"tokenizer.ggml.merges":       merges,
			"tokenizer.ggml.bos_token_id": int64(0),
			"tokenizer.ggml.eos_token_id": int64(1),
		}
	}
	return all
}

// digestBlocks are ranges, without their ends, in which Unicode 15 has every
// character assigned. Later versions, which newer Go releases come with,
// class these the same, but give classes to what was unassigned.
var digestBlocks = [...][2]rune{
	{0x80, 0x378},
	{0x3a3, 0x530},
	{0x600, 0x70e},
	{0x898, 0x984},
	{0x1000, 0x10c6},
	{0x2000, 0x2065},
	{0x2100, 0x218c},
	{0x2460, 0x2b74},
	{0x3041, 0x3097},
	{0x3220, 0xa48d},
	{0xac00, 0xd7a4},
	{0xe000, 0xfa6e},
	{0xff01, 0xffbf},
	{0x10137, 0x1018f},
	{0x1d7ce, 0x1da8c},
	{0x1f300, 0x1f6d8},
}

// digestText makes a text of n pieces: words of the vocabulary, letters of
// the small ones, printable ASCII, white space and characters of all kinds.
func digestText(r *rng, tok tokenizer.Tokenizer, n int) string {
	var b strings.Builder
	spaces := []string{" ", "  ", "\n", "\r\n", "\t", "\u00a0", "\u3000", "\u2581", " \n ", "'s", "'LL", "'Ve"}
	for range n {
		switch r.next(8) {
		case 0, 1:
			b.WriteString(strings.ToValidUTF8(string(tok.Piece(int32(r.next(tok.VocabSize())))), "?"))
		case 2, 3:
			b.WriteByte("abcd12's. A"[r.next(11)])
		case 4:
			b.WriteByte(byte(' ' + r.next(95)))
		case 5:
			b.WriteString(spaces[r.next(len(spaces))])
		case 6, 7:
			block := digestBlocks[r.next(len(digestBlocks))]
			b.WriteRune(block[0] + rune(r.next(int(block[1]-block[0]))))
		}
	}
	return b.String()
}

// TestTokenizerDigests tokenizes random texts with the tokenizers of
// testdata/tokenizer. digests.txt has a line for each, "name digest", of
// the ids and of the text they decode to; rust/tests/tokenizer.rs makes the
// same texts and checks the same digests. MIM_UPDATE=1 writes the files.
func TestTokenizerDigests(t *testing.T) {
	dir := filepath.Join("..", "testdata", "tokenizer")
	if os.Getenv("MIM_UPDATE") != "" {
		var list strings.Builder
		for name, md := range digestVocabs(t) {
			b, err := md.Encode()
			if err != nil {
				t.Fatal(err)
			}
			w := mim.NewWriter()
			if err := w.AddSection(mim.SectionMetadata, false, b); err != nil {
				t.Fatal(err)
			}
			if err := os.MkdirAll(dir, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := w.WriteFile(filepath.Join(dir, name+".mim")); err != nil {
				t.Fatal(err)
			}
		}
		files, _ := filepath.Glob(filepath.Join(dir, "*.mim"))
		for _, path := range files {
			name := strings.TrimSuffix(filepath.Base(path), ".mim")
			list.WriteString(name + " " + tokenizerDigest(t, path) + "\n")
		}
		if err := os.WriteFile(filepath.Join(dir, "digests.txt"), []byte(list.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	text, err := os.ReadFile(filepath.Join(dir, "digests.txt"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Fields(string(text))
	if len(lines) < 20 {
		t.Fatalf("only %d digests", len(lines)/2)
	}
	for i := 0; i+1 < len(lines); i += 2 {
		if got := tokenizerDigest(t, filepath.Join(dir, lines[i]+".mim")); got != lines[i+1] {
			t.Errorf("%s: digest %s, want %s", lines[i], got, lines[i+1])
		}
	}
}

func tokenizerDigest(t *testing.T, path string) string {
	t.Helper()
	f, err := mim.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	md, err := f.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.New(md)
	if err != nil {
		t.Fatal(err)
	}
	h := sha256.New()
	r := rng(0x2545f4914f6cdd1d)
	for i := range 1000 {
		n := 1 + r.next(40)
		if i%100 == 99 {
			n = 3000
		}
		s := digestText(&r, tok, n)
		if i%100 == 98 {
			// One long word.
			s = strings.Repeat(strings.Join(strings.Fields(s), ""), 20)
		}
		ids := tok.Encode(s, i%2 == 0)
		var b []byte
		for _, id := range ids {
			b = binary.LittleEndian.AppendUint32(b, uint32(id))
		}
		b = binary.LittleEndian.AppendUint32(b, uint32(len(ids)))
		h.Write(append(b, tok.Decode(ids)...))
	}
	return hex.EncodeToString(h.Sum(nil)[:8])
}

// BenchmarkTokenize encodes the prose of spec/container.md and decodes it
// again; the Rust side is rust/benches/tokenizer.rs.
func BenchmarkTokenize(b *testing.B) {
	text, err := os.ReadFile(filepath.Join("..", "spec", "container.md"))
	if err != nil {
		b.Fatal(err)
	}
	for _, name := range []string{"llama", "qwen2"} {
		f, err := mim.Open(filepath.Join("..", "testdata", "tokenizer", name+".mim"))
		if err != nil {
			b.Fatal(err)
		}
		md, err := f.Metadata()
		if err != nil {
			b.Fatal(err)
		}
		tok, err := tokenizer.New(md)
		if err != nil {
			b.Fatal(err)
		}
		ids := tok.Encode(string(text), true)
		b.Run(name+"/encode", func(b *testing.B) {
			b.SetBytes(int64(len(text)))
			b.ReportAllocs()
			for range b.N {
				tok.Encode(string(text), true)
			}
		})
		b.Run(name+"/decode", func(b *testing.B) {
			b.SetBytes(int64(len(text)))
			b.ReportAllocs()
			for range b.N {
				tok.Decode(ids)
			}
		})
		f.Close()
	}
}
