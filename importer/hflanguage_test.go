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

package importer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"testing"
	"unicode/utf8"

	mim "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/interp"
	"github.com/gsoultan/mimir-model/ref"
	"github.com/gsoultan/mimir-model/tokenizer"
)

// hfFromGGUF writes a GGUF fixture of arch the way Transformers holds the
// same model: its tensors under their Hugging Face names and layout
// (Llama's query and key rows in rotate-half order, Gemma's norms as
// w - 1), config.json, tokenizer.json and tokenizer_config.json. It undoes
// what llama.cpp's converter does, written from the converter's own
// description, so importing the result must give the GGUF file back.
func hfFromGGUF(t *testing.T, g *Source) (*Source, HFFiles) {
	t.Helper()
	md := g.Metadata
	arch := md["general.architecture"].(string)
	num := func(k string) any { return md[arch+"."+k] }
	gemma := arch == "gemma2" || arch == "gemma3"
	tokens := md["tokenizer.ggml.tokens"].([]string)
	cfg := map[string]any{
		"model_type":              map[string]string{"gemma3": "gemma3_text"}[arch],
		"hidden_size":             num("embedding_length"),
		"num_attention_heads":     num("attention.head_count"),
		"num_key_value_heads":     num("attention.head_count_kv"),
		"num_hidden_layers":       num("block_count"),
		"intermediate_size":       num("feed_forward_length"),
		"max_position_embeddings": num("context_length"),
		"vocab_size":              len(tokens),
		"rms_norm_eps":            num("attention.layer_norm_rms_epsilon"),
		"rope_theta":              num("rope.freq_base"),
		"_name_or_path":           md["general.name"],
	}
	if cfg["model_type"] == "" {
		cfg["model_type"] = arch
	}
	if v := num("attention.key_length"); v != nil {
		cfg["head_dim"] = v
	}
	if gemma {
		cfg["hidden_activation"] = "gelu_pytorch_tanh"
		cfg["sliding_window"] = num("attention.sliding_window")
		for _, k := range []string{"attn_logit_softcapping", "final_logit_softcapping"} {
			if v := num(k); v != nil {
				cfg[k] = v
			}
		}
	}
	if arch == "gemma3" {
		cfg["rope_scaling"] = map[string]any{"rope_type": "linear", "factor": num("rope.scaling.factor")}
		cfg["rope_local_base_freq"] = 10000
	}
	byName := map[string]Tensor{}
	for _, tt := range g.Tensors {
		byName[tt.Name] = tt
	}
	if arch == "phi3" {
		e, h := mi(num("embedding_length")), mi(num("attention.head_count"))
		cfg["partial_rotary_factor"] = float64(mi(num("rope.dimension_count"))) / float64(e/h)
		cfg["original_max_position_embeddings"] = num("rope.scaling.original_context_length")
		factors := func(name string) []float64 {
			d := byName[name].Data
			f := make([]float64, len(d)/4)
			for i := range f {
				f[i] = float64(math.Float32frombits(le32(d[4*i:])))
			}
			return f
		}
		cfg["rope_scaling"] = map[string]any{"type": "longrope", "short_factor": factors("rope_factors_short.weight"),
			"long_factor": factors("rope_factors_long.weight"), "attention_factor": num("rope.scaling.attn_factor")}
	}

	hf := &Source{Format: "safetensors", Metadata: mim.Metadata{}}
	for _, tt := range g.Tensors {
		name := tt.Name
		switch {
		case name == "token_embd.weight":
			name = "model.embed_tokens.weight"
		case name == "output_norm.weight":
			name = "model.norm.weight"
			if gemma {
				tt.Data = minusOne(tt.Data)
			}
		case name == "output.weight":
			name = "lm_head.weight"
		case strings.HasPrefix(name, "rope_factors_"):
			continue
		default:
			var l int
			var rest string
			if _, err := fmt.Sscanf(name, "blk.%d.%s", &l, &rest); err != nil {
				t.Fatalf("tensor %q", name)
			}
			hfRest := map[string]string{
				"attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
				"attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
				"attn_v.weight": "self_attn.v_proj.weight", "attn_q.bias": "self_attn.q_proj.bias",
				"attn_k.bias": "self_attn.k_proj.bias", "attn_v.bias": "self_attn.v_proj.bias",
				"attn_output.weight": "self_attn.o_proj.weight", "attn_qkv.weight": "self_attn.qkv_proj.weight",
				"attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
				"ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
				"ffn_down.weight": "mlp.down_proj.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
				"post_ffw_norm.weight": "post_feedforward_layernorm.weight",
			}[rest]
			if gemma && rest == "ffn_norm.weight" {
				hfRest = "pre_feedforward_layernorm.weight"
			}
			if arch == "phi3" && rest == "ffn_up.weight" {
				hfRest = "mlp.gate_up_proj.weight"
			}
			if hfRest == "" {
				t.Fatalf("tensor %q has no Hugging Face name", name)
			}
			if arch == "llama" && (rest == "attn_q.weight" || rest == "attn_k.weight") {
				n := mi(num("attention.head_count"))
				if rest == "attn_k.weight" {
					n = mi(num("attention.head_count_kv"))
				}
				tt.Data = rotateHalfRows(t, tt, int(n))
			}
			if gemma && strings.HasSuffix(rest, "norm.weight") {
				tt.Data = minusOne(tt.Data)
			}
			name = fmt.Sprintf("model.layers.%d.%s", l, hfRest)
		}
		tt.Name = name
		hf.Tensors = append(hf.Tensors, tt)
	}

	tc := map[string]any{
		"add_bos_token": md["tokenizer.ggml.add_bos_token"],
		"bos_token":     tokens[mi(md["tokenizer.ggml.bos_token_id"])],
		"eos_token":     map[string]any{"content": tokens[mi(md["tokenizer.ggml.eos_token_id"])]},
		"chat_template": "{{ messages }}",
	}
	tj := map[string]any{}
	types := md["tokenizer.ggml.token_type"].([]int64)
	var added []map[string]any
	vocab := map[string]int{}
	for i, s := range tokens {
		if types[i] == tokenControl {
			added = append(added, map[string]any{"id": i, "content": s, "special": true})
			continue
		}
		vocab[s] = i
	}
	tj["added_tokens"] = added
	if md["tokenizer.ggml.model"] == "gpt2" {
		tj["model"] = map[string]any{"type": "BPE", "vocab": vocab, "merges": md["tokenizer.ggml.merges"]}
		tj["pre_tokenizer"] = map[string]any{"type": "ByteLevel"}
	} else {
		// The merges of a SentencePiece BPE model, as Transformers'
		// SentencePieceExtractor makes them: every split of a piece into
		// two pieces, ordered by the score of the piece they make.
		scores := md["tokenizer.ggml.scores"].([]float64)
		type merge struct {
			a, b  string
			score float64
			id    int
		}
		var merges []merge
		for id, s := range tokens {
			if types[id] != 1 || utf8.RuneCountInString(s) < 2 {
				continue
			}
			for i := range s {
				if i == 0 {
					continue
				}
				if _, ok := vocab[s[:i]]; !ok {
					continue
				}
				if _, ok := vocab[s[i:]]; !ok {
					continue
				}
				merges = append(merges, merge{s[:i], s[i:], scores[id], id})
			}
		}
		sort.SliceStable(merges, func(i, j int) bool {
			if merges[i].score != merges[j].score {
				return merges[i].score > merges[j].score
			}
			return merges[i].id < merges[j].id
		})
		ms := make([][]string, len(merges))
		for i, m := range merges {
			ms[i] = []string{m.a, m.b}
		}
		unk := tokens[mi(md["tokenizer.ggml.unknown_token_id"])]
		tj["model"] = map[string]any{"type": "BPE", "vocab": vocab, "merges": ms, "byte_fallback": true, "unk_token": unk}
		if md["tokenizer.ggml.add_space_prefix"] == true {
			tj["normalizer"] = map[string]any{"type": "Sequence", "normalizers": []any{
				map[string]any{"type": "Prepend", "prepend": "▁"},
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"}}}
		} else {
			tj["normalizer"] = map[string]any{"type": "Replace", "pattern": map[string]any{"String": " "}, "content": "▁"}
		}
	}
	enc := func(v any) []byte {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	return hf, HFFiles{Config: enc(cfg), Tokenizer: enc(tj), TokenizerConfig: enc(tc)}
}

// rotateHalfRows is the inverse of llama.cpp's permute: within each of n
// heads of D rows, row k·D/2+j of the result is row 2j+k of t.
func rotateHalfRows(t *testing.T, tt Tensor, n int) []byte {
	row, err := mim.ByteSize(tt.DType, tt.Shape[1:])
	if err != nil {
		t.Fatal(err)
	}
	d := int(tt.Shape[0]) / n
	out := make([]byte, len(tt.Data))
	for h := 0; h < n; h++ {
		for j := 0; j < d/2; j++ {
			for k := 0; k < 2; k++ {
				src := uint64(h*d+2*j+k) * row
				dst := uint64(h*d+k*d/2+j) * row
				copy(out[dst:dst+row], tt.Data[src:src+row])
			}
		}
	}
	return out
}

// TestFromHuggingFaceLanguage imports each family's fixture as Transformers
// holds it and checks that the result is the GGUF file again: the same
// tensors, the same configuration for BuildLlama and a tokenizer that cuts
// text into the same ids.
func TestFromHuggingFaceLanguage(t *testing.T) {
	texts := []string{"Hello world", " the quick brown fox, 12345 jumps!", "naïve café über", "a\nb\tc  d", ""}
	for _, arch := range []string{"llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"} {
		t.Run(arch, func(t *testing.T) {
			g := familyFixture(t, arch)
			hf, files := hfFromGGUF(t, g)
			got, err := FromHuggingFace(hf, files)
			if err != nil {
				t.Fatal(err)
			}
			if got != arch {
				t.Fatalf("architecture %q", got)
			}
			want := map[string]Tensor{}
			for _, tt := range g.Tensors {
				want[tt.Name] = tt
			}
			if len(hf.Tensors) != len(g.Tensors) {
				t.Errorf("%d tensors, want %d", len(hf.Tensors), len(g.Tensors))
			}
			for _, tt := range hf.Tensors {
				w, ok := want[tt.Name]
				if !ok {
					t.Errorf("tensor %q is not in the GGUF file", tt.Name)
					continue
				}
				if tt.DType != w.DType || fmt.Sprint(tt.Shape) != fmt.Sprint(w.Shape) {
					t.Errorf("%s is %s%v, want %s%v", tt.Name, tt.DType, tt.Shape, w.DType, w.Shape)
					continue
				}
				if bytes.Equal(tt.Data, w.Data) {
					continue
				}
				if tt.DType == mim.F32 && strings.HasSuffix(tt.Name, "norm.weight") {
					for i := 0; i < len(tt.Data); i += 4 {
						a, b := math.Float32frombits(le32(tt.Data[i:])), math.Float32frombits(le32(w.Data[i:]))
						if math.Abs(float64(a-b)) > 1e-6 {
							t.Errorf("%s[%d] = %g, want %g", tt.Name, i/4, a, b)
							break
						}
					}
					continue
				}
				t.Errorf("%s differs from the GGUF file", tt.Name)
			}
			cg, err := LlamaConfigOf(g, 32)
			if err != nil {
				t.Fatal(err)
			}
			ch, err := LlamaConfigOf(hf, 32)
			if err != nil {
				t.Fatal(err)
			}
			if *cg != *ch {
				t.Errorf("config %+v, want %+v", *ch, *cg)
			}
			if _, err := BuildLlama(hf, LlamaOptions{Context: 32}); err != nil {
				t.Fatalf("BuildLlama: %v", err)
			}
			tg, err := tokenizer.New(g.Metadata)
			if err != nil {
				t.Fatal(err)
			}
			th, err := tokenizer.New(hf.Metadata)
			if err != nil {
				t.Fatal(err)
			}
			for _, s := range texts {
				a, b := th.Encode(s, true), tg.Encode(s, true)
				if fmt.Sprint(a) != fmt.Sprint(b) {
					t.Errorf("%q encodes as %v, want %v", s, a, b)
				}
			}
			if th.BOS() != tg.BOS() || th.EOS() != tg.EOS() {
				t.Errorf("bos, eos %d %d, want %d %d", th.BOS(), th.EOS(), tg.BOS(), tg.EOS())
			}
			if hf.Metadata["tokenizer.chat_template"] != "{{ messages }}" {
				t.Error("chat template not kept")
			}
		})
	}
}

func TestLlama3RopeFactors(t *testing.T) {
	// Llama 3.1 8B: theta 500000, 128 rotated features, factor 8.
	b := llama3RopeFactors(500000, 128, 8, 1, 4, 8192)
	f := func(i int) float32 { return math.Float32frombits(le32(b[4*i:])) }
	// The fastest pairs are left alone, the slowest divided by 8, and the
	// band between them is smoothed.
	if f(0) != 1 || f(63) != 8 {
		t.Errorf("factors %g ... %g", f(0), f(63))
	}
	for i := 1; i < 64; i++ {
		if f(i) < f(i-1) {
			t.Fatalf("factor %d = %g falls below %g", i, f(i), f(i-1))
		}
	}
}

func TestFromHuggingFaceLanguageRejects(t *testing.T) {
	g := familyFixture(t, "qwen2")
	for _, c := range []struct {
		what string
		edit func(hf *Source, f *HFFiles)
		want string
	}{
		{"a stray tensor", func(hf *Source, f *HFFiles) {
			hf.Tensors = append(hf.Tensors, Tensor{Name: "model.vision.weight", DType: mim.F32, Shape: []uint64{1}, Data: make([]byte, 4)})
		}, "model.vision.weight"},
		{"yarn scaling", func(hf *Source, f *HFFiles) {
			f.Config = bytes.Replace(f.Config, []byte(`"rope_theta"`), []byte(`"rope_scaling":{"rope_type":"yarn","factor":4},"rope_theta"`), 1)
		}, "yarn"},
		{"a WordPiece tokenizer", func(hf *Source, f *HFFiles) {
			f.Tokenizer = []byte(`{"model":{"type":"WordPiece","vocab":{}}}`)
		}, "WordPiece"},
	} {
		hf, files := hfFromGGUF(t, g)
		c.edit(hf, &files)
		if _, err := FromHuggingFace(hf, files); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want %q", c.what, err, c.want)
		}
	}
}

func mi(v any) int64 {
	switch x := v.(type) {
	case int64:
		return x
	case uint64:
		return int64(x)
	}
	panic(fmt.Sprintf("%T is not an integer", v))
}

// minusOne returns float32 data w as w - 1, a Gemma norm weight as
// Transformers holds it.
func minusOne(b []byte) []byte {
	d := make([]byte, len(b))
	for i := 0; i < len(d); i += 4 {
		putLE32(d[i:], math.Float32bits(math.Float32frombits(le32(b[i:]))-1))
	}
	return d
}

// floatSource returns g with every quantized or f32 matrix stored in dt
// (f32 or bf16), as a float checkpoint would hold the same model.
func floatSource(t *testing.T, g *Source, dt mim.DType) *Source {
	t.Helper()
	out := &Source{Format: g.Format, Metadata: g.Metadata}
	for _, tt := range g.Tensors {
		if len(tt.Shape) == 2 {
			n, _ := elements(tt)
			f := make([]float32, n)
			if err := mim.Dequantize(tt.DType, tt.Data, f); err != nil {
				t.Fatalf("%s: %v", tt.Name, err)
			}
			if dt == mim.BF16 {
				d := make([]byte, 2*n)
				for i, x := range f {
					h := mim.F32ToBF16(x)
					d[2*i], d[2*i+1] = byte(h), byte(h>>8)
				}
				tt = Tensor{Name: tt.Name, DType: mim.BF16, Shape: tt.Shape, Data: d}
			} else {
				d := make([]byte, 4*n)
				for i, x := range f {
					putLE32(d[4*i:], math.Float32bits(x))
				}
				tt = Tensor{Name: tt.Name, DType: mim.F32, Shape: tt.Shape, Data: d}
			}
		}
		out.Tensors = append(out.Tensors, tt)
	}
	return out
}

// logitsOf builds and runs s on ids and returns the last position's logits.
func logitsOf(t *testing.T, s *Source, ids []int32) []float32 {
	t.Helper()
	if _, err := BuildLlama(s, LlamaOptions{Context: 32}); err != nil {
		t.Fatal(err)
	}
	w := mim.NewWriter()
	if err := s.AddTo(w); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if _, err := w.WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	f, err := mim.Parse(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	p, err := interp.Load(f)
	if err != nil {
		t.Fatal(err)
	}
	tokens, _ := ref.New(mim.I32, []int{1, len(ids)})
	positions, _ := ref.New(mim.I64, []int{1, len(ids)})
	for i, id := range ids {
		tokens.SetBits(i, uint64(uint32(id)))
		positions.SetBits(i, uint64(i))
	}
	out, err := p.NewSession().Run(map[string]*ref.Tensor{"tokens": tokens, "positions": positions})
	if err != nil {
		t.Fatal(err)
	}
	logits := out["logits"]
	v := logits.Shape[2]
	r := make([]float32, v)
	for j := range r {
		r[j] = math.Float32frombits(uint32(logits.Bits((len(ids)-1)*v + j)))
	}
	return r
}

// TestHuggingFaceBF16Runs runs bf16 checkpoints as Transformers stores
// most models and checks their logits against the same weights in float32
// through the GGUF path: they differ only by bf16's rounding.
func TestHuggingFaceBF16Runs(t *testing.T) {
	ids := []int32{1, 17, 42, 99, 5}
	for _, arch := range []string{"llama", "gemma2", "phi3"} {
		t.Run(arch, func(t *testing.T) {
			want := logitsOf(t, floatSource(t, familyFixture(t, arch), mim.F32), ids)
			hf, files := hfFromGGUF(t, floatSource(t, familyFixture(t, arch), mim.BF16))
			if _, err := FromHuggingFace(hf, files); err != nil {
				t.Fatal(err)
			}
			got := logitsOf(t, hf, ids)
			var worst, scale float64
			for i := range want {
				worst = max(worst, math.Abs(float64(got[i]-want[i])))
				scale = max(scale, math.Abs(float64(want[i])))
			}
			t.Logf("worst %g of %g", worst, scale)
			if worst > 0.02*scale {
				t.Errorf("logits differ by up to %g, of values up to %g", worst, scale)
			}
		})
	}
}
