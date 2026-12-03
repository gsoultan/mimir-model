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
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strings"

	mim "github.com/gsoultan/mimir-model"
)

// Language models from Hugging Face safetensors.
//
// FromHuggingFace describes a Transformers checkpoint of the Llama, Qwen 2
// and 3, Gemma 2 and 3 or Phi 3 families the way llama.cpp's converter
// writes it as GGUF, so that BuildLlama builds the same graph for it as for
// the GGUF file: tensors renamed to GGUF's names, Llama's query and key
// rows put in the order of its interleaved rotation, Gemma's norm weights
// stored as 1 + w in float32, Llama 3.1's and Phi 3's rope factors as
// tensors, the hyperparameters under the architecture's prefix and the
// tokenizer under tokenizer.ggml. The weights keep their dtype (f32, f16 or
// bf16) and their bytes, but for those reordered or offset.

// hfLanguageTypes maps a config.json model_type to the architecture
// BuildLlama builds.
var hfLanguageTypes = map[string]string{
	"llama":       "llama",
	"mistral":     "llama",
	"qwen2":       "qwen2",
	"qwen3":       "qwen3",
	"gemma2":      "gemma2",
	"gemma3_text": "gemma3",
	"gemma3":      "gemma3",
	"phi3":        "phi3",
}

// hfLayerNames maps the names of a decoder layer's tensors, after
// "model.layers.N.", to GGUF's, after "blk.N.". post_attention_layernorm
// is the feed-forward norm except in Gemma (see hfTensorName).
var hfLayerNames = map[string]string{
	"input_layernorm.weight":            "attn_norm.weight",
	"post_attention_layernorm.weight":   "ffn_norm.weight",
	"pre_feedforward_layernorm.weight":  "ffn_norm.weight",
	"post_feedforward_layernorm.weight": "post_ffw_norm.weight",
	"self_attn.q_proj.weight":           "attn_q.weight",
	"self_attn.k_proj.weight":           "attn_k.weight",
	"self_attn.v_proj.weight":           "attn_v.weight",
	"self_attn.q_proj.bias":             "attn_q.bias",
	"self_attn.k_proj.bias":             "attn_k.bias",
	"self_attn.v_proj.bias":             "attn_v.bias",
	"self_attn.o_proj.weight":           "attn_output.weight",
	"self_attn.qkv_proj.weight":         "attn_qkv.weight",
	"self_attn.q_norm.weight":           "attn_q_norm.weight",
	"self_attn.k_norm.weight":           "attn_k_norm.weight",
	"mlp.gate_proj.weight":              "ffn_gate.weight",
	"mlp.up_proj.weight":                "ffn_up.weight",
	"mlp.down_proj.weight":              "ffn_down.weight",
	"mlp.gate_up_proj.weight":           "ffn_up.weight",
}

var hfLayer = regexp.MustCompile(`^model\.layers\.(\d+)\.(.+)$`)

// hfTensorName returns the GGUF name of a Hugging Face tensor of arch, ""
// for a tensor the model does not use, or an error for one it does not
// know.
func hfTensorName(arch, name string) (string, error) {
	switch name {
	case "model.embed_tokens.weight":
		return "token_embd.weight", nil
	case "model.norm.weight":
		return "output_norm.weight", nil
	case "lm_head.weight":
		return "output.weight", nil
	}
	m := hfLayer.FindStringSubmatch(name)
	if m == nil {
		return "", fmt.Errorf("tensor %q is not part of a %s model", name, arch)
	}
	rest := m[2]
	if strings.HasSuffix(rest, "rotary_emb.inv_freq") {
		return "", nil
	}
	g, ok := hfLayerNames[rest]
	if !ok {
		return "", fmt.Errorf("tensor %q is not part of a %s model", name, arch)
	}
	gemma := arch == "gemma2" || arch == "gemma3"
	if gemma && rest == "post_attention_layernorm.weight" {
		g = "post_attention_norm.weight"
	}
	if !gemma && (rest == "pre_feedforward_layernorm.weight" || rest == "post_feedforward_layernorm.weight") {
		return "", fmt.Errorf("tensor %q is not part of a %s model", name, arch)
	}
	return "blk." + m[1] + "." + g, nil
}

// languageMetadata describes a language model checkpoint of arch and puts
// its tensors in GGUF's names and layout.
func languageMetadata(src *Source, arch string, raw map[string]any, files HFFiles) error {
	c := &hfConfig{m: raw}
	if arch == "gemma3" {
		if _, ok := raw["text_config"]; ok {
			// Gemma3ForConditionalGeneration: the language model's config
			// and tensors are nested; the vision tower is left out.
			c = c.sub("text_config")
			if err := errorsOf(c); err != nil {
				return err
			}
		}
	}
	md := src.Metadata
	set := func(key string, v any) { md[arch+"."+key] = v }
	embed := c.int("hidden_size", 0)
	heads := c.int("num_attention_heads", 0)
	kvHeads := c.int("num_key_value_heads", heads)
	layers := c.int("num_hidden_layers", 0)
	ffn := c.int("intermediate_size", 0)
	ctx := c.int("max_position_embeddings", 0)
	vocab := c.int("vocab_size", 0)
	if err := errorsOf(c); err != nil {
		return err
	}
	headDim := embed / heads
	if _, ok := c.m["head_dim"].(json.Number); ok {
		headDim = c.int("head_dim", 0)
	}
	set("block_count", layers)
	set("embedding_length", embed)
	set("feed_forward_length", ffn)
	set("context_length", ctx)
	set("attention.head_count", heads)
	set("attention.head_count_kv", kvHeads)
	if headDim*heads != embed || arch == "qwen3" || arch == "gemma2" || arch == "gemma3" {
		set("attention.key_length", headDim)
		set("attention.value_length", headDim)
	}
	ropeDims := headDim
	if f := c.float("partial_rotary_factor", 1); f != 1 {
		ropeDims = int64(math.Round(float64(headDim) * f))
	}
	set("rope.dimension_count", ropeDims)
	theta := c.float("rope_theta", 10000)
	set("rope.freq_base", theta)
	eps := c.float("rms_norm_eps", 1e-6)
	set("attention.layer_norm_rms_epsilon", eps)
	md["general.architecture"] = arch

	var extra []Tensor
	if rs, ok := c.m["rope_scaling"].(map[string]any); ok {
		r := &hfConfig{m: rs, path: "rope_scaling."}
		typ := r.str("rope_type", r.str("type", ""))
		switch {
		case typ == "linear":
			set("rope.scaling.type", "linear")
			set("rope.scaling.factor", r.float("factor", 1))
		case typ == "llama3" && arch == "llama":
			f := llama3RopeFactors(theta, int(ropeDims), r.float("factor", 8), r.float("low_freq_factor", 1),
				r.float("high_freq_factor", 4), r.float("original_max_position_embeddings", 8192))
			extra = append(extra, Tensor{Name: "rope_freqs.weight", DType: mim.F32, Shape: []uint64{uint64(len(f) / 4)}, Data: f})
		case (typ == "longrope" || typ == "su") && arch == "phi3":
			var orig int64
			for _, cc := range []*hfConfig{c, r} {
				if _, ok := cc.m["original_max_position_embeddings"]; ok && orig == 0 {
					orig = cc.int("original_max_position_embeddings", 0)
				}
			}
			for _, k := range []string{"short_factor", "long_factor"} {
				f := r.floats(k, nil)
				if len(f) != int(ropeDims)/2 {
					r.fail(k, "has %d factors for %d rotated features", len(f), ropeDims)
					continue
				}
				extra = append(extra, Tensor{Name: "rope_factors_" + strings.TrimSuffix(k, "_factor") + ".weight",
					DType: mim.F32, Shape: []uint64{uint64(len(f))}, Data: f32Bytes(f)})
			}
			if orig > 0 {
				set("rope.scaling.original_context_length", orig)
				attn := 1.0
				if scale := float64(ctx) / float64(orig); scale > 1 {
					attn = math.Sqrt(1 + math.Log(scale)/math.Log(float64(orig)))
				}
				set("rope.scaling.attn_factor", r.float("attention_factor", attn))
			}
		default:
			r.fail("rope_type", "%q is not supported for %s", typ, arch)
		}
		if err := errorsOf(r); err != nil {
			return err
		}
	}
	switch arch {
	case "gemma2":
		set("attention.sliding_window", c.int("sliding_window", 4096))
		if v := c.float("attn_logit_softcapping", 0); v > 0 {
			set("attn_logit_softcapping", v)
		}
		if v := c.float("final_logit_softcapping", 0); v > 0 {
			set("final_logit_softcapping", v)
		}
	case "gemma3":
		set("attention.sliding_window", c.int("sliding_window", 4096))
		set("attention.sliding_window_pattern", c.int("sliding_window_pattern", 6))
		set("rope.freq_base_swa", c.float("rope_local_base_freq", 10000))
		if v := c.float("final_logit_softcapping", 0); v > 0 {
			set("final_logit_softcapping", v)
		}
	}
	if act := c.str("hidden_act", c.str("hidden_activation", "silu")); arch != "gemma2" && arch != "gemma3" && act != "silu" {
		c.fail("hidden_act", "= %q, want silu", act)
	}
	if err := errorsOf(c); err != nil {
		return err
	}

	// Tensors.
	tensors := make([]Tensor, 0, len(src.Tensors)+len(extra))
	for _, t := range src.Tensors {
		name := t.Name
		if arch == "gemma3" {
			if strings.HasPrefix(name, "vision_tower.") || strings.HasPrefix(name, "multi_modal_projector.") {
				continue
			}
			name = strings.TrimPrefix(name, "language_model.")
		}
		g, err := hfTensorName(arch, name)
		if err != nil {
			return err
		}
		if g == "" {
			continue
		}
		t.Name = g
		switch {
		case arch == "llama" && (strings.HasSuffix(g, ".attn_q.weight") || strings.HasSuffix(g, ".attn_k.weight")):
			n := heads
			if strings.HasSuffix(g, ".attn_k.weight") {
				n = kvHeads
			}
			if t.Data, err = interleaveRows(t, int(n)); err != nil {
				return err
			}
		case (arch == "gemma2" || arch == "gemma3") && strings.HasSuffix(g, "norm.weight"):
			if t, err = plusOne(t); err != nil {
				return err
			}
		}
		tensors = append(tensors, t)
	}
	src.Tensors = append(tensors, extra...)
	if _, ok := md["general.name"]; !ok {
		md["general.name"] = c.str("_name_or_path", arch)
	}
	return languageTokenizer(md, arch, raw, files, vocab)
}

// interleaveRows reorders the rows of a query or key projection of n heads
// from the rotate-half layout of Transformers to the adjacent pairs of
// llama.cpp's llama rope: within each head, row 2j+k comes from row
// k·D/2+j. It is llama.cpp's permute, done on whole rows, so it works for
// any dtype.
func interleaveRows(t Tensor, n int) ([]byte, error) {
	if len(t.Shape) != 2 || n <= 0 || t.Shape[0]%uint64(2*n) != 0 {
		return nil, fmt.Errorf("tensor %q is %v: its rows do not split into %d heads of pairs", t.Name, t.Shape, n)
	}
	row, err := mim.ByteSize(t.DType, t.Shape[1:])
	if err != nil {
		return nil, err
	}
	d := int(t.Shape[0]) / n
	out := make([]byte, len(t.Data))
	for h := 0; h < n; h++ {
		for j := 0; j < d/2; j++ {
			for k := 0; k < 2; k++ {
				dst := uint64(h*d+2*j+k) * row
				src := uint64(h*d+k*d/2+j) * row
				copy(out[dst:dst+row], t.Data[src:src+row])
			}
		}
	}
	return out, nil
}

// plusOne returns a Gemma norm weight w as 1 + w in float32, as llama.cpp
// stores it.
func plusOne(t Tensor) (Tensor, error) {
	n, err := elements(t)
	if err != nil {
		return t, err
	}
	f := make([]float32, n)
	switch t.DType {
	case mim.F32:
		for i := range f {
			f[i] = math.Float32frombits(le32(t.Data[4*i:]))
		}
	case mim.F16:
		for i := range f {
			f[i] = mim.F16ToF32(le16(t.Data[2*i:]))
		}
	case mim.BF16:
		for i := range f {
			f[i] = mim.BF16ToF32(le16(t.Data[2*i:]))
		}
	default:
		return t, fmt.Errorf("tensor %q is %s, want a float", t.Name, t.DType)
	}
	out := make([]byte, 4*n)
	for i, x := range f {
		putLE32(out[4*i:], math.Float32bits(x+1))
	}
	return Tensor{Name: t.Name, DType: mim.F32, Shape: t.Shape, Data: out}, nil
}

func elements(t Tensor) (int, error) {
	n := 1
	for _, d := range t.Shape {
		if d > 1<<40 {
			return 0, fmt.Errorf("tensor %q is too large", t.Name)
		}
		n *= int(d)
	}
	return n, nil
}

func le16(b []byte) uint16 { return uint16(b[0]) | uint16(b[1])<<8 }
func le32(b []byte) uint32 {
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
}
func putLE32(b []byte, v uint32) {
	b[0], b[1], b[2], b[3] = byte(v), byte(v>>8), byte(v>>16), byte(v>>24)
}

func f32Bytes(v []float64) []byte {
	out := make([]byte, 4*len(v))
	for i, x := range v {
		putLE32(out[4*i:], math.Float32bits(float32(x)))
	}
	return out
}

// llama3RopeFactors returns the rope_freqs.weight llama.cpp writes for a
// Llama 3.1 rope_scaling of type llama3: the factor each pair's frequency
// is divided by.
func llama3RopeFactors(base float64, dims int, factor, low, high, old float64) []byte {
	f := make([]float64, dims/2)
	lowWave, highWave := old/low, old/high
	for i := range f {
		freq := 1 / math.Pow(base, float64(2*i)/float64(dims))
		wave := 2 * math.Pi / freq
		switch {
		case wave < highWave:
			f[i] = 1
		case wave > lowWave:
			f[i] = factor
		default:
			smooth := (old/wave - low) / (high - low)
			f[i] = 1 / ((1-smooth)/factor + smooth)
		}
	}
	return f32Bytes(f)
}

// hfTokenizerJSON is the part of a tokenizer.json the language and
// embedding tokenizers need beyond hfTokenizer.
type hfTokenizerJSON struct {
	Model struct {
		Type         string          `json:"type"`
		Vocab        json.RawMessage `json:"vocab"`
		Merges       []json.RawMessage
		ByteFallback bool   `json:"byte_fallback"`
		UnkToken     string `json:"unk_token"`
		UnkID        *int64 `json:"unk_id"`
	} `json:"model"`
	AddedTokens []struct {
		ID      int64  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
	Normalizer    json.RawMessage `json:"normalizer"`
	PreTokenizer  json.RawMessage `json:"pre_tokenizer"`
	PostProcessor json.RawMessage `json:"post_processor"`
}

// hasComponent reports whether a normalizer, pre-tokenizer or post-processor
// (possibly a Sequence of them) has one of type typ, and returns it.
func hasComponent(raw json.RawMessage, typ string) (map[string]any, bool) {
	var v any
	if len(raw) == 0 || json.Unmarshal(raw, &v) != nil {
		return nil, false
	}
	var find func(v any) (map[string]any, bool)
	find = func(v any) (map[string]any, bool) {
		m, ok := v.(map[string]any)
		if !ok {
			return nil, false
		}
		if m["type"] == typ {
			return m, true
		}
		for _, k := range []string{"normalizers", "pretokenizers", "processors"} {
			if list, ok := m[k].([]any); ok {
				for _, e := range list {
					if r, ok := find(e); ok {
						return r, true
					}
				}
			}
		}
		return nil, false
	}
	return find(v)
}

// tokenConfig reads tokenizer_config.json: a special token by its key,
// as a string or an object with a content field.
func tokenConfigString(tc map[string]any, key string) string {
	switch v := tc[key].(type) {
	case string:
		return v
	case map[string]any:
		s, _ := v["content"].(string)
		return s
	}
	return ""
}

// languageTokenizer describes the tokenizer of a language model as GGUF
// does: byte-level BPE as "gpt2" with the pre-tokenizer llama.cpp names
// for the family, SentencePiece-style BPE with byte fallback as "llama",
// with each token's score -r for the token the r-th merge makes, so that
// merging by score follows the merges' order.
func languageTokenizer(md mim.Metadata, arch string, raw map[string]any, files HFFiles, vocab int64) error {
	if files.Tokenizer == nil {
		return fmt.Errorf("no tokenizer.json")
	}
	var tj hfTokenizerJSON
	if err := json.Unmarshal(files.Tokenizer, &tj); err != nil {
		return fmt.Errorf("tokenizer.json: %w", err)
	}
	tc := map[string]any{}
	if files.TokenizerConfig != nil {
		if err := json.Unmarshal(files.TokenizerConfig, &tc); err != nil {
			return fmt.Errorf("tokenizer_config.json: %w", err)
		}
	}
	_, byteLevel := hasComponent(tj.PreTokenizer, "ByteLevel")
	var tokens []string
	var types []int64
	switch {
	case byteLevel && tj.Model.Type == "BPE":
		var merges []string
		var err error
		if tokens, types, merges, _, err = bpeVocab(files.Tokenizer, vocab); err != nil {
			return err
		}
		pre := map[string]string{"llama": "llama-bpe", "qwen2": "qwen2", "qwen3": "qwen2", "phi3": "dbrx"}[arch]
		if pre == "" {
			return fmt.Errorf("tokenizer.json: byte-level BPE for %s is not supported", arch)
		}
		md["tokenizer.ggml.model"] = "gpt2"
		md["tokenizer.ggml.pre"] = pre
		md["tokenizer.ggml.merges"] = merges
	case tj.Model.Type == "BPE" && tj.Model.ByteFallback:
		var vm map[string]int64
		if err := json.Unmarshal(tj.Model.Vocab, &vm); err != nil {
			return fmt.Errorf("tokenizer.json: vocab: %w", err)
		}
		size := vocab
		top := int64(-1)
		for _, id := range vm {
			top = max(top, id)
		}
		for _, a := range tj.AddedTokens {
			top = max(top, a.ID)
		}
		if top >= size || size > 1<<24 {
			return fmt.Errorf("tokenizer.json: token ids up to %d for a vocabulary of %d", top, size)
		}
		tokens, types = make([]string, size), make([]int64, size)
		scores := make([]float64, size)
		for s, id := range vm {
			if id < 0 {
				return fmt.Errorf("tokenizer.json: token %q has id %d", s, id)
			}
			tokens[id], types[id] = s, tokenNormal
			if len(s) == 6 && strings.HasPrefix(s, "<0x") && s[5] == '>' {
				types[id] = tokenByte
			}
		}
		for r, m := range tj.Model.Merges {
			var pair []string
			var s string
			if json.Unmarshal(m, &s) == nil {
				pair = strings.SplitN(s, " ", 2)
			} else if err := json.Unmarshal(m, &pair); err != nil {
				return fmt.Errorf("tokenizer.json: merge %d is %s", r, m)
			}
			if len(pair) != 2 {
				return fmt.Errorf("tokenizer.json: merge %d is %s", r, m)
			}
			if id, ok := vm[pair[0]+pair[1]]; ok && scores[id] == 0 {
				scores[id] = -float64(r + 1)
			}
		}
		if id, ok := vm[tj.Model.UnkToken]; ok {
			types[id] = tokenUnknown
			md["tokenizer.ggml.unknown_token_id"] = id
		}
		for _, a := range tj.AddedTokens {
			if a.ID < 0 {
				return fmt.Errorf("tokenizer.json: added token %q has id %d", a.Content, a.ID)
			}
			if tokens[a.ID] == "" {
				tokens[a.ID] = a.Content
			}
			if types[a.ID] != tokenUnknown {
				types[a.ID] = tokenControl
				if !a.Special {
					types[a.ID] = tokenUserDefined
				}
			}
		}
		for i := range tokens {
			if types[i] == 0 {
				tokens[i], types[i] = fmt.Sprintf("<unused%d>", i), tokenUnused
			}
		}
		md["tokenizer.ggml.model"] = "llama"
		md["tokenizer.ggml.scores"] = scores
		md["tokenizer.ggml.add_space_prefix"] = addsSpacePrefix(tj)
	default:
		return fmt.Errorf("tokenizer.json: a %q model is not supported for %s; want byte-level BPE or BPE with byte fallback", tj.Model.Type, arch)
	}
	md["tokenizer.ggml.tokens"] = tokens
	md["tokenizer.ggml.token_type"] = types

	c := &hfConfig{m: raw}
	gen, err := optional("generation_config.json", files.GenerationConfig)
	if err != nil {
		return err
	}
	special := func(key, cfgKey string) {
		if s := tokenConfigString(tc, key); s != "" {
			if id := tokenID(tokens, s); id >= 0 {
				md["tokenizer.ggml."+strings.TrimSuffix(key, "_token")+"_token_id"] = id
				return
			}
		}
		for _, cc := range []*hfConfig{gen, c} {
			switch v := cc.m[cfgKey].(type) {
			case json.Number:
				if id, err := v.Int64(); err == nil && id >= 0 && id < int64(len(tokens)) {
					md["tokenizer.ggml."+strings.TrimSuffix(key, "_token")+"_token_id"] = id
					return
				}
			case []any:
				if len(v) > 0 {
					if n, ok := v[0].(json.Number); ok {
						if id, err := n.Int64(); err == nil && id >= 0 && id < int64(len(tokens)) {
							md["tokenizer.ggml."+strings.TrimSuffix(key, "_token")+"_token_id"] = id
							return
						}
					}
				}
			}
		}
	}
	special("bos_token", "bos_token_id")
	special("eos_token", "eos_token_id")
	special("pad_token", "pad_token_id")
	if s := tokenConfigString(tc, "unk_token"); s != "" {
		if id := tokenID(tokens, s); id >= 0 {
			md["tokenizer.ggml.unknown_token_id"] = id
		}
	}
	if _, ok := md["tokenizer.ggml.eos_token_id"]; !ok {
		return fmt.Errorf("no end-of-text token: neither tokenizer_config.json nor config.json names one")
	}
	if _, ok := md["tokenizer.ggml.bos_token_id"]; !ok {
		md["tokenizer.ggml.bos_token_id"] = md["tokenizer.ggml.eos_token_id"]
	}
	addBOS := md["tokenizer.ggml.model"] == "llama" || arch == "llama"
	if v, ok := tc["add_bos_token"].(bool); ok {
		addBOS = v
	} else if bos, ok := md["tokenizer.ggml.bos_token_id"].(int64); ok {
		addBOS = templateStartsWith(tj.PostProcessor, tokens[bos]) || (addBOS && len(tj.PostProcessor) == 0)
	}
	md["tokenizer.ggml.add_bos_token"] = addBOS
	if t, ok := tc["chat_template"].(string); ok && t != "" {
		md["tokenizer.chat_template"] = t
	}
	return nil
}

// addsSpacePrefix reports whether a SentencePiece-style tokenizer puts ▁
// before the text: a Prepend normalizer, or a Metaspace pre-tokenizer that
// prepends.
func addsSpacePrefix(tj hfTokenizerJSON) bool {
	if p, ok := hasComponent(tj.Normalizer, "Prepend"); ok {
		return p["prepend"] == space
	}
	if m, ok := hasComponent(tj.PreTokenizer, "Metaspace"); ok {
		if s, ok := m["prepend_scheme"].(string); ok {
			return s != "never"
		}
		v, ok := m["add_prefix_space"].(bool)
		return !ok || v
	}
	return false
}

const space = "▁"

// templateStartsWith reports whether a TemplateProcessing post-processor
// puts the special token tok first.
func templateStartsWith(raw json.RawMessage, tok string) bool {
	p, ok := hasComponent(raw, "TemplateProcessing")
	if !ok {
		return false
	}
	single, _ := p["single"].([]any)
	if len(single) == 0 {
		return false
	}
	first, _ := single[0].(map[string]any)
	st, ok := first["SpecialToken"].(map[string]any)
	return ok && st["id"] == tok
}

// Token types of tokenizer.ggml.token_type beyond normal and control.
const (
	tokenUnknown     = 2
	tokenUserDefined = 4
	tokenUnused      = 5
	tokenByte        = 6
)
