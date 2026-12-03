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
	"strings"

	mim "github.com/gsoultan/mimir-model"
)

// Text encoders from Hugging Face safetensors, for embeddings and
// re-ranking: BERT (BertModel, BertForSequenceClassification), XLM-RoBERTa
// (XLMRobertaModel, XLMRobertaForSequenceClassification), both written as
// general.architecture "bert", and Nomic BERT (NomicBertModel,
// "nomic-bert"). The weights keep their Hugging Face names, a "bert." or
// "roberta." prefix included. Under the architecture's prefix the metadata
// holds, with GGUF's names:
//
//	context_length, embedding_length, feed_forward_length, block_count,
//	attention.head_count, attention.layer_norm_epsilon,
//	token_type_count (type_vocab_size),
//	position_offset (XLM-RoBERTa: pad_token_id + 1, BERT: 0; from the
//	  config's model_type alone),
//	pooling_type (GGUF's numbers: 1 mean, 2 cls, 3 last, 4 rank for the
//	  *ForSequenceClassification re-rankers), from 1_Pooling/config.json
//	  when there is one, else cls,
//	query_prompt, document_prompt (from the "prompts" of
//	  config_sentence_transformers.json, when it has them),
//	rope.freq_base (nomic-bert only: rotary_emb_base, or
//	  rope_parameters.rope_theta).
//
// The tokenizer comes from tokenizer.json alone, whatever the model type:
// WordPiece as tokenizer.ggml.model "bert" with tokenizer.ggml.lowercase,
// SentencePiece Unigram as "t5" with tokenizer.ggml.scores and
// tokenizer.ggml.add_space_prefix; both with the tokens in id order and
// the padding, unknown, cls, separator and mask token ids under GGUF's
// names (tokenizer.ggml.seperator_token_id, spelled as GGUF spells it).

// GGUF's pooling types.
const (
	poolingMean = 1
	poolingCLS  = 2
	poolingLast = 3
	poolingRank = 4
)

func encoderMetadata(src *Source, arch string, raw map[string]any, files HFFiles) error {
	c := &hfConfig{m: raw}
	md := src.Metadata
	set := func(key string, v any) { md[arch+"."+key] = v }
	mt := c.str("model_type", "")
	if arch == "nomic-bert" {
		set("context_length", c.int("n_positions", 2048))
		set("embedding_length", c.int("n_embd", 0))
		set("feed_forward_length", c.int("n_inner", 0))
		set("block_count", c.int("n_layer", 0))
		set("attention.head_count", c.int("n_head", 0))
		set("attention.layer_norm_epsilon", c.float("layer_norm_epsilon", 1e-12))
		set("token_type_count", c.int("type_vocab_size", 2))
		set("position_offset", int64(0))
		base := c.float("rotary_emb_base", 0)
		if rp, ok := c.m["rope_parameters"].(map[string]any); ok && base == 0 {
			r := &hfConfig{m: rp, path: "rope_parameters."}
			base = r.float("rope_theta", 0)
			if err := errorsOf(r); err != nil {
				return err
			}
		}
		if base == 0 {
			base = 1000
		}
		set("rope.freq_base", base)
		if act := c.str("activation_function", "swiglu"); act != "swiglu" {
			c.fail("activation_function", "= %q, want swiglu", act)
		}
	} else {
		set("context_length", c.int("max_position_embeddings", 512))
		set("embedding_length", c.int("hidden_size", 0))
		set("feed_forward_length", c.int("intermediate_size", 0))
		set("block_count", c.int("num_hidden_layers", 0))
		set("attention.head_count", c.int("num_attention_heads", 0))
		set("attention.layer_norm_epsilon", c.float("layer_norm_eps", 1e-12))
		set("token_type_count", c.int("type_vocab_size", 2))
		offset := int64(0)
		if mt == "xlm-roberta" {
			pad := int64(1)
			if n, ok := c.m["pad_token_id"].(json.Number); ok {
				if v, err := n.Int64(); err == nil && v >= 0 {
					pad = v
				}
			}
			offset = pad + 1
		}
		set("position_offset", offset)
		if act := c.str("hidden_act", "gelu"); act != "gelu" {
			c.fail("hidden_act", "= %q, want gelu", act)
		}
		if pe := c.str("position_embedding_type", "absolute"); pe != "absolute" {
			c.fail("position_embedding_type", "= %q, want absolute", pe)
		}
	}
	md["general.architecture"] = arch
	if err := errorsOf(c); err != nil {
		return err
	}

	pooling := int64(poolingCLS)
	rank := false
	if as, ok := raw["architectures"].([]any); ok {
		for _, a := range as {
			if s, _ := a.(string); strings.HasSuffix(s, "ForSequenceClassification") {
				rank = true
			}
		}
	}
	if files.Pooling != nil {
		p, err := optional("1_Pooling/config.json", files.Pooling)
		if err != nil {
			return err
		}
		on := func(k string) bool { v, _ := p.m[k].(bool); return v }
		switch {
		case on("pooling_mode_mean_tokens"):
			pooling = poolingMean
		case on("pooling_mode_cls_token"):
			pooling = poolingCLS
		case on("pooling_mode_lasttoken"):
			pooling = poolingLast
		default:
			return fmt.Errorf("1_Pooling/config.json: no pooling mode of mean, cls or last token is on")
		}
	}
	if rank {
		pooling = poolingRank
	}
	set("pooling_type", pooling)
	if files.SentenceTransformers != nil {
		st, err := optional("config_sentence_transformers.json", files.SentenceTransformers)
		if err != nil {
			return err
		}
		if prompts, ok := st.m["prompts"].(map[string]any); ok {
			if q, ok := prompts["query"].(string); ok && q != "" {
				set("query_prompt", q)
			}
			for _, k := range []string{"document", "passage"} {
				if d, ok := prompts[k].(string); ok && d != "" {
					set("document_prompt", d)
					break
				}
			}
		}
	}
	if name, _ := raw["_name_or_path"].(string); name != "" {
		md["general.name"] = name
	}
	return encoderTokenizer(md, files)
}

// encoderTokenizer describes a WordPiece or Unigram tokenizer.json.
func encoderTokenizer(md mim.Metadata, files HFFiles) error {
	if files.Tokenizer == nil {
		return fmt.Errorf("no tokenizer.json")
	}
	var tj hfTokenizerJSON
	if err := json.Unmarshal(files.Tokenizer, &tj); err != nil {
		return fmt.Errorf("tokenizer.json: %w", err)
	}
	var tokens []string
	types := []int64{}
	switch tj.Model.Type {
	case "WordPiece":
		var vm map[string]int64
		if err := json.Unmarshal(tj.Model.Vocab, &vm); err != nil {
			return fmt.Errorf("tokenizer.json: vocab: %w", err)
		}
		top := int64(-1)
		for _, id := range vm {
			if id < 0 || id >= 1<<24 {
				return fmt.Errorf("tokenizer.json: a token has id %d", id)
			}
			top = max(top, id)
		}
		tokens = make([]string, top+1)
		for s, id := range vm {
			tokens[id] = s
		}
		md["tokenizer.ggml.model"] = "bert"
		lower := false
		if n, ok := hasComponent(tj.Normalizer, "BertNormalizer"); ok {
			lower, _ = n["lowercase"].(bool)
		} else if _, ok := hasComponent(tj.Normalizer, "Lowercase"); ok {
			lower = true
		}
		md["tokenizer.ggml.lowercase"] = lower
	case "Unigram":
		var pieces [][2]json.RawMessage
		if err := json.Unmarshal(tj.Model.Vocab, &pieces); err != nil {
			return fmt.Errorf("tokenizer.json: Unigram vocab: %w", err)
		}
		if len(pieces) >= 1<<24 {
			return fmt.Errorf("tokenizer.json: %d tokens", len(pieces))
		}
		tokens = make([]string, len(pieces))
		scores := make([]float64, len(pieces))
		for i, p := range pieces {
			if err := json.Unmarshal(p[0], &tokens[i]); err != nil {
				return fmt.Errorf("tokenizer.json: token %d: %w", i, err)
			}
			if err := json.Unmarshal(p[1], &scores[i]); err != nil {
				return fmt.Errorf("tokenizer.json: score of token %d: %w", i, err)
			}
		}
		md["tokenizer.ggml.model"] = "t5"
		md["tokenizer.ggml.scores"] = scores
		md["tokenizer.ggml.add_space_prefix"] = addsSpacePrefix(tj)
	default:
		return fmt.Errorf("tokenizer.json: a %q model; an encoder needs WordPiece or Unigram", tj.Model.Type)
	}
	for _, a := range tj.AddedTokens {
		if a.ID < 0 || a.ID >= 1<<24 {
			return fmt.Errorf("tokenizer.json: added token %q has id %d", a.Content, a.ID)
		}
		for int64(len(tokens)) <= a.ID {
			tokens = append(tokens, "")
		}
		tokens[a.ID] = a.Content
	}
	types = make([]int64, len(tokens))
	for i, s := range tokens {
		types[i] = tokenNormal
		if s == "" {
			tokens[i], types[i] = fmt.Sprintf("[unused%d]", i), tokenUnused
		}
	}
	for _, a := range tj.AddedTokens {
		if a.Special {
			types[a.ID] = tokenControl
		} else {
			types[a.ID] = tokenUserDefined
		}
	}
	find := func(names ...string) int64 {
		for _, n := range names {
			if id := tokenID(tokens, n); id >= 0 {
				return id
			}
		}
		return -1
	}
	unk := find(tj.Model.UnkToken, "[UNK]", "<unk>")
	if tj.Model.UnkID != nil && *tj.Model.UnkID >= 0 && *tj.Model.UnkID < int64(len(tokens)) {
		unk = *tj.Model.UnkID
	}
	ids := map[string]int64{
		"padding_token_id":   find("[PAD]", "<pad>"),
		"unknown_token_id":   unk,
		"cls_token_id":       find("[CLS]", "<s>"),
		"seperator_token_id": find("[SEP]", "</s>"),
		"mask_token_id":      find("[MASK]", "<mask>"),
	}
	for k, id := range ids {
		if id < 0 {
			if k == "mask_token_id" {
				continue
			}
			return fmt.Errorf("tokenizer.json: no %s token", strings.TrimSuffix(k, "_token_id"))
		}
		md["tokenizer.ggml."+k] = id
	}
	if unk >= 0 {
		types[unk] = tokenUnknown
	}
	md["tokenizer.ggml.tokens"] = tokens
	md["tokenizer.ggml.token_type"] = types
	return nil
}
