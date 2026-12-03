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
	"reflect"
	"strings"
	"testing"

	mim "github.com/gsoultan/mimir-model"
)

const wordPiece = `{"model":{"type":"WordPiece","unk_token":"[UNK]","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4,"hello":5,"##s":6}},
 "normalizer":{"type":"BertNormalizer","lowercase":true},
 "added_tokens":[{"id":0,"content":"[PAD]","special":true},{"id":1,"content":"[UNK]","special":true},{"id":2,"content":"[CLS]","special":true},{"id":3,"content":"[SEP]","special":true},{"id":4,"content":"[MASK]","special":true}]}`

const unigram = `{"model":{"type":"Unigram","unk_id":3,"vocab":[["<s>",0.0],["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁hello",-3.5],["s",-7.25]]},
 "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"},
 "added_tokens":[{"id":0,"content":"<s>","special":true},{"id":1,"content":"<pad>","special":true},{"id":2,"content":"</s>","special":true},{"id":3,"content":"<unk>","special":true},{"id":6,"content":"<mask>","special":true}]}`

func encoderSource() *Source {
	return &Source{Format: "safetensors", Metadata: mim.Metadata{}, Tensors: []Tensor{
		{Name: "embeddings.word_embeddings.weight", DType: mim.F32, Shape: []uint64{7, 1}, Data: make([]byte, 28)},
	}}
}

func TestFromHuggingFaceEncoders(t *testing.T) {
	for _, c := range []struct {
		name  string
		files HFFiles
		arch  string
		want  mim.Metadata
	}{
		{"bge (BERT, cls pooling)", HFFiles{
			Config:    []byte(`{"architectures":["BertModel"],"model_type":"bert","hidden_size":384,"num_hidden_layers":12,"num_attention_heads":12,"intermediate_size":1536,"max_position_embeddings":512,"layer_norm_eps":1e-12,"type_vocab_size":2,"hidden_act":"gelu"}`),
			Tokenizer: []byte(wordPiece),
			Pooling:   []byte(`{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":false}`),
		}, "bert", mim.Metadata{
			"bert.context_length": int64(512), "bert.embedding_length": int64(384), "bert.feed_forward_length": int64(1536),
			"bert.block_count": int64(12), "bert.attention.head_count": int64(12), "bert.attention.layer_norm_epsilon": 1e-12,
			"bert.token_type_count": int64(2), "bert.position_offset": int64(0), "bert.pooling_type": int64(poolingCLS),
			"tokenizer.ggml.model": "bert", "tokenizer.ggml.lowercase": true,
			"tokenizer.ggml.tokens":           []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "##s"},
			"tokenizer.ggml.token_type":       []int64{3, 2, 3, 3, 3, 1, 1},
			"tokenizer.ggml.padding_token_id": int64(0), "tokenizer.ggml.unknown_token_id": int64(1),
			"tokenizer.ggml.cls_token_id": int64(2), "tokenizer.ggml.seperator_token_id": int64(3),
			"tokenizer.ggml.mask_token_id": int64(4),
		}},
		{"multilingual-e5 (a BERT config with an XLM-R tokenizer, mean pooling, prompts)", HFFiles{
			Config:               []byte(`{"architectures":["BertModel"],"model_type":"bert","hidden_size":384,"num_hidden_layers":12,"num_attention_heads":12,"intermediate_size":1536,"max_position_embeddings":512,"pad_token_id":0}`),
			Tokenizer:            []byte(unigram),
			Pooling:              []byte(`{"pooling_mode_mean_tokens":true}`),
			SentenceTransformers: []byte(`{"prompts":{"query":"query: ","passage":"passage: "}}`),
		}, "bert", mim.Metadata{
			"bert.position_offset": int64(0), "bert.pooling_type": int64(poolingMean),
			"bert.query_prompt": "query: ", "bert.document_prompt": "passage: ",
			"tokenizer.ggml.model": "t5", "tokenizer.ggml.add_space_prefix": true,
			"tokenizer.ggml.tokens":       []string{"<s>", "<pad>", "</s>", "<unk>", "▁hello", "s", "<mask>"},
			"tokenizer.ggml.scores":       []float64{0, 0, 0, 0, -3.5, -7.25},
			"tokenizer.ggml.token_type":   []int64{3, 3, 3, 2, 1, 1, 3},
			"tokenizer.ggml.cls_token_id": int64(0), "tokenizer.ggml.padding_token_id": int64(1),
			"tokenizer.ggml.seperator_token_id": int64(2), "tokenizer.ggml.unknown_token_id": int64(3),
			"tokenizer.ggml.mask_token_id": int64(6),
		}},
		{"an XLM-R re-ranker", HFFiles{
			Config:    []byte(`{"architectures":["XLMRobertaForSequenceClassification"],"model_type":"xlm-roberta","hidden_size":384,"num_hidden_layers":6,"num_attention_heads":12,"intermediate_size":1536,"max_position_embeddings":514,"pad_token_id":1}`),
			Tokenizer: []byte(unigram),
		}, "bert", mim.Metadata{"bert.position_offset": int64(2), "bert.pooling_type": int64(poolingRank), "bert.context_length": int64(514)}},
		{"nomic-embed-text", HFFiles{
			Config:               []byte(`{"architectures":["NomicBertModel"],"model_type":"nomic_bert","n_embd":768,"n_layer":12,"n_head":12,"n_inner":3072,"n_positions":8192,"layer_norm_epsilon":1e-12,"type_vocab_size":2,"activation_function":"swiglu","rope_parameters":{"rope_theta":1000}}`),
			Tokenizer:            []byte(wordPiece),
			Pooling:              []byte(`{"pooling_mode_mean_tokens":true}`),
			SentenceTransformers: []byte(`{"prompts":{"query":"search_query: ","document":"search_document: "}}`),
		}, "nomic-bert", mim.Metadata{
			"nomic-bert.context_length": int64(8192), "nomic-bert.embedding_length": int64(768),
			"nomic-bert.rope.freq_base": float64(1000), "nomic-bert.pooling_type": int64(poolingMean),
			"nomic-bert.query_prompt": "search_query: ", "nomic-bert.document_prompt": "search_document: ",
			"nomic-bert.position_offset": int64(0),
		}},
	} {
		src := encoderSource()
		arch, err := FromHuggingFace(src, c.files)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if arch != c.arch {
			t.Errorf("%s: architecture %q, want %q", c.name, arch, c.arch)
		}
		for k, v := range c.want {
			if !reflect.DeepEqual(src.Metadata[k], v) {
				t.Errorf("%s: %s = %#v, want %#v", c.name, k, src.Metadata[k], v)
			}
		}
		if src.Tensors[0].Name != "embeddings.word_embeddings.weight" {
			t.Errorf("%s: tensor renamed to %q", c.name, src.Tensors[0].Name)
		}
		// The written file is valid.
		w := mim.NewWriter()
		if err := src.AddTo(w); err != nil {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}

func TestFromHuggingFaceEncoderRejects(t *testing.T) {
	cfg := []byte(`{"architectures":["BertModel"],"model_type":"bert","hidden_size":4,"num_hidden_layers":1,"num_attention_heads":1,"intermediate_size":4}`)
	for _, c := range []struct {
		what  string
		files HFFiles
		want  string
	}{
		{"a BPE tokenizer", HFFiles{Config: cfg, Tokenizer: []byte(`{"model":{"type":"BPE","vocab":{}}}`)}, "WordPiece or Unigram"},
		{"no pooling mode", HFFiles{Config: cfg, Tokenizer: []byte(wordPiece), Pooling: []byte(`{}`)}, "pooling mode"},
		{"relative positions", HFFiles{Config: []byte(strings.Replace(string(cfg), `"model_type"`, `"position_embedding_type":"relative_key","model_type"`, 1)), Tokenizer: []byte(wordPiece)}, "position_embedding_type"},
	} {
		if _, err := FromHuggingFace(encoderSource(), c.files); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want %q", c.what, err, c.want)
		}
	}
}
