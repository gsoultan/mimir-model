// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

package tokenizer

import (
	"crypto/sha256"
	"encoding/hex"
	"testing"
	"unicode"
)

// TestUnicodeClasses digests the classes of all characters that splitWords
// asks about; rust/src/tokenizer has the same digest of its own table.
func TestUnicodeClasses(t *testing.T) {
	if unicode.Version != "15.0.0" {
		t.Skipf("the digest is of Unicode 15.0.0, not %s", unicode.Version)
	}
	all := make([]byte, unicode.MaxRune+1)
	for r := range all {
		switch c := rune(r); {
		case unicode.IsLetter(c):
			all[r] = 1
		case unicode.IsNumber(c):
			all[r] = 2
		case unicode.IsSpace(c):
			all[r] = 3
		}
	}
	sum := sha256.Sum256(all)
	if got := hex.EncodeToString(sum[:]); got != "e4cd6671ceba047f4d99fd3acc6a7c9d4395ffd373f11295628c80d136a38d16" {
		t.Errorf("digest %s", got)
	}
}
