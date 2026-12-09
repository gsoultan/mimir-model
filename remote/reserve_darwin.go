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

//go:build darwin

package remote

import (
	"encoding/binary"
	"fmt"
	"syscall"
)

// canReserve reports an error when size bytes are far more than this Mac
// can hold. macOS grants any mapping, however large, and fails only when
// the pages are used, so a mapping proves nothing here; the file is
// instead held against four times the physical memory, room enough for
// the compressor and swap to let a model larger than memory be opened
// and looked at, and far short of the sizes that end the program.
func canReserve(size int64) error {
	if size <= 0 {
		return nil
	}
	s, err := syscall.Sysctl("hw.memsize")
	if err != nil {
		return nil // no figure to check against
	}
	// Sysctl drops a trailing zero byte; put it back.
	b := make([]byte, 8)
	copy(b, s)
	mem := binary.LittleEndian.Uint64(b)
	if mem > 0 && uint64(size)/4 > mem {
		return fmt.Errorf("remote: the file is %d bytes, more memory than this machine can give (it has %d)", size, mem)
	}
	return nil
}
