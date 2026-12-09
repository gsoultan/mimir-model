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

//go:build unix && !darwin

package remote

import (
	"fmt"
	"syscall"
)

// canReserve reports an error when the system would refuse size bytes of
// memory. A Go allocation the system refuses ends the program, with no
// error to return, so a server that claims a file larger than the machine
// can hold is checked against the kernel first: an anonymous mapping of
// that size is asked for and given back at once. The pages are never
// touched, so the check costs no memory.
func canReserve(size int64) error {
	if size <= 0 {
		return nil
	}
	b, err := syscall.Mmap(-1, 0, int(size), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		return fmt.Errorf("remote: the file is %d bytes, more memory than this machine can give: %w", size, err)
	}
	return syscall.Munmap(b)
}
