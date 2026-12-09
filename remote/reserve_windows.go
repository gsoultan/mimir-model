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

//go:build windows

package remote

import (
	"fmt"
	"syscall"
)

var (
	kernel32     = syscall.NewLazyDLL("kernel32.dll")
	virtualAlloc = kernel32.NewProc("VirtualAlloc")
	virtualFree  = kernel32.NewProc("VirtualFree")
)

// canReserve reports an error when Windows would refuse size bytes of
// memory, by committing that much address space and freeing it at once:
// a Go allocation the system refuses ends the program, with no error to
// return. The pages are never touched, so the check costs no memory.
func canReserve(size int64) error {
	if size <= 0 {
		return nil
	}
	const memCommitReserve, memRelease, pageReadWrite = 0x3000, 0x8000, 0x04
	p, _, err := virtualAlloc.Call(0, uintptr(size), memCommitReserve, pageReadWrite)
	if p == 0 {
		return fmt.Errorf("remote: the file is %d bytes, more memory than this machine can give: %v", size, err)
	}
	virtualFree.Call(p, 0, memRelease)
	return nil
}
