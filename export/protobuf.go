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

package export

import (
	"encoding/binary"
	"math"
)

// pb builds a protobuf message. Only the wire types ONNX uses are written:
// varints, 32-bit floats and length-delimited fields.
type pb struct{ b []byte }

func (m *pb) tag(field, wire int) { m.b = binary.AppendUvarint(m.b, uint64(field<<3|wire)) }

// int writes a varint field; negative values take ten bytes, as in proto3.
func (m *pb) int(field int, v int64) {
	m.tag(field, 0)
	m.b = binary.AppendUvarint(m.b, uint64(v))
}

func (m *pb) float(field int, v float32) {
	m.tag(field, 5)
	m.b = binary.LittleEndian.AppendUint32(m.b, math.Float32bits(v))
}

func (m *pb) bytes(field int, v []byte) {
	m.tag(field, 2)
	m.b = binary.AppendUvarint(m.b, uint64(len(v)))
	m.b = append(m.b, v...)
}

func (m *pb) str(field int, s string) { m.bytes(field, []byte(s)) }

func (m *pb) msg(field int, sub *pb) { m.bytes(field, sub.b) }

// ints writes a packed repeated int64 field.
func (m *pb) ints(field int, v []int64) {
	var p []byte
	for _, x := range v {
		p = binary.AppendUvarint(p, uint64(x))
	}
	m.bytes(field, p)
}
