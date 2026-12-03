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


// Command mim-sign signs mim files and checks their signatures
// (spec/signing.md).
//
//	mim-sign -keygen name              writes name.key (keep it secret) and name.pub
//	mim-sign -key name.key [-signer "Team A"] [-o out.mim] model.mim
//	mim-sign -verify [-trust keys.pub] model.mim
//
// Signing rewrites the file with a signature section; without -o it
// replaces the input. -verify checks that the file is signed and has not
// changed since, and with -trust that a key in that file signed it: PEM
// public keys or lines of base64, as -keygen writes them.
package main

import (
	"crypto/ed25519"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	mim "github.com/gsoultan/mimir-model"
)

func main() {
	keygen := flag.String("keygen", "", "write a new key pair to `name`.key and name.pub")
	key := flag.String("key", "", "sign with the private key in `file`")
	signer := flag.String("signer", "", "with -key, who is signing, recorded in the signature")
	out := flag.String("o", "", "with -key, the signed output (default: replace the input)")
	verify := flag.Bool("verify", false, "check the file's signature")
	trust := flag.String("trust", "", "with -verify, accept only the public keys in `file`")
	flag.Parse()
	if err := run(os.Stdout, *keygen, *key, *signer, *out, *verify, *trust, flag.Args()); err != nil {
		fmt.Fprintln(os.Stderr, "mim-sign:", err)
		var u usageError
		if errors.As(err, &u) {
			os.Exit(2)
		}
		os.Exit(1)
	}
}

type usageError string

func (u usageError) Error() string { return string(u) }

func run(w io.Writer, keygen, key, signer, out string, verify bool, trust string, args []string) error {
	switch {
	case keygen != "":
		if len(args) != 0 {
			return usageError("-keygen takes no files")
		}
		return generate(w, keygen)
	case key != "" && !verify:
		if len(args) != 1 {
			return usageError("usage: mim-sign -key name.key [-signer who] [-o out.mim] model.mim")
		}
		b, err := os.ReadFile(key)
		if err != nil {
			return err
		}
		priv, err := mim.ParsePrivateKey(b)
		if err != nil {
			return err
		}
		if out == "" {
			out = args[0]
		}
		if err := mim.SignFile(args[0], out, priv, signer); err != nil {
			return err
		}
		fmt.Fprintf(w, "signed %s with key %s\n", out, mim.KeyID(priv.Public().(ed25519.PublicKey)))
		return nil
	case verify:
		if len(args) != 1 {
			return usageError("usage: mim-sign -verify [-trust keys.pub] model.mim")
		}
		var keys []ed25519.PublicKey
		if trust != "" {
			b, err := os.ReadFile(trust)
			if err != nil {
				return err
			}
			if keys, err = mim.ParsePublicKeys(b); err != nil {
				return err
			}
			if len(keys) == 0 {
				return fmt.Errorf("%s holds no public keys", trust)
			}
		}
		f, err := mim.Open(args[0])
		if err != nil {
			return err
		}
		defer f.Close()
		sig, err := f.VerifySignature(keys...)
		if err != nil {
			return err
		}
		fmt.Fprintf(w, "%s: signature ok, key %s", args[0], sig.KeyID())
		if sig.Signer != "" {
			fmt.Fprintf(w, " (%q)", sig.Signer)
		}
		if !sig.Time.IsZero() {
			fmt.Fprintf(w, ", signed %s", sig.Time.Format("2006-01-02 15:04:05Z"))
		}
		fmt.Fprintln(w)
		return nil
	}
	return usageError("usage: mim-sign -keygen name | -key name.key model.mim | -verify [-trust keys.pub] model.mim")
}

// generate writes a new key pair. The private key file is created only
// readable by its owner and never overwrites an existing one.
func generate(w io.Writer, name string) error {
	pub, priv, err := mim.GenerateSigningKey()
	if err != nil {
		return err
	}
	pp, err := mim.MarshalPrivateKey(priv)
	if err != nil {
		return err
	}
	pb, err := mim.MarshalPublicKey(pub)
	if err != nil {
		return err
	}
	kf, err := os.OpenFile(name+".key", os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	if _, err := kf.Write(pp); err != nil {
		kf.Close()
		return err
	}
	if err := kf.Close(); err != nil {
		return err
	}
	if err := os.WriteFile(name+".pub", pb, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(w, "wrote %s.key and %s.pub, key %s\n", name, name, mim.KeyID(pub))
	return nil
}
