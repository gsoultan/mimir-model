//! Text generation with a language model stored as a `.mim` file with a
//! graph, such as one written by `mim-import -graph`.
//!
//! ```no_run
//! use mim::generate::{LanguageModel, Sampler};
//! use mim::tokenizer::Encoder;
//!
//! let bytes = mim::read("tinyllama.mim")?;
//! let model = LanguageModel::load(&mim::File::parse(&bytes)?)?;
//! let mut ids = vec![];
//! let prompt = "Once upon a time";
//! model.tokenizer().encode(prompt, true, &mut Encoder::new(), &mut ids)?;
//! let mut sampler = Sampler::greedy();
//! let mut text = vec![];
//! // On every core; 1 computes on this thread alone.
//! model.program().with_threads(0, |threads| {
//!     let mut g = model.generation(threads.session()?);
//!     let mut next = sampler.pick(g.feed(&ids)?);
//!     while next != model.tokenizer().eos() && g.position() < model.context() {
//!         text.extend_from_slice(model.tokenizer().piece(next));
//!         next = sampler.pick(g.feed(&[next])?);
//!     }
//!     Ok::<_, mim::Error>(())
//! })?;
//! # Ok::<(), mim::Error>(())
//! ```

use crate::error::{bail, Result};
use crate::interp::{Program, Session, Until};
use crate::{math, DType, File, TensorRef, Tokenizer};

/// A language model ready to run: a graph from `tokens` and `positions` to
/// logits, with its tokenizer.
#[derive(Debug)]
pub struct LanguageModel<'a> {
    program: Program<'a>,
    tokenizer: Tokenizer<'a>,
    context: usize,
    vocab: usize,
}

impl<'a> LanguageModel<'a> {
    /// Loads a file's graph and tokenizer, with fast paths on.
    pub fn load(f: &File<'a>) -> Result<LanguageModel<'a>> {
        LanguageModel::with_program(f, Program::load(f)?.fast_paths(true))
    }

    /// As [`LanguageModel::load`], with a program of the same file that is
    /// set up otherwise.
    pub fn with_program(f: &File<'a>, program: Program<'a>) -> Result<LanguageModel<'a>> {
        let tokenizer = Tokenizer::new(&f.metadata()?)?;
        let g = program.graph();
        let name = |id: Option<u32>| id.and_then(|id| g.value(id as usize)).map(|v| v.name);
        let fits = g.main().is_some_and(|main| {
            let inputs = main.inputs();
            inputs.len() == 2
                && main.outputs().len() == 1
                && name(inputs.get(0)) == Some("tokens")
                && name(inputs.get(1)) == Some("positions")
        });
        let bound = g.sym_dims().next().map(|d| d.bound);
        let (true, Some(bound)) = (fits, bound) else {
            bail!(
                InvalidOp,
                "the graph does not have the tokens and positions inputs of a language model"
            );
        };
        // The graph would read a token it has no row for as zeros.
        let logits = g.main().and_then(|m| g.value(m.outputs().get(0)? as usize));
        let vocab = logits.and_then(|v| usize::try_from(v.shape.dims().nth(2)?.0).ok());
        let vocab = vocab.unwrap_or(tokenizer.vocab_size());
        Ok(LanguageModel {
            program,
            tokenizer,
            vocab,
            context: usize::try_from(bound).unwrap_or(usize::MAX),
        })
    }

    /// The graph, ready to run.
    pub fn program(&self) -> &Program<'a> {
        &self.program
    }

    /// The tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer<'a> {
        &self.tokenizer
    }

    /// The most tokens a text can have, the prompt included.
    pub fn context(&self) -> usize {
        self.context
    }

    /// Starts a text in a new session of [`LanguageModel::program`].
    pub fn generation<'p>(&self, session: Session<'p, 'a>) -> Generation<'p, 'a> {
        Generation {
            session,
            context: self.context,
            vocab: self.vocab,
            position: 0,
            tokens: Vec::new(),
            positions: Vec::new(),
            logits: Vec::new(),
        }
    }
}

/// One text being read and written, with the key-value cache of what was
/// fed so far. Feeding one token at a time allocates nothing once the first
/// was fed.
#[derive(Debug)]
pub struct Generation<'p, 'a> {
    session: Session<'p, 'a>,
    context: usize,
    vocab: usize,
    position: usize,
    tokens: Vec<u8>,
    positions: Vec<u8>,
    logits: Vec<f32>,
}

impl Generation<'_, '_> {
    /// Runs the model on the next tokens of the text, and returns its
    /// logits for the one after them. If it fails, the text is as before.
    pub fn feed(&mut self, ids: &[u32]) -> Result<&[f32]> {
        self.feed_until(ids, &Until::default())
    }

    /// As [`Generation::feed`], giving up when `until` says so.
    pub fn feed_until(&mut self, ids: &[u32], until: &Until<'_>) -> Result<&[f32]> {
        let n = ids.len();
        if n == 0 {
            bail!(InvalidOp, "no tokens");
        }
        if n > self.context.saturating_sub(self.position) {
            bail!(
                InvalidOp,
                "{n} tokens after {} are more than the {} of the context",
                self.position,
                self.context
            );
        }
        self.tokens.clear();
        self.positions.clear();
        for (id, at) in ids.iter().zip(self.position..) {
            let id = match i32::try_from(*id) {
                Ok(i) if (*id as usize) < self.vocab => i,
                _ => bail!(
                    InvalidOp,
                    "token {id} does not exist; the model has {}",
                    self.vocab
                ),
            };
            self.tokens.extend_from_slice(&id.to_le_bytes());
            self.positions.extend_from_slice(&(at as i64).to_le_bytes());
        }
        let shape = [1, n];
        let inputs = [
            ("tokens", TensorRef::new(DType::I32, &shape, &self.tokens)?),
            (
                "positions",
                TensorRef::new(DType::I64, &shape, &self.positions)?,
            ),
        ];
        let out = self.session.run_until(&inputs, until)?;
        // The variables have changed by now, whatever the output looks like.
        self.position += n;
        let Some(out) = out.at(0) else {
            bail!(BadGraph, "the graph has no output");
        };
        let (DType::F32, &[_, rows, vocab]) = (out.dtype, out.shape) else {
            bail!(
                BadGraph,
                "logits are {}{:?}, want f32[1, {n}, V]",
                out.dtype.name(),
                out.shape
            );
        };
        let last = out.data.len().checked_sub(vocab.saturating_mul(4));
        let (true, true, Some(row)) = (rows == n, vocab > 0, last.and_then(|i| out.data.get(i..)))
        else {
            bail!(BadGraph, "logits are {:?}, want [1, {n}, V]", out.shape);
        };
        self.logits.clear();
        let values = row.as_chunks::<4>().0.iter();
        self.logits.extend(values.map(|b| f32::from_le_bytes(*b)));
        Ok(&self.logits)
    }

    /// How many tokens were fed so far.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The session, to look at its variables.
    pub fn session(&self) -> &Session<'_, '_> {
        &self.session
    }
}

/// How many of the most likely tokens a [`Sampler`] draws from.
const TOP: usize = 40;

/// Picks the next token from its logits.
#[derive(Clone, Debug)]
pub struct Sampler {
    temperature: f64,
    state: u64,
}

impl Sampler {
    /// Picks the most likely token; of equals, the first.
    pub fn greedy() -> Sampler {
        Sampler::new(0.0, 0)
    }

    /// Draws from the 40 most likely tokens at a temperature, or picks the
    /// most likely one if that is not above 0. The same seed gives the same
    /// draws on every machine, but not those of the Go package.
    pub fn new(temperature: f64, seed: u64) -> Sampler {
        Sampler {
            temperature,
            state: seed,
        }
    }

    /// The next token. It is 0 if there are no logits.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.temperature > 0.0 {
            self.draw(logits)
        } else {
            most_likely(logits)
        }
    }

    fn draw(&mut self, logits: &[f32]) -> u32 {
        let mut top = [(0u32, 0f32); TOP];
        let top = largest(logits, &mut top);
        let Some(&(_, first)) = top.first() else {
            return 0;
        };
        let weight = |x: f32| math::exp((f64::from(x) - f64::from(first)) / self.temperature);
        let sum: f64 = top.iter().map(|&(_, x)| weight(x)).sum();
        // SplitMix64, whose top 53 bits make a number from 0 up to 1.
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let unit = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        let mut left = unit * sum;
        for &(id, x) in top {
            left -= weight(x);
            if left < 0.0 {
                return id;
            }
        }
        // Rounding left a little over, or a logit is not a number.
        top.first().map_or(0, |t| t.0)
    }
}

fn most_likely(logits: &[f32]) -> u32 {
    let mut best = (0, f32::NEG_INFINITY);
    for (id, &x) in (0..).zip(logits) {
        if x > best.1 {
            best = (id, x);
        }
    }
    best.0
}

/// The largest logits and their tokens, largest first and equals in order,
/// in one pass.
fn largest<'t>(logits: &[f32], top: &'t mut [(u32, f32); TOP]) -> &'t [(u32, f32)] {
    let mut n = 0;
    let mut least = f32::NEG_INFINITY;
    for (id, &x) in (0..).zip(logits) {
        if x.is_nan() || n == TOP && x <= least {
            continue;
        }
        n = (n + 1).min(TOP);
        let Some(kept) = top.get_mut(..n) else {
            continue;
        };
        // The new one replaces the last and moves up past smaller ones.
        let at = kept
            .iter()
            .take(n - 1)
            .position(|t| t.1 < x)
            .unwrap_or(n - 1);
        if let Some(tail) = kept.get_mut(at..) {
            tail.rotate_right(1);
            if let Some(slot) = tail.first_mut() {
                *slot = (id, x);
            }
        }
        least = kept.last().map_or(least, |t| t.1);
    }
    top.get(..n).unwrap_or_default()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_are_those_of_a_sort() {
        let mut r = 7u64;
        for n in [0, 1, 5, 39, 40, 41, 1000] {
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
                    // Few values, so many are equal.
                    ((r >> 40) % 97) as f32 - 48.0
                })
                .collect();
            let mut want: Vec<(u32, f32)> = (0..).zip(v.iter().copied()).collect();
            want.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            want.truncate(TOP);
            let mut top = [(0, 0.0); TOP];
            assert_eq!(largest(&v, &mut top), want);
            assert_eq!(most_likely(&v), want.first().map_or(0, |t| t.0));
        }
    }

    #[test]
    fn draws_follow_the_probabilities() {
        // e^0, e^-1 and e^-2 at temperature 1, among others that never come.
        let mut v = vec![-1000f32; 100];
        (v[3], v[50], v[99]) = (5.0, 4.0, 3.0);
        let mut s = Sampler::new(1.0, 1);
        let mut seen = [0u32; 100];
        for _ in 0..100_000 {
            seen[s.pick(&v) as usize] += 1;
        }
        for (id, want) in [(3, 66524), (50, 24473), (99, 9003)] {
            assert!(seen[id].abs_diff(want) < 700, "{id}: {}", seen[id]);
        }
        assert_eq!(seen.iter().sum::<u32>(), seen[3] + seen[50] + seen[99]);
        let again = |seed| {
            let mut s = Sampler::new(1.0, seed);
            (0..50).map(|_| s.pick(&v)).collect::<Vec<_>>()
        };
        assert_eq!(again(9), again(9));
        assert_ne!(again(9), again(10));
    }

    #[test]
    fn odd_logits_and_temperatures_pick_something() {
        let nan = [f32::NAN; 3];
        let mixed = [f32::NAN, 1.0, f32::INFINITY, f32::NEG_INFINITY];
        for t in [0.0, -1.0, f64::NAN, 1e-300, 1.0, f64::INFINITY] {
            let mut s = Sampler::new(t, 3);
            assert_eq!(s.pick(&[]), 0);
            assert_eq!(s.pick(&nan), 0);
            assert_eq!(s.pick(&mixed), 2, "{t}");
            assert_eq!(s.pick(&[2.0]), 0);
        }
    }
}
