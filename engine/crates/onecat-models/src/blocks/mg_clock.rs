// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! The paired clock of this build's own kernels.
//!
//! With `ONECAT_MG_AB=<file>` the target and any paired drafter are recorded twice, on arm 0 and on arm 1:
//! a kernel whose switch says `ab` (`ONECAT_MG_<NAME>=ab`) takes the maker's form on arm 0 and ours on arm 1.
//! The rounds then change arms in blocks of [`BLOCK_ROUNDS`], and rank 0 writes how long each round took:
//! `round,arm,place in its block,rows,context,microseconds`. Rounds that follow anything else than a greedy
//! round have no time of their own and are left out.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{Context, Result};

/// Marks the graph of a round that was recorded on arm 1.
pub const MG_ARM_GRAPH_BIT: u64 = 1u64 << 21;
/// Rounds in a row on one arm. The tail of a round (the drafter's context) runs into the next one, so the first
/// round of a block is not counted by whoever reads the file.
pub const BLOCK_ROUNDS: u64 = 8;

fn file_name() -> Option<&'static PathBuf> {
    static NAME: OnceLock<Option<PathBuf>> = OnceLock::new();
    NAME.get_or_init(|| std::env::var_os("ONECAT_MG_AB").map(PathBuf::from))
        .as_ref()
}

/// Whether every writing round is recorded on both arms.
pub fn paired() -> bool {
    file_name().is_some()
}

/// Which draft and context kernels to use. Only a paired drafter has
/// two sets of these graphs. A target-only experiment keeps the common set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DraftMode {
    Off,
    On,
    Paired,
}

impl DraftMode {
    fn parse(name: &str, value: Option<&str>, clock: bool) -> Result<Self> {
        match value {
            None | Some("0") => Ok(Self::Off),
            Some("1") => Ok(Self::On),
            Some("ab") if clock => Ok(Self::Paired),
            Some("ab") => anyhow::bail!("{name}=ab requires ONECAT_MG_AB"),
            Some(v) => anyhow::bail!("{name} must be 0, 1 or ab, got {v:?}"),
        }
    }

    pub(crate) fn load() -> Result<Self> {
        static MODE: OnceLock<Result<DraftMode>> = OnceLock::new();
        Self::read("ONECAT_MG_DRAFTER", &MODE)
    }

    pub(crate) fn load_many_draft() -> Result<Self> {
        static MODE: OnceLock<Result<DraftMode>> = OnceLock::new();
        Self::read("ONECAT_MG_MANYDRAFT", &MODE)
    }

    pub(crate) fn load_head() -> Result<Self> {
        static MODE: OnceLock<Result<DraftMode>> = OnceLock::new();
        Self::read("ONECAT_MG_HEAD", &MODE)
    }

    pub(crate) fn load_many_head() -> Result<Self> {
        static MODE: OnceLock<Result<DraftMode>> = OnceLock::new();
        Self::read("ONECAT_MG_MANYHEAD", &MODE)
    }

    pub(crate) fn load_share_rows() -> Result<Self> {
        static MODE: OnceLock<Result<DraftMode>> = OnceLock::new();
        Self::read("ONECAT_MG_SHAREROWS", &MODE)
    }

    pub(crate) fn load_tree() -> Result<Self> {
        static MODE: OnceLock<Result<DraftMode>> = OnceLock::new();
        Self::read("ONECAT_MG_TREE", &MODE)
    }

    pub(crate) fn load_best() -> Result<Self> {
        static MODE: OnceLock<Result<DraftMode>> = OnceLock::new();
        Self::read("ONECAT_MG_BEST", &MODE)
    }

    fn read(name: &str, mode: &OnceLock<Result<Self>>) -> Result<Self> {
        mode.get_or_init(|| {
            let value = std::env::var_os(name);
            let value = value
                .as_ref()
                .map(|v| v.to_str().with_context(|| format!("{name} must be UTF-8")))
                .transpose()?;
            Self::parse(name, value, paired())
        })
        .as_ref()
        .copied()
        .map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub(crate) fn enabled(self, arm: i32) -> bool {
        self == Self::On || self.graph_bit(arm) != 0
    }

    pub(crate) fn graph_bit(self, arm: i32) -> u64 {
        if self == Self::Paired && arm == 1 {
            MG_ARM_GRAPH_BIT
        } else {
            0
        }
    }
}

pub struct MgClock {
    rounds: u64,
    last_end: Option<(Instant, usize)>,
    out: Option<BufWriter<File>>,
}

impl MgClock {
    pub fn from_env(rank: usize) -> Result<Option<Self>> {
        let Some(name) = file_name() else {
            return Ok(None);
        };
        let out = if rank == 0 {
            let f = File::create(name)
                .with_context(|| format!("ONECAT_MG_AB: cannot write '{}'", name.display()))?;
            Some(BufWriter::new(f))
        } else {
            None
        };
        Ok(Some(Self {
            rounds: 0,
            last_end: None,
            out,
        }))
    }

    /// The arm of the round that begins. Every rank counts the same rounds.
    pub fn arm(&self) -> i32 {
        ((self.rounds / BLOCK_ROUNDS) & 1) as i32
    }

    /// Between consecutive verify-ID receipts the stream completes the previous
    /// context sync, drafts and verifies. Keep this boundary so the CPU can
    /// overlap with sync exactly as in serving. Exclude the first interval
    /// across each arm or width change from paired timing.
    pub fn end_round(&mut self, rows: usize, context: i32) -> Result<()> {
        let (arm, place) = (self.arm(), self.rounds % BLOCK_ROUNDS);
        if let Some(out) = self.out.as_mut() {
            let now = Instant::now();
            if let Some((before, previous_rows)) = self.last_end.replace((now, rows))
                && previous_rows == rows
            {
                let us = (now - before).as_secs_f64() * 1e6;
                writeln!(
                    out,
                    "{},{arm},{place},{rows},{context},{us:.1}",
                    self.rounds
                )?;
            }
            if place + 1 == BLOCK_ROUNDS {
                out.flush()?;
            }
        }
        self.rounds += 1;
        Ok(())
    }

    /// Something else than a greedy round ran: the next round has no time of its own.
    pub fn interrupt(&mut self) {
        self.last_end = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, spec_graph_key};

    #[test]
    fn paired_drafter_covers_the_three_phases_of_every_bucket() {
        let mut clock = MgClock {
            rounds: 0,
            last_end: None,
            out: None,
        };
        for round in 0..24 {
            let arm = clock.arm();
            let expected = if (8..16).contains(&round) { 1 << 21 } else { 0 };
            for k in [1, 2, 4, 7, 15] {
                let phase = |base| spec_graph_key(base, 1, k, 15);
                for base in [
                    MTP_DRAFT_GRAPH_BASE,
                    MTP_SYNC_GRAPH_BASE,
                    MTP_VERIFY_GRAPH_BASE,
                ] {
                    let key = phase(base);
                    assert_eq!(DraftMode::Paired.graph_bit(arm) | key, key | expected);
                    assert_eq!(DraftMode::Off.graph_bit(arm) | key, key);
                    assert_eq!(DraftMode::On.graph_bit(arm) | key, key);
                }
            }
            assert_eq!(DraftMode::Paired.enabled(arm), expected != 0);
            assert!(DraftMode::On.enabled(arm));
            assert!(!DraftMode::Off.enabled(arm));
            clock.end_round(8, 2_000).unwrap();
        }
    }

    #[test]
    fn drafter_requires_an_explicit_mode_and_a_clock_for_ab() {
        for name in ["ONECAT_MG_DRAFTER", "ONECAT_MG_HEAD"] {
            let parse = |value, clock| DraftMode::parse(name, value, clock);
            assert_eq!(parse(None, false).unwrap(), DraftMode::Off);
            assert_eq!(parse(Some("0"), true).unwrap(), DraftMode::Off);
            assert_eq!(parse(Some("1"), false).unwrap(), DraftMode::On);
            assert_eq!(parse(Some("ab"), true).unwrap(), DraftMode::Paired);
            assert!(parse(Some("ab"), false).is_err());
            assert!(parse(Some("yes"), true).is_err());
        }
    }
}
