// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! How a long prompt is cut into passes when several boards read it in relay (`engine/relay.rs`).
//!
//! The boards work on neighbouring passes at the same time, each on its own layers. All passes together take one board's share
//! of their time, and the longest one takes it once more for every further board: until the last board has something to do, and
//! until the last pass is through. Small passes shorten that, and large ones lose less to what each pass costs beside its rows.

/// What a pass costs beside its rows, counted in rows.
const BESIDE: usize = 160;
/// Passes grow by so many rows: the feed-forward's multiplies then fill whole waves of a V100.
const STEP: usize = 256;

/// The passes of prompts that `boards` boards read in relay; they share passes of `least` rows and more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelayPasses {
    boards: usize,
    least: usize,
}

impl RelayPasses {
    pub fn new(boards: usize, least: usize) -> Self {
        Self { boards, least }
    }

    /// Whether a prompt with `rows` rows to read is worth several passes over the boards.
    pub(super) fn takes(&self, rows: usize) -> bool {
        rows >= 2 * self.least
    }

    /// The next pass of a prompt of `rows` rows of which `left` are left; none has more than `most` rows. The last stretch is cut
    /// so that no pass is too short to be shared: it goes in two halves or in one piece.
    pub(super) fn next(&self, rows: usize, left: usize, most: usize) -> usize {
        (self.least.next_multiple_of(STEP)..=most)
            .step_by(STEP)
            .min_by_key(|&pass| self.cost(rows, pass, most))
            .map_or(left.min(most), |pass| self.cut(left, pass, most))
    }

    fn cut(&self, left: usize, pass: usize, most: usize) -> usize {
        if left >= pass + self.least {
            pass
        } else if left > pass && left >= 2 * self.least {
            left / 2
        } else {
            left.min(most)
        }
    }

    /// The time of a prompt of `rows` rows in passes of `pass`, times the number of boards, in rows. The most there is when a pass
    /// would be too short to be shared.
    fn cost(&self, rows: usize, pass: usize, most: usize) -> usize {
        let full = rows.saturating_sub(self.least) / pass;
        let mut left = rows - full * pass;
        let (mut all, mut longest) = (full * (pass + BESIDE), full.min(1) * pass);
        while left > 0 {
            let last = self.cut(left, pass, most);
            if last < self.least && last < rows {
                return usize::MAX;
            }
            all += last + BESIDE;
            longest = longest.max(last);
            left -= last;
        }
        all + (self.boards - 1) * (longest + BESIDE)
    }
}

#[cfg(test)]
#[path = "relay_passes_tests.rs"]
mod tests;
