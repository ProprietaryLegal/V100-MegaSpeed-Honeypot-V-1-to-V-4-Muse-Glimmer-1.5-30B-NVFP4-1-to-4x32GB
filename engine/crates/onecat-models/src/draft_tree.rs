// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// PLI Labs in 2026. `DraftTree::grow` and `kept_by` follow `build` and `follow` of src/models/dspine/proposal_tree.h in
// https://github.com/iamwavecut/ninfer-all at 2ae49c7760df (Apache-2.0, Copyright the NInfer-all authors), rewritten in
// Rust and changed: a heat for the scores, cutting to a width, families for our attention kernel. Those portions retain
// Apache-2.0. See NOTICE.
//! A tree of drafts in the rows of one check (`ONECAT_MG_TREE`): how it is grown, and what the target's words keep of it.
//!
//! Row 0 is the word that waits; every other row holds a draft and hangs on an earlier row. The likeliest beginnings come
//! first, so the first rows of a tree are a tree too, and its drafts can be cut to any number. A chain is the tree in which
//! every row hangs on the one before it.
//! Basalt (`tree_window`, jesdga95/basalt, MIT) grows its trees the same way; none of its code is here.

/// Rows of a check, the waiting word among them.
pub const TREE_ROWS: usize = 8;

/// One draft per row behind row 0. Parents come before their children, and no two children of a row hold the same word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTree {
    drafts: Vec<Draft>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Draft {
    word: i32,
    parent: usize,
}

/// A tree of all drafts and how likely the drafter holds the words up to each of them.
#[derive(Debug, Clone, PartialEq)]
pub struct GrownTree {
    pub tree: DraftTree,
    pub shares: Vec<f32>,
}

impl DraftTree {
    /// The likeliest beginnings after the waiting word. `ids`: for each step the `k` candidates; `scores`: for each step and
    /// each candidate before it the scores of the `k` candidates (step 0: row 0). `heat`: what the scores are divided by.
    pub fn grow(ids: &[i32], scores: &[f32], k: usize, heat: f32) -> GrownTree {
        struct Open {
            share: f32,
            parent: usize,
            candidate: usize,
        }
        let steps = (ids.len() / k.max(1)).min(TREE_ROWS - 1);
        let mut open: Vec<Open> = Vec::with_capacity(k * TREE_ROWS);
        let mut tree = DraftTree {
            drafts: Vec::with_capacity(steps),
        };
        let (mut shares, mut depths) = (Vec::with_capacity(steps), vec![0usize]);
        let (mut candidate, mut share) = (0, 1.0f32);
        while tree.drafts.len() < steps {
            let (parent, depth) = (tree.drafts.len(), depths[tree.drafts.len()]);
            if depth < steps {
                let row = &scores[(depth * k + candidate) * k..][..k];
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights = row.iter().map(|v| ((v - top) / heat).exp());
                let sum: f32 = weights.clone().sum();
                open.extend(weights.enumerate().map(|(candidate, w)| Open {
                    share: share * w / sum,
                    parent,
                    candidate,
                }));
            }
            // The first of equals: the earlier row, then the earlier candidate.
            let Some(best) =
                (0..open.len()).reduce(|a, b| if open[b].share > open[a].share { b } else { a })
            else {
                break;
            };
            let next = open.remove(best);
            let depth = depths[next.parent];
            tree.drafts.push(Draft {
                word: ids[depth * k + next.candidate],
                parent: next.parent,
            });
            depths.push(depth + 1);
            shares.push(next.share);
            (candidate, share) = (next.candidate, next.share);
        }
        GrownTree { tree, shares }
    }

    /// The tree's first `drafts` drafts.
    pub fn cut(mut self, drafts: usize) -> Self {
        self.drafts.truncate(drafts);
        self
    }

    pub fn drafts(&self) -> usize {
        self.drafts.len()
    }

    /// The drafts row by row, without the waiting word.
    pub fn words(&self) -> impl Iterator<Item = i32> {
        self.drafts.iter().map(|d| d.word)
    }

    pub fn is_chain(&self) -> bool {
        self.drafts.iter().enumerate().all(|(i, d)| d.parent == i)
    }

    /// How many words each row stands behind the waiting one.
    pub fn depths(&self) -> Vec<usize> {
        let mut depths = vec![0];
        for d in &self.drafts {
            depths.push(depths[d.parent] + 1);
        }
        depths
    }

    /// For each row the rows it descends from, itself among them, in bits 0 to 7 and its depth from bit 8 on: what
    /// `onecat_gqa_round_tree_fp16` reads.
    pub fn families(&self) -> Vec<i32> {
        let mut families = vec![1];
        for (i, d) in self.drafts.iter().enumerate() {
            families.push((families[d.parent] & 0xff) | 1 << (i + 1));
        }
        for (family, depth) in families.iter_mut().zip(self.depths()) {
            *family |= (depth as i32) << 8;
        }
        families
    }

    fn child(&self, row: usize, word: i32) -> Option<usize> {
        self.drafts
            .iter()
            .position(|d| d.parent == row && d.word == word)
            .map(|i| i + 1)
    }

    /// The rows that are kept when the target's word after row `r` is `target[r]`: from the waiting word on, each the
    /// child that holds the target's word. The target's word after the last of them is the next to wait.
    pub fn kept_by(&self, target: &[i32]) -> Vec<usize> {
        let mut rows = vec![0];
        while let Some(row) = self.child(rows[rows.len() - 1], target[rows[rows.len() - 1]]) {
            rows.push(row);
        }
        rows
    }

    /// The rows that hold `words`, the drafts that were kept, in their order.
    pub fn rows_of(&self, words: &[i32]) -> Option<Vec<usize>> {
        let mut rows = vec![0];
        for &word in words {
            rows.push(self.child(rows[rows.len() - 1], word)?);
        }
        Some(rows)
    }
}

/// The table of a check that is a chain.
pub fn chain_families() -> [i32; TREE_ROWS] {
    std::array::from_fn(|r| ((2 << r) - 1) | (r as i32) << 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tree straight from its parents; the word of row `r` is `100 + r`.
    fn tree(parents: &[usize]) -> DraftTree {
        let draft = |(i, &parent)| Draft {
            word: 101 + i as i32,
            parent,
        };
        DraftTree {
            drafts: parents.iter().enumerate().map(draft).collect(),
        }
    }

    #[test]
    fn a_chain_is_the_lower_triangle() {
        let t = tree(&[0, 1, 2, 3, 4, 5, 6]);
        assert!(t.is_chain());
        assert_eq!(t.families(), chain_families());
        assert_eq!(t.families()[..3], [0b1, 0b11 | 1 << 8, 0b111 | 2 << 8]);
        assert_eq!(t.depths(), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(t.clone().cut(2).is_chain());
        assert!(!tree(&[0, 0]).is_chain());
    }

    #[test]
    fn a_row_sees_its_own_path_only() {
        // 0 - 1 - 3
        //   \ 2 - 4 - 5
        let t = tree(&[0, 0, 1, 2, 4]);
        assert_eq!(t.depths(), [0, 1, 1, 2, 2, 3]);
        assert_eq!(
            t.families(),
            [
                0b1,
                0b11 | 1 << 8,
                0b101 | 1 << 8,
                0b1011 | 2 << 8,
                0b1_0101 | 2 << 8,
                0b11_0101 | 3 << 8
            ]
        );
    }

    #[test]
    fn the_target_walks_from_row_to_child() {
        let t = tree(&[0, 0, 1, 2, 4]);
        // After row 0 the target says row 2's word, after row 2 row 4's, after row 4 something else.
        let target = [102, 7, 104, 7, 9, 7];
        assert_eq!(t.kept_by(&target), [0, 2, 4]);
        assert_eq!(t.rows_of(&[102, 104]), Some(vec![0, 2, 4]));
        assert_eq!(t.rows_of(&[]), Some(vec![0]));
        assert_eq!(t.rows_of(&[104]), None);
        assert_eq!(t.kept_by(&[1; 6]), [0]);
        assert_eq!(t.kept_by(&[102, 7, 104, 7, 105, 1]), [0, 2, 4, 5]);
    }

    #[test]
    fn it_grows_by_the_likeliest_beginning() {
        // Two steps, two candidates. First word 0.6 against 0.4; after either the second word is 0.9 against 0.1.
        let ln = |p: f32| p.ln();
        let scores = [
            ln(0.6),
            ln(0.4),
            0.0,
            0.0,
            ln(0.9),
            ln(0.1),
            ln(0.1),
            ln(0.9),
        ];
        let grown = DraftTree::grow(&[10, 11, 20, 21], &scores, 2, 1.0);
        // As many drafts as steps: 0.6, then 0.54 behind it (before the other first word's 0.4).
        assert_eq!(grown.tree.words().collect::<Vec<_>>(), [10, 20]);
        assert!(grown.tree.is_chain());
        assert!((grown.shares[0] - 0.6).abs() < 1e-6 && (grown.shares[1] - 0.54).abs() < 1e-6);
        // Hotter scores are flatter: at heat 4 the first words are near 0.53 and 0.47, the second 0.63 of the first.
        let flat = DraftTree::grow(&[10, 11, 20, 21], &scores, 2, 4.0);
        assert_eq!(flat.tree.words().collect::<Vec<_>>(), [10, 11]);
        assert_eq!(flat.tree.depths(), [0, 1, 1]);
    }

    #[test]
    fn its_beginning_is_a_tree_and_its_shares_fall() {
        let mut state = 1u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 24) as f32
        };
        for _ in 0..200 {
            let scores: Vec<f32> = (0..7 * 256).map(|_| 6.0 * random()).collect();
            let ids: Vec<i32> = (0..7 * 16).collect();
            let grown = DraftTree::grow(&ids, &scores, 16, 0.3);
            assert_eq!(grown.tree.drafts(), 7);
            assert!(grown.shares.windows(2).all(|w| w[0] >= w[1]));
            for (i, d) in grown.tree.drafts.iter().enumerate() {
                assert!(d.parent <= i);
                // The step a word stands in is its depth.
                assert_eq!(d.word as usize / 16 + 1, grown.tree.depths()[i + 1]);
            }
            // The best of every step after the best before it stands on the greedy path whenever a row is reached.
            let first = (0..16).fold(0, |a, b| if scores[b] > scores[a] { b } else { a });
            assert_eq!(grown.tree.drafts[0].word, first as i32);
        }
    }
}
