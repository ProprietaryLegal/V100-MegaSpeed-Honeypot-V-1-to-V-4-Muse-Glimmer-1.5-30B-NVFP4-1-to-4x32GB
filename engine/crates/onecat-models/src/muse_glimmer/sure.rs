// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! How many of the drafter's seven words the target checks, from how sure the drafter was (`ONECAT_MG_SURE`).
//!
//! The drafter always writes seven. Rank 0 reads the share of each among its 16 candidates and settles the width; the other
//! ranks take its word (`WidthChoice`). The check and the drafter's memory behind it then run on the recorded graphs of that
//! width. Greedy or sampled, the answer is the target's either way: a draft that is not checked is written as the next word.

/// How often a draft was right, the ones before it being right, by its share: below 0.1, 0.2, ... 1. MEASURED 2026-12-28 on
/// 6,700 rounds, greedy and sampled, behind 2,000 and 30,000 tokens.
const RIGHT: [f32; 10] = [0.16, 0.42, 0.77, 0.92, 0.98, 0.99, 0.99, 0.99, 0.99, 0.99];

/// What the rows of a wider check cost beside one draft, in words: 2, 3, 5 and 8 rows took 9.10, 9.27, 9.70 and 10.64 ms
/// (MEASURED), at 0.26 words a millisecond. Between the recorded widths the price rises evenly.
const PRICE: [f32; 7] = [0.0, 0.043, 0.10, 0.156, 0.237, 0.318, 0.40];

/// Of `widths` (drafts) the one whose expected words are worth most after the price of its rows. `shares`: one a draft.
pub(super) fn width_worth(
    shares: &[f32],
    widths: impl IntoIterator<Item = usize>,
) -> Option<usize> {
    let mut all_right = 1.0;
    let kept: Vec<f32> = shares
        .iter()
        .map(|&share| {
            all_right *= RIGHT[((share * 10.0) as usize).min(9)];
            all_right
        })
        .collect();
    drafts_worth(&kept, widths)
}

/// Of `widths` (drafts) the one worth most when `kept` says how likely each draft is kept, those before it included.
pub(super) fn drafts_worth(kept: &[f32], widths: impl IntoIterator<Item = usize>) -> Option<usize> {
    let worth = |k: usize| kept[..k].iter().sum::<f32>() - PRICE[k - 1];
    widths
        .into_iter()
        .filter(|&k| (1..=kept.len().min(PRICE.len())).contains(&k))
        .max_by(|&a, &b| worth(a).total_cmp(&worth(b)))
}

#[cfg(test)]
mod tests {
    use super::width_worth;

    const WIDTHS: [usize; 4] = [7, 4, 2, 1];

    #[test]
    fn a_sure_drafter_is_checked_whole_and_an_unsure_one_briefly() {
        assert_eq!(width_worth(&[0.6; 7], WIDTHS), Some(7));
        // First draft 0.16, second 0.16^2 = 0.026 words for 0.043.
        assert_eq!(width_worth(&[0.05; 7], WIDTHS), Some(1));
        // 0.42, 0.42^2 = 0.176 > 0.043; drafts 3 and 4 bring 0.074 + 0.031 = 0.105 for 0.113.
        assert_eq!(width_worth(&[0.15; 7], WIDTHS), Some(2));
        // Four sure ones, then doubt: 5 to 7 bring 0.15 + 0.02 + 0.00 for 0.244.
        let doubt = [0.6, 0.6, 0.6, 0.6, 0.05, 0.05, 0.05];
        assert_eq!(width_worth(&doubt, WIDTHS), Some(4));
    }

    #[test]
    fn only_a_recorded_width_is_chosen() {
        assert_eq!(width_worth(&[0.05; 7], [7, 4]), Some(4));
        assert_eq!(width_worth(&[0.6; 7], []), None);
        assert_eq!(width_worth(&[0.6; 3], [7, 2]), Some(2));
    }
}
