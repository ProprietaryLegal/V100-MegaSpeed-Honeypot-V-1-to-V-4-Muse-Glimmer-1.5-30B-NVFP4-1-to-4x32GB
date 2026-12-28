// SPDX-License-Identifier: LicenseRef-MITNC-1.0

use super::{BESIDE, RelayPasses};

/// The boards share passes in two parts, from this many rows on (`muse_glimmer::parts`).
const LEAST: usize = 1025;

fn passes_of(rule: RelayPasses, rows: usize, most: usize) -> Vec<usize> {
    let (mut left, mut passes) = (rows, Vec::new());
    while left > 0 {
        passes.push(rule.next(rows, left, most));
        left -= passes.last().unwrap();
    }
    passes
}

/// What a pass of `rows` rows takes. The feed-forward, 65 of 100 parts of it, works in whole waves of 256 rows (`cublasLt` cuts a
/// multiply into tiles of 128 rows by 128 columns, and a V100 has 160 of them under way: 2 x 78 for the gate and up weights).
fn pass_time(rows: usize) -> usize {
    (65 * rows.next_multiple_of(256) + 35 * rows) / 100 + BESIDE
}

/// When the last board is through with the last pass, in rows of one board that does all layers, times the number of boards. Every board
/// takes a pass when the board before has done it and it is through with the pass before.
fn finished(passes: &[usize], boards: usize) -> usize {
    let mut done = vec![0; boards];
    for &rows in passes {
        let mut before = 0;
        for board in &mut done {
            *board = before.max(*board) + pass_time(rows);
            before = *board;
        }
    }
    done[boards - 1]
}

#[test]
fn every_pass_of_a_long_prompt_can_be_shared() {
    for boards in [2, 3] {
        let rule = RelayPasses::new(boards, LEAST);
        for most in [2048, 4096, 8192] {
            for rows in (2 * LEAST..70_000).step_by(37) {
                let passes = passes_of(rule, rows, most);
                assert_eq!(passes.iter().sum::<usize>(), rows);
                assert!(passes.iter().all(|&p| p <= most), "{rows}: {passes:?}");
                assert!(passes.iter().all(|&p| p >= LEAST), "{rows}: {passes:?}");
            }
        }
    }
}

#[test]
fn no_even_cut_of_a_prompt_is_much_quicker() {
    for boards in [2, 3] {
        let rule = RelayPasses::new(boards, LEAST);
        for rows in (2400..120_000).step_by(611) {
            let ours = finished(&passes_of(rule, rows, 4096), boards);
            let best = (rows.div_ceil(4096)..=rows / LEAST)
                .map(|count| {
                    let mut even = vec![rows / count; count];
                    even[0] += rows % count;
                    finished(&even, boards)
                })
                .min()
                .unwrap();
            assert!(
                ours * 100 <= best * 104,
                "{rows} rows on {boards} boards: {ours}, {best}"
            );
        }
    }
}

#[test]
fn a_prompt_of_6162_rows_goes_over_three_boards_in_five_passes() {
    // 4 x (1,280 + 160) + (1,042 + 160) + 2 x (1,280 + 160) = 9,842; in passes of 2,048 rows it would be 11,094.
    let rule = RelayPasses::new(3, LEAST);
    assert_eq!(passes_of(rule, 6162, 4096), [1280, 1280, 1280, 1280, 1042]);
}

#[test]
fn a_prompt_too_short_for_two_shared_passes_stays_in_one() {
    let rule = RelayPasses::new(3, LEAST);
    assert!(!rule.takes(2049));
    assert_eq!(passes_of(rule, 2049, 4096), [2049]);
}

#[test]
fn the_last_stretch_goes_in_two_halves() {
    // 2,560 rows in whole passes, and 2,284 left: as one pass the other two boards would wait for it twice.
    let rule = RelayPasses::new(3, LEAST);
    assert_eq!(passes_of(rule, 4844, 4096), [1280, 1280, 1142, 1142]);
    assert_eq!(passes_of(rule, 2300, 4096), [1150, 1150]);
}

#[test]
fn passes_beside_writing_chats_keep_their_small_budget() {
    let rule = RelayPasses::new(3, LEAST);
    assert_eq!(rule.next(6000, 6000, 512), 512);
    assert_eq!(rule.next(6000, 300, 512), 300);
}
