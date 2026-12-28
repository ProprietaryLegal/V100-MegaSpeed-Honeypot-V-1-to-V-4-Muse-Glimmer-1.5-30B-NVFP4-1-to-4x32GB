// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

#[test]
fn copy_drafts_rejection_and_reuse_keep_only_verified_tokens() {
    let tok = ngram_test_tokenizer();
    for enabled in [false, true] {
        let mut sched = ContinuousScheduler::new(
            PagedKvPool::new(256, 16, true),
            16,
            1,
            512,
            4096,
            true,
            7,
            1,
            vec![EOS_TOK],
        )
        .with_spec_dynamic(false)
        .with_copy_drafts(enabled);
        for id in 1..=2 {
            let mut prompt = if id == 1 {
                (10..=22).collect::<Vec<_>>()
            } else {
                vec![66; 13]
            };
            prompt.extend([80, 81, 82, 10, 11, 12, 13, 14]);
            let (req, _rx) = make_req(id, prompt, 40);
            let cancel = req.cancel.clone();
            sched.enqueue(req);
            let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
                panic!("prefill")
            };
            sched.commit_step(&step, &[15], &tok);
            let Some(ScheduledWork::MtpRound(mut s)) = sched.schedule_next() else {
                panic!("first round")
            };
            assert_eq!(s.round.mtp_steps, 7);
            // The worker takes ownership at dispatch. No extra copies left at commit.
            let copies = std::mem::take(&mut s.round.copy_drafts);
            if enabled && id == 1 {
                assert_eq!(
                    copies,
                    [onecat_models::CopyDraft {
                        row: 0,
                        ids: (16..=22).collect()
                    }]
                );
            } else {
                assert!(copies.is_empty());
            }
            let drafts = [16, 17, 18, 19, 20, 21, 22];
            let target = [16, 17, 99, 88, 87, 86, 85, 84];
            let (stats, sync) = sched.commit_mtp_round(&s, &drafts, &target, None, &tok);
            assert_eq!(stats.mtp_draft_accepted, 2);
            assert_eq!(sync.unwrap().accept_indices, [2]);
            assert_eq!(sched.running[0].generated_tokens, [15, 16, 17, 99]);
            let Some(ScheduledWork::MtpRound(second)) = sched.schedule_next() else {
                panic!("resume")
            };
            assert_eq!(second.round.last_accepted_tokens, [99]);
            assert!(second.round.copy_drafts.is_empty());
            sched.commit_mtp_round(&second, &drafts, &target, None, &tok);
            cancel.cancel();
            sched.evict_cancelled();
            assert!(sched.running.is_empty());
        }
    }
}

#[test]
fn copy_drafts_mixed_fast_commit_uses_confirmed_prefix_and_replacement() {
    let mut sched = ContinuousScheduler::new(
        // Two committed slots plus eight candidate states per row.
        PagedKvPool::new(256, 16, true),
        2 + 2 * 8,
        2,
        512,
        4096,
        true,
        7,
        2,
        vec![EOS_TOK],
    )
    .with_spec_dynamic(false)
    .with_copy_drafts(true);
    let mut receivers = Vec::new();
    for id in 1..=2 {
        let mut prompt = if id == 2 {
            (10..=22).collect::<Vec<_>>()
        } else {
            vec![78; 13]
        };
        prompt.extend([80, 81, 82, 10, 11, 12, 13, 14]);
        let (req, rx) = make_req(id, prompt, 64);
        sched.enqueue(req);
        receivers.push(rx);
    }
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("prefill")
    };
    assert_eq!(step.seqs.len(), 2);
    sched.commit_step_fast(&step, &[15, 15]);
    let Some(ScheduledWork::MtpRound(mut s)) = sched.schedule_next() else {
        panic!("round")
    };
    let copies = std::mem::take(&mut s.round.copy_drafts);
    let i = s.seq_ids.iter().position(|&id| id == 2).unwrap();
    assert_eq!(
        copies,
        [onecat_models::CopyDraft {
            row: i,
            ids: (16..=22).collect()
        }]
    );
    let mut drafts = vec![55; 14];
    drafts[i * 7..(i + 1) * 7].copy_from_slice(&copies[0].ids);
    let mut verified = vec![33; 16];
    verified[i * 8..i * 8 + 3].copy_from_slice(&[16, 17, 99]);
    let mut counts = [1, 1];
    counts[i] = 3;
    let (_, sync, _) = sched.commit_mtp_round_fast_with_counts(
        &s,
        &drafts,
        &verified,
        Some(&counts),
        None,
        Some(2),
    );
    let sync = sync.unwrap();
    assert_eq!(sync.accept_indices[i], 2);
    assert_eq!(&sync.sync_tokens[i * 8..i * 8 + 3], &[16, 17, 99]);
    let Some(ScheduledWork::MtpRound(s)) = sched.schedule_next() else {
        panic!("after refusal")
    };
    assert!(s.round.copy_drafts.is_empty());
    let copied = sched.running.iter().find(|s| s.req.id == 2).unwrap();
    assert_eq!(copied.generated_tokens, [15, 16, 17, 99]);
    assert_eq!(copied.chat_copy.as_ref().unwrap().mixed, 1);
}

#[test]
fn copy_drafts_run_at_full_width_and_teach_the_drafters_lists_nothing() {
    let tok = ngram_test_tokenizer();
    let mut sched = ContinuousScheduler::new(
        PagedKvPool::new(256, 16, true),
        16,
        1,
        512,
        4096,
        true,
        7,
        1,
        vec![EOS_TOK],
    )
    .with_spec_dynamic(true)
    .with_copy_drafts(true);
    // A passage at the start, then more text than the drafter sees.
    let passage: Vec<i32> = (100..140).collect();
    let mut prompt = passage.clone();
    prompt.extend(std::iter::repeat_n([50, 51, 52, 53, 54], 460).flatten());
    let (req, _rx) = make_req(1, prompt, 200);
    sched.enqueue(req);
    // The answer: words of its own, then the passage. The drafter is wrong every time, so a round gives one word.
    let mut words = [(200..212).collect(), passage.clone()].concat().into_iter();
    let copied = loop {
        match sched.schedule_next() {
            Some(ScheduledWork::Standard(step)) => {
                sched.commit_step(&step, &[199], &tok);
            }
            Some(ScheduledWork::MtpRound(s)) if s.drafter_rests => break s,
            Some(ScheduledWork::MtpRound(s)) => {
                assert!(s.round.copy_drafts.is_empty());
                let k = s.round.mtp_steps as usize;
                let mut target = vec![0; k + 1];
                target[0] = words.next().expect("the passage ended without a copy");
                sched.commit_mtp_round(&s, &vec![1; k], &target, None, &tok);
            }
            None => panic!("nothing scheduled"),
        }
    };
    let narrow = sched.adaptive_spec.active_k_for_batch(&[1]);
    assert!(narrow < 7, "the drafter failed often enough: {narrow}");
    let at = passage.len() - words.len();
    assert_eq!(copied.round.mtp_steps, 7);
    assert_eq!(copied.round.copy_drafts[0].ids, passage[at..at + 7]);
    let priced = sched.policy_counts().0;
    sched.start_sync_sample(&copied, std::time::Instant::now());
    sched.retire_sync_sample();
    let (stats, _) = sched.commit_mtp_round(
        &copied,
        &passage[at..at + 7],
        &passage[at..at + 8],
        None,
        &tok,
    );
    assert_eq!(stats.mtp_draft_accepted, 7);
    assert_eq!(sched.policy_counts().0, priced);
    assert_eq!(sched.adaptive_spec.active_k_for_batch(&[1]), narrow);
}

/// A chat that repeats a passage word for word: the first round has seven of its words, the next ones fifteen, and where the
/// passage breaks or the answer nears its end the rounds are the drafter's again.
#[test]
fn copy_drafts_go_wide_while_a_passage_is_repeated() {
    let tok = ngram_test_tokenizer();
    let passage: Vec<i32> = (0..70).map(|i| 10 + (i * i + 3 * i) % 97 + i % 2).collect();
    for wide in [0, 15] {
        let mut sched = ContinuousScheduler::new(
            PagedKvPool::new(256, 16, true),
            2 + 3 * 8,
            3,
            512,
            4096,
            true,
            7,
            3,
            vec![EOS_TOK],
        )
        .with_spec_dynamic(true)
        .with_copy_drafts(true)
        .with_wide_copies(wide);
        let mut prompt = passage.clone();
        prompt.extend([180, 181, 182]);
        prompt.extend(&passage[..6]);
        let (req, _rx) = make_req(1, prompt, 45);
        sched.enqueue(req);
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            panic!("prefill")
        };
        sched.commit_step(&step, &[passage[6]], &tok);
        let (mut at, mut widths) = (7, Vec::new());
        while let Some(ScheduledWork::MtpRound(mut s)) = sched.schedule_next() {
            let k = s.round.mtp_steps as usize;
            widths.push(k);
            let copies = std::mem::take(&mut s.round.copy_drafts);
            assert_eq!(copies.len(), 1);
            assert_eq!(copies[0].ids, passage[at..at + k]);
            assert_eq!(s.round.out_state_slots.len(), k + 1);
            sched.commit_mtp_round(&s, &passage[at..at + k], &passage[at..=at + k], None, &tok);
            at += k + 1;
            if widths.iter().sum::<usize>() > 30 {
                break;
            }
        }
        // 1 + 8 + 16 words are written then; 45 - 25 = 20 are left: one more wide round, and none behind it.
        if wide == 0 {
            assert_eq!(widths, [7, 7, 7, 7, 7]);
        } else {
            assert_eq!(widths, [7, 15, 15]);
        }
    }
}
