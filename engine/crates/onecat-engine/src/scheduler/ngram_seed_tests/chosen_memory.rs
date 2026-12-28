//! Random chats with a model of the cards' memory: every position a pass reads must hold the chat's own word, also after rounds
//! in which fewer drafts were checked than were scheduled. Follow-up turns read what the earlier turn left behind.
use super::*;
use crate::engine::sampler::keep_tree_words;
use onecat_models::{DraftTree, WidthChoice};

struct Rng(u64);
impl Rng {
    fn n(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % m as u64) as usize
    }
}

#[derive(Default, Debug)]
struct Seen {
    chosen: usize,
    fewer: usize,
    unseen: usize,
    beside: usize,
    cancelled: usize,
    reused: usize,
    positions: usize,
    stops: usize,
    trees: usize,
    moved: usize,
    moved_at_the_end: usize,
}

/// What of a round is chosen once the drafts are there.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Chosen {
    Nothing,
    Width,
    Tree,
}

/// A tree of up to seven drafts over random words, among which the chat's own next words stand here and there.
fn random_tree(r: &mut Rng, own: impl Fn(usize) -> i32, drafts: usize) -> DraftTree {
    const K: usize = 5;
    let mut ids = Vec::new();
    for step in 0..7 {
        // Other words than any chat's, each once a step.
        ids.extend((0..K as i32).map(|c| 300 + c));
        if r.n(6) > 0 {
            ids[step * K + r.n(K)] = own(step);
        }
    }
    let scores: Vec<f32> = (0..7 * K * K).map(|_| r.n(1000) as f32 / 1000.0).collect();
    DraftTree::grow(&ids, &scores, K, 0.3).tree.cut(drafts)
}

const BS: usize = 16;

fn word(seed: u64, id: u64, at: usize) -> i32 {
    let mut r =
        Rng((seed ^ (id << 40) ^ ((at as u64) << 8)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    r.n(3);
    10 + r.n(200) as i32
}

fn run(seed: u64, choice: Chosen, t: &mut Seen) -> Vec<(u64, Vec<i32>)> {
    let chosen = choice != Chosen::Nothing;
    let mut r = Rng(seed.wrapping_mul(0xD134_2543_DE82_EF95) | 1);
    let tok = ngram_test_tokenizer();
    let conc = 1 + r.n(4);
    let slots = conc + 2 + conc * 8;
    let blocks = [14, 24, 60, 256][r.n(4)];
    let max_context = [150, 220, 4096][r.n(3)];
    let widths = [vec![7, 4, 2, 1], vec![7, 4, 2, 1], vec![7, 2], vec![7]][r.n(4)].clone();
    let copy = r.n(2) == 0;
    let hybrid = r.n(2) == 0;
    let good = [2, 4, 12, 60][r.n(4)];
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(blocks, BS, true),
        slots,
        conc,
        512,
        max_context,
        true,
        7,
        conc,
        vec![EOS_TOK],
    )
    .with_spec_dynamic(true)
    .with_copy_drafts(copy)
    .with_chosen_width(chosen);
    if hybrid {
        s = s
            .with_hybrid_prefix_cache_kind((slots + 1) as i32, 16, true)
            .with_tail_snapshots(true);
    }
    s = s.with_captured_spec_ks((1..=conc).map(|b| (b, widths.clone())).collect());
    let mut kv = vec![-1i32; (blocks + 2) * BS];
    let mut text: std::collections::HashMap<u64, Vec<i32>> = Default::default();
    let mut answer_at = std::collections::HashMap::new();
    let mut rxs = Vec::new();
    let mut cancels = std::collections::HashMap::new();
    let mut cancelled = std::collections::HashSet::new();
    let chats = 1 + r.n(4) as u64;
    let mut next = 1u64;
    let mut turn: Vec<Vec<i32>> = Vec::new();
    let mut left = chats + r.n(4) as u64;
    let mut steps = 0;
    let truth = |id: u64, at: usize| -> i32 { word(seed, id, at) };
    loop {
        steps += 1;
        assert!(steps < 8000, "seed {seed}: does not end");
        if left > 0 && (r.n(12) == 0 || !s.has_work()) {
            left -= 1;
            let id = next;
            next += 1;
            let mut prompt: Vec<i32> = if !turn.is_empty() && r.n(2) == 0 {
                turn[r.n(turn.len())].clone()
            } else {
                (0..10 + r.n(60)).map(|_| 10 + r.n(200) as i32).collect()
            };
            prompt.extend([211, 212, 213]);
            prompt.truncate(max_context.min(blocks * BS / 2) - 20);
            let (mut req, rx) = make_req(id, prompt.clone(), 1 + r.n(120));
            if r.n(2) == 0 {
                req.sampling.temperature = 1.0;
            }
            if r.n(5) == 0 {
                req.sampling.stop_strings = vec![format!("t{}", 10 + r.n(200))];
            }
            answer_at.insert(id, prompt.len());
            text.insert(id, prompt);
            cancels.insert(id, req.cancel.clone());
            rxs.push((id, rx));
            s.enqueue(req);
        }
        let Some(work) = s.schedule_next() else {
            if s.has_work() || left > 0 {
                continue;
            }
            break;
        };
        let generated = |s: &ContinuousScheduler, id: u64| {
            s.running
                .iter()
                .find(|q| q.req.id == id)
                .map(|q| q.generated_tokens.len())
        };
        let full = |id: u64, p: usize| -> i32 {
            let a = answer_at[&id];
            if p < a {
                text[&id][p]
            } else {
                truth(id, p - a)
            }
        };
        match work {
            ScheduledWork::Standard(step) => {
                let i = &step.input;
                for (n, &slot) in i.slot_mapping.iter().enumerate() {
                    kv[slot as usize] = i.token_ids[n];
                }
                let stride = i.max_blocks_per_seq as usize;
                for (row, m) in step.seqs.iter().enumerate() {
                    let from = i.positions[i.query_start_loc[row] as usize] as usize;
                    if from > 0 && generated(&s, m.seq_id) == Some(0) {
                        t.reused += 1;
                    }
                    for p in 0..i.seq_lens[row] as usize {
                        let b = i.block_table[row * stride + p / BS] as usize;
                        assert_eq!(
                            kv[b * BS + p % BS],
                            full(m.seq_id, p),
                            "seed {seed} chat {} pos {p} step",
                            m.seq_id
                        );
                        t.positions += 1;
                    }
                }
                let out: Vec<i32> = step
                    .seqs
                    .iter()
                    .map(|m| generated(&s, m.seq_id).map_or(0, |g| truth(m.seq_id, g)))
                    .collect();
                s.commit_step(&step, &out, &tok);
            }
            ScheduledWork::MtpRound(m) => {
                let k = m.round.mtp_steps as usize;
                let b = m.seq_ids.len();
                let mut checked = k;
                if let Some(c) = &m.round.choice {
                    assert_eq!((b, k), (1, 7), "seed {seed}");
                    assert!(m.round.copy_drafts.is_empty() && chosen, "seed {seed}");
                    checked = widths[r.n(widths.len())];
                    let _rank0 = c.owner();
                    if choice == Chosen::Tree {
                        let id = m.seq_ids[0];
                        let g = generated(&s, id).unwrap();
                        c.settle_tree(random_tree(&mut r, |step| truth(id, g + step), checked));
                    } else {
                        c.settle(checked);
                    }
                    t.chosen += 1;
                    t.fewer += usize::from(checked < k);
                    t.beside += usize::from(s.running.len() > 1);
                } else if chosen && b == 1 {
                    t.unseen += 1;
                }
                assert_eq!(m.round.checked_steps(), checked);
                let tree = m.round.choice.as_ref().and_then(WidthChoice::tree).cloned();
                t.trees += usize::from(tree.is_some());
                let stride = m.round.max_blocks_per_seq as usize;
                let mut drafts = vec![0; b * checked];
                let mut verify = vec![0; b * (checked + 1)];
                let mut counts = vec![1i32; b];
                for (row, &id) in m.seq_ids.iter().enumerate() {
                    let g = generated(&s, id).unwrap();
                    let base = m.round.base_kv_lens[row] as usize;
                    assert_eq!(base, answer_at[&id] + g - 1, "seed {seed} chat {id}");
                    assert_eq!(m.round.last_accepted_tokens[row], full(id, base));
                    assert!(base + k + 1 <= max_context);
                    let copied = m.round.copy_drafts.iter().find(|c| c.row == row);
                    for j in 0..checked {
                        drafts[row * checked + j] = match copied {
                            Some(c) => c.ids[j],
                            None if tree.is_some() => {
                                tree.as_ref().and_then(|t| t.words().nth(j)).unwrap()
                            }
                            None if r.n(good) == 0 => 5,
                            None => truth(id, g + j),
                        };
                    }
                    for j in 0..=checked {
                        let slot = m.round.verify_slot_mapping[row * (k + 1) + j] as usize;
                        let p = base + j;
                        assert_eq!(
                            slot,
                            m.round.block_table[row * stride + p / BS] as usize * BS + p % BS
                        );
                        kv[slot] = if j == 0 {
                            full(id, base)
                        } else {
                            drafts[row * checked + j - 1]
                        };
                    }
                    for p in 0..=base {
                        let b = m.round.block_table[row * stride + p / BS] as usize;
                        assert_eq!(
                            kv[b * BS + p % BS],
                            full(id, p),
                            "seed {seed} chat {id} pos {p} round"
                        );
                        t.positions += 1;
                    }
                    if let Some(tree) = &tree {
                        // The target after a row: the chat's next word where the row's path is the chat's own.
                        let depths = tree.depths();
                        let target: Vec<i32> = tree
                            .families()
                            .iter()
                            .enumerate()
                            .map(|(at, family)| {
                                let own = (1..=at)
                                    .filter(|a| family >> a & 1 == 1)
                                    .all(|a| drafts[a - 1] == truth(id, g + depths[a] - 1));
                                if own { truth(id, g + depths[at]) } else { 6 }
                            })
                            .collect();
                        (counts, verify) = keep_tree_words(tree, &target);
                        let kept = &verify[..counts[0] as usize - 1];
                        let choice = m.round.choice.as_ref().unwrap();
                        choice.keep(tree.rows_of(kept).unwrap());
                        continue;
                    }
                    let mut ok = true;
                    for j in 0..=checked {
                        verify[row * (checked + 1) + j] = if ok { truth(id, g + j) } else { 6 };
                        if ok && j < checked {
                            ok = drafts[row * checked + j] == truth(id, g + j);
                            counts[row] += i32::from(ok);
                        }
                    }
                }
                if r.n(60) == 0 {
                    let id = m.seq_ids[r.n(b)];
                    cancels[&id].cancel();
                    cancelled.insert(id);
                    s.evict_cancelled();
                    t.cancelled += 1;
                }
                let c = (!m.all_pure_greedy || tree.is_some()).then_some(&counts[..]);
                t.stops += usize::from(m.has_stop_strings);
                let sync = if m.has_stop_strings {
                    s.commit_mtp_round_with_counts(&m, &drafts, &verify, c, None, None, &tok)
                        .1
                } else {
                    let (_, sync, late) =
                        s.commit_mtp_round_fast_with_counts(&m, &drafts, &verify, c, None, None);
                    s.flush_emissions(late, &tok);
                    sync
                };
                // The cards do this before anything else that is sent to them.
                if let Some(sync) = sync.filter(|s| !s.kept_rows.is_empty()) {
                    assert!(tree.is_some() && b == 1, "seed {seed}");
                    let slots = &m.round.verify_slot_mapping;
                    let rows: Vec<i32> = (sync.kept_rows.iter())
                        .map(|&row| kv[slots[row] as usize])
                        .collect();
                    for (place, word) in rows.into_iter().enumerate() {
                        kv[slots[place] as usize] = word;
                    }
                    t.moved += 1;
                    t.moved_at_the_end += usize::from(sync.num_seqs == 0);
                }
            }
        }
        // A finished chat may be taken up again with all it said.
        for (&id, &a) in &answer_at {
            if r.n(30) == 0 && !s.running.iter().any(|q| q.req.id == id) && turn.len() < 6 {
                let mut p = text[&id].clone();
                p.extend((0..r.n(40)).map(|g| truth(id, g)));
                let _ = a;
                turn.push(p);
            }
        }
    }
    s.drain_deferred_gdn_slot_recycles();
    let mut u: Vec<_> = s.free_gdn_slots.iter().copied().collect();
    assert_eq!(u.len(), slots, "seed {seed}: state slots lost");
    u.sort_unstable();
    u.dedup();
    assert_eq!(u.len(), slots, "seed {seed}: state slot twice");
    // Snapshots of a hybrid cache hold blocks on purpose.
    assert!(
        hybrid || s.kv_pool.free_blocks() == blocks,
        "seed {seed}: {} of {blocks} blocks free",
        s.kv_pool.free_blocks()
    );
    let mut all = Vec::new();
    for (id, mut rx) in rxs {
        let mut out = Vec::new();
        while let Ok(o) = rx.try_recv() {
            if o.token_id >= 0 {
                out.push(o.token_id);
            }
        }
        for (g, &w) in out.iter().enumerate() {
            assert_eq!(w, truth(id, g), "seed {seed} chat {id} word {g}");
        }
        if !cancelled.contains(&id) {
            all.push((id, out));
        }
    }
    all.sort();
    all
}

#[test]
fn every_position_read_holds_the_chats_own_word_whatever_was_checked() {
    let (mut on, mut off) = (Seen::default(), Seen::default());
    for seed in 1..=400 {
        run(seed, Chosen::Width, &mut on);
        run(seed, Chosen::Nothing, &mut off);
    }
    assert_eq!(off.chosen, 0);
    for (name, c) in [
        ("fewer", on.fewer),
        ("unseen", on.unseen),
        ("beside", on.beside),
        ("reused", on.reused),
        ("cancelled", on.cancelled),
    ] {
        assert!(c > 0, "{name}: {on:?}");
    }
}

/// As above with trees of drafts: the kept rows stand apart until they have moved, also for the turn after the chat's end.
#[test]
fn every_position_read_holds_the_chats_own_word_whatever_a_tree_kept() {
    let mut on = Seen::default();
    for seed in 1..=600 {
        run(seed, Chosen::Tree, &mut on);
    }
    for (name, c) in [
        ("trees", on.trees),
        ("moved", on.moved),
        ("moved at the end", on.moved_at_the_end),
        ("reused", on.reused),
        ("cancelled", on.cancelled),
        ("stops", on.stops),
    ] {
        assert!(c > 20, "{name}: {on:?}");
    }
}
