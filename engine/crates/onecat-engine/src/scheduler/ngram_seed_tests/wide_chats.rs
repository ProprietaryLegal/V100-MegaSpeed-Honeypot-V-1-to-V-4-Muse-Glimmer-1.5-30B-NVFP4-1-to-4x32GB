//! Random chats whose right answers are known, with and without the wide copied drafts and the chosen width: set-ups, joins, cut-offs, stops.
use super::*;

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
struct Tally {
    wide: usize,
    back: usize,
    full: usize,
    cut: usize,
    cancelled_in_wide: usize,
    beside_others: usize,
    chosen: usize,
    fewer: usize,
    fewer_all_right: usize,
}

fn one(seed: u64, wide_on: bool, chosen: bool, t: &mut Tally) -> Vec<(u64, Vec<i32>)> {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let tok = ngram_test_tokenizer();
    let conc = 1 + r.n(5);
    let slots = conc + 2 + conc * 8;
    let blocks = [12, 20, 40, 256][r.n(4)];
    let max_context = [160, 300, 4096][r.n(3)];
    let hybrid = r.n(2) == 0;
    // The model lets the wide row in from three chats on; below it the scheduler is asked to cope all the same half the time.
    let wide = if wide_on && (conc >= 3 || seed % 2 == 0) {
        15
    } else {
        0
    };
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(blocks, 16, true),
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
    .with_copy_drafts(true)
    .with_chosen_width(chosen);
    if hybrid {
        s = s
            .with_hybrid_prefix_cache_kind((slots + 1) as i32, 16, true)
            .with_tail_snapshots(true);
    }
    s = s
        .with_captured_spec_ks((1..=conc).map(|b| (b, vec![7, 3, 1])).collect())
        .with_wide_copies(wide);
    let chats = 1 + r.n(4);
    let mut truth = std::collections::HashMap::new();
    let mut got: std::collections::HashMap<u64, Vec<i32>> = Default::default();
    let mut pend = Vec::new();
    let mut rxs = Vec::new();
    let mut maxes = std::collections::HashMap::new();
    for id in 1..=chats as u64 {
        let len = 20 + r.n(60);
        let passage: Vec<i32> = (0..len).map(|_| 10 + r.n(90) as i32).collect();
        let mut prompt = passage.clone();
        prompt.extend([180, 181, 182]);
        let mut answer = Vec::new();
        let slip = 1 + r.n(60);
        while answer.len() < 260 {
            for &w in &passage {
                if r.n(slip) == 0 {
                    answer.push(120 + r.n(50) as i32);
                } else {
                    answer.push(w);
                }
            }
        }
        if r.n(3) == 0 {
            let at = 20 + r.n(150);
            answer[at] = EOS_TOK;
        }
        let max = 1 + r.n(200);
        let (mut req, rx) = make_req(id, prompt, max);
        if r.n(3) == 0 {
            req.sampling.temperature = 1.0;
            req.sampling.top_p = 0.9;
        }
        if r.n(4) == 0 {
            req.sampling.stop_strings = vec![format!("t{}", 120 + r.n(50))];
        }
        truth.insert(id, answer);
        maxes.insert(id, max);
        pend.push(req);
        rxs.push((id, rx));
    }
    let mut last_wide = false;
    let mut steps = 0;
    let mut cancels = std::collections::HashMap::new();
    let mut cancelled = std::collections::HashSet::new();
    pend.reverse();
    let first = pend.pop().unwrap();
    cancels.insert(first.id, first.cancel.clone());
    s.enqueue(first);
    loop {
        steps += 1;
        assert!(steps < 5000, "seed {seed}: does not end");
        if !pend.is_empty() && (r.n(6) == 0 || !s.has_work()) {
            let q = pend.pop().unwrap();
            cancels.insert(q.id, q.cancel.clone());
            s.enqueue(q);
        }
        let Some(work) = s.schedule_next() else {
            if s.has_work() || !pend.is_empty() {
                continue;
            }
            break;
        };
        let at = |s: &ContinuousScheduler, id: u64| {
            s.running
                .iter()
                .find(|q| q.req.id == id)
                .map(|q| q.generated_tokens.len())
        };
        match work {
            ScheduledWork::Standard(step) => {
                last_wide = false;
                let out: Vec<i32> = step
                    .seqs
                    .iter()
                    .map(|m| {
                        at(&s, m.seq_id)
                            .map_or(0, |p| truth[&m.seq_id].get(p).copied().unwrap_or(5))
                    })
                    .collect();
                s.commit_step(&step, &out, &tok);
            }
            ScheduledWork::MtpRound(m) => {
                let k = m.round.mtp_steps as usize;
                let b = m.seq_ids.len();
                assert_eq!(m.round.out_state_slots.len(), b * (k + 1));
                assert_eq!(m.round.verify_slot_mapping.len(), b * (k + 1));
                let mut uniq = m.round.out_state_slots.clone();
                uniq.extend(&m.round.state_slots);
                uniq.sort();
                uniq.dedup();
                assert_eq!(
                    uniq.len(),
                    b * (k + 2),
                    "seed {seed}: a slot is handed out twice"
                );
                if k > 7 {
                    t.wide += 1;
                    assert_eq!((b, k), (1, 15));
                    assert!(
                        m.drafter_rests,
                        "seed {seed}: a wide round without its copies"
                    );
                    assert!(m.round.max_kv_len as usize <= max_context);
                    if s.running.len() > 1 {
                        t.beside_others += 1;
                    }
                } else if last_wide {
                    t.back += 1;
                }
                last_wide = k > 7;
                let mut drafts = vec![0i32; b * k];
                for (i, &id) in m.seq_ids.iter().enumerate() {
                    let p = at(&s, id).unwrap();
                    for j in 0..k {
                        drafts[i * k + j] = if r.n(3) == 0 {
                            7
                        } else {
                            truth[&id].get(p + j).copied().unwrap_or(5)
                        };
                    }
                }
                for c in &m.round.copy_drafts {
                    assert_eq!(c.ids.len(), k);
                    drafts[c.row * k..(c.row + 1) * k].copy_from_slice(&c.ids);
                }
                let mut verify = vec![0i32; b * (k + 1)];
                let mut counts = vec![1i32; b];
                for (i, &id) in m.seq_ids.iter().enumerate() {
                    let p = at(&s, id).unwrap();
                    let mut ok = true;
                    for j in 0..=k {
                        let w = truth[&id].get(p + j).copied().unwrap_or(5);
                        verify[i * (k + 1) + j] = if ok { w } else { 200 + r.n(40) as i32 };
                        if j < k && ok {
                            if drafts[i * k + j] == w {
                                counts[i] += 1;
                            } else {
                                ok = false;
                            }
                        }
                    }
                    if k > 7 {
                        if counts[i] == 16 {
                            t.full += 1
                        } else {
                            t.cut += 1
                        }
                    }
                }
                if r.n(40) == 0 {
                    let id = m.seq_ids[0];
                    cancels[&id].cancel();
                    cancelled.insert(id);
                    s.evict_cancelled();
                    if k > 7 {
                        t.cancelled_in_wide += 1;
                    }
                }
                if let Some(choice) = &m.round.choice {
                    assert_eq!((b, k), (1, 7), "seed {seed}");
                    assert!(m.round.copy_drafts.is_empty(), "seed {seed}");
                    let checked = [1, 2, 4, 7][r.n(4)];
                    choice.settle(checked);
                    // The cards then give back that many drafts and one word more.
                    drafts.truncate(checked);
                    verify.truncate(checked + 1);
                    t.chosen += 1;
                    t.fewer += usize::from(checked < k);
                    t.fewer_all_right += usize::from(checked < k && counts[0] as usize > checked);
                    counts[0] = counts[0].min(checked as i32 + 1);
                }
                let c = (!m.all_pure_greedy).then_some(&counts[..]);
                s.commit_mtp_round_with_counts(&m, &drafts, &verify, c, None, None, &tok);
            }
        }
    }
    s.drain_deferred_gdn_slot_recycles();
    assert_eq!(
        s.free_gdn_slots.len(),
        slots,
        "seed {seed}: state slots lost"
    );
    let mut u: Vec<_> = s.free_gdn_slots.iter().copied().collect();
    u.sort();
    u.dedup();
    assert_eq!(
        u.len(),
        slots,
        "seed {seed}: state slot twice in the free list"
    );
    for (id, mut rx) in rxs {
        let mut out = Vec::new();
        while let Ok(o) = rx.try_recv() {
            if o.token_id >= 0 {
                out.push(o.token_id);
            }
        }
        got.insert(id, out);
    }
    let mut v: Vec<_> = got
        .into_iter()
        .filter(|(id, _)| !cancelled.contains(id))
        .collect();
    v.sort();
    for (id, out) in &v {
        assert!(
            out.len() <= maxes[id],
            "seed {seed} chat {id}: {} words, asked for {}",
            out.len(),
            maxes[id]
        );
        for (j, w) in out.iter().enumerate() {
            assert_eq!(*w, truth[id][j], "seed {seed} chat {id}: word {j}");
        }
    }
    v
}

#[test]
fn random_chats_say_the_same_with_and_without_wide_copies() {
    let (mut on, mut off) = (Tally::default(), Tally::default());
    let mut compared = 0;
    for seed in 1..500u64 {
        let with = one(seed, true, false, &mut on);
        let without: std::collections::HashMap<_, _> =
            one(seed, false, false, &mut off).into_iter().collect();
        for (id, words) in &with {
            if let Some(other) = without.get(id) {
                assert_eq!(words, other, "seed {seed} chat {id}");
                compared += 1;
            }
        }
    }
    assert_eq!(off.wide, 0);
    // The set-ups did reach what they are for.
    assert!(compared > 500, "{compared} compared");
    let seen = [
        on.wide,
        on.full,
        on.cut,
        on.back,
        on.cancelled_in_wide,
        on.beside_others,
    ];
    assert!(seen.iter().all(|&n| n > 0), "{on:?}");
}

#[test]
fn random_chats_say_the_same_when_fewer_drafts_are_checked() {
    let (mut with, mut without) = (Tally::default(), Tally::default());
    let mut compared = 0;
    for seed in 1..500u64 {
        let few = one(seed, true, true, &mut with);
        let all: std::collections::HashMap<_, _> =
            one(seed, true, false, &mut without).into_iter().collect();
        for (id, words) in &few {
            if let Some(other) = all.get(id) {
                assert_eq!(words, other, "seed {seed} chat {id}");
                compared += 1;
            }
        }
    }
    assert!(compared > 500, "{compared} compared");
    assert_eq!(without.chosen, 0);
    let seen = [with.chosen, with.fewer, with.fewer_all_right, with.wide];
    assert!(seen.iter().all(|&n| n > 0), "{with:?}");
}
