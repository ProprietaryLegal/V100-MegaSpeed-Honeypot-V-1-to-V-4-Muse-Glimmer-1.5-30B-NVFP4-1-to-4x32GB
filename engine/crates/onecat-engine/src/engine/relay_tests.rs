// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! The rule for relayed passes, and the coordinator with stand-ins for the boards: which passes go to the helpers, what
//! waits for what, and that a helper that stops ends the server.

use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use tokio::sync::mpsc as tokio_mpsc;

use super::super::single_node::coordinator_loop_over_boards;
use super::super::single_node::tests::{dummy_tokenizer, push_test_req};
use super::super::types::{EngineStats, SchedulerRebuildConfig, SharedState};
use super::*;
use crate::request::{FinishReason, TokenOutput};

const LIMIT: Duration = Duration::from_secs(10);
const CHUNK: usize = 2048;

#[test]
fn the_other_visible_cards_are_the_helper_boards() {
    let boards = |home: &[i32], visible| helper_boards(home, visible).expect("whole boards");
    assert_eq!(boards(&[0, 1, 2, 3], 12), [[4, 5, 6, 7], [8, 9, 10, 11]]);
    assert_eq!(boards(&[4, 5, 6, 7], 12), [[0, 1, 2, 3], [8, 9, 10, 11]]);
    assert_eq!(boards(&[0, 1, 2, 3], 8), [[4, 5, 6, 7]]);
    assert!(helper_boards(&[0, 1, 2, 3], 4).is_err());
    assert!(helper_boards(&[0, 1, 2, 3], 10).is_err());
}

#[test]
fn a_cut_names_the_layers_between_the_boards() {
    assert_eq!(
        cut_legs(52, 3, "17,34").expect("a cut"),
        [0..17, 17..34, 34..52]
    );
    assert_eq!(cut_legs(52, 2, "30").expect("a cut"), [0..30, 30..52]);
    for wrong in ["34", "17,34,40", "34,17", "17,52", "0,17", "17,x", ""] {
        assert!(cut_legs(52, 3, wrong).is_err(), "{wrong}");
    }
}

/// A relayed pass as the first board got it.
#[derive(Clone, Debug)]
struct Seen {
    start: i32,
    rows: i32,
    how: RelayPass,
    /// What home had answered until then: relayed passes, and steps of chats that write.
    relayed: usize,
    writes: usize,
}

/// What the stand-ins have done so far.
#[derive(Default)]
struct Log {
    passes: Vec<Seen>,
    relayed: usize,
    writes: usize,
}

/// When home answers a relayed pass.
#[derive(Clone, Copy)]
enum Home {
    /// Once the first board has the pass two further on, of so many.
    TwoBehind(usize),
    /// After some milliseconds.
    Slow,
    /// Card 1 fails in the last pass, a little after card 0 has its answer.
    LosesTheLast,
}

#[derive(Default)]
struct Rig {
    log: Mutex<Log>,
    moved: Condvar,
}

impl Rig {
    fn change(&self, f: impl FnOnce(&mut Log)) {
        f(&mut self.log.lock());
        self.moved.notify_all();
    }

    /// Whether `f` came true in time.
    fn wait_until(&self, mut f: impl FnMut(&Log) -> bool) -> bool {
        let (end, mut log) = (Instant::now() + LIMIT, self.log.lock());
        while !f(&log) {
            if self.moved.wait_until(&mut log, end).timed_out() {
                return f(&log);
            }
        }
        true
    }
}

/// A server of two cards a board.
struct Server {
    shared: Arc<SharedState>,
    rig: Arc<Rig>,
    threads: Vec<JoinHandle<()>>,
    coordinator: Option<JoinHandle<()>>,
}

fn sched_cfg() -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 4,
        prefill_chunk: CHUNK,
        max_context: 32_768,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        has_gdn: false,
        model_family: ModelFamily::Qwen35Dense,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        configured_mtp_steps: 0,
        uses_ngram_drafter: false,
        copy_drafts: false,
        tp_size: 2,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

impl Server {
    /// `helper_stops_at`: the pass at which the first board fails instead of starting it.
    fn start(home: Home, helper_stops_at: Option<usize>) -> Self {
        let shared = Arc::new(SharedState::new(EngineStats::default()));
        let rig = Arc::new(Rig::default());
        let mut threads = Vec::new();
        let (mut txs, mut done_rxs) = (Vec::new(), Vec::new());
        for rank in 0..2 {
            let (tx, commands) = channel();
            let (done, done_rx) = channel();
            txs.push(tx);
            done_rxs.push(done_rx);
            let rig = Arc::clone(&rig);
            threads.push(thread::spawn(move || {
                home_card(rank, home, &rig, &commands, &done)
            }));
        }
        let (tx, passes) = channel::<Arc<StepDispatch>>();
        let (words_tx, words) = channel();
        let board = Arc::clone(&rig);
        let helper = thread::spawn(move || {
            while let Ok(pass) = passes.recv() {
                let how = pass.relay.expect("a relayed pass");
                board.change(|log| {
                    let seen = Seen {
                        start: pass.input.positions[0],
                        rows: pass.input.num_tokens,
                        how,
                        relayed: log.relayed,
                        writes: log.writes,
                    };
                    log.passes.push(seen);
                });
                if helper_stops_at == Some(board.log.lock().passes.len() - 1) {
                    let _ = words_tx.send(Err(anyhow::anyhow!("a card fell off")));
                    return;
                }
                if how.runs_ahead && words_tx.send(Ok(Word::Started)).is_err() {
                    return;
                }
            }
        });
        let crew = RelayCrew {
            passes: vec![tx],
            words,
            threads: vec![helper],
            boards: 2,
            block_size: 16,
            held: None,
        };
        let cfg = sched_cfg();
        let scheduler = cfg
            .build(4096, 32, 0, 33, 0, 0, 0, 0)
            .with_relay_passes(crew.passes());
        let for_loop = Arc::clone(&shared);
        let coordinator = thread::spawn(move || {
            coordinator_loop_over_boards(
                scheduler,
                cfg,
                for_loop,
                dummy_tokenizer(),
                txs,
                done_rxs,
                vec![1, 2, 4],
                Vec::new(),
                0,
                32_768,
                None,
                Some(crew),
            );
        });
        Self {
            shared,
            rig,
            threads,
            coordinator: Some(coordinator),
        }
    }

    fn ask(
        &self,
        id: u64,
        prompt: Vec<i32>,
        words: usize,
    ) -> tokio_mpsc::UnboundedReceiver<TokenOutput> {
        push_test_req(&self.shared, id, prompt, words)
    }

    /// Ends the loop, and with it all stand-ins: none of them may still wait for anything.
    fn stop(mut self) -> Vec<Seen> {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.wake.notify_all();
        self.coordinator
            .take()
            .expect("runs")
            .join()
            .expect("the loop");
        for thread in self.threads.drain(..) {
            thread.join().expect("a card");
        }
        std::mem::take(&mut self.rig.log.lock().passes)
    }
}

fn home_card(
    rank: usize,
    home: Home,
    rig: &Rig,
    commands: &Receiver<WorkerCmd>,
    done: &Sender<Result<WorkerResult>>,
) {
    let mut nth = 0;
    while let Ok(command) = commands.recv() {
        let WorkerCmd::Step(step) = command else {
            panic!("only steps are expected");
        };
        if step.relay.is_some() {
            nth += 1;
            match home {
                Home::TwoBehind(last) => assert!(
                    rig.wait_until(|log| log.passes.len() >= (nth + 2).min(last)),
                    "relayed pass {nth}: the first board got no further pass while home was busy"
                ),
                Home::Slow => thread::sleep(Duration::from_millis(5)),
                Home::LosesTheLast => {
                    if rank == 1 && step.relay.is_some_and(|how| !how.runs_ahead) {
                        thread::sleep(Duration::from_millis(5));
                        let _ =
                            done.send(Err(anyhow::anyhow!("the board at the other end is gone")));
                        return;
                    }
                }
            }
        }
        let tokens = if rank == 0 {
            vec![7; step.input.num_seqs as usize]
        } else {
            Vec::new()
        };
        let answer = WorkerResult::Tokens {
            tokens,
            logprobs: None,
            lookahead_launched: false,
        };
        if rank == 0 {
            rig.change(|log| {
                log.relayed += usize::from(step.relay.is_some());
                log.writes += usize::from(step.input.is_pure_decode);
            });
        }
        if done.send(Ok(answer)).is_err() {
            break;
        }
    }
}

fn answer(rx: &mut tokio_mpsc::UnboundedReceiver<TokenOutput>) -> (Vec<i32>, Option<FinishReason>) {
    let (mut tokens, end) = (Vec::new(), Instant::now() + LIMIT);
    while Instant::now() < end {
        match rx.try_recv() {
            Ok(out) => {
                tokens.push(out.token_id);
                if out.finish_reason.is_some() {
                    return (tokens, out.finish_reason);
                }
            }
            Err(tokio_mpsc::error::TryRecvError::Disconnected) => return (tokens, None),
            Err(tokio_mpsc::error::TryRecvError::Empty) => thread::sleep(Duration::from_millis(1)),
        }
    }
    panic!("no end of the answer after {LIMIT:?}, so far {tokens:?}");
}

fn text(len: usize, seed: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * i + seed * (i + 1)) % 60) as i32)
        .collect()
}

const AHEAD: RelayPass = RelayPass {
    refill: false,
    runs_ahead: true,
};
const LAST: RelayPass = RelayPass {
    refill: false,
    runs_ahead: false,
};

#[test]
fn passes_of_a_long_prompt_run_ahead_of_home() {
    // 5 x 2,048 + 1,100 = 8 x 1,280 + 1,100: two boards are through with small passes sooner than with passes of 2,048 rows.
    let server = Server::start(Home::TwoBehind(9), None);
    let mut rx = server.ask(1, text(5 * CHUNK + 1100, 1), 3);
    assert_eq!(answer(&mut rx), (vec![7, 7, 7], Some(FinishReason::Length)));
    let passes = server.stop();
    let mut expected: Vec<_> = (0..8).map(|n| (n * 1280, 1280, AHEAD)).collect();
    expected.push((8 * 1280, 1100, LAST));
    assert_eq!(
        passes
            .iter()
            .map(|p| (p.start, p.rows, p.how))
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn a_short_prompt_stays_at_home_and_a_long_one_has_no_pass_too_short_to_share() {
    let server = Server::start(Home::Slow, None);
    assert_eq!(answer(&mut server.ask(1, text(1024, 2), 2)).0, [7, 7]);
    // Two passes of 2,048 rows would leave 1,000, too few for the helpers.
    assert_eq!(
        answer(&mut server.ask(2, text(2 * CHUNK + 1000, 3), 2)).0,
        [7, 7]
    );
    let passes = server.stop();
    assert_eq!(
        passes.iter().map(|p| (p.start, p.rows)).collect::<Vec<_>>(),
        [(0, 1280), (1280, 1280), (2560, 1280), (3840, 1256)]
    );
}

/// Home may write into the helpers' memory only when they are through with every pass before.
#[test]
fn a_chat_the_helpers_do_not_hold_waits_for_the_passes_under_way() {
    let server = Server::start(Home::Slow, None);
    let first = text(2 * CHUNK + 1100, 4);
    assert_eq!(answer(&mut server.ask(1, first.clone(), 2)).0, [7, 7]);
    // A long prompt is under way when the next question of the first chat comes, which is shorter and goes first.
    let mut long = server.ask(2, text(12 * CHUNK + 1100, 5), 2);
    assert!(server.rig.wait_until(|log| log.passes.len() >= 5));
    let mut next = first;
    next.extend(text(2 * CHUNK, 6));
    assert_eq!(answer(&mut server.ask(3, next, 2)).0, [7, 7]);
    assert_eq!(answer(&mut long).0, [7, 7]);
    let passes = server.stop();
    let refills: Vec<_> = passes
        .iter()
        .enumerate()
        .filter(|(_, p)| p.how.refill)
        .collect();
    assert_eq!(
        refills.len(),
        2,
        "the next question, and the long prompt behind it: {passes:#?}"
    );
    assert_eq!(
        refills[0].1.start, 5184,
        "behind the whole blocks of the first question: {passes:#?}"
    );
    for (before, pass) in refills {
        assert!(
            pass.relayed >= before,
            "sent while passes were under way: {before} before it, {pass:?}"
        );
    }
}

#[test]
fn a_chat_that_writes_goes_on_between_the_passes_of_another() {
    let server = Server::start(Home::Slow, None);
    // Its prompt teaches the scheduler that reading is quick, so that passes beside a writing chat stay long.
    let mut writer = server.ask(1, text(1000, 7), 500);
    assert!(server.rig.wait_until(|log| log.writes > 10));
    let mut reader = server.ask(2, text(6 * CHUNK + 1100, 8), 2);
    assert_eq!(answer(&mut reader).0, [7, 7]);
    let (tokens, end) = answer(&mut writer);
    assert_eq!((tokens.len(), end), (500, Some(FinishReason::Length)));
    let passes = server.stop();
    assert_eq!(
        passes.iter().map(|p| p.rows).sum::<i32>(),
        6 * 2048 + 1100,
        "{passes:#?}"
    );
    assert!(
        passes.last().map(|p| p.writes) > passes.first().map(|p| p.writes),
        "{passes:#?}"
    );
    assert!(
        passes[1..].iter().all(|p| !p.how.refill),
        "the helpers keep the chat that is read: {passes:#?}"
    );
}

#[test]
fn a_helper_that_stops_ends_the_server() {
    let server = Server::start(Home::Slow, Some(2));
    let mut rx = server.ask(1, text(5 * CHUNK + 1100, 8), 3);
    let (tokens, _) = answer(&mut rx);
    assert!(
        tokens.iter().all(|&t| t != 7),
        "no answer from a broken relay: {tokens:?}"
    );
    let end = Instant::now() + LIMIT;
    while !server.shared.coordinator_exited.load(Ordering::Acquire) {
        assert!(Instant::now() < end, "the loop goes on without a board");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn no_word_goes_out_before_every_card_of_home_has_its_rows() {
    let server = Server::start(Home::LosesTheLast, None);
    let mut rx = server.ask(1, text(5 * CHUNK + 1100, 1), 1);
    let (tokens, _) = answer(&mut rx);
    assert!(
        tokens.iter().all(|&t| t != 7),
        "an answer although card 1 lacks rows: {tokens:?}"
    );
    server.stop();
}

#[test]
fn a_reader_that_is_given_up_leaves_an_idle_server() {
    let server = Server::start(Home::Slow, None);
    let rx = server.ask(1, text(12 * CHUNK + 1100, 22), 3);
    assert!(server.rig.wait_until(|log| log.passes.len() >= 3));
    drop(rx);
    let passes = || server.rig.log.lock().passes.len();
    let mut seen = 0;
    while passes() > seen {
        seen = passes();
        thread::sleep(Duration::from_millis(100));
    }
    assert!(seen < 13, "the prompt was read to its end all the same");
    assert_eq!(server.shared.gpu_step_tokens.load(Ordering::Acquire), 0);
    server.stop();
}

#[test]
fn the_helpers_hold_one_chat_in_its_places() {
    let input = |start: i32, rows: i32, slot: i32, first_block: i32| StepInput {
        positions: (start..start + rows).collect(),
        block_table: (first_block..first_block + 300).collect(),
        max_blocks_per_seq: 300,
        token_ids: vec![1; rows as usize],
        slot_mapping: Vec::new(),
        seq_lens: vec![start + rows],
        query_start_loc: vec![0, rows],
        state_slots: vec![slot],
        reset_state_slots: Vec::new(),
        logit_token_indices: Vec::new(),
        num_seqs: 1,
        num_tokens: rows,
        max_q_len: rows,
        max_kv_len: start + rows,
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
        writes_from: Vec::new(),
    };
    let held = Held::behind(5, &input(0, 2048, 3, 100)).expect("a chat");
    assert!(held.goes_on(5, &input(2048, 1100, 3, 100), 16));
    assert!(
        !held.goes_on(6, &input(2048, 1100, 3, 100), 16),
        "another chat"
    );
    assert!(
        !held.goes_on(5, &input(2048, 1100, 4, 100), 16),
        "another window"
    );
    assert!(
        !held.goes_on(5, &input(2064, 1100, 3, 100), 16),
        "home wrote in between"
    );
    assert!(
        !held.goes_on(5, &input(2048, 1100, 3, 101), 16),
        "other blocks"
    );
}
