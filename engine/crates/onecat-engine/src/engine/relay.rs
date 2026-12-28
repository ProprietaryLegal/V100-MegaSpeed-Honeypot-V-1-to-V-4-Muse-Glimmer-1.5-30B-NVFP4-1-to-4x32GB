// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Long prompts in relay over several boards (`ONECAT_MG_RELAY`): the threads of the boards that only read ("helpers"), and
//! which passes go to them. What a card does in such a pass is in `onecat_models::muse_glimmer::relay`.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Barrier};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, bail, ensure};
use onecat_models::{
    HelperWires, ModelRunner, MuseGlimmerRank, StepInput, relay_least_rows, relay_legs,
    relay_takes, relay_wires,
};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear::load_gemm_code;
use onecat_ops::{Comm, Session, device_query, devices_link, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, ModelFamily, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::{error, info};

use crate::scheduler::{RelayPasses, ScheduledStep};

use super::rank_worker_init::load_options;
use super::types::{StepDispatch, WorkerCmd, WorkerResult};

const SWITCH: &str = "ONECAT_MG_RELAY";
/// The layers at which the boards hand over, `17,34`; without it the legs are even.
const CUT: &str = "ONECAT_MG_RELAY_CUT";
/// For comparing answers: a server on one board cuts long prompts into the passes that so many boards would share.
const PASSES_AS: &str = "ONECAT_MG_RELAY_PASSES_AS";

/// How a step runs that all boards share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RelayPass {
    /// The helpers lack the chat's memory in front of the pass: home sends it.
    pub(super) refill: bool,
    /// Nobody waits for an answer: the next pass may start as soon as the first board has this one in hand.
    pub(super) runs_ahead: bool,
}

/// Whether the switch is on.
pub(super) fn is_on() -> Result<bool> {
    onecat_plan::mg_switch(SWITCH)
}

/// The pass rule of a relay for a server that reads on one board, if the switch asks for it.
pub(super) fn passes_as() -> Result<Option<RelayPasses>> {
    match std::env::var(PASSES_AS) {
        Ok(text) => {
            let boards = text
                .parse()
                .with_context(|| format!("{PASSES_AS}={text}"))?;
            ensure!(
                boards >= 2,
                "{PASSES_AS}={text}: a relay has two boards or more"
            );
            info!("{PASSES_AS}={boards}: long prompts are cut as for {boards} boards");
            Ok(Some(RelayPasses::new(boards, relay_least_rows())))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => bail!("{PASSES_AS}: {e}"),
    }
}

/// The boards of the relay and their layers.
pub(super) struct RelayPlan {
    /// The layers of the helpers in the order in which they read, then those of home.
    pub(super) legs: Vec<Range<usize>>,
    /// The cards of the helpers.
    boards: Vec<Vec<i32>>,
}

impl RelayPlan {
    /// The relay the switch asks for: home on the cards of `plan`, the helpers on all others of the `visible` ones.
    pub(super) fn from_env(
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        visible: usize,
    ) -> Result<Option<Self>> {
        if !is_on()? {
            return Ok(None);
        }
        ensure!(
            model_cfg.family == ModelFamily::MuseGlimmer,
            "{SWITCH} needs Muse Glimmer"
        );
        ensure!(
            !plan.prefill_lane.enabled,
            "{SWITCH} and the prefill lane do not go together"
        );
        let boards = helper_boards(&plan.devices, visible)?;
        let layers = model_cfg.num_hidden_layers;
        let legs = match std::env::var(CUT) {
            Ok(text) => cut_legs(layers, boards.len() + 1, &text)?,
            Err(std::env::VarError::NotPresent) => relay_legs(layers, boards.len() + 1),
            Err(e) => bail!("{CUT}: {e}"),
        };
        info!(
            "{SWITCH}=1: long prompts run over {} boards, home on cards {:?}, helpers on {boards:?}, layers {legs:?}",
            legs.len(),
            plan.devices
        );
        Ok(Some(Self { legs, boards }))
    }
}

/// The boards beside home: the other visible cards in order, as many a board as home has.
fn helper_boards(home: &[i32], visible: usize) -> Result<Vec<Vec<i32>>> {
    let others: Vec<i32> = (0..i32::try_from(visible)?)
        .filter(|card| !home.contains(card))
        .collect();
    ensure!(
        !home.is_empty() && !others.is_empty() && others.len().is_multiple_of(home.len()),
        "{SWITCH} needs whole boards of {} cards beside those that write, there are {} other cards",
        home.len(),
        others.len()
    );
    Ok(others.chunks(home.len()).map(<[i32]>::to_vec).collect())
}

/// The legs between the layers `text` names: `17,34` cuts 52 layers for three boards.
fn cut_legs(layers: usize, boards: usize, text: &str) -> Result<Vec<Range<usize>>> {
    let mut ends = text
        .split(',')
        .map(|end| end.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("{CUT}={text}"))?;
    ends.push(layers);
    let starts = std::iter::once(0).chain(ends.iter().copied());
    let legs: Vec<Range<usize>> = starts.zip(&ends).map(|(start, &end)| start..end).collect();
    ensure!(
        legs.len() == boards && legs.iter().all(|leg| leg.start < leg.end),
        "{CUT}={text} does not cut {layers} layers for {boards} boards"
    );
    Ok(legs)
}

/// Opens one session a card, side by side.
pub(super) fn open_sessions(cards: &[i32]) -> Result<Vec<Session>> {
    thread::scope(|s| {
        let opening: Vec<_> = cards
            .iter()
            .map(|&card| s.spawn(move || Ok(Session::new(card)?)))
            .collect();
        opening
            .into_iter()
            .map(|card| {
                card.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("Session::new thread panicked")))
            })
            .collect()
    })
}

/// What a helper card tells the coordinator, besides its failures.
enum Word {
    Joined,
    /// The first board has the next pass in hand that runs ahead.
    Started,
}

/// The chat whose memory the helpers hold, up to `end`.
struct Held {
    seq_id: u64,
    state_slot: i32,
    end: i32,
    table: Vec<i32>,
}

impl Held {
    fn behind(seq_id: u64, input: &StepInput) -> Option<Self> {
        Some(Self {
            seq_id,
            state_slot: *input.state_slots.first()?,
            end: *input.seq_lens.first()?,
            table: input.block_table.clone(),
        })
    }

    /// Whether `input` goes on where the helpers stand: the same chat in the same places.
    fn goes_on(&self, seq_id: u64, input: &StepInput, block_size: usize) -> bool {
        let blocks = usize::try_from(self.end).unwrap_or(0).div_ceil(block_size);
        self.seq_id == seq_id
            && input.state_slots.first() == Some(&self.state_slot)
            && input.positions.first() == Some(&self.end)
            && self.table.get(..blocks).is_some()
            && self.table.get(..blocks) == input.block_table.get(..blocks)
    }
}

/// The helpers, as the coordinator sees them.
pub(super) struct RelayCrew {
    passes: Vec<Sender<Arc<StepDispatch>>>,
    words: Receiver<Result<Word>>,
    threads: Vec<JoinHandle<()>>,
    /// The boards that read, home among them.
    boards: usize,
    block_size: usize,
    held: Option<Held>,
}

impl RelayCrew {
    /// Loads the helpers and joins them with home, whose ranks are ready and wait for commands. `kv_blocks`: the blocks of chat
    /// memory home hands out, by whose numbers the helpers' memory goes too.
    pub(super) fn start(
        relay: RelayPlan,
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        kv_blocks: usize,
        home: (&[Sender<WorkerCmd>], &[Receiver<Result<WorkerResult>>]),
    ) -> Result<Self> {
        let (home_txs, home_done) = home;
        let ranks = home_txs.len();
        let (words_tx, words) = channel();
        // Declared before all ends of ways: should the start fail, those close first, and no thread waits at one.
        let mut crew = Self {
            passes: Vec::new(),
            words,
            threads: Vec::new(),
            boards: relay.legs.len(),
            block_size: plan.block_size,
            held: None,
        };
        let mut boards = Vec::new();
        for cards in &relay.boards {
            let sessions = open_sessions(cards)?;
            let comms = Comm::create_local_p2p(&sessions)?;
            boards.push((sessions, comms, Vec::new()));
        }
        let mut home_wires = Vec::new();
        for rank in 0..ranks {
            let cards: Vec<i32> = std::iter::once(plan.devices[rank])
                .chain(relay.boards.iter().map(|b| b[rank]))
                .collect();
            for (i, &a) in cards.iter().enumerate() {
                for &b in &cards[i + 1..] {
                    devices_link(a, b).with_context(|| format!("relay: cards {a} and {b}"))?;
                }
            }
            let (helpers, home) = relay_wires(&relay.legs)?;
            home_wires.push(home);
            for ((_, _, wires), ends) in boards.iter_mut().zip(helpers) {
                wires.push(ends);
            }
        }
        for (board, (sessions, comms, wires)) in boards.into_iter().enumerate() {
            let (built, failed) = (
                Arc::new(Barrier::new(ranks)),
                Arc::new(AtomicBool::new(false)),
            );
            for (rank, ((sess, comm), wires)) in
                sessions.into_iter().zip(comms).zip(wires).enumerate()
            {
                let card = HelperCard {
                    board,
                    rank,
                    ranks,
                    sess,
                    comm,
                    config: config.clone(),
                    model_cfg: model_cfg.clone(),
                    plan: plan.clone(),
                    kv_blocks,
                    built: Arc::clone(&built),
                    failed: Arc::clone(&failed),
                    words: words_tx.clone(),
                };
                let (tx, passes) = channel();
                crew.passes.push(tx);
                let thread = thread::Builder::new()
                    .name(format!("onecat-relay-{board}-{rank}"))
                    .spawn(move || card.run(wires, &passes))
                    .with_context(|| {
                        format!("failed to spawn card {rank} of helper board {board}")
                    })?;
                crew.threads.push(thread);
            }
        }
        drop(words_tx);
        for (tx, wires) in home_txs.iter().zip(home_wires) {
            let join = WorkerCmd::JoinRelay {
                wires,
                max_step_tokens: plan.prefill_chunk,
            };
            tx.send(join)
                .ok()
                .context("relay: a card of home has stopped")?;
        }
        for _ in &crew.threads {
            let word = crew
                .words
                .recv()
                .context("relay: the helpers have stopped")??;
            ensure!(
                matches!(word, Word::Joined),
                "relay: a pass before all have joined"
            );
        }
        for done in home_done {
            let joined = done.recv().context("relay: a card of home has stopped")??;
            ensure!(
                matches!(joined, WorkerResult::Synced),
                "relay: home did not join"
            );
        }
        Ok(crew)
    }

    /// How the scheduler should cut long prompts for all boards.
    pub(super) fn passes(&self) -> RelayPasses {
        RelayPasses::new(self.boards, relay_least_rows())
    }

    /// Whether all boards share `step`, and how. A prompt of a single pass stays at home: there is no other pass the boards could
    /// work on meanwhile.
    pub(super) fn takes(&self, step: &ScheduledStep, kv_overflow: bool) -> Option<RelayPass> {
        let input = &step.input;
        if kv_overflow || step.split_save.is_some() || !relay_takes(input) {
            return None;
        }
        let seq_id = step.seqs.first()?.seq_id;
        let at_start = input.positions.first() == Some(&0);
        let goes_on = |held: &Held| held.goes_on(seq_id, input, self.block_size);
        let held = self.held.as_ref().is_some_and(goes_on);
        let runs_ahead = input.logit_token_indices.is_empty();
        (runs_ahead || held).then_some(RelayPass {
            refill: !at_start && !held,
            runs_ahead,
        })
    }

    /// Hands a pass of sequence `seq_id` to all helpers. `false`: one of them has stopped.
    pub(super) fn send(&mut self, seq_id: u64, pass: &Arc<StepDispatch>) -> bool {
        self.held = Held::behind(seq_id, &pass.input);
        self.passes
            .iter()
            .all(|card| card.send(Arc::clone(pass)).is_ok())
    }

    /// Waits until the first board has the pass in hand that runs ahead. `false`: a helper has stopped.
    pub(super) fn first_board_started(&self) -> bool {
        match self.words.recv() {
            Ok(Ok(Word::Started)) => true,
            Ok(Ok(Word::Joined)) => {
                error!("relay: a helper joined twice");
                false
            }
            Ok(Err(e)) => {
                error!(error = %e, "relay: a helper has stopped");
                false
            }
            Err(_) => {
                error!("relay: all helpers have stopped");
                false
            }
        }
    }
}

impl Drop for RelayCrew {
    fn drop(&mut self) {
        self.passes.clear();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// One card of a helper board, on a thread of its own.
struct HelperCard {
    board: usize,
    rank: usize,
    ranks: usize,
    sess: Session,
    comm: Comm,
    config: EngineConfig,
    model_cfg: ModelConfig,
    plan: SM70ExecutionPlan,
    kv_blocks: usize,
    /// The cards of the board wait here for each other before they first work together.
    built: Arc<Barrier>,
    failed: Arc<AtomicBool>,
    words: Sender<Result<Word>>,
}

impl HelperCard {
    fn run(self, wires: HelperWires, passes: &Receiver<Arc<StepDispatch>>) {
        let res = self
            .join(wires)
            .and_then(|runner| self.serve(runner, passes));
        if let Err(e) = res {
            error!(board = self.board, rank = self.rank, error = %e, "relay: a card of a helper board stops");
            let _ = ops_comm::abort(&self.comm);
            let _ = self.words.send(Err(e));
        }
    }

    fn build(&self) -> Result<MuseGlimmerRank> {
        self.sess.bind_thread()?;
        load_gemm_code(&self.sess, self.sess.compute_stream())?;
        let arena = WeightArena::load_rank(
            &self.sess,
            Some(&self.comm),
            &self.config.pack_dir,
            self.rank,
            self.ranks,
            &load_options(&self.config),
        )?;
        let mut plan = self.plan.clone();
        plan.vram = self.plan.vram.for_loaded_rank(
            arena.manifest.arena_bytes,
            device_query(self.sess.device_id())?.free_vram_bytes,
            self.plan.block_size,
        );
        MuseGlimmerRank::new_helper(
            &self.sess,
            arena,
            &self.model_cfg,
            &plan,
            self.rank,
            self.kv_blocks,
        )
    }

    fn join(&self, wires: HelperWires) -> Result<MuseGlimmerRank> {
        let runner = self.build();
        self.failed.fetch_or(runner.is_err(), Ordering::AcqRel);
        self.built.wait();
        let mut runner = runner?;
        ensure!(
            !self.failed.load(Ordering::Acquire),
            "another card of the board has stopped"
        );
        let stream = self.sess.compute_stream();
        runner.warmup_comm(&self.sess, Some(&self.comm), stream)?;
        stream_sync(stream)?;
        runner.relay_join_helper(&self.sess, wires, self.plan.prefill_chunk)?;
        let used = device_query(self.sess.device_id())?;
        info!(
            board = self.board,
            rank = self.rank,
            free_bytes = used.free_vram_bytes,
            "relay: a helper card has joined"
        );
        self.words
            .send(Ok(Word::Joined))
            .ok()
            .context("relay: nobody waits for this card")?;
        Ok(runner)
    }

    fn serve(
        &self,
        mut runner: MuseGlimmerRank,
        passes: &Receiver<Arc<StepDispatch>>,
    ) -> Result<()> {
        let stream = self.sess.compute_stream();
        let tells = self.board == 0 && self.rank == 0;
        while let Ok(pass) = passes.recv() {
            let how = pass
                .relay
                .context("relay: a helper got a pass of home alone")?;
            if tells && how.runs_ahead {
                self.words
                    .send(Ok(Word::Started))
                    .ok()
                    .context("relay: the coordinator has stopped")?;
            }
            if let Err(e) =
                runner.relay_leg(&self.sess, &self.comm, &pass.input, how.refill, stream)
            {
                // The cards of this board and of the others may still write into this one's memory.
                std::mem::forget(runner);
                return Err(e);
            }
        }
        self.sess.sync()?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "relay_tests.rs"]
mod tests;
