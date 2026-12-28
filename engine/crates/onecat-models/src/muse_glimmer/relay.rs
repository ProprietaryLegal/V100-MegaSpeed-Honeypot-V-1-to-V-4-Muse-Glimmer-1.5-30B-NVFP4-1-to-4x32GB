// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Long prompt passes in relay over several boards of linked cards (`ONECAT_MG_RELAY`).
//!
//! Each board runs a leg, some of the layers, and hands the rows on to the next one, so that several passes of a prompt are
//! under way at a time. The last board writes the answers ("home"). The others ("helpers") send it the chat memory of their
//! layers and the rows the drafter reads: behind every pass home is in the state in which it would be had it run all layers.
//!
//! Card j of a board sends to card j of another one, straight from card to card. Each way has some slots at the receiving
//! end; a slot goes back to the sender once the receiver has used it. Everything a card receives lies in buffers of its own
//! until its turn comes, because the board before may be two passes ahead.

use std::ops::Range;
use std::sync::mpsc::{Receiver, Sender, channel};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, Session, Stream,
};

use crate::blocks::{LayerCancelPacer, PagedKvArena};
use crate::inkling2::swa_ring::SwaRingManager;
use crate::{ModelRunner, StepInput};

use super::MuseGlimmerRank;
use super::layers::embed_rows;
use super::parts::{Part, PassParts, TapStage, TwoParts};

/// Passes that may lie at the next board: one in work, one waiting.
const ROW_SLOTS: usize = 2;
/// Passes whose chat memory may wait at home: the first board is two passes ahead.
const KEPT_SLOTS: usize = 3;
const NEIGHBOUR_GONE: &str = "relay: the board at the other end has stopped";
/// A helper holds one chat, the one that is read, always in the same place. Home has more places than a helper.
const HELPER_SLOT: i32 = 0;

/// How large the parcels of a relay can be.
#[derive(Clone, Copy)]
pub(super) struct ParcelSizes {
    /// Rows of one part of a pass that one card computes, and the bytes of a row.
    rows: usize,
    row_bytes: usize,
    /// Blocks of chat memory that a pass touches, and the bytes of one in a layer's K or V.
    blocks: usize,
    block_bytes: usize,
}

impl ParcelSizes {
    pub(super) fn new(
        max_step_tokens: usize,
        ranks: usize,
        hidden: usize,
        block_size: usize,
        block_bytes: usize,
    ) -> Self {
        Self {
            rows: PassParts::most_own_rows(max_step_tokens, ranks),
            row_bytes: hidden * 2,
            blocks: max_step_tokens.div_ceil(block_size) + 1,
            block_bytes,
        }
    }

    /// The rows of a pass, both parts of it, on the way to the next board.
    fn rows(&self) -> usize {
        2 * self.rows * self.row_bytes
    }

    /// What home gets of `layers` layers, `taps` of which the drafter reads.
    fn kept(&self, layers: usize, taps: usize) -> usize {
        taps * self.rows * self.row_bytes + 2 * layers * self.blocks * self.block_bytes
    }

    /// What the ways into home take of its card, when the boards run `legs` and home the last of them. 0: no relay.
    pub(super) fn at_home(&self, legs: &[Range<usize>], tapped: &[usize]) -> usize {
        let Some((_, helpers)) = legs.split_last() else {
            return 0;
        };
        let taps = |leg: &Range<usize>| tapped.iter().filter(|&t| leg.contains(t)).count();
        let kept: usize = helpers
            .iter()
            .map(|leg| self.kept(leg.len(), taps(leg)))
            .sum();
        ROW_SLOTS * self.rows() + KEPT_SLOTS * kept
    }
}

/// Something has been sent into a slot; the event says when it is there.
struct Parcel {
    slot: usize,
    landed: Event,
}

/// The receiving end of a way between two cards.
struct Inbox {
    slots: Vec<DeviceBuffer>,
    parcels: Receiver<Parcel>,
    free: Sender<Parcel>,
    open: Option<Parcel>,
}

/// What the sending end needs to know of an `Inbox`.
pub struct Door {
    slots: Vec<DeviceMutPtr>,
    bytes: usize,
    parcels: Sender<Parcel>,
    free: (Sender<Parcel>, Receiver<Parcel>),
}

impl Inbox {
    fn new(sess: &Session, slots: usize, bytes: usize) -> Result<(Self, Door)> {
        let slots = (0..slots)
            .map(|_| Ok(sess.alloc_buffer(bytes)?))
            .collect::<Result<Vec<_>>>()?;
        let (parcel_tx, parcels) = channel();
        let (free, free_rx) = channel();
        let door = Door {
            slots: slots.iter().map(DeviceMutPtr::from_buf).collect(),
            bytes,
            parcels: parcel_tx,
            free: (free.clone(), free_rx),
        };
        let inbox = Self {
            slots,
            parcels,
            free,
            open: None,
        };
        Ok((inbox, door))
    }

    /// Waits for the next parcel; what `stream` does from now on finds it in place.
    fn open(&mut self, stream: OnecatStream) -> Result<DeviceMutPtr> {
        ensure!(
            self.open.is_none(),
            "relay: the parcel before is still open"
        );
        let parcel = self.parcels.recv().context(NEIGHBOUR_GONE)?;
        ops_mem::stream_wait_event(stream, &parcel.landed)?;
        let at = DeviceMutPtr::from_buf(&self.slots[parcel.slot]);
        self.open = Some(parcel);
        Ok(at)
    }

    /// Gives the slot back. Everything that read it must have run.
    fn close(&mut self) -> Result<()> {
        match self.open.take() {
            Some(parcel) => self.free.send(parcel).ok().context(NEIGHBOUR_GONE),
            None => Ok(()),
        }
    }
}

impl Inbox {
    /// Closes the way after a failure. What is still coming in lands in memory that is not given back.
    fn leave(self) {
        std::mem::forget(self.slots);
    }
}

/// The sending end. A parcel is packed in `stage` and leaves beside the computing.
struct Outbox {
    stage: DeviceBuffer,
    /// The last parcel has left `stage`.
    left: Event,
    slots: Vec<DeviceMutPtr>,
    parcels: Sender<Parcel>,
    free: Receiver<Parcel>,
    copy: Stream,
}

impl Outbox {
    fn new(sess: &Session, door: Door) -> Result<Self> {
        let (fill, free) = door.free;
        for slot in 0..door.slots.len() {
            let landed = Event::new(sess, false)?;
            fill.send(Parcel { slot, landed })
                .ok()
                .context(NEIGHBOUR_GONE)?;
        }
        Ok(Self {
            stage: sess.alloc_buffer(door.bytes)?,
            left: Event::new(sess, false)?,
            slots: door.slots,
            parcels: door.parcels,
            free,
            copy: Stream::new(sess, false)?,
        })
    }

    /// What `stream` does from now on may write into `stage`.
    fn wait_until_empty(&self, stream: OnecatStream) -> Result<()> {
        ops_mem::stream_wait_event(stream, &self.left)
    }

    /// Sends the first `bytes` of `stage`. Everything that wrote them must have run.
    fn send(&self, bytes: usize) -> Result<()> {
        ensure!(
            bytes <= self.stage.len(),
            "relay: a parcel of {bytes} bytes is too long"
        );
        let parcel = self.free.recv().context(NEIGHBOUR_GONE)?;
        let stream = self.copy.raw();
        let to = self.slots[parcel.slot];
        ops_mem::memcpy_d2d_over_pcie_async(to, DevicePtr::from_buf(&self.stage), bytes, stream)?;
        ops_mem::event_record(&parcel.landed, stream)?;
        ops_mem::event_record(&self.left, stream)?;
        self.parcels.send(parcel).ok().context(NEIGHBOUR_GONE)
    }

    /// Closes the way after a failure. What is still leaving comes from memory that is not given back.
    fn leave(self) {
        std::mem::forget((self.stage, self.copy));
    }
}

/// Where the chat memory of one layer lies on a card.
#[derive(Clone, Copy)]
pub struct LayerMemory {
    k: DeviceMutPtr,
    v: DeviceMutPtr,
}

/// The chat memory of a helper's card, for the layers of its leg.
struct HelperMemory {
    ring_blocks: usize,
    layers: Vec<LayerMemory>,
}

/// The ways of a helper's card, to and from the cards with its number on the other boards.
pub struct HelperWires {
    pub leg: Range<usize>,
    /// Takes this card's door for rows to the board before; the first board has none.
    rows_in: Option<Sender<Door>>,
    rows_out: Receiver<Door>,
    kept_out: Receiver<Door>,
    memory: Sender<HelperMemory>,
    taps: Receiver<Vec<usize>>,
    asks: Sender<usize>,
    refilled: Receiver<Event>,
}

/// The ways between home's card and the helpers' cards with its number.
pub struct HomeWires {
    leg: Range<usize>,
    rows_in: Sender<Door>,
    helpers: Vec<HomeEnd>,
}

struct HomeEnd {
    leg: Range<usize>,
    kept_in: Sender<Door>,
    memory: Receiver<HelperMemory>,
    taps: Sender<Vec<usize>>,
    asks: Receiver<usize>,
    refilled: Sender<Event>,
}

/// The ways of the cards with one number, for boards that run `legs` one after another; the last one is home.
pub fn relay_wires(legs: &[Range<usize>]) -> Result<(Vec<HelperWires>, HomeWires)> {
    let Some((home, helpers)) = legs.split_last().filter(|(_, h)| !h.is_empty()) else {
        bail!("relay: needs two boards or more");
    };
    let (mut wires, mut ends) = (Vec::new(), Vec::new());
    let mut rows_in = None;
    for leg in helpers {
        let (rows_tx, rows_out) = channel();
        let (kept_in, kept_out) = channel();
        let (memory_tx, memory) = channel();
        let (taps_tx, taps) = channel();
        let (asks_tx, asks) = channel();
        let (refilled_tx, refilled) = channel();
        wires.push(HelperWires {
            leg: leg.clone(),
            rows_in: rows_in.replace(rows_tx),
            rows_out,
            kept_out,
            memory: memory_tx,
            taps,
            asks: asks_tx,
            refilled,
        });
        ends.push(HomeEnd {
            leg: leg.clone(),
            kept_in,
            memory,
            taps: taps_tx,
            asks,
            refilled: refilled_tx,
        });
    }
    let home = HomeWires {
        leg: home.clone(),
        rows_in: rows_in.context("relay: no helper")?,
        helpers: ends,
    };
    Ok((wires, home))
}

/// What home does beside its layers in every pass, counted in layers: it prepares the drafter's memory and takes in what the
/// helpers send (15 of 143 ms in passes of 1,536 rows, where a layer takes 6.8).
const HOME_BESIDE: usize = 2;

/// The legs of `boards` boards for a model of `layers` layers, so that all of them need the same time; the last one is home.
pub fn relay_legs(layers: usize, boards: usize) -> Vec<Range<usize>> {
    let end = |b: usize| (b * (layers + HOME_BESIDE)).div_ceil(boards).min(layers);
    (0..boards).map(|b| end(b)..end(b + 1)).collect()
}

/// This card's part in the relay.
pub(super) enum Relay {
    Helper(Helper),
    Home(Home),
}

pub(super) struct Helper {
    leg: Range<usize>,
    from: Option<Inbox>,
    rows: Outbox,
    kept: Outbox,
    taps: Vec<usize>,
    asks: Sender<usize>,
    refilled: Receiver<Event>,
}

pub(super) struct Home {
    leg: Range<usize>,
    from: Inbox,
    helpers: Vec<KeptFrom>,
    copy: Stream,
    armed: Option<Pass>,
}

struct KeptFrom {
    leg: Range<usize>,
    inbox: Inbox,
    memory: Vec<LayerMemory>,
    taps: Vec<usize>,
    asks: Receiver<usize>,
    refilled: Sender<Event>,
}

/// The one sequence of a relayed pass.
#[derive(Clone, Debug)]
struct Pass {
    /// Tokens in the chat memory before the pass.
    start: usize,
    rows: usize,
    state_slot: i32,
    table: Vec<i32>,
    /// The helpers lack the chat's memory up to `start`.
    refill: bool,
}

/// The fewest rows of a pass that the boards can share.
pub fn relay_least_rows() -> usize {
    PassParts::min_rows()
}

/// Whether the boards can share `input`: a prompt pass of one sequence, long enough to run in two parts, without pictures and
/// adapters.
pub fn relay_takes(input: &StepInput) -> bool {
    let rows = input.num_tokens;
    input.num_seqs == 1
        && !input.is_pure_decode
        && usize::try_from(rows).is_ok_and(|rows| rows >= relay_least_rows())
        && input.vision_inputs.is_empty()
        && input.lora_adapter_ids.is_empty()
        && input.positions.first().copied() == input.seq_lens.first().map(|end| end - rows)
}

impl Pass {
    fn of(input: &StepInput, refill: bool) -> Result<Self> {
        ensure!(
            relay_takes(input),
            "relay: the boards cannot share this step"
        );
        let rows = usize::try_from(input.num_tokens)?;
        let start = usize::try_from(*input.positions.first().context("relay: no position")?)?;
        let table = input
            .block_table
            .get(..usize::try_from(input.max_blocks_per_seq)?)
            .context("relay: no block table")?;
        Ok(Self {
            start,
            rows,
            state_slot: *input.state_slots.first().context("relay: no state slot")?,
            table: table.to_vec(),
            refill,
        })
    }

    /// The blocks the pass writes, counted along the chat.
    fn blocks(&self, block_size: usize) -> Range<usize> {
        self.start / block_size..(self.start + self.rows).div_ceil(block_size)
    }
}

/// `input` as a helper runs it: the chat in the helper's own place.
fn in_helper_slot(input: &StepInput) -> StepInput {
    StepInput {
        state_slots: vec![HELPER_SLOT; input.state_slots.len()],
        reset_state_slots: vec![HELPER_SLOT; input.reset_state_slots.len()],
        ..input.clone()
    }
}

/// A run of blocks that lie side by side: the first one and how many.
type Run = (usize, usize);

fn runs(blocks: impl Iterator<Item = usize>) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for block in blocks {
        match out.last_mut() {
            Some((first, count)) if *first + *count == block => *count += 1,
            _ => out.push((block, 1)),
        }
    }
    out
}

/// One chat's memory on this card.
struct ChatMemory<'a> {
    rank: &'a MuseGlimmerRank,
    ring: &'a SwaRingManager,
    /// The first block of the chat's ring.
    ring_at: usize,
    pass: &'a Pass,
}

impl ChatMemory<'_> {
    fn block_size(&self) -> usize {
        self.ring.block_size
    }

    /// Where the blocks `blocks` of the chat lie in the memory of `layer`.
    fn runs(&self, layer: usize, blocks: Range<usize>) -> Result<Vec<Run>> {
        if self.rank.shared.layers[layer].in_swa_ring {
            ensure!(
                blocks.len() <= self.ring.ring_blocks,
                "relay: more blocks than a ring has"
            );
            let n = self.ring.ring_blocks;
            return Ok(runs(blocks.map(|b| self.ring_at + b % n)));
        }
        let ids = self
            .pass
            .table
            .get(blocks)
            .context("relay: the block table is too short")?;
        ensure!(
            ids.iter().all(|&b| b >= 0),
            "relay: a block without a place"
        );
        Ok(runs(ids.iter().map(|&b| b as usize)))
    }

    fn arena(&self, layer: usize) -> &PagedKvArena {
        if self.rank.shared.layers[layer].in_swa_ring {
            &self.ring.arena
        } else {
            &self.rank.shared.kv_arena
        }
    }

    fn at(&self, layer: usize) -> LayerMemory {
        self.rank.layer_memory(self.ring, layer)
    }

    /// Bytes of a parcel with `blocks` blocks of the layers `leg`.
    fn parcel_bytes(&self, leg: &Range<usize>, blocks: &Range<usize>) -> usize {
        leg.clone()
            .map(|l| 2 * blocks.len() * self.arena(l).data_bytes_per_block)
            .sum()
    }

    /// Copies `blocks` of the layers `leg` into the parcel at `parcel`, or out of it: per layer the keys, then the values.
    fn copy(
        &self,
        leg: &Range<usize>,
        blocks: &Range<usize>,
        parcel: DeviceMutPtr,
        pack: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut at = parcel;
        for layer in leg.clone() {
            let bytes = self.arena(layer).data_bytes_per_block;
            let runs = self.runs(layer, blocks.clone())?;
            let memory = self.at(layer);
            for side in [memory.k, memory.v] {
                for &(first, count) in &runs {
                    let here = side.byte_add(first * bytes);
                    let (to, from) = if pack { (at, here) } else { (here, at) };
                    ops_mem::memcpy_d2d_async(to, from.as_const(), count * bytes, stream)?;
                    at = at.byte_add(count * bytes);
                }
            }
        }
        Ok(())
    }
}

impl MuseGlimmerRank {
    fn layer_memory(&self, ring: &SwaRingManager, layer: usize) -> LayerMemory {
        let l = &self.shared.layers[layer];
        let arena = if l.in_swa_ring {
            &ring.arena
        } else {
            &self.shared.kv_arena
        };
        let kv = arena.layer(l.kv_layer);
        LayerMemory {
            k: DeviceMutPtr::from_buf(&kv.k_cache),
            v: DeviceMutPtr::from_buf(&kv.v_cache),
        }
    }

    /// The layers behind which the drafter reads, among `leg`.
    fn tapped_layers(&self, leg: &Range<usize>) -> Vec<usize> {
        let Some(df) = self.dflash2.as_ref() else {
            return Vec::new();
        };
        leg.clone()
            .filter(|&l| df.shared.tap_of_layer(l).is_some())
            .collect()
    }

    fn relay_ready(&self) -> Result<&SwaRingManager> {
        let ring = self
            .swa_ring
            .as_ref()
            .context("relay: needs the ring of the window layers")?;
        ensure!(
            !ring.arena.kv_codec_kind.has_scales()
                && !self.shared.kv_arena.kv_codec_kind.has_scales(),
            "relay: only with a chat memory in FP16"
        );
        ensure!(
            self.scratch.parts.as_ref().is_some_and(PassParts::ready),
            "relay: needs passes in two parts on linked cards"
        );
        Ok(ring)
    }

    fn parcel_sizes(&self, ring: &SwaRingManager, max_step_tokens: usize) -> ParcelSizes {
        ParcelSizes::new(
            max_step_tokens,
            self.shared.tp_size,
            self.shared.hidden_size as usize,
            ring.block_size,
            ring.arena.data_bytes_per_block,
        )
    }

    /// Joins the relay as a helper. All cards of a number join at the same time; each opens its doors before it waits.
    pub fn relay_join_helper(
        &mut self,
        sess: &Session,
        wires: HelperWires,
        max_step_tokens: usize,
    ) -> Result<()> {
        let ring = self.relay_ready()?;
        let sizes = self.parcel_sizes(ring, max_step_tokens);
        let from = match wires.rows_in {
            Some(to_board_before) => {
                let (inbox, door) = Inbox::new(sess, ROW_SLOTS, sizes.rows())?;
                to_board_before.send(door).ok().context(NEIGHBOUR_GONE)?;
                Some(inbox)
            }
            None => None,
        };
        let memory = HelperMemory {
            ring_blocks: ring.ring_blocks,
            layers: wires
                .leg
                .clone()
                .map(|l| self.layer_memory(ring, l))
                .collect(),
        };
        wires.memory.send(memory).ok().context(NEIGHBOUR_GONE)?;
        let taps = wires.taps.recv().context(NEIGHBOUR_GONE)?;
        let rows = Outbox::new(sess, wires.rows_out.recv().context(NEIGHBOUR_GONE)?)?;
        let kept = Outbox::new(sess, wires.kept_out.recv().context(NEIGHBOUR_GONE)?)?;
        self.relay = Some(Relay::Helper(Helper {
            leg: wires.leg,
            from,
            rows,
            kept,
            taps,
            asks: wires.asks,
            refilled: wires.refilled,
        }));
        Ok(())
    }

    /// Joins the relay as the board that writes.
    pub(super) fn join_home(
        &mut self,
        sess: &Session,
        wires: HomeWires,
        max_step_tokens: usize,
    ) -> Result<()> {
        let ring = self.relay_ready()?;
        let sizes = self.parcel_sizes(ring, max_step_tokens);
        let (from, door) = Inbox::new(sess, ROW_SLOTS, sizes.rows())?;
        wires.rows_in.send(door).ok().context(NEIGHBOUR_GONE)?;
        let mut helpers = Vec::new();
        for end in wires.helpers {
            let taps = self.tapped_layers(&end.leg);
            let (inbox, door) =
                Inbox::new(sess, KEPT_SLOTS, sizes.kept(end.leg.len(), taps.len()))?;
            end.kept_in.send(door).ok().context(NEIGHBOUR_GONE)?;
            end.taps.send(taps.clone()).ok().context(NEIGHBOUR_GONE)?;
            helpers.push((end, inbox, taps));
        }
        let helpers = helpers
            .into_iter()
            .map(|(end, inbox, taps)| {
                let memory = end.memory.recv().context(NEIGHBOUR_GONE)?;
                // A block of a chat has one number for all boards, also in the ring of the window layers.
                ensure!(
                    memory.ring_blocks == ring.ring_blocks,
                    "relay: rings of {} blocks at a helper, {} at home",
                    memory.ring_blocks,
                    ring.ring_blocks
                );
                Ok(KeptFrom {
                    memory: memory.layers,
                    leg: end.leg,
                    inbox,
                    taps,
                    asks: end.asks,
                    refilled: end.refilled,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.relay = Some(Relay::Home(Home {
            leg: wires.leg,
            from,
            helpers,
            copy: Stream::new(sess, false)?,
            armed: None,
        }));
        Ok(())
    }

    /// The pass that is prepared next runs in relay.
    pub(super) fn arm_relay(&mut self, input: &StepInput, refill: bool) -> Result<()> {
        let pass = Pass::of(input, refill)?;
        let Some(Relay::Home(home)) = self.relay.as_mut() else {
            bail!("relay: this card has not joined as home");
        };
        home.armed = Some(pass);
        Ok(())
    }

    pub(super) fn relay_armed(&self) -> bool {
        matches!(&self.relay, Some(Relay::Home(home)) if home.armed.is_some())
    }

    /// Gives the slots of the pass back once the stream has run dry. After a failure this card leaves the relay instead: the
    /// others find their ways closed and stop too.
    pub(super) fn end_relay_pass(&mut self, completed: bool) -> Result<()> {
        let Some(Relay::Home(mut home)) = self.relay.take() else {
            bail!("relay: this card has not joined as home");
        };
        if !completed {
            home.from.leave();
            home.helpers.into_iter().for_each(|h| h.inbox.leave());
            return Ok(());
        }
        home.from.close()?;
        home.helpers.iter_mut().try_for_each(|h| h.inbox.close())?;
        self.relay = Some(Relay::Home(home));
        Ok(())
    }

    /// The layers `leg` of the staged pass, between `rows_in` (the rows of the board before, where there is one) and
    /// `rows_out`. Behind it `after` runs with the pass.
    #[allow(clippy::too_many_arguments)]
    fn run_leg(
        &self,
        sess: &Session,
        comm: &Comm,
        pass: &Pass,
        leg: &Range<usize>,
        words: bool,
        rows_in: Option<DeviceMutPtr>,
        rows_out: Option<&Outbox>,
        tap_stage: Option<TapStage<'_>>,
        after: impl FnOnce(&TwoParts<'_>, &[Part; 2]) -> Result<()>,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (&*self.shared, &self.scratch);
        let staged = sc.parts.as_ref().context("relay: no passes in two parts")?;
        let parts = staged
            .staged_parts()
            .context("relay: the pass was not cut in two")?;
        let ptrs = self.step_ptrs();
        let run = TwoParts {
            sess,
            comm,
            sh,
            sc,
            swa_kv: self.swa_ring.as_ref().map(|r| &r.arena),
            df_shared: self.dflash2.as_ref().map(|d| d.shared.as_ref()),
            df_aux_taps: self.dflash2.as_ref().map(|d| d.d_aux_taps.as_slice()),
            tap_stage,
            staged,
            ptrs: &ptrs,
            max_blocks_per_seq: i32::try_from(pass.table.len())?,
            words,
            stream,
        };
        let (rows, row) = (i32::try_from(pass.rows)?, run.row_bytes());
        let own = run.own_rows(&parts);
        let (hidden, residual) = (
            DeviceMutPtr::from_buf(&sc.d_hidden),
            DeviceMutPtr::from_buf(&sc.d_residual),
        );
        // Both parts of the normed rows, then both parts of the residual.
        let copy_own = |parcel: DeviceMutPtr, pack: bool| -> Result<()> {
            let mut at = parcel;
            for buf in [hidden, residual] {
                for (first, count) in own {
                    let here = buf.byte_add(first * row);
                    let (to, from) = if pack { (at, here) } else { (here, at) };
                    ops_mem::memcpy_d2d_async(to, from.as_const(), count * row, stream)?;
                    at = at.byte_add(count * row);
                }
            }
            Ok(())
        };
        match rows_in {
            Some(at) => {
                copy_own(at, false)?;
                run.share_hidden(&parts)?;
            }
            None => embed_rows(sess, Some(comm), sh, sc, ptrs.token_ids, rows, None, stream)?,
        }
        let done = run.run(leg.clone(), &mut LayerCancelPacer::new(None, rows))?;
        ensure!(done, "relay: a leg was given up");
        if let Some(out) = rows_out {
            out.wait_until_empty(stream)?;
            copy_own(DeviceMutPtr::from_buf(&out.stage), true)?;
        }
        after(&run, &parts)
    }

    /// One pass on a helper: prepares it, runs the leg and hands everything on. After a failure this card has left the relay,
    /// and its memory must not be given back while others may still write into it.
    pub fn relay_leg(
        &mut self,
        sess: &Session,
        comm: &Comm,
        input: &StepInput,
        refill: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(Relay::Helper(mut helper)) = self.relay.take() else {
            bail!("relay: this card has not joined as a helper");
        };
        let res = self.helper_pass(&mut helper, sess, comm, input, refill, stream);
        if res.is_ok() {
            self.relay = Some(Relay::Helper(helper));
        } else {
            helper.from.into_iter().for_each(Inbox::leave);
            helper.rows.leave();
            helper.kept.leave();
        }
        res
    }

    fn helper_pass(
        &mut self,
        helper: &mut Helper,
        sess: &Session,
        comm: &Comm,
        input: &StepInput,
        refill: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let input = in_helper_slot(input);
        let pass = Pass::of(&input, refill)?;
        self.prepare_step(sess, &input, stream)?;
        let ring_at = self.ring_of(pass.state_slot)?;
        let refilled = if refill {
            helper.asks.send(ring_at).ok().context(NEIGHBOUR_GONE)?;
            let event = helper.refilled.recv().context(NEIGHBOUR_GONE)?;
            ops_mem::stream_wait_event(stream, &event)?;
            Some(event)
        } else {
            None
        };
        let rows_in = helper.from.as_mut().map(|f| f.open(stream)).transpose()?;
        let ring = self.swa_ring.as_ref().context("relay: no ring")?;
        let memory = ChatMemory {
            rank: self,
            ring,
            ring_at,
            pass: &pass,
        };
        let blocks = pass.blocks(memory.block_size());
        let (mut rows_bytes, mut kept_bytes) = (0, 0);
        self.run_leg(
            sess,
            comm,
            &pass,
            &helper.leg,
            true,
            rows_in,
            Some(&helper.rows),
            Some(TapStage {
                buf: &helper.kept.stage,
                layers: &helper.taps,
                empty: &helper.kept.left,
            }),
            |run, parts| {
                rows_bytes = 2 * run.tap_at(1, 0, parts);
                let taps_bytes = run.tap_at(helper.taps.len(), 0, parts);
                kept_bytes = taps_bytes + memory.parcel_bytes(&helper.leg, &blocks);
                ensure!(
                    kept_bytes <= helper.kept.stage.len(),
                    "relay: no room for {kept_bytes} bytes"
                );
                helper.kept.wait_until_empty(stream)?;
                let at = DeviceMutPtr::from_buf_offset(&helper.kept.stage, taps_bytes);
                memory.copy(&helper.leg, &blocks, at, true, stream)
            },
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        drop(refilled);
        if let Some(from) = helper.from.as_mut() {
            from.close()?;
        }
        helper.rows.send(rows_bytes)?;
        helper.kept.send(kept_bytes)
    }

    /// The first block of the ring of `state_slot`.
    fn ring_of(&mut self, state_slot: i32) -> Result<usize> {
        let ring = self.swa_ring.as_mut().context("relay: no ring")?;
        Ok(ring.bind_slot(state_slot)? * ring.ring_blocks)
    }

    /// Home's leg of the armed pass, with everything the helpers send. Leaves the last layer's normed rows in `d_hidden`.
    pub(super) fn home_leg(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        words: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let comm = comm.context("relay: needs linked cards")?;
        let Some(Relay::Home(mut home)) = self.relay.take() else {
            bail!("relay: this card has not joined as home");
        };
        let res = self.home_pass(&mut home, sess, comm, words, stream);
        self.relay = Some(Relay::Home(home));
        res
    }

    fn home_pass(
        &mut self,
        home: &mut Home,
        sess: &Session,
        comm: &Comm,
        words: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let pass = home.armed.take().context("relay: no pass is armed")?;
        let ring_at = self.ring_of(pass.state_slot)?;
        let ring = self.swa_ring.as_ref().context("relay: no ring")?;
        let memory = ChatMemory {
            rank: self,
            ring,
            ring_at,
            pass: &pass,
        };
        if pass.refill {
            // What this card's stream still does to the chat's memory comes first.
            let settled = Event::new(sess, false)?;
            ops_mem::event_record(&settled, stream)?;
            ops_mem::stream_wait_event(home.copy.raw(), &settled)?;
            for helper in &home.helpers {
                self.refill(helper, &memory, home.copy.raw())?;
                let done = Event::new(sess, false)?;
                ops_mem::event_record(&done, home.copy.raw())?;
                helper.refilled.send(done).ok().context(NEIGHBOUR_GONE)?;
            }
        }
        let rows_in = home.from.open(stream)?;
        let blocks = pass.blocks(memory.block_size());
        let helpers = &mut home.helpers;
        self.run_leg(
            sess,
            comm,
            &pass,
            &home.leg,
            words,
            Some(rows_in),
            None,
            None,
            |run, parts| {
                for helper in helpers {
                    let at = helper.inbox.open(stream)?;
                    for (nth, &layer) in helper.taps.iter().enumerate() {
                        for p in 0..parts.len() {
                            let rows = at.byte_add(run.tap_at(nth, p, parts));
                            run.share_tap(layer, p, parts, rows.as_const())?;
                        }
                    }
                    let kept = at.byte_add(run.tap_at(helper.taps.len(), 0, parts));
                    memory.copy(&helper.leg, &blocks, kept, false, stream)?;
                }
                run.drafter_rows_wait()
            },
            stream,
        )
    }

    /// Sends a helper the chat's memory in front of the pass: everything the global layers have, the last window of the others.
    fn refill(
        &self,
        helper: &KeptFrom,
        memory: &ChatMemory<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let there = helper.asks.recv().context(NEIGHBOUR_GONE)?;
        let size = memory.block_size();
        let end = memory.pass.start.div_ceil(size);
        let window = memory.pass.start.saturating_sub(memory.ring.max_swa_window) / size;
        for (layer, to) in helper.leg.clone().zip(&helper.memory) {
            let in_ring = self.shared.layers[layer].in_swa_ring;
            let bytes = memory.arena(layer).data_bytes_per_block;
            let from = memory.at(layer);
            for (first, count) in memory.runs(layer, if in_ring { window..end } else { 0..end })? {
                // Block numbers are the same on all boards, but for the ring the chat has.
                let first_there = if in_ring {
                    first - memory.ring_at + there
                } else {
                    first
                };
                for (from, to) in [(from.k, to.k), (from.v, to.v)] {
                    ops_mem::memcpy_d2d_over_pcie_async(
                        to.byte_add(first_there * bytes),
                        from.byte_add(first * bytes).as_const(),
                        count * bytes,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legs_cover_all_layers_once() {
        assert_eq!(relay_legs(52, 3), [0..18, 18..36, 36..52]);
        assert_eq!(relay_legs(52, 2), [0..27, 27..52]);
        for boards in 2..6 {
            let legs = relay_legs(52, boards);
            assert_eq!(legs.iter().map(ExactSizeIterator::len).sum::<usize>(), 52);
            assert!(legs.windows(2).all(|w| w[0].end == w[1].start));
            let (home, helpers) = legs.split_last().unwrap();
            for helper in helpers {
                assert!(helper.len().abs_diff(helpers[0].len()) <= 1);
                // Home has the fewest layers, and what it does beside them does not make it the slowest.
                assert!(home.len() < helper.len() && home.len() + HOME_BESIDE <= helpers[0].len());
            }
        }
    }

    #[test]
    fn the_ways_into_home_are_counted_before_the_chat_memory() {
        // Passes of 4,096 rows on four cards, blocks of 16 tokens, two KV heads of 128 a card in FP16: 257 blocks of 8 KiB.
        let sizes = ParcelSizes::new(4096, 4, 6656, 16, 16 * 2 * 128 * 2);
        let (row, block) = (6656 * 2, 8192);
        assert_eq!(sizes.at_home(&[], &[1, 13]), 0);
        // Home runs the last 16 of 52 layers; the drafter reads behind three layers of the helpers.
        let legs = [0..18, 18..36, 36..52];
        let rows_in = 2 * (2 * 1026 * row);
        let kept = 3 * (3 * 1026 * row + 36 * 2 * 257 * block);
        assert_eq!(sizes.at_home(&legs, &[1, 13, 25, 37, 49]), rows_in + kept);
    }

    #[test]
    fn blocks_side_by_side_are_one_run() {
        assert_eq!(
            runs([4, 5, 6, 9, 10, 3].into_iter()),
            [(4, 3), (9, 2), (3, 1)]
        );
        // A ring of 385 blocks that begins at 770: the pass goes over its end.
        let ring = |b: std::ops::Range<usize>| runs(b.map(|b| 770 + b % 385));
        assert_eq!(ring(300..500), [(1070, 85), (770, 115)]);
        assert_eq!(ring(385..641), [(770, 256)]);
    }

    fn step(start: i32, rows: i32) -> StepInput {
        StepInput {
            positions: (start..start + rows).collect(),
            block_table: (100..200).collect(),
            max_blocks_per_seq: 100,
            token_ids: vec![1; rows as usize],
            slot_mapping: Vec::new(),
            seq_lens: vec![start + rows],
            query_start_loc: vec![0, rows],
            state_slots: vec![3],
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
        }
    }

    #[test]
    fn a_pass_writes_the_blocks_of_its_rows() {
        let pass = Pass::of(&step(0, 1100), false).expect("a pass");
        assert_eq!((pass.start, pass.blocks(16)), (0, 0..69));
        // The pass before ended inside block 68: this one writes on in it.
        let pass = Pass::of(&step(1100, 1100), true).expect("a pass");
        assert_eq!(
            (pass.start, pass.blocks(16), pass.refill),
            (1100, 68..138, true)
        );
    }

    #[test]
    fn a_pass_that_is_not_one_prompt_is_refused() {
        let two = StepInput {
            num_seqs: 2,
            ..step(0, 1100)
        };
        assert!(Pass::of(&two, false).is_err());
        let mut shifted = step(16, 1100);
        shifted.positions[0] = 17;
        assert!(Pass::of(&shifted, false).is_err());
        // In one piece a pass has no parts to hand on.
        assert!(!relay_takes(&step(0, 1024)) && relay_takes(&step(0, 1025)));
        let adapted = StepInput {
            lora_adapter_ids: vec![1],
            ..step(0, 1100)
        };
        assert!(!relay_takes(&adapted));
    }

    #[test]
    fn a_helper_reads_every_chat_in_its_own_place() {
        let at_home = StepInput {
            state_slots: vec![9],
            reset_state_slots: vec![9],
            ..step(16, 1100)
        };
        let there = in_helper_slot(&at_home);
        assert_eq!(
            (there.state_slots, there.reset_state_slots),
            (vec![0], vec![0])
        );
        assert_eq!(
            (there.positions, there.block_table),
            (at_home.positions, at_home.block_table)
        );
        assert!(in_helper_slot(&step(16, 1100)).reset_state_slots.is_empty());
    }

    #[test]
    fn each_helper_talks_to_the_next_board_and_to_home() {
        let (helpers, home) = relay_wires(&relay_legs(52, 3)).expect("wires");
        assert_eq!(helpers.len(), 2);
        assert!(helpers[0].rows_in.is_none() && helpers[1].rows_in.is_some());
        assert_eq!(
            home.helpers
                .iter()
                .map(|h| h.leg.clone())
                .collect::<Vec<_>>(),
            [0..18, 18..36]
        );
        assert_eq!(home.leg, 36..52);
        assert!(relay_wires(&[0..52]).is_err());
        // A board that is gone is an error at the other end, not a wait without end.
        drop(helpers);
        assert!(home.helpers[0].asks.recv().is_err());
    }
}
