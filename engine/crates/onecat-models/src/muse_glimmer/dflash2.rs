// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — DFlash-2 parallel-block speculative decoding lifecycle for `MuseGlimmerRank`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ops::Range;

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session, mg_arm_set};

use onecat_plan::SM70ExecutionPlan;
use onecat_weights::{MuseGlimmerPackMeta, WeightArena};
use tracing::{info, warn};

use crate::blocks::dflash2::{DFlash2DraftHeadMode, DFlash2HostConfig, DFlash2Meta};
use crate::blocks::dflash2::{SharedRows, rows_in_sight};
use crate::blocks::mg_clock::{MG_ARM_GRAPH_BIT, MgClock};
use crate::blocks::{DFlash2RoundLayout, SharedDFlash2Engine};
use crate::{
    DraftTree, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, ModelRunner, MtpRoundInput,
    MtpSyncInput, StepInput, WidthChoice, spec_graph_key,
};

use super::layers::forward_backbone;
use super::parts::{Part, TAP_SLOT};
use super::sure::{drafts_worth, width_worth};
use super::tree::heat;
use super::types::StepPtrs;
use super::{MuseGlimmerRank, WIDE_COPY_STEPS};

/// The rows before the drafter's window that `ONECAT_MG_DFSKIP` keeps all the same: a round's drafts begin a few rows
/// apart.
const SPARE_SIGHT: usize = 16;

/// Who launches the drafter's sync after a check.
pub(super) enum SyncOrder {
    /// The round itself, before it returns.
    InRound,
    /// The caller of the next round, once its sampling is on the stream.
    HoldNext,
    /// The check of `layout` has run; its sync waits for the caller.
    Held {
        layout: DFlash2RoundLayout,
        sync_key: u64,
    },
}

/// What the check of a round has left on the card.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CheckLeaves {
    /// Hidden rows in `scratch.d_hidden`; the head has not run.
    Hidden,
    /// The head's product in `lm_head.d_logits`, neither capped nor masked.
    Scores,
    /// The best word of every row in `d_verify_out_ids`.
    Words,
}

/// Per-rank limits already resolved by the target. Prepare both sets of
/// optional drafter operations before measuring free memory for KV.
pub(super) struct DraftSetup {
    pub rank: usize,
    pub max_pos: usize,
    pub max_step_tokens: usize,
    pub max_batch: usize,
    pub df_max_batch: usize,
    pub df_steps: usize,
    pub head_scale: Option<f32>,
}

impl DraftSetup {
    pub(super) fn load(
        self,
        sess: &Session,
        arena: &WeightArena,
        dm: Option<&DFlash2Meta>,
        meta: &MuseGlimmerPackMeta,
        plan: &SM70ExecutionPlan,
        stream: OnecatStream,
    ) -> Result<(Option<SharedDFlash2Engine>, bool)> {
        let Some(dm) = dm else {
            return Ok((None, false));
        };
        let mut df = SharedDFlash2Engine::init_without_kv(
            sess,
            arena,
            dm,
            DFlash2HostConfig {
                hidden_size: meta.hidden_size as i32,
                vocab_size: meta.vocab_size as i32,
                rms_eps: meta.rms_norm_eps,
                gemma_rms_norm: false,
                rope_theta: meta.rope_theta,
                tp_size: plan.tp_size.max(1),
                rank: self.rank,
                kv_codec: plan.kv_codec,
                block_size: plan.block_size.max(1) as i32,
                total_kv_blocks: 0,
                max_pos: self.max_pos,
                max_step_tokens: self.max_step_tokens,
                max_batch: self.max_batch,
                max_blocks_per_seq_cap: 1,
                dummy_kv_block: 0,
                dummy_gdn_slot: 0,
                phys_dummy_gdn_slot: 0,
                df_max_batch: self.df_max_batch,
                df_steps: self.df_steps,
                target_layer_ids: None,
                mask_token_id: None,
                draft_head_mode: DFlash2DraftHeadMode::QpnOrCertify,
            },
            stream,
        )?;
        if let (Some(scale), Some(selector)) = (self.head_scale, df.candidate_selector.as_mut()) {
            selector.follow_head_scale(scale);
        }
        if plan.tp_size > 1 {
            df.prepare_column_draft()?;
        }
        if onecat_plan::mg_switch("ONECAT_MG_WIDECOPY")? {
            let fits = df.allow_wide_copies(WIDE_COPY_STEPS);
            if self.rank == 0 && fits {
                info!(
                    "ONECAT_MG_WIDECOPY=1: a chat that repeats earlier text has up to {WIDE_COPY_STEPS} drafts a round"
                );
            } else if self.rank == 0 {
                warn!(
                    "ONECAT_MG_WIDECOPY=1 does nothing here: the drafter's buffers hold fewer than {WIDE_COPY_STEPS} drafts; --max-concurrency 3 or more makes room"
                );
            }
        }
        if self.rank == 0 && df.draft_mode != crate::blocks::mg_clock::DraftMode::Off {
            info!(mode = ?df.draft_mode, tp = df.shared.host.tp_size, "ONECAT_MG_DRAFTER enabled for writing rounds");
        }
        let use_dfrows = plan.tp_size > 1 && onecat_plan::mg_switch("ONECAT_MG_DFROWS")?;
        if use_dfrows {
            df.prepare_own_rows(sess, stream)?;
            if self.rank == 0 {
                info!(
                    "ONECAT_MG_DFROWS=1: the cards share out what a prompt pass prepares for the drafter"
                );
            }
        }
        Ok((Some(df), use_dfrows))
    }
}

impl MuseGlimmerRank {
    #[inline]
    pub(super) fn df_ref(&self) -> Result<&SharedDFlash2Engine> {
        self.dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))
    }

    #[inline]
    pub(super) fn active_capture_k(&self) -> usize {
        let most = self
            .dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::widest_steps);
        if most == 0 {
            0
        } else {
            self.capture_spec_k.clamp(1, most)
        }
    }

    #[inline]
    fn verify_step_ptrs(
        df: &SharedDFlash2Engine,
        d_bt: DevicePtr,
        has_rope_delta: bool,
        swa: (DevicePtr, DevicePtr),
        families: DevicePtr,
    ) -> StepPtrs {
        StepPtrs {
            token_ids: df.ver_slot_ptr(0),
            positions: if has_rope_delta {
                df.ver_slot_ptr(12)
            } else {
                df.ver_slot_ptr(1)
            },
            slot_mapping: df.ver_slot_ptr(2),
            block_table: d_bt,
            seq_lens: df.ver_slot_ptr(3),
            query_start_loc: df.ver_slot_ptr(6),
            swa_slot_mapping: swa.0,
            swa_block_table: swa.1,
            families,
        }
    }

    fn families_ptr(&self, arm: i32) -> DevicePtr {
        self.row_tree
            .as_ref()
            .map_or(DevicePtr::null(), |t| t.table(arm))
    }

    pub(super) fn dflash2_prefill_sync(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref df) = self.dflash2 else {
            return Ok(());
        };
        let positions = DevicePtr::from_buf(&self.step_io.d_positions);
        let slots = df.draft_ring.map_or_else(
            || DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            |r| r.ctx_slot_mapping,
        );
        let ws = &self.scratch.d_workspace;
        let rows = input.num_tokens.max(0) as usize;
        let seen = if self.shared.skip_unseen {
            let reach = df.shared.sliding_window.max(0) as usize + SPARE_SIGHT;
            rows_in_sight(&input.writes_from, rows, reach)
        } else {
            vec![0..rows]
        };
        if self.shared.shares_drafter_rows(input.num_tokens) {
            let staged = self.scratch.parts.as_ref().and_then(|p| p.staged_parts());
            let mut parts = staged.map_or_else(
                || vec![0..rows],
                |parts| parts.iter().map(Part::rows).collect(),
            );
            // Whole parts: which rows are a rank's own hangs on where a part begins and ends.
            parts.retain(|part| {
                let meets = |piece: &Range<usize>| piece.start < part.end && part.start < piece.end;
                seen.iter().any(meets)
            });
            let rows = SharedRows {
                comm: comm.context("ONECAT_MG_DFROWS: needs linked cards")?,
                slot: TAP_SLOT,
                parts: &parts,
            };
            let scratch = df.ctx_scratch_ref();
            return df
                .shared
                .populate_from_own_rows(sess, &scratch, &rows, positions, slots, ws, stream);
        }
        for piece in seen {
            df.prefill_sync_rows(sess, piece, positions, slots, ws, stream)?;
        }
        Ok(())
    }

    pub(super) fn prepare_draft_capture(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        if let Some(ref mut swa) = self.swa_ring
            && df.draft_ring.is_some()
        {
            let (n, cap) = (bucket_size * (k + 1), self.step_io.max_blocks_per_seq_cap);
            swa.stage_graph_capture_tokens(bucket_size, n, cap, stream)?;
            df.draft_ring_slots.clear();
            df.draft_ring_slots.extend_from_slice(swa.staged_slots(n));
        }
        df.prepare_draft_capture_with_k(
            bucket_size,
            k,
            &self.step_io.d_block_table,
            &mut self.step_io.h_pad_block_table,
            stream,
        )
    }

    pub(super) fn forward_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self.df_ref()?;
        df.forward_draft(
            sess,
            comm,
            self.shared.embed_tokens,
            &self.lm_head,
            &self.step_io.d_block_table,
            &self.scratch.d_workspace,
            bucket_size,
            k,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )
    }

    pub(super) fn prepare_verify_capture(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        df.prepare_verify_capture_with_k(bucket_size, k, &self.step_io.d_block_table, stream)?;
        if let Some(ref mut swa) = self.swa_ring {
            swa.stage_graph_capture_tokens(
                bucket_size,
                bucket_size * (k + 1),
                self.step_io.max_blocks_per_seq_cap,
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn forward_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_sharded() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        let k = self.active_capture_k();
        let k1 = k + 1;
        let verify_tokens = (bucket_size * k1) as i32;
        let df = self.df_ref()?;
        df.scatter_draft_tokens_to_verify(bucket_size, k, stream)?;
        let ptrs = Self::verify_step_ptrs(
            df,
            DevicePtr::from_buf(&self.step_io.d_block_table),
            false,
            (self.swa_slot_mapping_ptr(), self.swa_block_table_ptr()),
            self.families_ptr(self.shared.kernels.arm()),
        );
        let _ = forward_backbone(
            sess,
            comm,
            &self.shared,
            &self.scratch,
            self.swa_ring.as_ref().map(|r| &r.arena),
            Some(&df.shared),
            Some(&df.d_aux_taps),
            bucket_size as i32,
            verify_tokens,
            k1 as i32,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            &ptrs,
            None,
            stream,
            None,
            false,
            true,
        )?;
        match self.check_graph_leaves(comm) {
            CheckLeaves::Hidden => Ok(()),
            CheckLeaves::Scores => self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                verify_tokens,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                8,
                0,
                stream,
            ),
            CheckLeaves::Words => self.run_verify_greedy_argmax(
                sess,
                comm,
                verify_tokens,
                DeviceMutPtr::from_buf(&df.d_verify_out_ids),
                stream,
            ),
        }
    }

    /// What a recorded check ends with. With `ONECAT_MG_SAMPLED` these are the scores: a round with sampling caps,
    /// masks and samples them, a greedy one masks them and takes the best.
    fn check_graph_leaves(&self, comm: Option<&Comm>) -> CheckLeaves {
        if !self.lm_head.can_capture_argmax(comm) {
            CheckLeaves::Hidden
        } else if self.sampled && self.check_makes_exact_scores() {
            CheckLeaves::Scores
        } else {
            CheckLeaves::Words
        }
    }

    pub(super) fn prepare_sync_capture(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        df.prepare_sync_capture_with_k(bucket_size, k, &self.step_io.d_block_table, stream)
    }

    pub(super) fn forward_sync_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self.df_ref()?;
        df.sync_context_kv(
            sess,
            comm,
            (bucket_size * (k + 1)) as i32,
            df.ver_slot_ptr(1),
            df.ctx_slot_ptr(),
            &self.scratch.d_workspace,
            stream,
        )
    }

    /// `ONECAT_MG_SURE`: rank 0 chooses the width from the drafter's scores, everybody sets the check up for it. With
    /// `ONECAT_MG_TREE` it also chooses which drafts: the likeliest beginnings instead of one path.
    #[allow(clippy::too_many_arguments)]
    fn check_what_is_worth_it(
        &mut self,
        sess: &Session,
        arm: i32,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        layout: DFlash2RoundLayout,
        choice: &WidthChoice,
        stream: OnecatStream,
    ) -> Result<DFlash2RoundLayout> {
        let max_k = self.df_ref()?.max_steps();
        let k = if self.shared.rank == 0 {
            let recorded = |k: usize| {
                [MTP_VERIFY_GRAPH_BASE, MTP_SYNC_GRAPH_BASE]
                    .iter()
                    .all(|&base| graph_cache.has(spec_graph_key(base, layout.eff_b, k, max_k)))
            };
            let widths = self
                .spec_capture_widths_for_bucket(1)
                .into_iter()
                .filter(|&k| !layout.use_graph || recorded(k));
            let selector = self
                .df_ref()?
                .candidate_selector
                .as_ref()
                .context("ONECAT_MG_SURE: the drafter has no candidate selector")?;
            if self.row_tree.as_ref().is_some_and(|t| t.on(arm)) {
                let (ids, scores) = selector.lattice(layout.active_k, stream)?;
                let heat = heat(selector.head_scale());
                let grown = DraftTree::grow(&ids, &scores, selector.top_k(), heat);
                let k = drafts_worth(&grown.shares, widths).unwrap_or(layout.active_k);
                choice.settle_tree(grown.tree.cut(k));
                k
            } else {
                let shares = selector.path_shares(layout.active_k, stream)?;
                let k = width_worth(&shares, widths).unwrap_or(layout.active_k);
                choice.settle(k);
                k
            }
        } else {
            choice.wait()?
        };
        let df = self
            .dflash2
            .as_mut()
            .context("MuseGlimmer DFlash-2 state not initialized")?;
        match choice.tree() {
            Some(tree) => df.plant_verify(sess, round, layout, tree, stream),
            None => df.narrow_verify(round, layout, k, stream),
        }
    }

    pub(super) fn execute_dflash2_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let hold_sync = match std::mem::replace(&mut self.sync_order, SyncOrder::InRound) {
            SyncOrder::InRound => false,
            SyncOrder::HoldNext => true,
            SyncOrder::Held { .. } => {
                bail!("the drafter's sync of the round before was never launched")
            }
        };
        let arm = self.mg_clock.as_ref().map_or(0, MgClock::arm);
        let max_k = self.df_ref()?.max_steps();
        let lm_sharded = self.lm_head.is_sharded();
        let rank = self.shared.rank;
        if let (Some(swa), Some(df)) = (self.swa_ring.as_mut(), self.dflash2.as_mut()) {
            let l = df.round_layout(graph_cache, round, bucket_size);
            swa.stage_mtp_verify_k1(round, l.eff_b, l.k1, l.dst_stride, stream)?;
            if df.draft_ring.is_some() {
                df.draft_ring_slots.clear();
                df.draft_ring_slots
                    .extend_from_slice(swa.staged_slots(l.eff_b * l.k1));
            }
        }
        let layout = {
            let df = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
            df.draft_arm = arm;
            df.draft_and_prepare_verify_zero_bubble(
                sess,
                comm,
                graph_cache,
                self.shared.embed_tokens,
                &self.lm_head,
                None,
                round,
                bucket_size,
                &self.step_io.d_block_table,
                &self.scratch.d_workspace,
                true,
                stream,
            )?
        };
        let layout = match &round.choice {
            Some(choice) => {
                self.check_what_is_worth_it(sess, arm, graph_cache, round, layout, choice, stream)?
            }
            None => layout,
        };
        if let Some(rows) = self.row_tree.as_mut() {
            let tree = round.choice.as_ref().and_then(WidthChoice::tree);
            rows.stage(tree, stream)?;
            if tree.is_some() {
                let ring = self.swa_ring.as_ref().map(|r| r.staged_slots(layout.k1));
                let pool = round.verify_slot_mapping.get(..layout.k1);
                rows.wrote(
                    pool.context("ONECAT_MG_TREE: a check without places in the pool")?,
                    ring.unwrap_or_default(),
                );
            }
        }
        self.has_rope_pos_delta = layout.has_rope_delta;

        let left = if layout.use_graph {
            self.check_graph_leaves(comm)
        } else {
            CheckLeaves::Hidden
        };
        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, layout.eff_b, layout.active_k, max_k)
            | self.df_ref()?.draft_graph_bit(arm);
        if layout.use_graph {
            let mut vk =
                spec_graph_key(MTP_VERIFY_GRAPH_BASE, layout.eff_b, layout.active_k, max_k);
            if arm == 1 {
                vk |= MG_ARM_GRAPH_BIT;
            }
            graph_cache.launch(vk, stream)?;
        } else {
            mg_arm_set(arm)?;
            let df = self.df_ref()?;
            let ptrs = Self::verify_step_ptrs(
                df,
                DevicePtr::from_buf(&self.step_io.d_block_table),
                layout.has_rope_delta,
                (self.swa_slot_mapping_ptr(), self.swa_block_table_ptr()),
                self.families_ptr(arm),
            );
            let _ = forward_backbone(
                sess,
                comm,
                &self.shared,
                &self.scratch,
                self.swa_ring.as_ref().map(|r| &r.arena),
                Some(&df.shared),
                Some(&df.d_aux_taps),
                layout.eff_b as i32,
                (layout.eff_b * layout.k1) as i32,
                layout.k1 as i32,
                round.max_kv_len,
                layout.dst_stride as i32,
                &ptrs,
                None,
                stream,
                None,
                false,
                true,
            )?;
            mg_arm_set(0)?;
        }

        let n_verify = (layout.actual_b * layout.k1) as i32;
        if round.materialize_logits {
            if let Some(clock) = self.mg_clock.as_mut() {
                clock.interrupt();
            }
            if left == CheckLeaves::Scores {
                self.lm_head.apply_softcap_mask_and_local_argmax(
                    n_verify,
                    self.shared.meta.final_logit_softcapping,
                    false,
                    stream,
                )?;
            } else {
                self.project_exact_logits(
                    sess,
                    DevicePtr::from_buf(&self.scratch.d_hidden),
                    n_verify,
                    false,
                    stream,
                )?;
            }
            let df = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
            df.spec_timer.mark_after_verify(stream)?;
            // Populate DFlash2 draft ring context KV before returning so finishing stochastic
            // rounds (where `any_alive == false` skips `execute_dflash2_sync`) still have fully
            // materialized draft tails for `save_state_tails` prefix snapshotting.
            if hold_sync {
                self.sync_order = SyncOrder::Held { layout, sync_key };
            } else {
                self.launch_round_sync(sess, comm, graph_cache, &layout, sync_key, stream)?;
            }
            let df = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
            df.finish_pending_draft_d2h(sess)?;
            return Ok((
                df.collect_draft_tokens(layout.actual_b, layout.active_k),
                Vec::new(),
            ));
        }

        let out_ptr = DeviceMutPtr::from_buf(&self.df_ref()?.d_verify_out_ids);
        match left {
            CheckLeaves::Words => {}
            CheckLeaves::Scores => {
                self.choose_verify_words(comm, n_verify, out_ptr, stream)?;
            }
            CheckLeaves::Hidden => {
                self.run_verify_greedy_argmax(sess, comm, n_verify, out_ptr, stream)?;
            }
        }

        let sync_on_host = rank == 0 || comm.is_none() || !lm_sharded;
        let copy_stream = sess.copy_stream();
        let ver_count = layout.actual_b * layout.k1;
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        if sync_on_host {
            df.spec_timer.mark_after_verify(stream)?;
            df.ver_meta_h2d_done_ev.record(stream)?;
        }
        self.launch_round_sync(sess, comm, graph_cache, &layout, sync_key, stream)?;
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        if sync_on_host {
            ops_mem::stream_wait_event(copy_stream, &df.ver_meta_h2d_done_ev)?;
            if rank == 0 || lm_sharded {
                df.d_verify_out_ids
                    .copy_to_host_slice(&mut df.h_verify_ids[..ver_count], copy_stream)?;
            }
            df.verify_ids_done.record(copy_stream)?;
            df.verify_ids_done.sync()?;
            df.draft_d2h_pending = false;
            let drafts = df.collect_draft_tokens(layout.actual_b, layout.active_k);
            let verify = if rank == 0 || lm_sharded {
                df.h_verify_ids[..ver_count].to_vec()
            } else {
                vec![0i32; ver_count]
            };
            if let Some(clock) = self.mg_clock.as_mut() {
                clock.end_round(ver_count, round.max_kv_len)?;
            }
            Ok((drafts, verify))
        } else {
            if let Some(clock) = self.mg_clock.as_mut() {
                clock.end_round(ver_count, round.max_kv_len)?;
            }
            Ok((Vec::new(), Vec::new()))
        }
    }

    /// Launches the drafter's sync of the round just checked.
    fn launch_round_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        layout: &DFlash2RoundLayout,
        sync_key: u64,
        stream: OnecatStream,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        if layout.use_graph && graph_cache.has(sync_key) {
            graph_cache.launch(sync_key, stream)?;
        } else {
            let pos_ptr = if layout.has_rope_delta {
                df.ver_slot_ptr(12)
            } else {
                df.ver_slot_ptr(1)
            };
            df.sync_context_kv(
                sess,
                comm,
                (layout.eff_b * layout.k1) as i32,
                pos_ptr,
                df.ctx_slot_ptr(),
                &self.scratch.d_workspace,
                stream,
            )?;
        }
        df.sync_launched_in_round = true;
        df.prev_round_synced_async = true;
        Ok(())
    }

    /// Asks the next round to leave its sync to `launch_held_sync`. False: the round launches it itself.
    pub(super) fn hold_sync(&mut self) -> bool {
        if self.sampled {
            self.sync_order = SyncOrder::HoldNext;
        }
        self.sampled
    }

    pub(super) fn launch_held_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        stream: OnecatStream,
    ) -> Result<()> {
        match std::mem::replace(&mut self.sync_order, SyncOrder::InRound) {
            SyncOrder::Held { layout, sync_key } => {
                self.launch_round_sync(sess, comm, graph_cache, &layout, sync_key, stream)
            }
            SyncOrder::InRound | SyncOrder::HoldNext => {
                bail!("no sync of the drafter is held back")
            }
        }
    }

    /// Whether the recorded check projects the very scores `project_exact_logits` makes: the whole head, and the
    /// output multiplier in its weights. The softcap and the mask come after both.
    fn check_makes_exact_scores(&self) -> bool {
        let mult = self.shared.meta.output_multiplier;
        self.lm_head.qpn4_draft().is_none()
            && self.lm_head.qpn8_target().is_none()
            && (self.lm_head_scaled_in_weight || (mult - 1.0).abs() <= 1e-6 || mult <= 0.0)
    }

    pub(super) fn execute_dflash2_sync(
        &mut self,
        sess: &Session,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if !sync.kept_rows.is_empty() {
            let rows = self
                .row_tree
                .as_mut()
                .context("rows of a tree are kept, but ONECAT_MG_TREE is off")?;
            let df = self
                .dflash2
                .as_ref()
                .context("MuseGlimmer DFlash-2 state not initialized")?;
            rows.keep(
                &sync.kept_rows,
                &self.shared.kv_arena,
                self.swa_ring.as_ref().map(|r| &r.arena),
                &df.shared,
                df.draft_ring.is_some(),
                stream,
            )?;
        }
        if sync.num_seqs == 0 {
            return Ok(());
        }
        if let Some(ref mut swa) = self.swa_ring {
            swa.commit_mtp_sync(&sync.accept_indices);
        }
        let has_rope_delta = self.has_rope_pos_delta;
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        df.sync_post_verify(
            sess,
            graph_cache,
            None,
            sync,
            has_rope_delta,
            &self.scratch.d_workspace,
            stream,
        )
    }

    /// Runs strictly-monotonic greedy target verify LM head + masked argmax (skips `tanh` softcap).
    pub(super) fn run_verify_greedy_argmax(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_rows: i32,
        out_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.qpn4_draft().is_some() || self.lm_head.qpn8_target().is_some() {
            return self.lm_head.run_qpn8_certify_argmax(
                sess,
                comm,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                num_rows,
                out_ids,
                true,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                stream,
            );
        }
        self.lm_head.project_logits_only(
            sess,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            num_rows,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            8,
            0,
            stream,
        )?;
        self.choose_verify_words(comm, num_rows, out_ids, stream)
    }
}
