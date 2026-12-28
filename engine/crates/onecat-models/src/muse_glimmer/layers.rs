// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Muse-Glimmer 1.5 52-layer forward backbone (safe Rust, zero `unsafe`).
//
// Implements exact upstream math:
//   - Weightless RMSNorm on target embeddings (`embed_tokens` stays raw for DFlash-2), then the
//     picture features over the `<|patch|>` rows when vision is on
//   - 4-Norm Gemma2-style sandwich (`1 + w`; pre `rms_norm_eps=1e-5`, post `post_norm_eps=1e-8`)
//   - Standard final RMSNorm (`w`, no `+1` offset, `eps=1e-5`)
//   - 4-way fused `[q, gate, k, v]` via `DenseLinearExCall` (preserving per-proj `weight_scale_2`)
//   - Weightless QK-Norm (`d_ones_d`) + `qk_scale_factor / sqrt(head_dim)` exact FP32 pre-scale
//   - iRoPE 3:1: SWA layers (`rotary_dim=128, sliding_window=2048`), full layers (NoPE `rotary_dim=0`)
//   - Gated PagedAttention (`sigmoid(gate) * attn_out`), `o_proj`/`down_proj` DirectPush + 1-stage AR
//   - DFlash-2 post-layer residual taps after `residual += post_ffn_ln(mlp_out)`

use std::ops::RangeInclusive;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatCommSandwichNormDesc,
    OnecatDtype, OnecatGemmNvfp4Desc, OnecatNvfp4Qpn2Split4Desc, OnecatPagedAttnDesc,
    OnecatQkNormRopeKvDesc, OnecatQuantLayout, OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::dense_ops::supports_k16_activation;
use crate::blocks::dflash2::{DFlash2Shared, share_of};
use crate::blocks::{LayerCancelPacer, PagedKvArena, StepCancelContext, require_comm};
use crate::draft_tree::TREE_ROWS;

use super::parts::TwoParts;
use super::projections::{
    MAX_PUSH_ROWS, forward_row_parallel_dp, project_qkvg, project_swiglu_mlp,
};
use super::types::{MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayerInput {
    Hidden,
    HiddenK16,
    Projected,
}

// A successful call consumes this layer's attention mail and produces
// the FP16 input to down_proj. No K16 copy is needed at these widths.
fn try_project_gate(
    comm: &Comm,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    i: usize,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let layer = &sh.layers[i];
    let LinearWeight::Nvfp4 {
        codes,
        scales,
        global_scale,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        n,
        k,
    } = layer.mlp_gate_up_proj
    else {
        return Ok(false);
    };
    if n != 2 * sh.inter_local || k != sh.hidden_size {
        return Ok(false);
    }
    ops_comm::try_nvfp4_push_sandwich_gated(
        comm,
        &OnecatCommSandwichNormDesc {
            hidden_inout: sc.d_hidden.as_mut_ptr(),
            residual_inout: sc.d_residual.as_mut_ptr(),
            post_norm_weight: layer.post_attention_layernorm.as_ptr(),
            next_norm_weight: layer.pre_feedforward_layernorm.as_ptr(),
            num_tokens,
            hidden_size: sh.hidden_size,
            post_eps: sh.meta.post_norm_eps,
            next_eps: sh.meta.rms_norm_eps,
            post_gemma_style: true,
            next_gemma_style: true,
            recv_only: true,
            ..Default::default()
        },
        &OnecatGemmNvfp4Desc {
            input: sc.d_hidden.as_ptr(),
            weight_codes: codes.as_ptr(),
            weight_scales: scales.as_ptr(),
            global_scale_host: global_scale,
            output: sc.d_mlp_mid.as_mut_ptr(),
            m: num_tokens,
            n,
            k,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
            fuse_silu_mul: true,
            ..Default::default()
        },
        stream,
    )
}

// The DirectPush producer has already run. Only a successful combined
// receive owns the following layer's projection. The residual tap stays
// after this operation and before that layer's QK norm and KV write.
fn try_project_next(
    comm: &Comm,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    i: usize,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let Some(next) = sh.layers.get(i + 1) else {
        return Ok(false);
    };
    let LinearWeight::Nvfp4 {
        codes,
        scales,
        global_scale,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        n,
        k,
    } = next.qkvg_proj
    else {
        return Ok(false);
    };
    let q = sh.local_q_heads * sh.head_dim;
    let kv = sh.local_kv_heads * sh.head_dim;
    if n != 2 * (q + kv) || k != sh.hidden_size {
        return Ok(false);
    }
    ops_comm::try_nvfp4_push_sandwich_split4(
        comm,
        &OnecatCommSandwichNormDesc {
            hidden_inout: sc.d_hidden.as_mut_ptr(),
            residual_inout: sc.d_residual.as_mut_ptr(),
            post_norm_weight: sh.layers[i].post_feedforward_layernorm.as_ptr(),
            next_norm_weight: next.input_layernorm.as_ptr(),
            num_tokens,
            hidden_size: sh.hidden_size,
            post_eps: sh.meta.post_norm_eps,
            next_eps: sh.meta.rms_norm_eps,
            post_gemma_style: true,
            next_gemma_style: true,
            recv_only: true,
            ..Default::default()
        },
        &OnecatNvfp4Qpn2Split4Desc {
            a_fp16: sc.d_hidden.as_ptr(),
            w_codes: codes.as_ptr(),
            w_scales: scales.as_ptr(),
            global_scale,
            out0: sc.d_q.as_mut_ptr(),
            out1: sc.d_gate.as_mut_ptr(),
            out2: sc.d_k.as_mut_ptr(),
            out3: sc.d_v.as_mut_ptr(),
            w0: q,
            w1: q,
            w2: kv,
            w3: kv,
            m: num_tokens,
            k,
            ..Default::default()
        },
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_backbone(
    sess: &Session,
    comm: Option<&Comm>,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    swa_kv: Option<&PagedKvArena>,
    df_shared: Option<&DFlash2Shared>,
    df_aux_taps: Option<&[DeviceBuffer]>,
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    max_kv_len: i32,
    max_blocks_per_seq: i32,
    ptrs: &StepPtrs,
    cancel: Option<StepCancelContext<'_>>,
    stream: OnecatStream,
    vision: Option<&mut super::vision::MuseGlimmerVisionState>,
    in_parts: bool,
    words: bool,
) -> Result<bool> {
    if num_tokens <= 0 || num_seqs <= 0 {
        return Ok(true);
    }
    let h = sh.hidden_size;
    let q_dim = sh.local_q_heads * sh.head_dim;
    let kv_dim = sh.local_kv_heads * sh.head_dim;
    let pre_eps = sh.meta.rms_norm_eps;
    let post_eps = sh.meta.post_norm_eps;
    let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
    let ws_bytes = sc.d_workspace.len();
    let mailbox = if sh.kernels.direct_push && sh.tp_size > 1 {
        comm.and_then(DirectPushMailbox::query)
    } else {
        None
    };
    // Decided once a pass: both kinds of sandwich norm cannot share one residual.
    let split_rows = splits_rows(
        sh.tp_size,
        comm.is_some_and(Comm::has_nvlink_p2p),
        num_tokens as usize,
        h as usize,
        mailbox
            .as_ref()
            .map_or(0, |mb| mb.max_elems.max(0) as usize),
        df_aux_taps
            .unwrap_or_default()
            .iter()
            .map(DeviceBuffer::len)
            .fold(sc.d_residual.len(), usize::min),
        sh.kernels.shares_round_rows(),
    );
    let dp = mailbox.filter(|_| !split_rows);
    let mut pacer = LayerCancelPacer::new(cancel, num_tokens);
    if pacer.before_layer(0)? {
        return Ok(false);
    }

    embed_rows(
        sess,
        comm,
        sh,
        sc,
        ptrs.token_ids,
        num_tokens,
        vision,
        stream,
    )?;

    let num_layers = sh.layers.len();
    if let (true, Some(staged), Some(comm)) =
        (in_parts, sc.parts.as_ref().filter(|p| p.staged()), comm)
    {
        let done = TwoParts {
            sess,
            comm,
            sh,
            sc,
            swa_kv,
            df_shared,
            df_aux_taps,
            tap_stage: None,
            staged,
            ptrs,
            max_blocks_per_seq,
            words,
            stream,
        }
        .run(0..num_layers, &mut pacer)?;
        return Ok(done && !pacer.check_before_head(num_layers));
    }
    let in_k16_range = (9..=40).contains(&num_tokens) && !split_rows;
    let ends_with_kv = sh.ends_with_kv(words, df_shared);
    let mut input = LayerInput::Hidden;
    for (i, l) in sh.layers.iter().enumerate() {
        if i > 0 && pacer.before_layer(i)? {
            return Ok(false);
        }

        // 2a. Q / Gate / K / V projection (4-way fused EX on M <= 512, exact fallback otherwise).
        if input != LayerInput::Projected {
            project_qkvg(
                sess,
                l,
                sc,
                DevicePtr::from_buf(&sc.d_hidden),
                input == LayerInput::HiddenK16,
                num_tokens,
                q_dim,
                kv_dim,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }

        if ends_with_kv && i + 1 == num_layers {
            write_kv(sh, sc, swa_kv, i, ptrs, num_tokens, stream)?;
            pacer.after_layer(i, stream)?;
            break;
        }

        // 2b, 2c. KV write and gated attention.
        write_kv_and_attend(
            sess,
            sh,
            sc,
            swa_kv,
            i,
            ptrs,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            ws_bytes,
            stream,
        )?;

        // 2d. `o_proj` (DirectPush when eligible) -> post-attn norm (1e-8) -> res add -> pre-FFN norm.
        let did_attn_dp = forward_row_parallel_dp(
            sess,
            dp.as_ref(),
            &l.o_proj,
            DevicePtr::from(sc.d_attn_out.ptr()),
            DevicePtr::null(),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            h,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        let mid_k16_valid = if sh.kernels.aheadg
            && did_attn_dp
            && num_tokens <= 8
            && !split_rows
            && try_project_gate(
                require_comm(comm, "MuseGlimmer DirectPush gate")?,
                sh,
                sc,
                i,
                num_tokens,
                stream,
            )? {
            false
        } else {
            let want_mlp_k16 = in_k16_range && supports_k16_activation(&l.mlp_gate_up_proj);
            let mlp_in_k16_valid = ar_sandwich_norm(
                comm,
                sh.tp_size,
                sc,
                l.post_attention_layernorm,
                l.pre_feedforward_layernorm,
                post_eps,
                pre_eps,
                true,
                num_tokens,
                h,
                did_attn_dp,
                want_mlp_k16,
                split_rows,
                stream,
            )?;

            // 2e. SwiGLU MLP (`gate_proj`, `up_proj`) with fused SiLU-mul + optional K16 twin -> `down_proj`.
            project_swiglu_mlp(
                sess,
                l,
                sc,
                DevicePtr::from_buf(&sc.d_hidden),
                mlp_in_k16_valid,
                !split_rows,
                sh.inter_local,
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?
        };
        let did_mlp_dp = forward_row_parallel_dp(
            sess,
            dp.as_ref(),
            &l.mlp_down_proj,
            DevicePtr::from_buf(&sc.d_mlp_mid),
            if mid_k16_valid {
                DevicePtr::from_buf(&sc.d_mlp_mid_k16)
            } else {
                DevicePtr::null()
            },
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            h,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 2f. Post-FFN norm (1e-8, 1+w) -> res add -> next `input_layernorm` (1+w) OR `final_norm` (w).
        let (next_norm, next_gemma, want_next_k16) = if i + 1 < num_layers {
            (
                sh.layers[i + 1].input_layernorm,
                true,
                in_k16_range && supports_k16_activation(&sh.layers[i + 1].qkvg_proj),
            )
        } else {
            (sh.final_norm, false, false)
        };
        input = if sh.kernels.aheadq
            && did_mlp_dp
            && num_tokens <= 8
            && !split_rows
            && try_project_next(
                require_comm(comm, "MuseGlimmer DirectPush receive")?,
                sh,
                sc,
                i,
                num_tokens,
                stream,
            )? {
            LayerInput::Projected
        } else if ar_sandwich_norm(
            comm,
            sh.tp_size,
            sc,
            l.post_feedforward_layernorm,
            next_norm,
            post_eps,
            pre_eps,
            next_gemma,
            num_tokens,
            h,
            did_mlp_dp,
            want_next_k16,
            split_rows,
            stream,
        )? {
            LayerInput::HiddenK16
        } else {
            LayerInput::Hidden
        };

        // 2g. Tap post-layer residual stream for DFlash-2 when layer `i` is in `target_layer_ids`.
        if let (Some(df_sh), Some(taps)) = (df_shared, df_aux_taps) {
            if in_parts && sh.shares_drafter_rows(num_tokens) {
                if let Some(tap) = df_sh.tap_of_layer(i).and_then(|t| taps.get(t)) {
                    let own = share_of(&(0..num_tokens as usize), sh.rank, sh.tp_size);
                    let (at, bytes) = (own.start * h as usize * 2, own.len() * h as usize * 2);
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(tap, at),
                        DevicePtr::from_buf_offset(&sc.d_residual, at),
                        bytes,
                        stream,
                    )?;
                }
                pacer.after_layer(i, stream)?;
                continue;
            }
            df_sh.capture_target_hidden_into(
                i,
                &sc.d_residual,
                taps,
                num_tokens,
                split_rows,
                comm,
                stream,
            )?;
        }
        pacer.after_layer(i, stream)?;
    }
    Ok(!pacer.check_before_head(num_layers))
}

/// Raw embedding lookup -> weightless RMSNorm (`embed_norm`) -> pictures -> layer 0 `input_layernorm`: fills
/// `d_residual` and `d_hidden`.
#[allow(clippy::too_many_arguments)]
pub(super) fn embed_rows(
    sess: &Session,
    comm: Option<&Comm>,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    token_ids: DevicePtr,
    num_tokens: i32,
    vision: Option<&mut super::vision::MuseGlimmerVisionState>,
    stream: OnecatStream,
) -> Result<()> {
    let (h, pre_eps) = (sh.hidden_size, sh.meta.rms_norm_eps);
    ops_tensor::embedding_lookup_fp16(
        token_ids,
        sh.embed_tokens,
        DeviceMutPtr::from_buf(&sc.d_residual),
        num_tokens,
        h,
        sh.vocab_size,
        stream,
    )?;
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_residual),
        sh.d_ones_h.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_residual),
        num_tokens,
        h,
        pre_eps,
        false,
        stream,
    )?;
    // Pictures: projected (and RMS-normed) features replace the normed `<|patch|>` embeddings.
    if let Some(vis) = vision {
        vis.encode_and_scatter(
            sess,
            comm,
            DeviceMutPtr::from_buf(&sc.d_residual),
            num_tokens,
            stream,
        )?;
    }
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_residual),
        sh.layers[0].input_layernorm.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_hidden),
        num_tokens,
        h,
        pre_eps,
        true,
        stream,
    )
}

/// Where a layer keeps its K and V: the SWA ring or the paged pool, and the step's slots and blocks in it.
fn kv_memory<'a>(
    sh: &'a MuseGlimmerShared,
    swa_kv: Option<&'a PagedKvArena>,
    layer: usize,
    ptrs: &StepPtrs,
) -> Result<(&'a PagedKvArena, DevicePtr, DevicePtr)> {
    if !sh.layers[layer].in_swa_ring {
        return Ok((&sh.kv_arena, ptrs.slot_mapping, ptrs.block_table));
    }
    let Some(ring) = swa_kv else {
        bail!("MuseGlimmer layer {layer} keeps its KV in the SWA ring, but no ring was given");
    };
    Ok((ring, ptrs.swa_slot_mapping, ptrs.swa_block_table))
}

/// Weightless QK norm and optional RoPE (iRoPE: SWA layers use RoPE, global ones are NoPE) of `d_q` and
/// `d_k`, and the write of `d_k` and `d_v` into `arena`.
fn kv_write(
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    arena: &PagedKvArena,
    slot_mapping: DevicePtr,
    layer: usize,
    ptrs: &StepPtrs,
    num_tokens: i32,
) -> OnecatQkNormRopeKvDesc {
    let l = &sh.layers[layer];
    let kv = arena.layer(l.kv_layer);
    OnecatQkNormRopeKvDesc {
        q: sc.d_q.as_mut_ptr(),
        k: sc.d_k.as_mut_ptr(),
        v: sc.d_v.as_ptr(),
        q_norm_w: sh.d_ones_d.as_ptr(),
        k_norm_w: sh.d_ones_d.as_ptr(),
        cos_sin_cache: sh.cos_sin_cache.as_ptr(),
        positions: ptrs.positions.as_typed_ptr::<i32>(),
        slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
        k_cache: kv.k_cache.as_mut_ptr(),
        v_cache: kv.v_cache.as_mut_ptr(),
        k_scales: kv.k_scales_mut_ptr(),
        v_scales: kv.v_scales_mut_ptr(),
        num_tokens,
        num_q_heads: sh.local_q_heads,
        num_kv_heads: sh.local_kv_heads,
        head_dim: sh.head_dim,
        rotary_dim: l.rotary_dim,
        block_size: arena.block_size,
        rms_eps: sh.meta.rms_norm_eps,
        gemma_norm: false,
        neox_style: true,
        kv_codec: arena.kv_codec,
    }
}

/// The K and V of `layer` alone, from `d_k` and `d_v`: all that is left of the last layer in a pass nobody
/// takes a word from.
pub(super) fn write_kv(
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    swa_kv: Option<&PagedKvArena>,
    layer: usize,
    ptrs: &StepPtrs,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    let (arena, slot_mapping, _) = kv_memory(sh, swa_kv, layer, ptrs)?;
    let write = kv_write(sh, sc, arena, slot_mapping, layer, ptrs, num_tokens);
    ops_attention::qk_norm_rope_kv_write(&write, stream)
}

/// The KV write of a layer (`kv_write`) and its gated paged attention (`sigmoid(gate) * attn_out`) with the
/// layer's sliding window, from `d_q`, `d_k`, `d_v` and `d_gate` into `d_attn_out`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_kv_and_attend(
    sess: &Session,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    swa_kv: Option<&PagedKvArena>,
    layer: usize,
    ptrs: &StepPtrs,
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    max_kv_len: i32,
    max_blocks_per_seq: i32,
    workspace_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let l = &sh.layers[layer];
    let (arena, slot_mapping, block_table) = kv_memory(sh, swa_kv, layer, ptrs)?;
    let kv = arena.layer(l.kv_layer);
    let norm = kv_write(sh, sc, arena, slot_mapping, layer, ptrs, num_tokens);
    let pa_desc = OnecatPagedAttnDesc {
        q: sc.d_q.as_ptr(),
        k_cache: kv.k_cache.as_ptr(),
        v_cache: kv.v_cache.as_ptr(),
        k_scales: kv.k_scales_ptr(),
        v_scales: kv.v_scales_ptr(),
        block_table: block_table.as_typed_ptr::<i32>(),
        seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
        query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
        output: sc.d_attn_out.as_mut_ptr(),
        workspace: sc.d_workspace.as_mut_ptr(),
        workspace_bytes,
        num_seqs,
        num_tokens,
        max_q_len,
        max_kv_len,
        max_blocks_per_seq,
        num_q_heads: sh.local_q_heads,
        num_kv_heads: sh.local_kv_heads,
        head_dim: sh.head_dim,
        block_size: arena.block_size,
        sliding_window: l.sliding_window,
        softmax_scale: sh.softmax_scale,
        kv_codec: arena.kv_codec,
        is_causal: true,
    };
    let gate = DevicePtr::from(sc.d_gate.ptr());
    let families = if num_seqs == 1 && num_tokens as usize <= TREE_ROWS {
        ptrs.families
    } else {
        DevicePtr::null()
    };
    if sh.kernels.attn1
        && ops_attention::try_gqa_round_fp16(&norm, &pa_desc, gate, families, stream)?
    {
        return Ok(());
    }
    if !families.is_null() {
        bail!(
            "ONECAT_MG_TREE: a check of {num_tokens} rows did not get the attention that knows trees"
        );
    }
    ops_attention::qk_norm_rope_kv_write(&norm, stream)?;
    ops_attention::paged_attention_gated_fp16(sess, &pa_desc, gate, stream)
}

/// The rounds whose rows the ranks share out under `ONECAT_MG_SHAREROWS`. Below, pushing all partial sums to all
/// ranks costs less. A round of 40 rows is 3.1 % shorter on four cards and 4.3 % on two, one of 48 rows 5.4 % and
/// 3.5 %; one of 64 rows is not (four cards 0.8 % longer, two cards 2.5 %).
const SHARED_ROUNDS: RangeInclusive<usize> = 33..=56;

/// Whether the ranks share out the rows of a pass in its sandwich norms
/// (`ops_comm::prefill_sandwich_norm_fp16`): every rank finishes `ceil(num_tokens / tp_size)` rows
/// for all of them and keeps the residual of these rows only. Passes whose projections may push
/// (`push_elems`: what a mailbox holds) keep whole residuals. `buffer_bytes` is the smallest of the
/// residual and the drafter's taps, which are gathered in equal shares. With `rounds`
/// (`ONECAT_MG_SHAREROWS`) those of [`SHARED_ROUNDS`] share their rows out too, and nothing of them is
/// pushed (1CatRT pull request 2348 by Jozkah, ae51799fbb).
fn splits_rows(
    tp_size: usize,
    nvlink: bool,
    num_tokens: usize,
    hidden_size: usize,
    push_elems: usize,
    buffer_bytes: usize,
    rounds: bool,
) -> bool {
    let pushes = num_tokens <= MAX_PUSH_ROWS && num_tokens * hidden_size <= push_elems;
    let round = rounds && SHARED_ROUNDS.contains(&num_tokens);
    let rows = num_tokens.div_ceil(tp_size.max(1)) * tp_size;
    matches!(tp_size, 2 | 4)
        && nvlink
        && (round || (num_tokens > 64 && !pushes))
        && hidden_size.is_multiple_of(8)
        && hidden_size <= 8192
        && rows * hidden_size * 2 <= buffer_bytes
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn ar_sandwich_norm(
    comm: Option<&Comm>,
    tp_size: usize,
    sc: &MuseGlimmerScratch,
    post_ln_w: DevicePtr,
    next_ln_w: DevicePtr,
    post_eps: f32,
    next_eps: f32,
    next_gemma: bool,
    num_tokens: i32,
    hidden_size: i32,
    did_direct_push: bool,
    want_k16: bool,
    split_rows: bool,
    stream: OnecatStream,
) -> Result<bool> {
    let local_rows = || OnecatCommSandwichNormDesc {
        hidden_inout: sc.d_hidden.as_mut_ptr(),
        residual_inout: sc.d_residual.as_mut_ptr(),
        post_norm_weight: post_ln_w.as_ptr(),
        next_norm_weight: next_ln_w.as_ptr(),
        num_tokens,
        hidden_size,
        post_eps,
        next_eps,
        post_gemma_style: true,
        next_gemma_style: next_gemma,
        ..Default::default()
    };
    if tp_size == 1 && ops_comm::try_local_sandwich_norm_fp16(&local_rows(), stream)? {
        return Ok(false);
    }
    if tp_size > 1 {
        let comm_ref = require_comm(comm, "MuseGlimmer ar_sandwich_norm")?;
        if split_rows {
            ops_comm::prefill_sandwich_norm_fp16(comm_ref, &local_rows(), stream)?;
            return Ok(false);
        }
        if (did_direct_push || num_tokens <= 64)
            && (num_tokens as i64) * (hidden_size as i64) <= 1_310_720
        {
            match ops_comm::push_1stage_sandwich_norm_fp16(
                comm_ref,
                &OnecatCommSandwichNormDesc {
                    hidden_inout: sc.d_hidden.as_mut_ptr(),
                    residual_inout: sc.d_residual.as_mut_ptr(),
                    post_norm_weight: post_ln_w.as_ptr(),
                    next_norm_weight: next_ln_w.as_ptr(),
                    k16_output: if want_k16 {
                        sc.d_hidden_k16.as_mut_ptr()
                    } else {
                        ptr::null_mut()
                    },
                    num_tokens,
                    hidden_size,
                    post_eps,
                    next_eps,
                    post_gemma_style: true,
                    next_gemma_style: next_gemma,
                    recv_only: did_direct_push,
                },
                stream,
            ) {
                Ok(()) => return Ok(want_k16),
                Err(err) if did_direct_push => return Err(err),
                Err(_) => {}
            }
        }
        ops_comm::all_reduce(
            comm_ref,
            DevicePtr::from_buf(&sc.d_hidden),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            (num_tokens as usize) * (hidden_size as usize),
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
    }
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_hidden),
        post_ln_w.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_hidden),
        num_tokens,
        hidden_size,
        post_eps,
        true,
        stream,
    )?;
    ops_norm::fused_add_rms_norm_fp16(
        &OnecatRmsNormDesc {
            hidden_inout: sc.d_hidden.as_mut_ptr(),
            residual_inout: sc.d_residual.as_mut_ptr(),
            weight: next_ln_w.as_ptr(),
            num_tokens,
            hidden_size,
            eps: next_eps,
            gemma_style: next_gemma,
            ..Default::default()
        },
        stream,
    )?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn rms_norm_inplace_or_copy(
    input: DevicePtr,
    weight: *const std::ffi::c_void,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    gemma_style: bool,
    stream: OnecatStream,
) -> Result<()> {
    ops_norm::rms_norm_fp16(
        &OnecatRmsNormDesc {
            input: input.as_ptr(),
            weight,
            output: output.as_mut_ptr(),
            num_tokens,
            hidden_size,
            eps,
            gemma_style,
            ..Default::default()
        },
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::splits_rows;

    const H: usize = 6_656;
    const MAILBOX: usize = 1_310_720;
    const BUFFER: usize = 4_096 * H * 2;

    #[test]
    fn rows_are_shared_out_once_no_projection_can_push() {
        // 196 rows of 6,656 are the most a mailbox holds.
        assert!(!splits_rows(4, true, 196, H, MAILBOX, BUFFER, false));
        assert!(splits_rows(4, true, 197, H, MAILBOX, BUFFER, false));
        assert!(splits_rows(4, true, 4_096, H, MAILBOX, BUFFER, false));
        // A narrower model may push up to 256 rows; without a mailbox nothing is pushed.
        assert!(!splits_rows(2, true, 256, 2_048, MAILBOX, BUFFER, false));
        assert!(splits_rows(2, true, 257, 2_048, MAILBOX, BUFFER, false));
        assert!(splits_rows(4, true, 65, H, 0, BUFFER, false));
        assert!(!splits_rows(4, true, 64, H, 0, BUFFER, false));
    }

    #[test]
    fn rounds_of_many_chats_share_their_rows_out_under_the_switch() {
        assert!(!splits_rows(4, true, 32, H, MAILBOX, BUFFER, true));
        assert!(splits_rows(4, true, 33, H, MAILBOX, BUFFER, true));
        assert!(splits_rows(2, true, 48, H, MAILBOX, BUFFER, true));
        assert!(splits_rows(2, true, 56, H, MAILBOX, BUFFER, true));
        // Sixteen chats, and prompt passes, keep their way.
        for rows in [57, 64, 65, 196, 197, 4_096] {
            assert_eq!(
                splits_rows(4, true, rows, H, MAILBOX, BUFFER, true),
                splits_rows(4, true, rows, H, MAILBOX, BUFFER, false),
                "{rows}"
            );
        }
        assert!(!splits_rows(1, true, 48, H, MAILBOX, BUFFER, true));
    }

    #[test]
    fn equal_shares_must_fit_the_residual_and_the_taps() {
        assert!(splits_rows(4, true, 4_093, H, MAILBOX, BUFFER, false));
        assert!(!splits_rows(
            4,
            true,
            4_093,
            H,
            MAILBOX,
            4_095 * H * 2,
            false
        ));
    }

    #[test]
    fn needs_nvlink_between_two_or_four_ranks_and_a_width_the_kernel_takes() {
        assert!(!splits_rows(4, false, 4_096, H, MAILBOX, BUFFER, false));
        assert!(!splits_rows(1, true, 4_096, H, MAILBOX, BUFFER, false));
        assert!(!splits_rows(8, true, 4_096, H, MAILBOX, BUFFER, false));
        assert!(!splits_rows(4, true, 1_024, H + 4, MAILBOX, BUFFER, false));
        assert!(!splits_rows(4, true, 1_024, 8_200, MAILBOX, BUFFER, false));
    }
}
