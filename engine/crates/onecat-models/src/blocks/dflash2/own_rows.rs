// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The drafter's memory of a prompt pass, shared out (`ONECAT_MG_DFROWS`). The maker's way (`ctx_kv`) has every card run the same
//! `fc` on all rows, 13 of 280 ms in a pass of 1,536 rows, and before it sends the rows behind five layers to all cards. Here a
//! card runs `fc` and its norm on its own rows only and sends their result, a fifth of the bytes; and the K and V of all draft
//! layers are one product. Only the drafter reads what comes out: another rounding can change how many drafts are taken, and with
//! them how many rows a round has. The model computes every word itself; its probabilities may part in the last digits where a
//! round had other rows (seen once in 30 answers, 0.011 at most, with the same words).

use std::ops::Range;
use std::ptr;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::comm::RowExchange;
use onecat_ops::linear as ops_linear;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatConcat5WayDesc, OnecatDequantNvfp4Desc,
    OnecatGemmFp16Desc, OnecatSpecRmsNormResDesc, OnecatStream, Session,
};
use onecat_plan::KvCodecKind;

use crate::LinearWeight;

use super::weights::linear_forward_fast;
use super::{DFlash2CtxScratchRef, DFlash2Shared, SharedDFlash2Engine};

/// The layers behind which the drafter reads: `concat_5way_fp16` takes five.
const TAPS: usize = 5;

/// The K and V projections of all draft layers, `K0 V0 K1 V1 ...`, as one matrix of FP16 weights: one product in place of ten so
/// narrow (256 columns) that each keeps a dozen blocks busy on 80 SMs.
pub(super) struct CtxKvInOne {
    weights: DeviceBuffer,
    /// The factor of the product. The weights carry their own scale relative to the largest one.
    alpha: f32,
    n: i32,
    k: i32,
}

/// The rows of a pass which the ranks share out, `ceil(rows / ranks)` of every part each.
pub struct SharedRows<'a> {
    pub comm: &'a Comm,
    /// The first of as many slots of the row exchange as there are parts.
    pub slot: usize,
    /// The parts of the pass to fill the memory from, one behind the other. The first need not begin at row 0
    /// (`rows_in_sight`).
    pub parts: &'a [Range<usize>],
}

/// The rows of a pass of `rows` rows which a drafter that looks back `window` tokens will still see when somebody writes from
/// one of `writes_from` on (`StepInput::writes_from`: rows counted from the first one of the pass; empty: all rows). Pieces
/// one behind the other. The rows before them are read by nobody: each of the drafter's layers looks back over the window only,
/// and the next pass brings its own rows (after rafaelkupper/silex and jesdga95/basalt, which do the same on one card).
pub fn rows_in_sight(writes_from: &[i32], rows: usize, window: usize) -> Vec<Range<usize>> {
    if writes_from.is_empty() {
        return vec![0..rows];
    }
    let mut seen: Vec<Range<usize>> = writes_from
        .iter()
        .map(|&place| place.max(0) as usize)
        .map(|place| place.saturating_sub(window)..place.min(rows))
        .filter(|piece| !piece.is_empty())
        .collect();
    seen.sort_by_key(|piece| piece.start);
    let mut pieces: Vec<Range<usize>> = Vec::with_capacity(seen.len());
    for piece in seen {
        match pieces.last_mut() {
            Some(last) if piece.start <= last.end => last.end = last.end.max(piece.end),
            _ => pieces.push(piece),
        }
    }
    pieces
}

/// The rows of `part` that rank `rank` of `ranks` finishes for all, as the row exchange cuts them.
pub fn share_of(part: &Range<usize>, rank: usize, ranks: usize) -> Range<usize> {
    let share = part.len().div_ceil(ranks);
    let first = part.start + (rank * share).min(part.len());
    first..(first + share).min(part.end)
}

impl SharedDFlash2Engine {
    /// Makes `DFlash2Shared::populate_from_own_rows` possible. Before `shared` is handed on, and before the KV takes the rest of
    /// the card's memory.
    pub fn prepare_own_rows(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        let sh = Arc::get_mut(&mut self.shared).context("DFlash2: shared already")?;
        let (n, k) = (sh.local_kv_heads * sh.head_dim, sh.hidden_size);
        ensure!(
            sh.host.kv_codec == KvCodecKind::Fp16
                && sh.head_dim == 128
                && sh.target_layer_ids.len() == TAPS,
            "DFlash2: shares out FP16 KV with heads of 128 behind {TAPS} layers only"
        );
        let layers = sh.layers.iter().flat_map(|l| [&l.k_proj, &l.v_proj]);
        let scales = layers
            .clone()
            .map(|w| match *w {
                LinearWeight::Nvfp4 {
                    global_scale,
                    n: wn,
                    k: wk,
                    ..
                } if (wn, wk) == (n, k) && global_scale > 0.0 => Ok(global_scale),
                _ => bail!("DFlash2: no NVFP4 projection of {n} x {k}: {w:?}"),
            })
            .collect::<Result<Vec<f32>>>()?;
        let largest = scales.iter().copied().fold(0.0, f32::max);
        let bytes = n as usize * k as usize * 2;
        let weights = sess.alloc_buffer(scales.len() * bytes)?;
        for (i, (w, own)) in layers.zip(&scales).enumerate() {
            let &LinearWeight::Nvfp4 {
                codes,
                scales,
                layout,
                ..
            } = w
            else {
                unreachable!("looked at above");
            };
            ops_linear::dequant_nvfp4_to_fp16(
                sess,
                &OnecatDequantNvfp4Desc {
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    out_fp16: DeviceMutPtr::from_buf_offset(&weights, i * bytes).as_mut_ptr(),
                    // Code times block scale is up to 2,688: a 128th of it, as everywhere in this engine.
                    global_scale: own / largest / 128.0,
                    n,
                    k,
                    layout,
                },
                stream,
            )?;
        }
        sh.ctx_kv_in_one = Some(CtxKvInOne {
            weights,
            alpha: largest * 128.0,
            n: n * scales.len() as i32,
            k,
        });
        Ok(())
    }
}

impl DFlash2Shared {
    /// Fills the drafter's memory from the rows this rank has in `d_aux_taps`: its own ones, at their place in the pass. All ranks
    /// call it for the same pass; the exchanges in the layers before it keep a rank from being a whole pass ahead of another, so
    /// nobody writes into `d_ctx_hidden` while a peer still reads the rows of the pass before.
    #[allow(clippy::too_many_arguments)]
    pub fn populate_from_own_rows(
        &self,
        sess: &Session,
        scratch: &DFlash2CtxScratchRef<'_>,
        rows: &SharedRows<'_>,
        positions: DevicePtr,
        slot_mapping: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let one = self
            .ctx_kv_in_one
            .as_ref()
            .context("DFlash2: prepare_own_rows was not called")?;
        let row_bytes = self.hidden_size as usize * 2;
        let (rank, ranks) = (rows.comm.rank() as usize, rows.comm.world_size() as usize);
        let own: Vec<Range<usize>> = rows
            .parts
            .iter()
            .map(|part| share_of(part, rank, ranks))
            .collect();
        let (Some(first), Some(last)) = (rows.parts.first(), rows.parts.last()) else {
            return Ok(());
        };
        let (total, from) = (last.end, first.start);
        let mine = own.iter().map(ExactSizeIterator::len).sum::<usize>();
        let cat = scratch.d_aux_cat;
        ensure!(
            total * row_bytes <= scratch.d_ctx_hidden.len()
                && mine * (TAPS + 1) * row_bytes <= cat.len()
                && total * one.n as usize * 2 <= cat.len(),
            "DFlash2: no room for a pass of {total} rows, {mine} of them here"
        );

        // The own rows behind the five layers side by side, all parts together, and `fc` on them.
        let mut at = 0;
        for part in own.iter().filter(|part| !part.is_empty()) {
            let tap = |t: usize| {
                DevicePtr::from_buf_offset(&scratch.d_aux_taps[t], part.start * row_bytes).as_ptr()
            };
            ops_tensor::concat_5way_fp16(
                &OnecatConcat5WayDesc {
                    src0: tap(0),
                    src1: tap(1),
                    src2: tap(2),
                    src3: tap(3),
                    src4: tap(4),
                    dst: DeviceMutPtr::from_buf_offset(cat, at * TAPS * row_bytes).as_mut_ptr(),
                    num_rows: part.len() as i32,
                    cols_per_src: self.hidden_size,
                },
                stream,
            )?;
            at += part.len();
        }
        let projected = mine * TAPS * row_bytes;
        if mine > 0 {
            linear_forward_fast(
                &self.fc,
                sess,
                DevicePtr::from_buf(cat),
                DeviceMutPtr::from_buf_offset(cat, projected),
                mine as i32,
                1.0,
                DeviceMutPtr::from_buf(d_workspace),
                d_workspace.len(),
                stream,
            )?;
        }

        // Normed to their place in the pass, and to the other ranks.
        let mut at = projected;
        for (p, (part, own)) in rows.parts.iter().zip(&own).enumerate() {
            ops_comm::rows_wait(rows.comm, rows.slot + p, stream)?;
            if !own.is_empty() {
                ops_spec::spec_rmsnorm_f32_res(
                    &OnecatSpecRmsNormResDesc {
                        x: DevicePtr::from_buf_offset(cat, at).as_ptr(),
                        residual_f32: ptr::null_mut(),
                        weight: self.hidden_norm.as_ptr(),
                        out: DeviceMutPtr::from_buf_offset(
                            scratch.d_ctx_hidden,
                            own.start * row_bytes,
                        )
                        .as_mut_ptr(),
                        num_tokens: own.len() as i32,
                        hidden_size: self.hidden_size,
                        eps: self.host.rms_eps,
                        residual_scale: 1.0,
                        has_residual: false,
                    },
                    stream,
                )?;
                at += own.len() * row_bytes;
            }
            ops_comm::rows_to_all(
                rows.comm,
                &RowExchange {
                    slot: rows.slot + p,
                    buf: scratch.d_ctx_hidden,
                    offset: part.start * row_bytes,
                    num_rows: part.len() as i32,
                    row_bytes,
                },
                stream,
            )?;
        }
        for p in 0..rows.parts.len() {
            ops_comm::rows_wait(rows.comm, rows.slot + p, stream)?;
        }

        // K and V of all rows of the parts for this rank's heads.
        let kept = (total - from) as i32;
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: DevicePtr::from_buf_offset(scratch.d_ctx_hidden, from * row_bytes).as_ptr(),
                b: one.weights.as_ptr(),
                bias: ptr::null(),
                c: cat.as_mut_ptr(),
                m: kept,
                n: one.n,
                k: one.k,
                alpha: one.alpha,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            },
            stream,
        )?;
        self.write_ctx_kv(
            DevicePtr::from_buf(cat),
            positions.elem_add::<i32>(from),
            slot_mapping.elem_add::<i32>(from),
            kept,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{rows_in_sight, share_of};

    #[test]
    fn a_pass_far_before_the_end_shows_the_drafter_nothing() {
        // The prompt ends 28,000 rows behind this pass, and no state is saved before that.
        assert!(rows_in_sight(&[30_048], 2_048, 2_064).is_empty());
        assert!(rows_in_sight(&[4_112], 2_048, 2_064).is_empty());
        assert_eq!(rows_in_sight(&[4_111], 2_048, 2_064), [2_047..2_048]);
    }

    #[test]
    fn the_window_before_every_place_is_seen() {
        // The last pass and the one before it, for a prompt that ends 700 rows into the last.
        assert_eq!(rows_in_sight(&[700], 700, 2_064), [0..700]);
        assert_eq!(rows_in_sight(&[2_748], 2_048, 2_064), [684..2_048]);
        // A state saved inside the pass, and the end of the prompt just out of the pass's sight.
        assert_eq!(
            rows_in_sight(&[512, 3_584], 2_048, 2_064),
            [0..512, 1_520..2_048]
        );
        assert_eq!(
            rows_in_sight(&[3_584, 512, 1_900], 2_048, 2_064),
            [0..2_048]
        );
    }

    #[test]
    fn without_knowledge_all_rows_are_taken() {
        assert_eq!(rows_in_sight(&[], 1_024, 2_064), [0..1_024]);
    }

    /// Every row within the window before a place somebody writes from is in a piece, and no other row between pieces is.
    #[test]
    fn exactly_the_rows_in_sight_are_kept() {
        let (rows, window) = (96usize, 40usize);
        for a in 1..200i32 {
            for b in 1..200i32 {
                let pieces = rows_in_sight(&[a, b], rows, window);
                for row in 0..rows {
                    let seen = [a, b].iter().any(|&p| {
                        let p = p as usize;
                        row < p && row + window >= p
                    });
                    assert_eq!(
                        pieces.iter().any(|r| r.contains(&row)),
                        seen,
                        "{a} {b} {row}"
                    );
                }
                assert!(pieces.windows(2).all(|w| w[0].end < w[1].start));
            }
        }
    }

    #[test]
    fn every_row_belongs_to_one_rank() {
        assert_eq!(share_of(&(0..10), 0, 4), 0..3);
        assert_eq!(share_of(&(0..10), 3, 4), 9..10);
        assert_eq!(share_of(&(768..1537), 1, 4), 961..1154);
        assert_eq!(share_of(&(5..7), 3, 4), 7..7);
        for rows in [1, 2, 65, 300, 1024, 2047] {
            for ranks in [2, 4] {
                let part = 100..100 + rows;
                let shares: Vec<_> = (0..ranks).map(|r| share_of(&part, r, ranks)).collect();
                assert_eq!(shares[0].start, 100);
                assert_eq!(shares[ranks - 1].end, 100 + rows);
                assert!(shares.windows(2).all(|w| w[0].end == w[1].start));
            }
        }
    }
}
