// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Single-hop TP2 greedy verification. Both the recorded check and the
//! greedy tail of a graph that leaves scores use the same selection.

use anyhow::{Context, Result};
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session, mem};
use onecat_plan::LmHeadTop1Policy;
use tracing::{info, warn};

use super::MuseGlimmerRank;
use crate::blocks::UnifiedLmHead;
use crate::blocks::mg_clock::DraftMode;

pub(super) struct BestWord {
    mode: DraftMode,
    global_ids: DeviceBuffer,
}

impl BestWord {
    pub(super) fn prepare(
        sess: &Session,
        head: &UnifiedLmHead,
        verifies: bool,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let mode = DraftMode::load_best()?;
        if mode == DraftMode::Off {
            return Ok(None);
        }
        if !verifies
            || head.tp_size != 2
            || !head.is_sharded()
            || head.top1_policy != LmHeadTop1Policy::P2pLl1HopTop1x
        {
            if head.rank == 0 {
                warn!(
                    "ONECAT_MG_BEST off, requires DFlash2 and two NVLink ranks with a split vocabulary"
                );
            }
            return Ok(None);
        }
        // The packed kernel uses the map only for the winning column. An
        // increasing map preserves the lower-global-id tie break within a rank.
        let ids: Vec<i32> = (head.vocab_offset..head.vocab_offset + head.vocab_local).collect();
        let global_ids = sess.alloc_buffer(std::mem::size_of_val(ids.as_slice()))?;
        mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&global_ids), &ids, stream)?;
        mem::stream_sync(stream)?;
        if head.rank == 0 {
            info!(
                ?mode,
                "ONECAT_MG_BEST enabled for two-rank greedy verification"
            );
        }
        Ok(Some(Self { mode, global_ids }))
    }

    pub(super) fn bytes(&self) -> usize {
        self.global_ids.len()
    }
}

impl MuseGlimmerRank {
    pub(super) fn choose_verify_words(
        &self,
        comm: Option<&Comm>,
        rows: i32,
        out: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let head = &self.lm_head;
        if let Some(best) = &self.best
            && (1..=512).contains(&rows)
            && best.mode.enabled(self.df_ref()?.draft_arm)
        {
            let comm = comm.context("ONECAT_MG_BEST requires both ranks")?;
            head.mask_padded_tail_fp16(rows, stream)?;
            onecat_ops::lm_head::local_argmax_remap_fp16(
                DevicePtr::from_buf(&head.d_logits),
                DevicePtr::from_buf(&best.global_ids),
                DeviceMutPtr::from_buf(&head.d_local_argmax_packed),
                rows,
                head.vocab_local,
                stream,
            )?;
            return onecat_ops::comm::top1x_argmax(
                comm,
                DevicePtr::from_buf(&head.d_local_argmax_packed),
                out,
                rows,
                stream,
            );
        }
        head.apply_softcap_mask_and_local_argmax(rows, 0.0, true, stream)?;
        head.finish_greedy_argmax(comm, rows, out, true, true, false, stream)
    }
}
