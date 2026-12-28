// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! A single card owns all the columns. Resolve the layout before allocating
//! exchange buffers or opening a ranking file for a different pack.
use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_ops::{DeviceBuffer, DeviceMutPtr};
use onecat_weights::MuseGlimmerPackMeta;
use tracing::{info, warn};

use super::types::MuseGlimmerScratch;
use crate::blocks::SharedDFlash2Engine;
use crate::blocks::dflash2::DFlash2Meta;
use crate::blocks::mg_clock::DraftMode;

pub(super) fn report_layout() -> Result<()> {
    // The native switches are parsed by the library at load time. Report
    // eligibility here without reading them again or changing another rank.
    info!("ONECAT_MG_AHEADQ off, ONECAT_MG_AHEADG off on TP1 (no DirectPush receives)");
    info!("ONECAT_MG_GLOBAL off on TP1 (requires 8 query heads and 1 KV head)");
    if onecat_plan::mg_switch("ONECAT_MG_DFROWS")? {
        warn!("ONECAT_MG_DFROWS off on TP1 (no peers to exchange prompt rows)");
    }
    if DraftMode::load()? != DraftMode::Off {
        warn!("ONECAT_MG_DRAFTER off on TP1 (column exchange requires peers)");
    }
    if DraftMode::load_head()? != DraftMode::Off {
        warn!("ONECAT_MG_HEAD off on TP1 (ranking file requires a sharded vocabulary)");
    }
    Ok(())
}

/// Contiguous attention matrix with the backing allocation kept alive.
pub(super) struct Plane {
    buffer: Arc<DeviceBuffer>,
    offset: usize,
}

impl From<DeviceBuffer> for Plane {
    fn from(owned: DeviceBuffer) -> Self {
        Self {
            buffer: Arc::new(owned),
            offset: 0,
        }
    }
}

impl Plane {
    #[inline]
    pub(super) fn ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.buffer, self.offset)
    }

    #[inline]
    pub(super) fn as_ptr(&self) -> *const c_void {
        self.ptr().as_ptr()
    }

    #[inline]
    pub(super) fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr().as_mut_ptr()
    }
}

// Split QKVG reads d_gate_up. Its four outputs and attention output are
// simultaneously live but all five are dead before SiLU writes d_mlp_mid.
fn share_attention(target: &mut MuseGlimmerScratch) -> Result<usize> {
    let mut used = 0usize;
    for plane in [
        &mut target.d_q,
        &mut target.d_gate,
        &mut target.d_k,
        &mut target.d_v,
        &mut target.d_attn_out,
    ] {
        let bytes = plane.buffer.len();
        ensure!(
            used.is_multiple_of(16) && bytes <= target.d_mlp_mid.len() - used,
            "ONECAT_MG_SCRATCH requires space for all five aligned attention matrices"
        );
        plane.buffer = Arc::clone(&target.d_mlp_mid);
        plane.offset = used;
        used += bytes;
    }
    Ok(used)
}

// TP1 never splits the prompt over streams. The target's last down projection
// consumes the intermediate before context sync starts, including graph replay.
// Only the five taps survive across that boundary. Drop the original
// buffers before querying free memory, keeping the drafter's row cap unchanged.
pub(super) fn share_scratch(
    tp: usize,
    target: &mut MuseGlimmerScratch,
    draft: Option<(&mut SharedDFlash2Engine, &DFlash2Meta)>,
    meta: &MuseGlimmerPackMeta,
    rotation: &Arc<DeviceBuffer>,
) -> Result<usize> {
    if !onecat_plan::mg_switch("ONECAT_MG_SCRATCH")? {
        return Ok(0);
    }
    if tp != 1 {
        info!("ONECAT_MG_SCRATCH off (requires a single target rank)");
        return Ok(0);
    }
    let Some((df, dm)) = draft else {
        info!("ONECAT_MG_SCRATCH off on TP1 (no DFlash2 context)");
        return Ok(0);
    };
    let cat = df.d_aux_cat.len();
    let hidden = df.d_ctx_hidden.len();
    ensure!(
        target.parts.is_none() && cat <= target.d_gate_up.len() && hidden <= target.d_mlp_mid.len(),
        "ONECAT_MG_SCRATCH requires sequential target buffers of at least {cat} and {hidden} bytes"
    );
    let attention = share_attention(target)?;
    // Both caches were initialized with identical positions, scale 1 and
    // the FP64 cache builder. A different drafter may use its own base.
    let shared_rope = dm.head_dim as usize == meta.head_dim
        && dm.rope_theta.unwrap_or(meta.rope_theta) == meta.rope_theta
        && rotation.len() == df.shared.cos_sin_cache.len();
    let table = if shared_rope {
        let shared = Arc::get_mut(&mut df.shared).context("DFlash2 already shared at setup")?;
        shared.cos_sin_cache = Arc::clone(rotation);
        rotation.len()
    } else {
        0
    };
    df.d_aux_cat = Arc::clone(&target.d_gate_up);
    df.d_ctx_hidden = Arc::clone(&target.d_mlp_mid);
    let bytes = cat + hidden + attention + table;
    info!(
        bytes,
        attention, shared_rope, "ONECAT_MG_SCRATCH=1 on TP1: DFlash2 reuses target MLP buffers"
    );
    Ok(bytes)
}
