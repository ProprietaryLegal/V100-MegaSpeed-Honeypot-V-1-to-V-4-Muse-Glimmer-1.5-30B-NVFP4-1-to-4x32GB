// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Writing rounds only. Use the existing QPN2 matrices and the layer workspace.
//! Prompt processing has a separate path. Wider rounds keep the one-chat
//! reduction order by assigning independent blocks to each eight-row tile.
use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatNvfp4Qpn2ExDesc, OnecatQuantLayout,
    OnecatSpecRmsNormResDesc, OnecatStream, Session, linear, spec,
};

use super::{DFlash2CtxScratchRef, DFlash2Shared, SharedDFlash2Engine};
use crate::LinearWeight;
use crate::blocks::mg_clock::DraftMode;

const H: i32 = 6656;
const TAPS: usize = 5;
const LAYERS: usize = 5;

fn projection(w: LinearWeight, n: i32, k: i32) -> Result<OnecatNvfp4Qpn2ExDesc> {
    let LinearWeight::Nvfp4 {
        codes,
        scales,
        global_scale,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        n: cols,
        k: width,
    } = w
    else {
        bail!("ONECAT_MG_DRAFTER requires QPN2 weights");
    };
    ensure!(
        (cols, width) == (n, k) && global_scale.is_finite() && global_scale > 0.0,
        "ONECAT_MG_DRAFTER expected {n} x {k} with a positive scale, got {cols} x {width} and {global_scale}"
    );
    Ok(OnecatNvfp4Qpn2ExDesc {
        w_codes: codes.as_ptr(),
        w_scales: scales.as_ptr(),
        global_scale,
        n,
        k,
        ..Default::default()
    })
}

impl SharedDFlash2Engine {
    pub(crate) fn prepare_column_draft(&mut self) -> Result<()> {
        self.draft_mode = DraftMode::load()?;
        self.many_draft_mode = DraftMode::load_many_draft()?;
        if self.many_draft_mode != DraftMode::Off {
            ensure!(
                self.draft_mode == DraftMode::On,
                "ONECAT_MG_MANYDRAFT requires ONECAT_MG_DRAFTER=1"
            );
            if self.shared.host.rank == 0 {
                tracing::info!(mode = ?self.many_draft_mode, "ONECAT_MG_MANYDRAFT enabled for 9 to 16 rows");
            }
        }
        if self.draft_mode != DraftMode::Off {
            let sh = &self.shared;
            ensure!(
                matches!(sh.host.tp_size, 2 | 4)
                    && sh.hidden_size == H
                    && sh.target_layer_ids.len() == TAPS,
                "ONECAT_MG_DRAFTER needs two or four ranks and five taps of width {H}"
            );
            projection(sh.fc, H, H * TAPS as i32)?;
            let kv = 1024 / sh.host.tp_size as i32;
            let q = 4 * kv;
            ensure!(
                sh.layers.len() == LAYERS
                    && sh.local_kv_heads * sh.head_dim == kv
                    && sh.local_q_heads * sh.head_dim == q,
                "ONECAT_MG_DRAFTER needs {LAYERS} layers and local widths {q} for Q and {kv} for K,V"
            );
            for l in &sh.layers {
                projection(l.q_proj, q, H)?;
                projection(l.k_proj, kv, H)?;
                projection(l.v_proj, kv, H)?;
            }
        }
        Ok(())
    }

    pub(super) fn draft_norm(
        &self,
        desc: &OnecatSpecRmsNormResDesc,
        stream: OnecatStream,
    ) -> Result<()> {
        if (1..=8).contains(&desc.num_tokens) && self.draft_mode.enabled(self.draft_arm) {
            spec::spec_draft_norm(desc, stream)
        } else {
            spec::spec_rmsnorm_f32_res(desc, stream)
        }
    }

    pub(super) fn project_query(
        &self,
        l: &super::DFlash2LayerWeights,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let desc = |weight, n, out: &DeviceBuffer| -> Result<_> {
            let mut d = projection(weight, n, H)?;
            d.m = rows;
            d.a_fp16 = self.d_draft_conv_out.as_ptr();
            d.out_fp16 = out.as_mut_ptr();
            Ok(d)
        };
        let kv = self.shared.local_kv_heads * self.shared.head_dim;
        linear::nvfp4_project_many(
            &[
                desc(l.q_proj, 4 * kv, &self.d_draft_q)?,
                desc(l.k_proj, kv, &self.d_draft_k)?,
                desc(l.v_proj, kv, &self.d_draft_v)?,
            ],
            stream,
        )
    }

    pub(super) fn columns_enabled(&self, rows: i32) -> bool {
        match rows {
            1..=8 => self.draft_mode.enabled(self.draft_arm),
            // Two chats. Wider rounds were not shown to be shorter, on two cards they are longer.
            9..=16 => self.many_draft_mode.enabled(self.draft_arm),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_context_kv(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        rows: i32,
        positions: DevicePtr,
        slots: DevicePtr,
        workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let group = if self.columns_enabled(rows) {
            Some(comm.context("ONECAT_MG_DRAFTER needs an NVLink group")?)
        } else {
            None
        };
        self.shared.populate(
            sess,
            &self.ctx_scratch_ref(),
            0..rows.max(0) as usize,
            positions,
            slots,
            workspace,
            group,
            stream,
        )
    }
}

impl DFlash2Shared {
    // fc has consumed the tap buffer. Reuse its first 10 local KV widths
    // per row, in matrix-major order, without modifying the weights.
    pub(super) fn project_context(
        &self,
        scratch: &DFlash2CtxScratchRef<'_>,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<usize> {
        let kv = self.local_kv_heads * self.head_dim;
        let stride = rows as usize * kv as usize * 2;
        let mut ds = [OnecatNvfp4Qpn2ExDesc::default(); 2 * LAYERS];
        ensure!(
            ds.len() * stride <= scratch.d_aux_cat.len(),
            "context KV scratch too small"
        );
        for (d, l) in self.layers.iter().enumerate() {
            for (j, weight) in [l.k_proj, l.v_proj].into_iter().enumerate() {
                let i = 2 * d + j;
                ds[i] = projection(weight, kv, H)?;
                ds[i].m = rows;
                ds[i].a_fp16 = scratch.d_ctx_hidden.as_ptr();
                ds[i].out_fp16 =
                    DeviceMutPtr::from_buf_offset(scratch.d_aux_cat, i * stride).as_mut_ptr();
            }
        }
        linear::nvfp4_project_many(&ds, stream)?;
        Ok(stride)
    }

    pub(super) fn gather_columns(
        &self,
        group: &Comm,
        scratch: &DFlash2CtxScratchRef<'_>,
        rows: i32,
        workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut fc = projection(self.fc, H, H * TAPS as i32)?;
        fc.a_fp16 = scratch.d_aux_cat.as_ptr();
        fc.out_fp16 = scratch.d_ctx_hidden.as_mut_ptr();
        fc.workspace = workspace.as_mut_ptr();
        fc.workspace_bytes = workspace.len();
        fc.m = rows;
        linear::nvfp4_column_gather(group, &fc, stream)
    }
}
