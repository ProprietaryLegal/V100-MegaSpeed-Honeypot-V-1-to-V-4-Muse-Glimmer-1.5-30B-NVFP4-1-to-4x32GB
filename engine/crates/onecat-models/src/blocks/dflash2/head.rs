// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Muse TP4 and TP2. Project for ranking and preserve the original QPN2
//! product and scale for every entry delivered to the selector.
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmNvfp4Desc, OnecatLmHeadQpnDesc,
    OnecatQuantLayout, OnecatStream, Session, lm_head, mem, spec,
};
use onecat_weights::WeightArena;
use tracing::info;

use super::SharedDFlash2Engine;
use crate::LinearWeight;
use crate::blocks::mg_clock::DraftMode;
use crate::blocks::{LmHeadWeight, UnifiedLmHead};

const HIDDEN: usize = 6656;
const WORDS: usize = 50560;
const LIVE: usize = 202048;
const WIDTH: usize = 1536;
const FINALISTS: i32 = 256;
const ROTATION: usize = WIDTH * HIDDEN * 2;
const CODES: usize = WIDTH * WORDS / 2;
const SCALES: usize = WIDTH * WORDS / 32;
const EXACT: usize = WORDS * (HIDDEN / 16) * 9;
const HEAD_BYTES: usize = ROTATION + CODES + SCALES + EXACT;
const _: () = assert!(HEAD_BYTES <= 300_000_000);
const HEADER: usize = 128;
const TOP: usize = 16;
/// Both short lists of a rank with two tables, for eight chats of seven drafts.
const PAIR_BYTES: usize = 2 * 8 * 7 * TOP * size_of::<u64>();

struct Table {
    codes: DeviceBuffer,
    scales: DeviceBuffer,
    exact: DeviceBuffer,
    offset: i32,
}

struct Neighbor {
    table: Table,
    packed: DeviceBuffer,
}

pub(crate) struct ProjectedHead {
    mode: DraftMode,
    many: DraftMode,
    rotation: DeviceBuffer,
    first: Table,
    neighbor: Option<Neighbor>,
    global_scale: f32,
}

// draft_head.cc writes four 50560-word tables. draft_head_pair.sh checks
// tensor identity before binding those same tables to two new manifests.
fn read_header(file: &mut File, rank: usize, tp: usize, manifest: u64) -> Result<()> {
    ensure!(
        file.metadata()?.len() == (HEADER + ROTATION + 4 * (CODES + SCALES)) as u64,
        "wrong length for Muse draft head at width {WIDTH}"
    );
    let mut header = [0u8; HEADER];
    file.read_exact(&mut header)?;
    for (field, expected) in
        header
            .chunks_exact(4)
            .zip([0x3148474d, WIDTH, HIDDEN, WORDS * (4 / tp), LIVE, tp, 1])
    {
        ensure!(
            field == (expected as u32).to_le_bytes(),
            "invalid Muse draft head format, shape or seed"
        );
    }
    let start = 32 + rank * 8;
    ensure!(
        manifest != 0 && header[start..start + 8] == manifest.to_le_bytes(),
        "Muse draft head does not match rank {rank}"
    );
    ensure!(
        header[28..32] != [0; 4] && header[64..].iter().all(u8::is_ascii_hexdigit),
        "missing Muse draft head calibration record"
    );
    Ok(())
}

fn upload(
    file: &mut File,
    sess: &Session,
    bytes: usize,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let mut data = vec![0; bytes];
    file.read_exact(&mut data)?;
    let buffer = sess.alloc_buffer(bytes)?;
    mem::memcpy_h2d_raw_bytes(DeviceMutPtr::from_buf(&buffer), &data, stream)?;
    mem::stream_sync(stream)?;
    Ok(buffer)
}

impl SharedDFlash2Engine {
    pub(crate) fn prepare_projected_head(
        &mut self,
        sess: &Session,
        arena: &WeightArena,
        head: &UnifiedLmHead,
        stream: OnecatStream,
    ) -> Result<usize> {
        let mode = DraftMode::load_head()?;
        let many = DraftMode::load_many_head()?;
        ensure!(
            many == DraftMode::Off || mode == DraftMode::On,
            "ONECAT_MG_MANYHEAD requires ONECAT_MG_HEAD=1"
        );
        if mode == DraftMode::Off {
            return Ok(0);
        }
        let selector = self
            .candidate_selector
            .as_ref()
            .context("ONECAT_MG_HEAD requires the DFlash2 selector")?;
        let LmHeadWeight::Linear(LinearWeight::Nvfp4 {
            codes,
            scales,
            global_scale,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
            n,
            k,
        }) = head.weight
        else {
            bail!("ONECAT_MG_HEAD requires a QPN2 vocabulary");
        };
        // The full selector calls mask_padded_tail_fp16 with softcap
        // zero. The target's final softcap belongs to verification only.
        ensure!(
            matches!(head.tp_size, 2 | 4)
                && head.rank < head.tp_size
                && head.sharded
                && head.hidden_size == k
                && n == (WORDS * (4 / head.tp_size)) as i32
                && k == HIDDEN as i32
                && head.vocab_local == n
                && head.vocab_offset == head.rank as i32 * n
                && head.unpadded_vocab_size == LIVE as i32
                && global_scale.is_finite()
                && global_scale > 0.0
                && selector.top_k == TOP as i32,
            "ONECAT_MG_HEAD requires the Muse TP2 or TP4 head and 16 candidates"
        );
        let dir = arena.pack_dir();
        let mut name = dir
            .file_name()
            .context("expected Muse pack directory")?
            .to_owned();
        name.push(".head");
        let path = dir.with_file_name(name);
        if head.tp_size == 2 && !path.try_exists()? {
            if head.rank == 0 {
                tracing::warn!(
                    ?path,
                    "ONECAT_MG_HEAD off at TP2, missing paired ranking file"
                );
            }
            return Ok(0);
        }
        let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        read_header(
            &mut file,
            head.rank,
            head.tp_size,
            arena.header.manifest_fnv64,
        )
        .with_context(|| format!("reading {}", path.display()))?;
        let rotation = upload(&mut file, sess, ROTATION, stream)?;
        let parts = 4 / head.tp_size;
        file.seek(SeekFrom::Start(
            (HEADER + ROTATION + head.rank * parts * (CODES + SCALES)) as u64,
        ))?;
        // QPN2 interleaves within groups of 32 words. Both halves begin
        // on a complete group. Keep the kernel's 16-bit local indices.
        let mut load = |part: usize| -> Result<Table> {
            let exact = sess.alloc_buffer(EXACT)?;
            let desc = OnecatGemmNvfp4Desc {
                weight_codes: codes.byte_add(part * WORDS * HIDDEN / 2).as_ptr(),
                weight_scales: scales.byte_add(part * WORDS * HIDDEN / 16).as_ptr(),
                n: WORDS as i32,
                k,
                layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
                ..Default::default()
            };
            let codes = upload(&mut file, sess, CODES, stream)?;
            let scales = upload(&mut file, sess, SCALES, stream)?;
            lm_head::nvfp4_projected_pack(&desc, DeviceMutPtr::from_buf(&exact), EXACT, stream)?;
            mem::stream_sync(stream)?;
            Ok(Table {
                codes,
                scales,
                exact,
                offset: head.vocab_offset + (part * WORDS) as i32,
            })
        };
        let first = load(0)?;
        let (neighbor, bytes) = if parts == 2 {
            let second = Neighbor {
                table: load(1)?,
                packed: sess.alloc_buffer(PAIR_BYTES)?,
            };
            (
                Some(second),
                HEAD_BYTES + CODES + SCALES + EXACT + PAIR_BYTES,
            )
        } else {
            (None, HEAD_BYTES)
        };
        self.projected_head = Some(ProjectedHead {
            mode,
            many,
            rotation,
            first,
            neighbor,
            global_scale,
        });
        if head.rank == 0 {
            info!(
                ?mode,
                width = WIDTH,
                finalists = FINALISTS,
                parts,
                bytes,
                "ONECAT_MG_HEAD enabled for single-chat DFlash2 rounds"
            );
            if many != DraftMode::Off {
                info!(?many, "ONECAT_MG_MANYHEAD enabled for 2 to 8 chats");
            }
        }
        Ok(bytes)
    }

    pub(crate) fn draft_graph_bit(&self, arm: i32) -> u64 {
        self.draft_mode.graph_bit(arm)
            | self.many_draft_mode.graph_bit(arm)
            | self
                .projected_head
                .as_ref()
                .map_or(0, |h| h.mode.graph_bit(arm) | h.many.graph_bit(arm))
    }

    pub(super) fn selected_head(&self, batch: usize, steps: usize) -> Option<&ProjectedHead> {
        self.projected_head.as_ref().filter(|head| {
            (1..=7).contains(&steps)
                && match batch {
                    1 => head.mode.enabled(self.draft_arm),
                    2..=8 => head.many.enabled(self.draft_arm),
                    _ => false,
                }
        })
    }
}

impl ProjectedHead {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn top16(
        &self,
        input: DevicePtr,
        rows: usize,
        vals: &DeviceBuffer,
        ids: &DeviceBuffer,
        workspace: DeviceMutPtr,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let m = rows as i32;
        let n = WORDS as i32;
        let input = input.as_ptr();
        let select = |table: &Table| {
            lm_head::nvfp4_projected_topk(
                &OnecatGemmNvfp4Desc {
                    input,
                    global_scale_host: self.global_scale,
                    workspace: workspace.as_mut_ptr(),
                    workspace_bytes,
                    m,
                    n,
                    k: HIDDEN as i32,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
                    ..Default::default()
                },
                &OnecatLmHeadQpnDesc {
                    input,
                    codes: table.codes.as_ptr(),
                    scales_f16: table.scales.as_ptr(),
                    fp16_weight: self.rotation.as_ptr(),
                    out_vals: vals.as_mut_ptr().cast(),
                    out_ids: ids.as_mut_ptr().cast(),
                    m,
                    n,
                    k: WIDTH as i32,
                    vocab_offset: table.offset,
                    unpadded_vocab_size: LIVE as i32,
                    ..Default::default()
                },
                FINALISTS,
                DevicePtr::from_buf(&table.exact),
                stream,
            )
        };
        let Some(second) = &self.neighbor else {
            return select(&self.first);
        };
        let count = rows * TOP;
        for (i, part) in [&self.first, &second.table].into_iter().enumerate() {
            select(part)?;
            spec::spec_topk_pack_pairs_u64(
                DevicePtr::from_buf(vals),
                DevicePtr::from_buf(ids),
                DeviceMutPtr::from_buf_offset(&second.packed, i * count * size_of::<u64>()),
                count as i32,
                stream,
            )?;
        }
        spec::spec_topk_merge_packed_u64(
            DevicePtr::from_buf(&second.packed),
            DeviceMutPtr::from_buf(vals),
            DeviceMutPtr::from_buf(ids),
            2,
            m,
            TOP as i32,
            stream,
        )
    }
}
