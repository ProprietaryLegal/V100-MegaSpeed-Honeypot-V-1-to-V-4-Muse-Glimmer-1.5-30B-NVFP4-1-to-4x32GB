// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! `ONECAT_MG_TREE`: the drafts of a chat that is alone are a tree instead of a chain, in the same rows.
//!
//! Rank 0 grows the tree from the scores `ONECAT_MG_SURE` reads and cuts it to the width that is worth its rows. Every rank
//! puts its words, positions and table of families in front of the recorded check. Each row writes its K and V where a chain
//! would; once the engine knows which rows were kept, their K and V move together (after jesdga95/basalt's `tree_compact`).

use anyhow::{Context, Result, ensure};
use onecat_ops::attention as ops_attention;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, PinnedBuf, Session};

use crate::blocks::PagedKvArena;
use crate::blocks::dflash2::DFlash2Shared;
use crate::blocks::mg_clock::DraftMode;
use crate::draft_tree::{DraftTree, TREE_ROWS, chain_families};

/// The drafter's scores are divided by this, times the factor its head carries, before they are shares. MEASURED 2026-12-28
/// on 28,704 places of 48 answers: 0.30 at a factor of 0.196 fits what followed best; the scores as they are would make
/// the tree lose to the chain.
const HEAT: f32 = 1.53;

pub(super) fn heat(head_scale: f32) -> f32 {
    HEAT * head_scale
}

/// Where the rows of the last tree wrote their K and V.
struct Written {
    pool: Vec<i32>,
    ring: Vec<i32>,
}

pub(super) struct RowTree {
    mode: DraftMode,
    families: DeviceBuffer,
    staged: PinnedBuf<i32>,
    /// The table on the card is that of a chain.
    chain: bool,
    written: Option<Written>,
}

impl RowTree {
    /// `None`: the switch is off.
    pub(super) fn prepare(
        sess: &Session,
        attn1: bool,
        sure: bool,
        writes: bool,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let mode = DraftMode::load_tree()?;
        if mode == DraftMode::Off || !writes {
            return Ok(None);
        }
        ensure!(
            attn1 && sure,
            "ONECAT_MG_TREE needs ONECAT_MG_ATTN1 and ONECAT_MG_SURE"
        );
        let chain = chain_families();
        let families = sess.alloc_buffer(TREE_ROWS * 4)?;
        families.copy_from_host_slice(&chain, stream)?;
        onecat_ops::stream_sync(stream)?;
        Ok(Some(Self {
            mode,
            families,
            staged: PinnedBuf::filled(TREE_ROWS, 0i32)?,
            chain: true,
            written: None,
        }))
    }

    pub(super) fn on(&self, arm: i32) -> bool {
        self.mode.enabled(arm)
    }

    /// What the check of one chat reads on `arm`; null: its rows are a chain.
    pub(super) fn table(&self, arm: i32) -> DevicePtr {
        if self.on(arm) {
            DevicePtr::from_buf(&self.families)
        } else {
            DevicePtr::null()
        }
    }

    /// Puts the table of the next check on the card. `None`: a chain. The copy before it is through: its round has ended.
    pub(super) fn stage(&mut self, tree: Option<&DraftTree>, stream: OnecatStream) -> Result<()> {
        let tree = tree.filter(|t| !t.is_chain());
        if tree.is_none() && self.chain {
            return Ok(());
        }
        self.staged.copy_from_slice(&chain_families());
        if let Some(tree) = tree {
            let families = tree.families();
            self.staged[..families.len()].copy_from_slice(&families);
        }
        self.families.copy_from_host_slice(&self.staged, stream)?;
        self.chain = tree.is_none();
        Ok(())
    }

    pub(super) fn wrote(&mut self, pool: &[i32], ring: &[i32]) {
        self.written = Some(Written {
            pool: pool.to_vec(),
            ring: ring.to_vec(),
        });
    }

    /// Moves the K and V of `rows`, the kept rows of the last tree, to the first places.
    pub(super) fn keep(
        &mut self,
        rows: &[usize],
        arena: &PagedKvArena,
        ring: Option<&PagedKvArena>,
        drafter: &DFlash2Shared,
        drafter_in_ring: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let written = self
            .written
            .take()
            .context("ONECAT_MG_TREE: rows are kept of a tree that was never checked")?;
        let row_bytes = |heads: i32, dim: i32| (heads * dim * 2) as usize;
        let caches = |a: &PagedKvArena| -> Vec<DeviceMutPtr> {
            a.layers
                .iter()
                .flat_map(|l| [&l.k_cache, &l.v_cache])
                .map(DeviceMutPtr::from_buf)
                .collect()
        };
        let drafts: Vec<DeviceMutPtr> = drafter
            .k_caches
            .iter()
            .chain(&drafter.v_caches)
            .map(DeviceMutPtr::from_buf)
            .collect();
        let draft_bytes = row_bytes(drafter.local_kv_heads, drafter.head_dim);
        let bytes = row_bytes(arena.local_kv_heads, arena.head_dim);
        let mut pool = caches(arena);
        let mut in_ring = ring.map(caches).unwrap_or_default();
        let mut apart = Vec::new();
        match (drafter_in_ring, draft_bytes == bytes) {
            (true, true) => in_ring.extend(drafts),
            (false, true) => pool.extend(drafts),
            _ => apart = drafts,
        }
        let apart_slots = if drafter_in_ring {
            &written.ring
        } else {
            &written.pool
        };
        for (caches, bytes, slots) in [
            (&pool, bytes, &written.pool),
            (&in_ring, bytes, &written.ring),
            (&apart, draft_bytes, apart_slots),
        ] {
            let (from, to): (Vec<i32>, Vec<i32>) = rows
                .iter()
                .enumerate()
                .filter(|&(place, &row)| place != row)
                .map(|(place, &row)| Ok((slot(slots, row)?, slot(slots, place)?)))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            if !from.is_empty() && !caches.is_empty() {
                ops_attention::kv_rows_keep(caches, bytes, &from, &to, stream)?;
            }
        }
        Ok(())
    }
}

fn slot(slots: &[i32], row: usize) -> Result<i32> {
    slots.get(row).copied().with_context(|| {
        format!(
            "ONECAT_MG_TREE: row {row} of a check with {} rows",
            slots.len()
        )
    })
}
