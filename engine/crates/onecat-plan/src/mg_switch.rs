// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The switches of the Muse Glimmer build that the host decides (the kernels' own are read by `MgSwitch` in csrc).

use anyhow::{Result, bail};

/// `name=1` is on, unset or `0` is the maker's way, anything else is an error.
pub fn mg_switch(name: &str) -> Result<bool> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(v) if v == "0" => Ok(false),
        Ok(v) if v == "1" => Ok(true),
        other => bail!("{name} must be 0 or 1, it is {other:?}"),
    }
}
