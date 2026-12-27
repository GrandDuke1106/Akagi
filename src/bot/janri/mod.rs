//! Built-in, in-process native Janri (`v1` & `v2-Apex`) engine integration.
//!
//! Links directly against Janri's 5 pure-Rust/LibTorch inference crates
//! (`janri-shanten`, `janri-core`, `janri-obs`, `janri-nn`, `janri-search`) so
//! both `Janri v1` (46-action stateless) and `Janri v2-Apex` (684-action stateful
//! `FTT` + `W = 128` `V2RingHistory` + `(w, κ)` `V2RewardCond` + `[4_rel, 5]` value
//! heads + cross-kyoku `SeatGameHistory`) run in-process with zero Python/subprocess
//! overhead, dynamic `.safetensors` `mtime` hot-reloading, runtime `PureCpu` /
//! `TorchCpu` / `CUDA FP32` / `CUDA BF16` switching, blind posterior search, rich
//! `meta.show` + `meta.janri` HUD payloads, and local history game review.

pub mod cache;
pub mod meta;
pub mod mjai_conv;
pub mod review;
pub mod ruleset;
pub mod session;
#[cfg(test)]
mod tests;

pub use cache::{
    get_or_load_engine, get_or_load_engine_blocking, get_or_load_engine_for_players,
    get_or_load_engine_for_players_blocking, probe_engine_status, JanriEngineStatus,
    LoadedJanriEngine,
};
pub use meta::{JanriHudMeta, JanriSearchMeta};
pub use mjai_conv::{akagi_to_janri_event, janri_to_akagi_response};
pub use review::{
    render_janri_review_html, review_mjai_events, JanriBlunderSeverity, JanriCandidateReview,
    JanriDecisionReview, JanriKyokuReviewSummary, JanriReviewReport, JanriReviewSummary,
};
pub use ruleset::{resolve_ruleset, resolve_ruleset_for_players};
pub use session::{build, JanriBot};

use janri_search::{BeliefSamplerConfig, SearchConfig, SearchTriggerConfig};

/// Reserved built-in bot identifier for the in-process Janri (`v1` 4P & `v2-Apex` 4P/3P) engine.
pub const JANRI_4P: &str = "janri";

/// Whether `name` selects the built-in native Janri engine.
pub fn is_janri(name: &str) -> bool {
    name == JANRI_4P
}

/// Build an optional [`SearchConfig`] from [`crate::config::JanriConfig`].
pub fn build_search_config(cfg: &crate::config::JanriConfig) -> Option<SearchConfig> {
    if cfg.search_worlds == 0 {
        return None;
    }
    let mut num_worlds = cfg.search_worlds;
    let mut horizon_decisions = (cfg.search_depth.max(1) * 4).clamp(4, 16);
    if !cfg.search_force {
        if cfg.search_budget_ms > 0 && cfg.search_budget_ms < 80 {
            num_worlds = num_worlds.min(16);
            horizon_decisions = horizon_decisions.min(4);
        } else if cfg.search_budget_ms > 0 && cfg.search_budget_ms < 200 {
            num_worlds = num_worlds.min(32);
            horizon_decisions = horizon_decisions.min(6);
        }
    }
    let trigger = SearchTriggerConfig {
        min_entropy_nats: cfg.search_min_entropy.max(0.0),
        top2_prob_gap_max: cfg.search_max_gap.clamp(0.0, 1.0),
        ..SearchTriggerConfig::default()
    };
    let sampler = BeliefSamplerConfig {
        num_worlds,
        ..BeliefSamplerConfig::default()
    };
    Some(SearchConfig {
        trigger,
        sampler,
        force_trigger: cfg.search_force,
        horizon_decisions,
        top_k_candidates: cfg.search_top_k.max(2),
        budget_ms: cfg.search_budget_ms,
        ..SearchConfig::default()
    })
}
