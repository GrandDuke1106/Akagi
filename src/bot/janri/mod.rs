//! Built-in, in-process native Janri (`v1` & `v2`) engine integration.
//!
//! Links directly against Janri's 5 pure-Rust/LibTorch inference crates
//! (`janri-shanten`, `janri-core`, `janri-obs`, `janri-nn`, `janri-search`) so
//! both `Janri v1` (46-action stateless) and `Janri v2` (684-action stateful
//! `FTT` + `W = 128` `V2RingHistory` + cross-kyoku `SeatGameHistory`) run
//! in-process with zero Python/subprocess overhead, dynamic `.safetensors`
//! `mtime` hot-reloading, runtime `PureCpu` / `TorchCpu` / `CUDA FP32` /
//! `CUDA BF16` switching, blind posterior search, rich `meta.show` +
//! `meta.janri` HUD payloads, and local history game review.

pub mod cache;
pub mod meta;
pub mod review;
pub mod session;

pub use cache::{get_or_load_engine, probe_engine_status, JanriEngineStatus, LoadedJanriEngine};
pub use meta::{JanriHudMeta, JanriSearchMeta};
pub use review::{
    render_janri_review_html, review_mjai_events, JanriBlunderSeverity, JanriCandidateReview,
    JanriDecisionReview, JanriKyokuReviewSummary, JanriReviewReport, JanriReviewSummary,
};
pub use session::{build, JanriBot};

use crate::config::Platform;
use crate::schema::{GameMeta, KyokuMode, MatchInfo, MjaiEvent as AkagiEvent};
use janri_core::{MjaiEvent as JanriEvent, RulesetConfig};
use janri_search::{BeliefSamplerConfig, SearchConfig, SearchTriggerConfig};

/// Reserved built-in bot identifier for the in-process Janri 4-player engine.
pub const JANRI_4P: &str = "janri";

/// Whether `name` selects the built-in native Janri engine.
pub fn is_janri(name: &str) -> bool {
    name == JANRI_4P
}

/// Resolve a configured Janri ruleset name (or `"auto"`) to a canonical label
/// and [`RulesetConfig`], taking into account Akagi's active platform, live
/// [`GameMeta`], or historical [`KyokuMode`].
pub fn resolve_ruleset(
    spec: &str,
    platform: Platform,
    game_meta: Option<&GameMeta>,
    kyoku_mode: Option<KyokuMode>,
) -> (&'static str, RulesetConfig) {
    match spec.trim().to_ascii_lowercase().as_str() {
        "mahjong-soul" | "majsoul" | "mahjong-soul-hanchan" => {
            ("mahjong-soul", RulesetConfig::mahjong_soul_hanchan())
        }
        "mahjong-soul-tonpu" | "majsoul-tonpu" => {
            let mut r = RulesetConfig::mahjong_soul_hanchan();
            r.base_rounds = 4;
            ("mahjong-soul-tonpu", r)
        }
        "mahjong-soul-tournament" | "majsoul-tournament" => (
            "mahjong-soul-tournament",
            RulesetConfig::mahjong_soul_tournament(),
        ),
        "tenhou-hanchan" | "tenhou" => ("tenhou-hanchan", RulesetConfig::tenhou_hanchan()),
        "tenhou-tonpu" => ("tenhou-tonpu", RulesetConfig::tenhou_tonpu()),
        "riichi-dev-openskill" | "riichi-dev" => {
            ("riichi-dev-openskill", RulesetConfig::riichi_dev_openskill())
        }
        "m-league" | "mleague" => ("m-league", RulesetConfig::m_league()),
        _ => resolve_auto_ruleset(platform, game_meta, kyoku_mode),
    }
}

fn resolve_auto_ruleset(
    platform: Platform,
    game_meta: Option<&GameMeta>,
    kyoku_mode: Option<KyokuMode>,
) -> (&'static str, RulesetConfig) {
    if let Some(meta) = game_meta {
        if let Some(info) = &meta.match_info {
            match info {
                MatchInfo::Majsoul {
                    contest_uid,
                    room_id,
                    ..
                } => {
                    if contest_uid.is_some_and(|c| c > 0) || room_id.is_some_and(|r| r > 0) {
                        return (
                            "mahjong-soul-tournament",
                            RulesetConfig::mahjong_soul_tournament(),
                        );
                    }
                    if meta.match_mode == Some(1) {
                        let mut r = RulesetConfig::mahjong_soul_hanchan();
                        r.base_rounds = 4;
                        return ("mahjong-soul-tonpu", r);
                    }
                    return ("mahjong-soul", RulesetConfig::mahjong_soul_hanchan());
                }
                MatchInfo::Tenhou { go_type, .. } => {
                    if let Some(gt) = go_type {
                        if (gt & 0x08) == 0 {
                            return ("tenhou-tonpu", RulesetConfig::tenhou_tonpu());
                        }
                    }
                    return ("tenhou-hanchan", RulesetConfig::tenhou_hanchan());
                }
                MatchInfo::RiichiCity { .. } => {
                    return ("mahjong-soul", RulesetConfig::mahjong_soul_hanchan());
                }
            }
        }
        if meta.match_mode == Some(1) && platform == Platform::Majsoul {
            let mut r = RulesetConfig::mahjong_soul_hanchan();
            r.base_rounds = 4;
            return ("mahjong-soul-tonpu", r);
        }
    }

    match (platform, kyoku_mode) {
        (Platform::Tenhou, Some(KyokuMode::EastOnly)) => {
            ("tenhou-tonpu", RulesetConfig::tenhou_tonpu())
        }
        (Platform::Tenhou, _) => ("tenhou-hanchan", RulesetConfig::tenhou_hanchan()),
        (_, Some(KyokuMode::EastOnly)) => {
            let mut r = RulesetConfig::mahjong_soul_hanchan();
            r.base_rounds = 4;
            ("mahjong-soul-tonpu", r)
        }
        _ => ("mahjong-soul", RulesetConfig::mahjong_soul_hanchan()),
    }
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

/// Convert an Akagi [`AkagiEvent`] into a 4-player [`JanriEvent`].
///
/// When `censor_for_seat` is `Some(hero_seat)`, all non-hero hands in
/// `StartKyoku` and non-hero draws in `Tsumo` are replaced with `"?"` so live
/// sessions never observe opponent private tiles even in omniscient test logs.
pub fn akagi_to_janri_event(
    ev: &AkagiEvent,
    censor_for_seat: Option<u8>,
) -> Option<JanriEvent> {
    match ev {
        AkagiEvent::StartGame {
            names,
            kyoku_first,
            aka_flag,
            id,
            num_players,
            ..
        } => {
            if *num_players != 4 {
                return None;
            }
            Some(JanriEvent::StartGame {
                names: names.clone(),
                id: *id,
                kyoku_first: *kyoku_first,
                aka_flag: *aka_flag,
            })
        }
        AkagiEvent::StartKyoku {
            bakaze,
            dora_marker,
            kyoku,
            honba,
            kyotaku,
            oya,
            scores,
            tehais,
            num_players,
            ..
        } => {
            if *num_players != 4 || tehais.len() < 4 {
                return None;
            }
            let scores_arr = if scores.len() >= 4 {
                Some([scores[0], scores[1], scores[2], scores[3]])
            } else {
                None
            };
            let tehais_arr: [[String; 13]; 4] = std::array::from_fn(|s| {
                let hide = censor_for_seat.is_some_and(|hero| hero as usize != s);
                if hide {
                    std::array::from_fn(|_| "?".to_string())
                } else {
                    std::array::from_fn(|i| {
                        tehais[s]
                            .get(i)
                            .cloned()
                            .unwrap_or_else(|| "?".to_string())
                    })
                }
            });
            Some(JanriEvent::StartKyoku {
                bakaze: bakaze.clone(),
                kyoku: *kyoku,
                honba: *honba,
                kyotaku: *kyotaku,
                oya: *oya,
                dora_marker: dora_marker.clone(),
                scores: scores_arr,
                tehais: tehais_arr,
            })
        }
        AkagiEvent::Tsumo { actor, pai } => {
            let masked = if censor_for_seat.is_some_and(|hero| hero != *actor) {
                "?".to_string()
            } else {
                pai.clone()
            };
            Some(JanriEvent::Tsumo {
                actor: *actor,
                pai: masked,
            })
        }
        AkagiEvent::Dahai {
            actor,
            pai,
            tsumogiri,
        } => Some(JanriEvent::Dahai {
            actor: *actor,
            pai: pai.clone(),
            tsumogiri: *tsumogiri,
        }),
        AkagiEvent::Chi {
            actor,
            target,
            pai,
            consumed,
        } => Some(JanriEvent::Chi {
            actor: *actor,
            target: *target,
            pai: pai.clone(),
            consumed: consumed.clone(),
        }),
        AkagiEvent::Pon {
            actor,
            target,
            pai,
            consumed,
        } => Some(JanriEvent::Pon {
            actor: *actor,
            target: *target,
            pai: pai.clone(),
            consumed: consumed.clone(),
        }),
        AkagiEvent::Daiminkan {
            actor,
            target,
            pai,
            consumed,
        } => Some(JanriEvent::Daiminkan {
            actor: *actor,
            target: *target,
            pai: pai.clone(),
            consumed: consumed.clone(),
        }),
        AkagiEvent::Kakan {
            actor,
            pai,
            consumed,
        } => Some(JanriEvent::Kakan {
            actor: *actor,
            pai: pai.clone(),
            consumed: consumed.clone(),
        }),
        AkagiEvent::Ankan { actor, consumed } => Some(JanriEvent::Ankan {
            actor: *actor,
            consumed: consumed.clone(),
        }),
        AkagiEvent::Dora { dora_marker } => Some(JanriEvent::Dora {
            dora_marker: dora_marker.clone(),
        }),
        AkagiEvent::Reach { actor, .. } => Some(JanriEvent::Reach { actor: *actor }),
        AkagiEvent::ReachAccepted { actor } => Some(JanriEvent::ReachAccepted {
            actor: *actor,
            deltas: None,
            scores: None,
        }),
        AkagiEvent::Hora {
            actor,
            target,
            deltas,
            ura_markers,
        } => {
            let d4 = deltas
                .as_ref()
                .filter(|v| v.len() >= 4)
                .map(|v| [v[0], v[1], v[2], v[3]]);
            Some(JanriEvent::Hora {
                actor: *actor,
                target: *target,
                pai: None,
                ura_markers: ura_markers.clone().unwrap_or_default(),
                deltas: d4,
                scores: None,
            })
        }
        AkagiEvent::Ryukyoku { deltas } => {
            let d4 = deltas
                .as_ref()
                .filter(|v| v.len() >= 4)
                .map(|v| [v[0], v[1], v[2], v[3]]);
            Some(JanriEvent::Ryukyoku {
                reason: None,
                deltas: d4,
                scores: None,
            })
        }
        AkagiEvent::Kita { .. } => None,
        AkagiEvent::EndKyoku => Some(JanriEvent::EndKyoku),
        AkagiEvent::EndGame { .. } => Some(JanriEvent::EndGame),
        AkagiEvent::None => Some(JanriEvent::None),
    }
}

/// Convert an outgoing [`JanriEvent`] response back to Akagi's [`AkagiEvent`],
/// optionally populating `Reach.pai` with the predicted/atomic riichi discard.
pub fn janri_to_akagi_response(
    ev: JanriEvent,
    reach_discard_pai: Option<String>,
) -> AkagiEvent {
    match ev {
        JanriEvent::Dahai {
            actor,
            pai,
            tsumogiri,
        } => AkagiEvent::Dahai {
            actor,
            pai,
            tsumogiri,
        },
        JanriEvent::Reach { actor } => AkagiEvent::Reach {
            actor,
            pai: reach_discard_pai,
        },
        JanriEvent::Chi {
            actor,
            target,
            pai,
            consumed,
        } => AkagiEvent::Chi {
            actor,
            target,
            pai,
            consumed,
        },
        JanriEvent::Pon {
            actor,
            target,
            pai,
            consumed,
        } => AkagiEvent::Pon {
            actor,
            target,
            pai,
            consumed,
        },
        JanriEvent::Daiminkan {
            actor,
            target,
            pai,
            consumed,
        } => AkagiEvent::Daiminkan {
            actor,
            target,
            pai,
            consumed,
        },
        JanriEvent::Kakan {
            actor,
            pai,
            consumed,
        } => AkagiEvent::Kakan {
            actor,
            pai,
            consumed,
        },
        JanriEvent::Ankan { actor, consumed } => AkagiEvent::Ankan { actor, consumed },
        JanriEvent::Hora { actor, target, .. } => AkagiEvent::Hora {
            actor,
            target,
            deltas: None,
            ura_markers: None,
        },
        JanriEvent::Ryukyoku { .. } => AkagiEvent::Ryukyoku { deltas: None },
        _ => AkagiEvent::None,
    }
}
