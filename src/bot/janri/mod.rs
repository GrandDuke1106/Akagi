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

pub use cache::{
    get_or_load_engine, get_or_load_engine_for_players, probe_engine_status, JanriEngineStatus,
    LoadedJanriEngine,
};
pub use meta::{JanriHudMeta, JanriSearchMeta};
pub use review::{
    render_janri_review_html, review_mjai_events, JanriBlunderSeverity, JanriCandidateReview,
    JanriDecisionReview, JanriKyokuReviewSummary, JanriReviewReport, JanriReviewSummary,
};
pub use session::{build, JanriBot};

use crate::config::Platform;
use crate::schema::{GameMeta, KyokuMode, MatchInfo, MjaiEvent as AkagiEvent};
use janri_core::{MjaiEvent as JanriEvent, RankWeights, RulesetConfig};
use janri_search::{BeliefSamplerConfig, SearchConfig, SearchTriggerConfig};

/// Reserved built-in bot identifier for the in-process Janri (`v1` 4P & `v2` 4P/3P) engine.
pub const JANRI_4P: &str = "janri";

/// Whether `name` selects the built-in native Janri engine.
pub fn is_janri(name: &str) -> bool {
    name == JANRI_4P
}

/// Resolve a configured Janri ruleset name (or `"auto"`) for a 4-player game.
pub fn resolve_ruleset(
    spec: &str,
    platform: Platform,
    game_meta: Option<&GameMeta>,
    kyoku_mode: Option<KyokuMode>,
) -> (&'static str, RulesetConfig) {
    resolve_ruleset_for_players(spec, 4, platform, game_meta, kyoku_mode)
}

/// Resolve a configured Janri ruleset name (or `"auto"`) for `num_players` (`4` or `3`),
/// ensuring the returned [`RulesetConfig`] always matches `num_players` even if the user
/// left a 4P preset selected when entering a 3P Sanma match (or vice versa).
pub fn resolve_ruleset_for_players(
    spec: &str,
    num_players: u8,
    platform: Platform,
    game_meta: Option<&GameMeta>,
    kyoku_mode: Option<KyokuMode>,
) -> (&'static str, RulesetConfig) {
    let lowered = spec.trim().to_ascii_lowercase();
    if num_players == 3 {
        return match lowered.as_str() {
            "mahjong-soul-sanma" | "majsoul-sanma" | "mahjong-soul-sanma-hanchan"
            | "mahjong-soul" | "majsoul" | "mahjong-soul-hanchan" => (
                "mahjong-soul-sanma",
                RulesetConfig::mahjong_soul_sanma_hanchan(),
            ),
            "mahjong-soul-sanma-tonpu"
            | "majsoul-sanma-tonpu"
            | "mahjong-soul-tonpu"
            | "majsoul-tonpu" => {
                let mut r = RulesetConfig::mahjong_soul_sanma_hanchan();
                r.base_rounds = 3;
                ("mahjong-soul-sanma-tonpu", r)
            }
            "mahjong-soul-sanma-marudori" | "majsoul-sanma-marudori" => (
                "mahjong-soul-sanma-marudori",
                RulesetConfig::mahjong_soul_sanma_marudori(),
            ),
            "tenhou-sanma-hanchan" | "tenhou-sanma" | "tenhou-hanchan" | "tenhou" => (
                "tenhou-sanma-hanchan",
                RulesetConfig::tenhou_sanma_hanchan(),
            ),
            "tenhou-sanma-tonpu" | "tenhou-tonpu" => {
                ("tenhou-sanma-tonpu", RulesetConfig::tenhou_sanma_tonpu())
            }
            "sanma-openskill"
            | "riichi-dev-sanma"
            | "riichi-dev-openskill"
            | "riichi-dev"
            | "mahjong-soul-tournament"
            | "majsoul-tournament" => ("sanma-openskill", RulesetConfig::sanma_openskill()),
            _ => resolve_auto_sanma_ruleset(platform, game_meta, kyoku_mode),
        };
    }

    match lowered.as_str() {
        "mahjong-soul"
        | "majsoul"
        | "mahjong-soul-hanchan"
        | "mahjong-soul-sanma"
        | "majsoul-sanma"
        | "mahjong-soul-sanma-hanchan"
        | "mahjong-soul-sanma-marudori"
        | "majsoul-sanma-marudori" => ("mahjong-soul", RulesetConfig::mahjong_soul_hanchan()),
        "mahjong-soul-tonpu"
        | "majsoul-tonpu"
        | "mahjong-soul-sanma-tonpu"
        | "majsoul-sanma-tonpu" => {
            let mut r = RulesetConfig::mahjong_soul_hanchan();
            r.base_rounds = 4;
            ("mahjong-soul-tonpu", r)
        }
        "mahjong-soul-tournament" | "majsoul-tournament" => (
            "mahjong-soul-tournament",
            RulesetConfig::mahjong_soul_tournament(),
        ),
        "tenhou-hanchan" | "tenhou" | "tenhou-sanma-hanchan" | "tenhou-sanma" => {
            ("tenhou-hanchan", RulesetConfig::tenhou_hanchan())
        }
        "tenhou-tonpu" | "tenhou-sanma-tonpu" => ("tenhou-tonpu", RulesetConfig::tenhou_tonpu()),
        "riichi-dev-openskill" | "riichi-dev" | "sanma-openskill" | "riichi-dev-sanma" => {
            ("riichi-dev-openskill", RulesetConfig::riichi_dev_openskill())
        }
        "m-league" | "mleague" => ("m-league", RulesetConfig::m_league()),
        _ => resolve_auto_ruleset(platform, game_meta, kyoku_mode),
    }
}

fn resolve_auto_sanma_ruleset(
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
                        let mut r = RulesetConfig::mahjong_soul_sanma_hanchan();
                        r.rank_weights = RankWeights::SANMA_OPENSKILL;
                        return ("mahjong-soul-sanma-tournament", r);
                    }
                    if meta.match_mode == Some(1) {
                        let mut r = RulesetConfig::mahjong_soul_sanma_hanchan();
                        r.base_rounds = 3;
                        return ("mahjong-soul-sanma-tonpu", r);
                    }
                    return (
                        "mahjong-soul-sanma",
                        RulesetConfig::mahjong_soul_sanma_hanchan(),
                    );
                }
                MatchInfo::Tenhou { go_type, .. } => {
                    if let Some(gt) = go_type {
                        if (gt & 0x08) == 0 {
                            return ("tenhou-sanma-tonpu", RulesetConfig::tenhou_sanma_tonpu());
                        }
                    }
                    return (
                        "tenhou-sanma-hanchan",
                        RulesetConfig::tenhou_sanma_hanchan(),
                    );
                }
                MatchInfo::RiichiCity { .. } => {
                    return (
                        "mahjong-soul-sanma",
                        RulesetConfig::mahjong_soul_sanma_hanchan(),
                    );
                }
            }
        }
        if meta.match_mode == Some(1) && platform == Platform::Majsoul {
            let mut r = RulesetConfig::mahjong_soul_sanma_hanchan();
            r.base_rounds = 3;
            return ("mahjong-soul-sanma-tonpu", r);
        }
    }

    match (platform, kyoku_mode) {
        (Platform::Tenhou, Some(KyokuMode::EastOnly)) => {
            ("tenhou-sanma-tonpu", RulesetConfig::tenhou_sanma_tonpu())
        }
        (Platform::Tenhou, _) => (
            "tenhou-sanma-hanchan",
            RulesetConfig::tenhou_sanma_hanchan(),
        ),
        (_, Some(KyokuMode::EastOnly)) => {
            let mut r = RulesetConfig::mahjong_soul_sanma_hanchan();
            r.base_rounds = 3;
            ("mahjong-soul-sanma-tonpu", r)
        }
        _ => (
            "mahjong-soul-sanma",
            RulesetConfig::mahjong_soul_sanma_hanchan(),
        ),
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

/// Convert an Akagi [`AkagiEvent`] into a 4-player or 3-player Sanma [`JanriEvent`].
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
            if *num_players != 4 && *num_players != 3 {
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
            let p_cnt = *num_players as usize;
            if (p_cnt != 4 && p_cnt != 3) || tehais.len() < p_cnt {
                return None;
            }
            let scores_arr = if scores.len() >= 4 {
                Some([scores[0], scores[1], scores[2], scores[3]])
            } else if p_cnt == 3 && scores.len() == 3 {
                Some([scores[0], scores[1], scores[2], 0])
            } else {
                None
            };
            let tehais_arr: [[String; 13]; 4] = std::array::from_fn(|s| {
                if s >= p_cnt {
                    return std::array::from_fn(|_| String::new());
                }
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
            let d4 = deltas.as_ref().and_then(|v| {
                if v.len() >= 4 {
                    Some([v[0], v[1], v[2], v[3]])
                } else if v.len() == 3 {
                    Some([v[0], v[1], v[2], 0])
                } else {
                    None
                }
            });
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
            let d4 = deltas.as_ref().and_then(|v| {
                if v.len() >= 4 {
                    Some([v[0], v[1], v[2], v[3]])
                } else if v.len() == 3 {
                    Some([v[0], v[1], v[2], 0])
                } else {
                    None
                }
            });
            Some(JanriEvent::Ryukyoku {
                reason: None,
                deltas: d4,
                scores: None,
            })
        }
        AkagiEvent::Kita { actor, pai } => Some(JanriEvent::Kita {
            actor: *actor,
            pai: pai.clone().unwrap_or_else(|| "N".to_string()),
        }),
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
        JanriEvent::Kita { actor, pai } => AkagiEvent::Kita {
            actor,
            pai: Some(if pai.is_empty() { "N".to_string() } else { pai }),
        },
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

#[cfg(test)]
mod tests {
    use super::*;
    use janri_nn::{InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration};
    use std::path::PathBuf;
    use std::sync::Arc;

    #[test]
    fn ruleset_resolution_respects_player_count_and_cross_mode_guardrails() {
        let (name_3p, r_3p) =
            resolve_ruleset_for_players("auto", 3, Platform::Majsoul, None, None);
        assert_eq!(name_3p, "mahjong-soul-sanma");
        assert_eq!(r_3p.num_players, 3);
        assert!(r_3p.is_sanma());

        // Leaving a 4P preset selected in config while starting a 3P Sanma match
        // must automatically map to the 3P Sanma ruleset rather than feeding a 4P
        // RulesetConfig into a 3P KyokuState.
        let (mapped_3p, mr_3p) =
            resolve_ruleset_for_players("tenhou-hanchan", 3, Platform::Tenhou, None, None);
        assert_eq!(mapped_3p, "tenhou-sanma-hanchan");
        assert_eq!(mr_3p.num_players, 3);

        // Conversely, leaving a 3P preset selected when entering a 4P match maps back to 4P.
        let (mapped_4p, mr_4p) = resolve_ruleset_for_players(
            "mahjong-soul-sanma-marudori",
            4,
            Platform::Majsoul,
            None,
            None,
        );
        assert_eq!(mapped_4p, "mahjong-soul");
        assert_eq!(mr_4p.num_players, 4);
    }

    #[test]
    fn sanma_events_and_kita_convert_and_review_cleanly_on_v2() {
        let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg.num_players = 3;
        let weights = JanriWeights::init(cfg.clone(), 42);
        let engine = InferenceEngine::new_pure_cpu(weights);
        let loaded = LoadedJanriEngine {
            engine: Arc::new(engine),
            generation: ModelGeneration::V2,
            num_players: 3,
            d_model: cfg.d_model,
            num_layers: cfg.num_layers,
            weights_path: PathBuf::from("tiny_v2_sanma.safetensors"),
            weights_name: "tiny_v2_sanma.safetensors".to_string(),
            actual_backend: "pure-cpu".to_string(),
            fallback_reason: None,
            file_size_bytes: 1024,
            mtime_ms: None,
        };

        let events = vec![
            AkagiEvent::StartGame {
                names: vec!["Hero".into(), "Shimo".into(), "Kami".into()],
                kyoku_first: Some(3),
                aka_flag: Some(true),
                id: Some(0),
                num_players: 3,
                game_meta: None,
            },
            AkagiEvent::StartKyoku {
                bakaze: "E".into(),
                dora_marker: "1p".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                scores: vec![35000, 35000, 35000],
                tehais: vec![
                    vec![
                        "1m".into(), "9m".into(), "1p".into(), "2p".into(), "3p".into(),
                        "4p".into(), "5pr".into(), "6p".into(), "2s".into(), "3s".into(),
                        "4s".into(), "E".into(), "N".into(),
                    ],
                    vec![
                        "1m".into(), "1p".into(), "1p".into(), "9p".into(), "9p".into(),
                        "1s".into(), "1s".into(), "9s".into(), "9s".into(), "S".into(),
                        "S".into(), "W".into(), "W".into(),
                    ],
                    vec![
                        "9m".into(), "2p".into(), "3p".into(), "4p".into(), "7p".into(),
                        "8p".into(), "5sr".into(), "6s".into(), "7s".into(), "P".into(),
                        "P".into(), "F".into(), "C".into(),
                    ],
                ],
                num_players: 3,
                catch_up: 0,
            },
            AkagiEvent::Tsumo {
                actor: 0,
                pai: "E".into(),
            },
            AkagiEvent::Kita {
                actor: 0,
                pai: Some("N".into()),
            },
            AkagiEvent::Tsumo {
                actor: 0,
                pai: "7s".into(),
            },
            AkagiEvent::Dahai {
                actor: 0,
                pai: "9m".into(),
                tsumogiri: false,
            },
            AkagiEvent::EndKyoku,
            AkagiEvent::confirmed_game(
                Some(vec![35000, 35000, 35000]),
                Some(vec![1, 2, 3]),
            ),
        ];

        // Verify bidirectional Kita conversion.
        let kita_j = akagi_to_janri_event(&events[3], Some(0)).expect("3p Kita converts");
        assert!(matches!(kita_j, JanriEvent::Kita { actor: 0, .. }));
        let kita_back = janri_to_akagi_response(kita_j, None);
        assert_eq!(
            kita_back,
            AkagiEvent::Kita {
                actor: 0,
                pai: Some("N".into()),
            }
        );

        let report = review_mjai_events(
            &events,
            &loaded,
            RulesetConfig::mahjong_soul_sanma_hanchan(),
            "mahjong-soul-sanma",
            Some(0),
            InferenceGatingConfig::default(),
            None,
        )
        .expect("3p Sanma v2 review succeeds");
        assert_eq!(report.num_players, 3);
        assert_eq!(report.total_kyokus, 1);
        assert!(
            report.decisions.len() >= 2,
            "expected Kita + post-rinshan discard decisions, got {}",
            report.decisions.len()
        );
        assert_eq!(report.decisions[0].player_action_label, "Kita N");
        for d in &report.decisions {
            assert_eq!(d.rank_probs[3], 0.0, "3P Sanma 4th-place prob must be 0.0");
            let sum3 = d.rank_probs[0] + d.rank_probs[1] + d.rank_probs[2];
            assert!(
                (sum3 - 1.0).abs() < 1e-4,
                "3P Sanma 1st..3rd rank probs must sum to 1.0, got {sum3}"
            );
            assert_eq!(d.turn, 1, "both Kita and post-rinshan discard are turn 1");
        }

        // Also exercise gated V2 posterior rollout search on 3P Sanma.
        let mut scfg = SearchConfig::default();
        scfg.force_trigger = true;
        scfg.sampler.num_worlds = 2;
        scfg.top_k_candidates = 2;
        scfg.horizon_decisions = 2;
        let searched = review_mjai_events(
            &events,
            &loaded,
            RulesetConfig::mahjong_soul_sanma_hanchan(),
            "mahjong-soul-sanma",
            Some(0),
            InferenceGatingConfig {
                deal_in_risk_penalty: 0.25,
                enable_all_last_minogashi_gate: true,
            },
            Some(&scfg),
        )
        .expect("3p Sanma v2 gated search review succeeds");
        assert!(
            searched
                .decisions
                .iter()
                .any(|d| d.search_worlds_evaluated > 0),
            "expected forced v2 search_v2_with_gating to evaluate worlds"
        );
    }

    #[test]
    fn v2_review_masks_right_censored_chi_when_preempted_by_pon() {
        let cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        let weights = JanriWeights::init(cfg.clone(), 99);
        let engine = InferenceEngine::new_pure_cpu(weights);
        let loaded = LoadedJanriEngine {
            engine: Arc::new(engine),
            generation: ModelGeneration::V2,
            num_players: 4,
            d_model: cfg.d_model,
            num_layers: cfg.num_layers,
            weights_path: PathBuf::from("tiny_v2_4p.safetensors"),
            weights_name: "tiny_v2_4p.safetensors".to_string(),
            actual_backend: "pure-cpu".to_string(),
            fallback_reason: None,
            file_size_bytes: 1024,
            mtime_ms: None,
        };

        // Seat 0 discards `3m`:
        // - Seat 1 (`45m...`) can only `Chi 3m` (priority 1)
        // - Seat 2 (`33m...`) calls `Pon 3m` (priority 2, preempting Seat 1!)
        // - Seat 3 (`12m789p789s55566z`) can `Ron 3m` (priority 3, genuinely passed!)
        let events = vec![
            AkagiEvent::StartGame {
                names: vec!["P0".into(), "P1".into(), "P2".into(), "P3".into()],
                kyoku_first: Some(4),
                aka_flag: Some(true),
                id: Some(1),
                num_players: 4,
                game_meta: None,
            },
            AkagiEvent::StartKyoku {
                bakaze: "E".into(),
                dora_marker: "1m".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                scores: vec![25000, 25000, 25000, 25000],
                tehais: vec![
                    vec![
                        "3m".into(), "9m".into(), "1p".into(), "9p".into(), "1s".into(),
                        "9s".into(), "E".into(), "S".into(), "W".into(), "N".into(),
                        "P".into(), "F".into(), "C".into(),
                    ],
                    vec![
                        "4m".into(), "5m".into(), "1p".into(), "2p".into(), "4p".into(),
                        "4s".into(), "5s".into(), "8s".into(), "S".into(), "S".into(),
                        "W".into(), "N".into(), "F".into(),
                    ],
                    vec![
                        "3m".into(), "3m".into(), "2p".into(), "3p".into(), "5p".into(),
                        "5s".into(), "6s".into(), "8s".into(), "W".into(), "W".into(),
                        "N".into(), "F".into(), "C".into(),
                    ],
                    vec![
                        "1m".into(), "2m".into(), "7p".into(), "8p".into(), "9p".into(),
                        "7s".into(), "8s".into(), "9s".into(), "P".into(), "P".into(),
                        "P".into(), "F".into(), "F".into(),
                    ],
                ],
                num_players: 4,
                catch_up: 0,
            },
            AkagiEvent::Tsumo {
                actor: 0,
                pai: "C".into(),
            },
            AkagiEvent::Dahai {
                actor: 0,
                pai: "3m".into(),
                tsumogiri: false,
            },
            AkagiEvent::Pon {
                actor: 2,
                target: 0,
                pai: "3m".into(),
                consumed: ["3m".into(), "3m".into()],
            },
            AkagiEvent::Dahai {
                actor: 2,
                pai: "C".into(),
                tsumogiri: false,
            },
            AkagiEvent::EndKyoku,
        ];

        // Seat 1's `Chi 3m` was right-censored by Seat 2's `Pon 3m` -> 0 reviewed decisions!
        let r_seat1 = review_mjai_events(
            &events,
            &loaded,
            RulesetConfig::mahjong_soul_hanchan(),
            "mahjong-soul",
            Some(1),
            InferenceGatingConfig::default(),
            None,
        )
        .expect("seat 1 review succeeds");
        assert_eq!(
            r_seat1.decisions.len(),
            0,
            "right-censored Chi preempted by Pon must NOT be scored as a Pass decision"
        );

        // Seat 3 had higher-priority `Ron 3m` and genuinely chose `Pass` -> 1 reviewed decision (`Pass`)!
        let r_seat3 = review_mjai_events(
            &events,
            &loaded,
            RulesetConfig::mahjong_soul_hanchan(),
            "mahjong-soul",
            Some(3),
            InferenceGatingConfig::default(),
            None,
        )
        .expect("seat 3 review succeeds");
        assert_eq!(r_seat3.decisions.len(), 1);
        assert_eq!(r_seat3.decisions[0].player_action_label, "Pass");
    }
}
