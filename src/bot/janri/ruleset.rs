//! 4-player Riichi and 3-player Sanma ruleset resolution for Janri (`v1` & `v2-Apex`).

use crate::config::Platform;
use crate::schema::{GameMeta, KyokuMode, MatchInfo};
use janri_core::{RankWeights, RulesetConfig};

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
            "mahjong-soul-sanma"
            | "majsoul-sanma"
            | "mahjong-soul-sanma-hanchan"
            | "mahjong-soul"
            | "majsoul"
            | "mahjong-soul-hanchan" => (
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
            "tenhou-sanma-tonpu" | "tenhou-tonpu" => (
                "tenhou-sanma-tonpu",
                RulesetConfig::tenhou_sanma_tonpu(),
            ),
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
