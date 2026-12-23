//! Local whole-game Janri (`v1` & `v2`) replay reviewer over Akagi's recorded
//! 4-player and 3-player Sanma `.mjai.jsonl` history event streams, plus HTML export.

use crate::bot::janri::cache::LoadedJanriEngine;
use crate::bot::janri::meta::{describe_akagi_action, format_kyoku_label};
use crate::bot::janri::{akagi_to_janri_event, janri_to_akagi_response};
use crate::schema::MjaiEvent as AkagiEvent;
use anyhow::{bail, Result};
use janri_core::mjai::{decode_mjai_chi, parse_known_tile};
use janri_core::{
    action_to_mjai_response, compute_v2_claim_overridden_seats, v1_action_claim_priority,
    v2_action_claim_priority, v2_action_to_mjai_response, Action, DecisionPhase, KyokuState,
    LegalActionMask, MjaiEvent as JanriEvent, RulesetConfig, SeatGameHistory, V2Action,
    V2DecodedAction, V2LegalMask, V2TileFamily, NUM_V2_ACTIONS,
};
use janri_nn::{
    select_v2_greedy_with_gating, InferenceEngine, InferenceGatingConfig, ModelGeneration,
    V2RingHistory, V2_DEFAULT_EVAL_ALPHA,
};
use janri_obs::{PublicObs, V2EntityObs, NUM_TILE_TOKENS};
use janri_search::{PosteriorSearchEngine, SearchConfig};
use janri_shanten::{MeldInfo, MeldKind, Tile34};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Blunder severity classification matching `janri review` thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JanriBlunderSeverity {
    Optimal,
    Inaccuracy,
    Mistake,
    Blunder,
}

impl JanriBlunderSeverity {
    pub fn from_ev_loss(ev_loss: f32) -> Self {
        if ev_loss > 0.18 {
            Self::Blunder
        } else if ev_loss > 0.08 {
            Self::Mistake
        } else if ev_loss > 0.03 {
            Self::Inaccuracy
        } else {
            Self::Optimal
        }
    }

    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Optimal => "Optimal",
            Self::Inaccuracy => "Inaccuracy",
            Self::Mistake => "Mistake",
            Self::Blunder => "Blunder",
        }
    }
}

/// Ranked candidate action inside a reviewed decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriCandidateReview {
    pub action_id: u16,
    pub label: String,
    pub pais: Vec<String>,
    pub prob: f32,
    pub advantage: f32,
    pub q_value: f32,
    pub deal_in_risk: f32,
}

/// Diagnostic review for a single non-forced player decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriDecisionReview {
    pub decision_index: usize,
    pub kyoku_index: usize,
    pub kyoku_label: String,
    pub turn: u8,
    pub seat: u8,
    pub phase_kind: String,
    pub hand_tiles: Vec<String>,
    pub melds_str: String,
    pub dora_indicators: Vec<String>,
    pub scores: [i32; 4],
    pub rank_probs: [f32; 4],
    pub expected_utility: f32,
    pub player_action_label: String,
    pub player_action_pais: Vec<String>,
    pub player_prob: f32,
    pub top_ai_action_label: String,
    pub top_ai_action_pais: Vec<String>,
    pub top_ai_prob: f32,
    pub is_top1_match: bool,
    pub is_top2_match: bool,
    pub ev_loss: f32,
    pub severity: JanriBlunderSeverity,
    pub candidates: Vec<JanriCandidateReview>,
    pub search_worlds_evaluated: usize,
}

/// Per-kyoku summary metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriKyokuReviewSummary {
    pub kyoku_index: usize,
    pub kyoku_label: String,
    pub decisions: usize,
    pub top1_matches: usize,
    pub mean_ev_loss: f64,
    pub inaccuracies: usize,
    pub mistakes: usize,
    pub blunders: usize,
}

/// Match-level summary metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriReviewSummary {
    pub total_decisions: usize,
    pub top1_matches: usize,
    pub top2_matches: usize,
    pub top1_match_rate: f64,
    pub top2_match_rate: f64,
    pub mean_ev_loss: f64,
    pub optimal_count: usize,
    pub inaccuracy_count: usize,
    pub mistake_count: usize,
    pub blunder_count: usize,
    pub rating_score: f64,
}

const fn default_num_players_4() -> u8 {
    4
}

/// Complete local review report returned to the frontend & HTML exporter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriReviewReport {
    pub generation: String,
    #[serde(default = "default_num_players_4")]
    pub num_players: u8,
    pub weights_name: String,
    pub backend: String,
    pub ruleset_name: String,
    pub rank_weights: [f32; 4],
    pub reviewed_seat: Option<u8>,
    pub player_names: Vec<String>,
    pub total_kyokus: usize,
    pub summary: JanriReviewSummary,
    pub kyokus: Vec<JanriKyokuReviewSummary>,
    pub decisions: Vec<JanriDecisionReview>,
}

/// Evaluate a recorded 4-player or 3-player Sanma Akagi mjai event stream using
/// the loaded Janri (`v1` or `v2`) engine.
pub fn review_mjai_events(
    akagi_events: &[AkagiEvent],
    loaded: &LoadedJanriEngine,
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
) -> Result<JanriReviewReport> {
    let max_seats = rules.active_players() as u8;
    if let Some(seat) = reviewed_seat {
        if seat >= max_seats {
            bail!(
                "invalid seat {seat}; this {}p game supports seats 0..={}",
                max_seats,
                max_seats - 1
            );
        }
    }

    let mut janri_events = Vec::with_capacity(akagi_events.len());
    for ev in akagi_events {
        if let AkagiEvent::StartGame { num_players, .. } = ev {
            if *num_players != 4 && *num_players != 3 {
                bail!("Janri review supports 4-player and 3-player Sanma games (got {num_players}p)");
            }
            if *num_players == 3 && loaded.generation == ModelGeneration::V1 {
                bail!("3-player Sanma review requires a Janri v2 3P checkpoint (current model is Janri v1 4P)");
            }
        }
        if let Some(jev) = akagi_to_janri_event(ev, None) {
            janri_events.push(jev);
        }
    }
    if janri_events.is_empty() {
        bail!("no valid mjai events found in game log");
    }

    match loaded.generation {
        ModelGeneration::V1 => review_v1(
            &janri_events,
            loaded,
            rules,
            ruleset_name,
            reviewed_seat,
            gating,
            search_cfg,
        ),
        ModelGeneration::V2 => review_v2(
            &janri_events,
            loaded,
            rules,
            ruleset_name,
            reviewed_seat,
            gating,
            search_cfg,
        ),
    }
}

fn phase_kind_name(phase: DecisionPhase) -> &'static str {
    match phase {
        DecisionPhase::SelfTurn { .. } => "self_turn",
        DecisionPhase::MeldDiscard { .. } => "meld_discard",
        DecisionPhase::ReachDiscard { .. } => "reach_discard",
        DecisionPhase::KanSelect { .. } => "kan_select",
        DecisionPhase::Claim { .. } => "claim",
        DecisionPhase::Finished => "finished",
    }
}

fn hand_to_mjai_tiles(ks: &KyokuState, seat: u8) -> Vec<String> {
    let h = &ks.players[seat as usize].hand;
    let mut out = Vec::with_capacity(14);
    for t_idx in 0..NUM_TILE_TOKENS {
        let cnt = h.counts[t_idx];
        if cnt == 0 {
            continue;
        }
        let tile = Tile34(t_idx as u8);
        let mut has_aka = tile.aka_slot().is_some_and(|slot| h.aka[slot]);
        for _ in 0..cnt {
            if has_aka {
                out.push(tile.to_mjai_str(true).to_string());
                has_aka = false;
            } else {
                out.push(tile.to_mjai_str(false).to_string());
            }
        }
    }
    out
}

fn format_melds(melds: &[MeldInfo]) -> String {
    if melds.is_empty() {
        return String::new();
    }
    let mut parts = Vec::with_capacity(melds.len());
    for m in melds {
        let kind = match m.kind {
            MeldKind::Chi => "Chi",
            MeldKind::Pon => "Pon",
            MeldKind::Daiminkan => "Daiminkan",
            MeldKind::Kakan => "Kakan",
            MeldKind::Ankan => "Ankan",
        };
        let tiles: Vec<String> = m
            .tiles()
            .into_iter()
            .map(|t| t.to_mjai_str(false).to_string())
            .collect();
        parts.push(format!("{kind}[{}]", tiles.join("")));
    }
    parts.join(" ")
}

fn dora_strs(ks: &KyokuState) -> Vec<String> {
    ks.dora_indicators
        .iter()
        .map(|&t| {
            let is_aka = t
                .aka_slot()
                .is_some_and(|slot| (ks.dora_indicator_aka_mask & (1u8 << slot)) != 0);
            t.to_mjai_str(is_aka).to_string()
        })
        .collect()
}

fn describe_v1_action(ks: &KyokuState, seat: u8, act: Action) -> (String, Vec<String>) {
    if ks.phase.is_kan_select() {
        if let Some(kt) = act.as_kan_tile() {
            let s = kt.to_mjai_str(false).to_string();
            return (format!("Kan {s}"), vec![s]);
        }
    }
    let jev = action_to_mjai_response(ks, seat, act, None);
    let aev = janri_to_akagi_response(jev, None);
    let (label, _, pais) = describe_akagi_action(&aev);
    let text = if pais.is_empty() {
        label.to_string()
    } else {
        format!("{label} {}", pais.join(""))
    };
    (text, pais)
}

fn describe_v2_action(ks: &KyokuState, seat: u8, act: V2Action) -> (String, Vec<String>) {
    match act.decode() {
        Some(V2DecodedAction::Pass) => ("Pass".to_string(), vec![]),
        Some(V2DecodedAction::Kyuushu) => ("Ryukyoku".to_string(), vec![]),
        Some(V2DecodedAction::Kita) => ("Kita N".to_string(), vec!["N".to_string()]),
        Some(V2DecodedAction::Noop) | None => ("None".to_string(), vec![]),
        Some(V2DecodedAction::Tile { tile, family }) => match family {
            V2TileFamily::Tedashi => {
                let s = tile.to_mjai_str(false).to_string();
                (format!("Discard {s}"), vec![s])
            }
            V2TileFamily::TedashiRed => {
                let s = tile.to_mjai_str(true).to_string();
                (format!("Discard {s}"), vec![s])
            }
            V2TileFamily::Tsumogiri => {
                let s = tile.to_mjai_str(false).to_string();
                (format!("Discard {s} (摸切)"), vec![s])
            }
            V2TileFamily::TsumogiriRed => {
                let s = tile.to_mjai_str(true).to_string();
                (format!("Discard {s} (摸切)"), vec![s])
            }
            V2TileFamily::RiichiTedashi => {
                let s = tile.to_mjai_str(false).to_string();
                (format!("Riichi + {s}"), vec![s])
            }
            V2TileFamily::RiichiTedashiRed => {
                let s = tile.to_mjai_str(true).to_string();
                (format!("Riichi + {s}"), vec![s])
            }
            V2TileFamily::RiichiTsumogiri => {
                let s = tile.to_mjai_str(false).to_string();
                (format!("Riichi + {s} (摸切)"), vec![s])
            }
            V2TileFamily::RiichiTsumogiriRed => {
                let s = tile.to_mjai_str(true).to_string();
                (format!("Riichi + {s} (摸切)"), vec![s])
            }
            V2TileFamily::Kan => {
                let s = tile.to_mjai_str(false).to_string();
                (format!("Kan {s}"), vec![s])
            }
            V2TileFamily::Tsumo => {
                let s = tile.to_mjai_str(false).to_string();
                (format!("Tsumo {s}"), vec![s])
            }
            V2TileFamily::Ron => {
                let s = tile.to_mjai_str(false).to_string();
                (format!("Ron {s}"), vec![s])
            }
            V2TileFamily::Pon | V2TileFamily::PonRed => {
                let jev = v2_action_to_mjai_response(ks, seat, act, true);
                let aev = janri_to_akagi_response(jev, None);
                let (_, _, pais) = describe_akagi_action(&aev);
                (format!("Pon {}", pais.join("")), pais)
            }
            V2TileFamily::OpenKan => {
                let jev = v2_action_to_mjai_response(ks, seat, act, true);
                let aev = janri_to_akagi_response(jev, None);
                let (_, _, pais) = describe_akagi_action(&aev);
                (format!("Kan {}", pais.join("")), pais)
            }
            V2TileFamily::ChiLow
            | V2TileFamily::ChiMid
            | V2TileFamily::ChiHigh
            | V2TileFamily::ChiLowRed
            | V2TileFamily::ChiMidRed
            | V2TileFamily::ChiHighRed => {
                let jev = v2_action_to_mjai_response(ks, seat, act, true);
                let aev = janri_to_akagi_response(jev, None);
                let (_, _, pais) = describe_akagi_action(&aev);
                (format!("Chi {}", pais.join("")), pais)
            }
        },
    }
}

fn match_v1_self_action(tail: &[JanriEvent], actor: u8, ks: &KyokuState) -> Option<Action> {
    let first = tail.iter().find(|ev| !matches!(ev, JanriEvent::None))?;
    match first {
        JanriEvent::Reach { actor: a } if *a == actor => Some(Action::REACH),
        JanriEvent::Dahai { actor: a, pai, .. } if *a == actor => {
            let (t, is_aka) = parse_known_tile(pai).ok()?;
            Some(Action::from_discard(t, is_aka))
        }
        JanriEvent::Ankan { actor: a, consumed } if *a == actor => {
            if ks.phase.is_kan_select() {
                let (t, _) = parse_known_tile(&consumed[0]).ok()?;
                Some(Action::from_kan_tile(t))
            } else {
                Some(Action::KAN)
            }
        }
        JanriEvent::Kakan { actor: a, pai, .. } if *a == actor => {
            if ks.phase.is_kan_select() {
                let (t, _) = parse_known_tile(pai).ok()?;
                Some(Action::from_kan_tile(t))
            } else {
                Some(Action::KAN)
            }
        }
        JanriEvent::Hora {
            actor: a, target, ..
        } if *a == actor && *target == actor => Some(Action::HORA),
        JanriEvent::Ryukyoku { .. } => Some(Action::RYUKYOKU),
        _ => None,
    }
}

fn match_v1_claim_action(
    ks: &KyokuState,
    tail: &[JanriEvent],
    discarder: u8,
    seat: u8,
) -> Option<Action> {
    let mask = ks.legal_actions(seat);
    if mask.count() <= 1 {
        return mask.iter().next();
    }
    let p_u8 = ks.rules.active_players() as u8;
    let mut choices = [Action::PASS; 4];
    let mut post_discard_abort = false;

    let mut cur = 0usize;
    while cur < tail.len()
        && matches!(
            tail[cur],
            JanriEvent::ReachAccepted { .. } | JanriEvent::Dora { .. } | JanriEvent::None
        )
    {
        cur += 1;
    }

    if let Some(first_ev) = tail.get(cur) {
        match first_ev {
            JanriEvent::Hora { target, .. } if *target == discarder => {
                let mut scan = cur;
                while scan < tail.len() {
                    match &tail[scan] {
                        JanriEvent::Hora { actor, target, .. }
                            if *target == discarder && *actor != *target =>
                        {
                            choices[(*actor as usize) & 3] = Action::HORA;
                            scan += 1;
                        }
                        JanriEvent::ReachAccepted { .. }
                        | JanriEvent::Dora { .. }
                        | JanriEvent::None => {
                            scan += 1;
                        }
                        _ => break,
                    }
                }
            }
            JanriEvent::Ryukyoku { reason, .. } => {
                let ron_capable: Vec<u8> = (0..p_u8)
                    .filter(|&s| s != discarder && ks.legal_actions(s).contains(Action::HORA))
                    .collect();
                if reason.as_deref() == Some("sanchahou")
                    || (ron_capable.len() == 3 && ks.live_remaining > 0)
                {
                    for s in ron_capable {
                        choices[s as usize] = Action::HORA;
                    }
                } else {
                    post_discard_abort = true;
                }
            }
            JanriEvent::Pon { actor, .. } => {
                choices[(*actor as usize) & 3] = Action::PON;
            }
            JanriEvent::Daiminkan { actor, .. } => {
                choices[(*actor as usize) & 3] = Action::KAN;
            }
            JanriEvent::Chi {
                actor,
                pai,
                consumed,
                ..
            } => {
                if let Ok((_, _, chi_act, _)) = decode_mjai_chi(pai, consumed) {
                    choices[(*actor as usize) & 3] = chi_act;
                }
            }
            _ => {}
        }
    }

    let mut seat_v2_masks: [Option<V2LegalMask>; 4] = [None; 4];
    let mut chosen_prios = [0u8; 4];
    for s in 0..p_u8 {
        if s == discarder {
            continue;
        }
        seat_v2_masks[s as usize] = Some(ks.legal_v2_actions(s));
        chosen_prios[s as usize] = v1_action_claim_priority(choices[s as usize]);
    }
    let overridden =
        compute_v2_claim_overridden_seats(ks, &seat_v2_masks, &chosen_prios, post_discard_abort);
    if overridden[seat as usize] {
        return None;
    }

    let my_picked = choices[seat as usize];
    if mask.contains(my_picked) {
        Some(my_picked)
    } else if mask.contains(Action::PASS) {
        Some(Action::PASS)
    } else {
        mask.iter().next()
    }
}

fn match_v2_self_action(
    ks: &KyokuState,
    tail: &[JanriEvent],
    actor: u8,
    legal: V2LegalMask,
) -> Option<V2Action> {
    let mut non_none = tail.iter().filter(|ev| !matches!(ev, JanriEvent::None));
    match non_none.next()? {
        JanriEvent::Reach { actor: a } if *a == actor => {
            if let Some(JanriEvent::Dahai {
                actor: a2,
                pai,
                tsumogiri,
            }) = non_none.next()
            {
                if *a2 == actor {
                    let (t, is_aka) = parse_known_tile(pai).ok()?;
                    let primary_fam = match (*tsumogiri, is_aka) {
                        (false, false) => V2TileFamily::RiichiTedashi,
                        (false, true) => V2TileFamily::RiichiTedashiRed,
                        (true, false) => V2TileFamily::RiichiTsumogiri,
                        (true, true) => V2TileFamily::RiichiTsumogiriRed,
                    };
                    let primary = V2Action::from_tile_family(t, primary_fam);
                    if legal.contains(primary) {
                        return Some(primary);
                    }
                    let alt_fam = match (!*tsumogiri, is_aka) {
                        (false, false) => V2TileFamily::RiichiTedashi,
                        (false, true) => V2TileFamily::RiichiTedashiRed,
                        (true, false) => V2TileFamily::RiichiTsumogiri,
                        (true, true) => V2TileFamily::RiichiTsumogiriRed,
                    };
                    let alt = V2Action::from_tile_family(t, alt_fam);
                    return Some(if legal.contains(alt) { alt } else { primary });
                }
            }
            None
        }
        JanriEvent::Dahai {
            actor: a,
            pai,
            tsumogiri,
        } if *a == actor => {
            let (t, is_aka) = parse_known_tile(pai).ok()?;
            let primary_fam = match (*tsumogiri, is_aka) {
                (false, false) => V2TileFamily::Tedashi,
                (false, true) => V2TileFamily::TedashiRed,
                (true, false) => V2TileFamily::Tsumogiri,
                (true, true) => V2TileFamily::TsumogiriRed,
            };
            let primary = V2Action::from_tile_family(t, primary_fam);
            if legal.contains(primary) {
                return Some(primary);
            }
            // Post-meld `Chi/Pon` discards logged with `tsumogiri: true` map legally to `Tedashi*` (`last_drawn == None`).
            let alt_fam = match (!*tsumogiri, is_aka) {
                (false, false) => V2TileFamily::Tedashi,
                (false, true) => V2TileFamily::TedashiRed,
                (true, false) => V2TileFamily::Tsumogiri,
                (true, true) => V2TileFamily::TsumogiriRed,
            };
            let alt = V2Action::from_tile_family(t, alt_fam);
            Some(if legal.contains(alt) { alt } else { primary })
        }
        JanriEvent::Ankan { actor: a, consumed } if *a == actor => {
            let (t, _) = parse_known_tile(&consumed[0]).ok()?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Kan))
        }
        JanriEvent::Kakan { actor: a, pai, .. } if *a == actor => {
            let (t, _) = parse_known_tile(pai).ok()?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Kan))
        }
        JanriEvent::Hora {
            actor: a,
            target,
            pai,
            ..
        } if *a == actor && *target == actor => {
            let t = pai
                .as_deref()
                .and_then(|s| parse_known_tile(s).ok())
                .map(|(x, _)| x)
                .or_else(|| ks.players[actor as usize].last_drawn.map(|(x, _)| x))?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Tsumo))
        }
        JanriEvent::Kita { actor: a, .. } if *a == actor => Some(V2Action::KITA),
        JanriEvent::Ryukyoku { .. } => Some(V2Action::KYUUSHU),
        _ => None,
    }
}

/// Match `seat`'s observed claim decision in an MJAI event log tail, returning `None` when
/// `seat`'s true click was right-censored by another player's higher-priority claim
/// (`Ron > Pon/OpenKan > Chi`), upstream `Atamahane` head-bump `Ron`, or post-discard abortive draw.
fn match_v2_claim_action(
    ks: &KyokuState,
    tail: &[JanriEvent],
    discarder: u8,
    seat: u8,
    ct: Tile34,
) -> Option<V2Action> {
    let mask = ks.legal_v2_actions(seat);
    if mask.is_forced() {
        return Some(mask.first_action().unwrap_or(V2Action::NOOP));
    }
    let p_u8 = ks.rules.active_players() as u8;
    let mut choices = [V2Action::PASS; 4];
    let mut post_discard_abort = false;

    let mut cur = 0usize;
    while cur < tail.len()
        && matches!(
            tail[cur],
            JanriEvent::ReachAccepted { .. } | JanriEvent::Dora { .. } | JanriEvent::None
        )
    {
        cur += 1;
    }

    if let Some(first_ev) = tail.get(cur) {
        match first_ev {
            JanriEvent::Hora { target, .. } if *target == discarder => {
                let mut scan = cur;
                while scan < tail.len() {
                    match &tail[scan] {
                        JanriEvent::Hora { actor, target, .. }
                            if *target == discarder && *actor != *target =>
                        {
                            choices[(*actor as usize) & 3] =
                                V2Action::from_tile_family(ct, V2TileFamily::Ron);
                            scan += 1;
                        }
                        JanriEvent::ReachAccepted { .. }
                        | JanriEvent::Dora { .. }
                        | JanriEvent::None => {
                            scan += 1;
                        }
                        _ => break,
                    }
                }
            }
            JanriEvent::Ryukyoku { reason, .. } => {
                let ron_act = V2Action::from_tile_family(ct, V2TileFamily::Ron);
                let ron_capable: Vec<u8> = (0..p_u8)
                    .filter(|&s| s != discarder && ks.legal_v2_actions(s).contains(ron_act))
                    .collect();
                if reason.as_deref() == Some("sanchahou")
                    || (ron_capable.len() == 3 && ks.live_remaining > 0)
                {
                    for s in ron_capable {
                        choices[s as usize] = ron_act;
                    }
                } else {
                    post_discard_abort = true;
                }
            }
            JanriEvent::Pon {
                actor, consumed, ..
            } => {
                let own_red = consumed
                    .iter()
                    .any(|s| parse_known_tile(s).is_ok_and(|(_, aka)| aka));
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(
                    ct,
                    if own_red {
                        V2TileFamily::PonRed
                    } else {
                        V2TileFamily::Pon
                    },
                );
            }
            JanriEvent::Daiminkan { actor, .. } => {
                choices[(*actor as usize) & 3] =
                    V2Action::from_tile_family(ct, V2TileFamily::OpenKan);
            }
            JanriEvent::Chi {
                actor, consumed, ..
            } => {
                let (p1, a1) = parse_known_tile(&consumed[0]).unwrap_or((ct, false));
                let (p2, a2) = parse_known_tile(&consumed[1]).unwrap_or((ct, false));
                let own_red = a1 || a2;
                let min_p = p1.0.min(p2.0);
                let max_p = p1.0.max(p2.0);
                let fam = if ct.0 < min_p {
                    if own_red {
                        V2TileFamily::ChiLowRed
                    } else {
                        V2TileFamily::ChiLow
                    }
                } else if ct.0 > max_p {
                    if own_red {
                        V2TileFamily::ChiHighRed
                    } else {
                        V2TileFamily::ChiHigh
                    }
                } else if own_red {
                    V2TileFamily::ChiMidRed
                } else {
                    V2TileFamily::ChiMid
                };
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(ct, fam);
            }
            _ => {}
        }
    }

    let mut seat_masks: [Option<V2LegalMask>; 4] = [None; 4];
    let mut chosen_all = [V2Action::NOOP; 4];
    let mut chosen_prios = [0u8; 4];
    for s in 0..p_u8 {
        if s == discarder {
            continue;
        }
        let m = if s == seat {
            mask
        } else {
            ks.legal_v2_actions(s)
        };
        seat_masks[s as usize] = Some(m);
        let picked = choices[s as usize];
        let c_act = if m.is_forced() && picked == V2Action::PASS {
            m.first_action().unwrap_or(V2Action::NOOP)
        } else if picked != V2Action::PASS || m.contains(V2Action::PASS) {
            picked
        } else {
            m.first_action().unwrap_or(V2Action::NOOP)
        };
        chosen_all[s as usize] = c_act;
        chosen_prios[s as usize] = v2_action_claim_priority(c_act);
    }

    let overridden =
        compute_v2_claim_overridden_seats(ks, &seat_masks, &chosen_prios, post_discard_abort);
    if overridden[seat as usize] {
        return None;
    }

    let my_picked = chosen_all[seat as usize];
    if mask.contains(my_picked) {
        Some(my_picked)
    } else if mask.contains(V2Action::PASS) {
        Some(V2Action::PASS)
    } else {
        Some(mask.first_action().unwrap_or(V2Action::NOOP))
    }
}

fn finalize_summary(
    decisions: &[JanriDecisionReview],
    kyoku_summaries: &mut [JanriKyokuReviewSummary],
) -> JanriReviewSummary {
    for ks in kyoku_summaries.iter_mut() {
        if ks.decisions > 0 {
            ks.mean_ev_loss /= ks.decisions as f64;
        }
    }
    let total_decisions = decisions.len();
    let mut top1_matches = 0usize;
    let mut top2_matches = 0usize;
    let mut sum_ev_loss = 0.0f64;
    let mut optimal_count = 0usize;
    let mut inaccuracy_count = 0usize;
    let mut mistake_count = 0usize;
    let mut blunder_count = 0usize;
    for d in decisions {
        if d.is_top1_match {
            top1_matches += 1;
        }
        if d.is_top2_match {
            top2_matches += 1;
        }
        sum_ev_loss += f64::from(d.ev_loss);
        match d.severity {
            JanriBlunderSeverity::Optimal => optimal_count += 1,
            JanriBlunderSeverity::Inaccuracy => inaccuracy_count += 1,
            JanriBlunderSeverity::Mistake => mistake_count += 1,
            JanriBlunderSeverity::Blunder => blunder_count += 1,
        }
    }
    let (top1_rate, top2_rate, mean_ev_loss, rating_score) = if total_decisions > 0 {
        let r1 = top1_matches as f64 / total_decisions as f64;
        let r2 = top2_matches as f64 / total_decisions as f64;
        let mean = sum_ev_loss / total_decisions as f64;
        let rating = (100.0 * (-4.5 * mean).exp()).clamp(0.0, 100.0);
        (r1, r2, mean, rating)
    } else {
        (1.0, 1.0, 0.0, 100.0)
    };
    JanriReviewSummary {
        total_decisions,
        top1_matches,
        top2_matches,
        top1_match_rate: top1_rate,
        top2_match_rate: top2_rate,
        mean_ev_loss,
        optimal_count,
        inaccuracy_count,
        mistake_count,
        blunder_count,
        rating_score,
    }
}

fn review_v1(
    events: &[JanriEvent],
    loaded: &LoadedJanriEngine,
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
) -> Result<JanriReviewReport> {
    let engine: &InferenceEngine = &loaded.engine;
    let active_seats: [bool; 4] = std::array::from_fn(|s| match reviewed_seat {
        Some(rs) => rs as usize == s,
        None => true,
    });

    let mut player_names = vec![
        "Player0".to_string(),
        "Player1".to_string(),
        "Player2".to_string(),
        "Player3".to_string(),
    ];
    let mut tracked_scores = [rules.start_score; 4];
    let mut table_history = [SeatGameHistory::default(); 4];
    let mut current_kyoku: Option<KyokuState> = None;
    let mut kyoku_summaries: Vec<JanriKyokuReviewSummary> = Vec::new();
    let mut decisions: Vec<JanriDecisionReview> = Vec::new();

    let eval_one = |ks: &KyokuState,
                    seat: u8,
                    legal: LegalActionMask,
                    player_act: Action,
                    kyoku_index: usize,
                    kyoku_label: &str,
                    kyoku_summaries: &mut Vec<JanriKyokuReviewSummary>,
                    decisions: &mut Vec<JanriDecisionReview>| {
        if !active_seats[seat as usize]
            || ks.players[seat as usize].unknown_tiles > 0
            || legal.count() < 2
            || !legal.contains(player_act)
        {
            return;
        }
        let pub_obs = PublicObs::encode(ks, seat);
        let mut search_worlds_evaluated = 0usize;
        let mut search_override_top: Option<Action> = None;
        let mut search_cands = Vec::new();

        let out = if let Some(scfg) = search_cfg {
            let s_res = PosteriorSearchEngine::search_or_greedy(
                engine,
                ks,
                seat,
                rules.rank_weights,
                gating,
                scfg,
            );
            if s_res.num_worlds_evaluated > 0 && !s_res.candidates.is_empty() {
                search_worlds_evaluated = s_res.num_worlds_evaluated;
                search_override_top = Some(s_res.chosen_action);
                search_cands = s_res.candidates;
            }
            s_res.base_output
        } else {
            engine.forward_single(&pub_obs, None, legal, rules.rank_weights, gating)
        };

        let mut legal_acts: Vec<Action> = legal.iter().collect();
        let mut advs = out.advantages;
        if !search_cands.is_empty() {
            let raw_max = legal_acts
                .iter()
                .map(|&a| advs[a.index()])
                .fold(f32::NEG_INFINITY, f32::max);
            let best_score = search_cands[0].score;
            let mut min_searched = raw_max;
            for ce in &search_cands {
                let aligned = raw_max + (ce.score - best_score);
                advs[ce.action.index()] = aligned;
                min_searched = min_searched.min(aligned);
            }
            for &a in &legal_acts {
                if !search_cands.iter().any(|c| c.action == a) {
                    advs[a.index()] = advs[a.index()].min(min_searched - 1e-4);
                }
            }
            legal_acts.sort_by(|&a, &b| {
                let pa = search_cands.iter().position(|c| c.action == a);
                let pb = search_cands.iter().position(|c| c.action == b);
                match (pa, pb) {
                    (Some(ia), Some(ib)) => ia.cmp(&ib),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => out.probs[b.index()]
                        .total_cmp(&out.probs[a.index()])
                        .then_with(|| a.0.cmp(&b.0)),
                }
            });
        } else {
            legal_acts.sort_by(|&a, &b| {
                out.probs[b.index()]
                    .total_cmp(&out.probs[a.index()])
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        let top_ai_act = search_override_top.unwrap_or(legal_acts[0]);
        let is_top1 = player_act == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == player_act);
        let max_adv = legal_acts
            .iter()
            .map(|&a| advs[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);
        let player_adv = advs[player_act.index()];
        let ev_loss = (max_adv - player_adv).max(0.0);
        let severity = JanriBlunderSeverity::from_ev_loss(ev_loss);

        if let Some(ksum) = kyoku_summaries.get_mut(kyoku_index) {
            ksum.decisions += 1;
            if is_top1 {
                ksum.top1_matches += 1;
            }
            ksum.mean_ev_loss += f64::from(ev_loss);
            match severity {
                JanriBlunderSeverity::Optimal => {}
                JanriBlunderSeverity::Inaccuracy => ksum.inaccuracies += 1,
                JanriBlunderSeverity::Mistake => ksum.mistakes += 1,
                JanriBlunderSeverity::Blunder => ksum.blunders += 1,
            }
        }

        let tile_risk = |t_idx: usize| -> f32 {
            let mut p_safe = 1.0f32;
            for opp in 0..3usize {
                let is_genbutsu = pub_obs.spatial[(76 + opp) * NUM_TILE_TOKENS + t_idx] > 0.5;
                if !is_genbutsu {
                    p_safe *= 1.0 - out.opp_wait_probs[opp][t_idx].clamp(0.0, 1.0);
                }
            }
            (1.0 - p_safe).clamp(0.0, 1.0)
        };

        let candidates: Vec<JanriCandidateReview> = legal_acts
            .iter()
            .take(8)
            .map(|&act| {
                let (label, pais) = describe_v1_action(ks, seat, act);
                let risk = if !ks.phase.is_kan_select() {
                    act.as_discard()
                        .map(|(t, _)| tile_risk(t.index()))
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                let adv = advs[act.index()];
                JanriCandidateReview {
                    action_id: u16::from(act.0),
                    label,
                    pais,
                    prob: out.probs[act.index()],
                    advantage: adv,
                    q_value: out.expected_utility + adv,
                    deal_in_risk: risk,
                }
            })
            .collect();

        let (player_action_label, player_action_pais) = describe_v1_action(ks, seat, player_act);
        let (top_ai_action_label, top_ai_action_pais) = describe_v1_action(ks, seat, top_ai_act);

        decisions.push(JanriDecisionReview {
            decision_index: decisions.len(),
            kyoku_index,
            kyoku_label: kyoku_label.to_string(),
            turn: (ks.players[seat as usize].discards.len() as u8).saturating_add(1),
            seat,
            phase_kind: phase_kind_name(ks.phase).to_string(),
            hand_tiles: hand_to_mjai_tiles(ks, seat),
            melds_str: format_melds(&ks.players[seat as usize].melds),
            dora_indicators: dora_strs(ks),
            scores: ks.scores,
            rank_probs: out.rank_probabilities_for_players(rules.num_players),
            expected_utility: out.expected_utility,
            player_action_label,
            player_action_pais,
            player_prob: out.probs[player_act.index()],
            top_ai_action_label,
            top_ai_action_pais,
            top_ai_prob: out.probs[top_ai_act.index()],
            is_top1_match: is_top1,
            is_top2_match: is_top2,
            ev_loss,
            severity,
            candidates,
            search_worlds_evaluated,
        });
    };

    for (idx, ev) in events.iter().enumerate() {
        let tail = &events[idx + 1..];
        match ev {
            JanriEvent::StartGame { names, .. } => {
                if !names.is_empty() {
                    player_names = names.clone();
                }
                tracked_scores = [rules.start_score; 4];
                table_history = [SeatGameHistory::default(); 4];
                current_kyoku = None;
            }
            JanriEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
            } => {
                if let Some(prev) = current_kyoku.as_mut() {
                    prev.record_completed_into_history(&mut table_history);
                }
                if let Ok(mut ks) = KyokuState::from_start_kyoku_mjai(
                    rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    tracked_scores,
                    tehais,
                ) {
                    ks.table_history = table_history;
                    tracked_scores = ks.scores;
                    let k_label = format_kyoku_label(&ks);
                    kyoku_summaries.push(JanriKyokuReviewSummary {
                        kyoku_index: kyoku_summaries.len(),
                        kyoku_label: k_label,
                        decisions: 0,
                        top1_matches: 0,
                        mean_ev_loss: 0.0,
                        inaccuracies: 0,
                        mistakes: 0,
                        blunders: 0,
                    });
                    current_kyoku = Some(ks);
                }
            }
            _ => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                if ks.apply_live_mjai_event(ev).is_err() {
                    continue;
                }
                tracked_scores = ks.scores;
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();

                match ev {
                    JanriEvent::Tsumo { actor, .. }
                    | JanriEvent::Chi { actor, .. }
                    | JanriEvent::Pon { actor, .. }
                    | JanriEvent::Reach { actor } => {
                        let seat = *actor;
                        let legal = ks.legal_actions(seat);
                        if let Some(pa) = match_v1_self_action(tail, seat, ks) {
                            eval_one(
                                ks,
                                seat,
                                legal,
                                pa,
                                kyoku_index,
                                &k_label,
                                &mut kyoku_summaries,
                                &mut decisions,
                            );
                        }
                    }
                    JanriEvent::Dahai { actor, .. } | JanriEvent::Kakan { actor, .. } => {
                        let discarder = *actor;
                        if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                            for seat in 0..4u8 {
                                if seat == discarder {
                                    continue;
                                }
                                let legal = ks.legal_actions(seat);
                                if let Some(pa) = match_v1_claim_action(ks, tail, discarder, seat) {
                                    eval_one(
                                        ks,
                                        seat,
                                        legal,
                                        pa,
                                        kyoku_index,
                                        &k_label,
                                        &mut kyoku_summaries,
                                        &mut decisions,
                                    );
                                }
                            }
                        }
                    }
                    JanriEvent::EndKyoku | JanriEvent::EndGame => {
                        ks.record_completed_into_history(&mut table_history);
                    }
                    _ => {}
                }
            }
        }
    }

    let summary = finalize_summary(&decisions, &mut kyoku_summaries);
    Ok(JanriReviewReport {
        generation: "v1".to_string(),
        num_players: rules.num_players,
        weights_name: loaded.weights_name.clone(),
        backend: loaded.actual_backend.clone(),
        ruleset_name: ruleset_name.to_string(),
        rank_weights: rules.rank_weights.0,
        reviewed_seat,
        player_names,
        total_kyokus: kyoku_summaries.len(),
        summary,
        kyokus: kyoku_summaries,
        decisions,
    })
}

fn review_v2(
    events: &[JanriEvent],
    loaded: &LoadedJanriEngine,
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
) -> Result<JanriReviewReport> {
    let engine: &InferenceEngine = &loaded.engine;
    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let active_opps = p_cnt.saturating_sub(1).min(3);
    let active_seats: [bool; 4] = std::array::from_fn(|s| {
        s < p_cnt
            && match reviewed_seat {
                Some(rs) => rs as usize == s,
                None => true,
            }
    });
    let mut rings: [V2RingHistory; 4] = std::array::from_fn(|_| engine.v2_new_ring());

    let mut player_names: Vec<String> = (0..p_cnt).map(|s| format!("Player{s}")).collect();
    let mut tracked_scores = [rules.start_score; 4];
    if rules.is_sanma() {
        tracked_scores[3] = 0;
    }
    let mut table_history = [SeatGameHistory::default(); 4];
    let mut current_kyoku: Option<KyokuState> = None;
    let mut kyoku_summaries: Vec<JanriKyokuReviewSummary> = Vec::new();
    let mut decisions: Vec<JanriDecisionReview> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    let eval_frame = |ks: &KyokuState,
                      seat: u8,
                      legal: V2LegalMask,
                      awaiting_dmk: bool,
                      player_action_opt: Option<V2Action>,
                      kyoku_index: usize,
                      kyoku_label: &str,
                      ring: &mut V2RingHistory,
                      kyoku_summaries: &mut Vec<JanriKyokuReviewSummary>,
                      decisions: &mut Vec<JanriDecisionReview>| {
        if !active_seats[seat as usize] || ks.players[seat as usize].unknown_tiles > 0 {
            return;
        }
        let is_reviewable = !awaiting_dmk
            && legal.count() >= 2
            && player_action_opt.is_some_and(|pa| legal.contains(pa));

        if !is_reviewable {
            let obs = V2EntityObs::encode(
                ks,
                seat,
                rules.rank_weights,
                V2_DEFAULT_EVAL_ALPHA,
                awaiting_dmk,
            );
            let _ = engine.v2_forward_with_ring(ring, &obs, None, legal, rules.rank_weights, true);
            return;
        }

        let player_act = player_action_opt.unwrap();

        let mut search_worlds_evaluated = 0usize;
        let mut search_override_top: Option<V2Action> = None;
        let mut search_cands = Vec::new();

        // Keep V2 review strictly blind to opponents' hidden hands (`ora = None`) so EV loss
        // and rankings never leak future/private information and match `top_ai_act` & search.
        let out = if let Some(scfg) = search_cfg {
            let s_res = PosteriorSearchEngine::search_v2_with_gating(
                engine,
                ring,
                ks,
                seat,
                legal,
                false,
                rules.rank_weights,
                V2_DEFAULT_EVAL_ALPHA,
                gating,
                scfg,
            );
            if s_res.num_worlds_evaluated > 0 && !s_res.candidates.is_empty() {
                search_worlds_evaluated = s_res.num_worlds_evaluated;
                search_override_top = Some(s_res.chosen_action);
                search_cands = s_res.candidates;
            }
            *s_res.base_output
        } else {
            let obs =
                V2EntityObs::encode(ks, seat, rules.rank_weights, V2_DEFAULT_EVAL_ALPHA, false);
            engine.v2_forward_with_ring(ring, &obs, None, legal, rules.rank_weights, true)
        };

        let mut legal_acts: Vec<V2Action> = legal.iter().collect();
        let w = rules.rank_weights.0;
        let mut advs = vec![0.0f32; NUM_V2_ACTIONS];
        if let Some(ref oq) = out.oracle_q {
            let vb = oq.v_base[0];
            let v_u = w[0] * vb[0] + w[1] * vb[1] + w[2] * vb[2] + w[3] * vb[3];
            for &a in &legal_acts {
                let qa = oq.q_actions[a.index()][0];
                let q_u = w[0] * qa[0] + w[1] * qa[1] + w[2] * qa[2] + w[3] * qa[3];
                advs[a.index()] = q_u - v_u;
            }
        } else {
            let mean_lp: f32 = legal_acts
                .iter()
                .map(|&a| out.probs[a.index()] * out.masked_log_probs[a.index()].max(-16.0))
                .sum();
            let temp_scale = (V2_DEFAULT_EVAL_ALPHA * rules.rank_weights.rms()).max(0.02);
            let mut center = 0.0f32;
            for &a in &legal_acts {
                let p = out.probs[a.index()];
                let lp = out.masked_log_probs[a.index()].max(-16.0);
                let shrink = p / (p + 4e-4);
                let imp = ((lp - mean_lp) * temp_scale) * shrink;
                advs[a.index()] = imp;
                center += p * imp;
            }
            for &a in &legal_acts {
                advs[a.index()] -= center;
            }
        }

        if !search_cands.is_empty() {
            let raw_max = legal_acts
                .iter()
                .map(|&a| advs[a.index()])
                .fold(f32::NEG_INFINITY, f32::max);
            let best_score = search_cands[0].score;
            let mut min_searched = raw_max;
            for ce in &search_cands {
                let aligned = raw_max + (ce.score - best_score);
                advs[ce.action.index()] = aligned;
                min_searched = min_searched.min(aligned);
            }
            for &a in &legal_acts {
                if !search_cands.iter().any(|c| c.action == a) {
                    advs[a.index()] = advs[a.index()].min(min_searched - 1e-4);
                }
            }
            legal_acts.sort_by(|&a, &b| {
                let pa = search_cands.iter().position(|c| c.action == a);
                let pb = search_cands.iter().position(|c| c.action == b);
                match (pa, pb) {
                    (Some(ia), Some(ib)) => ia.cmp(&ib),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => out.probs[b.index()]
                        .total_cmp(&out.probs[a.index()])
                        .then_with(|| a.0.cmp(&b.0)),
                }
            });
        }
        let gated_top = select_v2_greedy_with_gating(ks, seat, legal, &out, gating);
        if search_cands.is_empty() {
            legal_acts.sort_by(|&a, &b| {
                let a_top = a == gated_top;
                let b_top = b == gated_top;
                b_top
                    .cmp(&a_top)
                    .then_with(|| out.probs[b.index()].total_cmp(&out.probs[a.index()]))
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        let top_ai_act = search_override_top.unwrap_or(gated_top);
        let is_top1 = player_act == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == player_act);
        let max_adv = legal_acts
            .iter()
            .map(|&a| advs[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);
        let player_adv = advs[player_act.index()];
        let ev_loss = (max_adv - player_adv).max(0.0);
        let severity = JanriBlunderSeverity::from_ev_loss(ev_loss);

        if let Some(ksum) = kyoku_summaries.get_mut(kyoku_index) {
            ksum.decisions += 1;
            if is_top1 {
                ksum.top1_matches += 1;
            }
            ksum.mean_ev_loss += f64::from(ev_loss);
            match severity {
                JanriBlunderSeverity::Optimal => {}
                JanriBlunderSeverity::Inaccuracy => ksum.inaccuracies += 1,
                JanriBlunderSeverity::Mistake => ksum.mistakes += 1,
                JanriBlunderSeverity::Blunder => ksum.blunders += 1,
            }
        }

        let candidates: Vec<JanriCandidateReview> = legal_acts
            .iter()
            .take(8)
            .map(|&act| {
                let (label, pais) = describe_v2_action(ks, seat, act);
                let risk = match act.decode() {
                    Some(V2DecodedAction::Tile { tile, family })
                        if family.is_discard_or_riichi() =>
                    {
                        let mut p_safe = 1.0f32;
                        for row in out.opp_danger_probs.iter().take(active_opps) {
                            p_safe *= 1.0 - row[tile.index()].clamp(0.0, 1.0);
                        }
                        (1.0 - p_safe).clamp(0.0, 1.0)
                    }
                    _ => 0.0,
                };
                let adv = advs[act.index()];
                JanriCandidateReview {
                    action_id: act.0,
                    label,
                    pais,
                    prob: out.probs[act.index()],
                    advantage: adv,
                    q_value: out.expected_utility + adv,
                    deal_in_risk: risk,
                }
            })
            .collect();

        let (player_action_label, player_action_pais) = describe_v2_action(ks, seat, player_act);
        let (top_ai_action_label, top_ai_action_pais) = describe_v2_action(ks, seat, top_ai_act);

        decisions.push(JanriDecisionReview {
            decision_index: decisions.len(),
            kyoku_index,
            kyoku_label: kyoku_label.to_string(),
            turn: (ks.players[seat as usize].discards.len() as u8).saturating_add(1),
            seat,
            phase_kind: phase_kind_name(ks.phase).to_string(),
            hand_tiles: hand_to_mjai_tiles(ks, seat),
            melds_str: format_melds(&ks.players[seat as usize].melds),
            dora_indicators: dora_strs(ks),
            scores: ks.scores,
            rank_probs: out.rank_probabilities_for_players(rules.num_players),
            expected_utility: out.expected_utility,
            player_action_label,
            player_action_pais,
            player_prob: out.probs[player_act.index()],
            top_ai_action_label,
            top_ai_action_pais,
            top_ai_prob: out.probs[top_ai_act.index()],
            is_top1_match: is_top1,
            is_top2_match: is_top2,
            ev_loss,
            severity,
            candidates,
            search_worlds_evaluated,
        });
    };

    for (idx, ev) in events.iter().enumerate() {
        let tail = &events[idx + 1..];
        match ev {
            JanriEvent::StartGame { names, .. } => {
                if !names.is_empty() {
                    player_names = names.clone();
                }
                tracked_scores = [rules.start_score; 4];
                if rules.is_sanma() {
                    tracked_scores[3] = 0;
                }
                table_history = [SeatGameHistory::default(); 4];
                current_kyoku = None;
                for r in &mut rings {
                    r.reset();
                }
            }
            JanriEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
            } => {
                if let Some(prev) = current_kyoku.as_mut() {
                    prev.record_completed_into_history(&mut table_history);
                }
                for r in &mut rings {
                    r.reset();
                }
                if let Ok(mut ks) = KyokuState::from_start_kyoku_mjai(
                    rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    tracked_scores,
                    tehais,
                ) {
                    ks.table_history = table_history;
                    tracked_scores = ks.scores;
                    let k_label = format_kyoku_label(&ks);
                    kyoku_summaries.push(JanriKyokuReviewSummary {
                        kyoku_index: kyoku_summaries.len(),
                        kyoku_label: k_label,
                        decisions: 0,
                        top1_matches: 0,
                        mean_ev_loss: 0.0,
                        inaccuracies: 0,
                        mistakes: 0,
                        blunders: 0,
                    });
                    current_kyoku = Some(ks);
                }
            }
            JanriEvent::Tsumo { actor, pai } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                if ks.apply_live_mjai_event(ev).is_err() {
                    continue;
                }
                tracked_scores = ks.scores;
                if pai != "?" && (*actor as usize) < p_cnt && active_seats[*actor as usize] {
                    let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                    let k_label = kyoku_summaries
                        .get(kyoku_index)
                        .map(|k| k.kyoku_label.clone())
                        .unwrap_or_default();
                    let m = ks.legal_v2_actions(*actor);
                    let legal = if m.is_empty() { V2LegalMask::NOOP_ONLY } else { m };
                    let pa = match_v2_self_action(ks, tail, *actor, legal);
                    eval_frame(
                        ks,
                        *actor,
                        legal,
                        false,
                        pa,
                        kyoku_index,
                        &k_label,
                        &mut rings[*actor as usize],
                        &mut kyoku_summaries,
                        &mut decisions,
                    );
                }
            }
            JanriEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                let Ok((tile, is_aka)) = parse_known_tile(pai) else {
                    continue;
                };
                if (*actor as usize) >= p_cnt {
                    continue;
                }
                let is_reach_discard = matches!(ks.phase, DecisionPhase::ReachDiscard { .. })
                    || (ks.players[*actor as usize].reach_declared
                        && !ks.players[*actor as usize].is_riichi);
                ks.resolve_pending_claims_as_all_pass();
                ks.kuikae_forbidden = 0;
                ks.execute_discard_without_auto_resolve(
                    *actor,
                    tile,
                    is_aka,
                    is_reach_discard,
                    Some(*tsumogiri),
                );
                tracked_scores = ks.scores;
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();
                for s in 0..p_u8 {
                    if s == *actor || !active_seats[s as usize] {
                        continue;
                    }
                    let m = ks.legal_v2_actions(s);
                    let legal = if m.is_empty() { V2LegalMask::NOOP_ONLY } else { m };
                    let pa = match_v2_claim_action(ks, tail, *actor, s, tile);
                    eval_frame(
                        ks,
                        s,
                        legal,
                        false,
                        pa,
                        kyoku_index,
                        &k_label,
                        &mut rings[s as usize],
                        &mut kyoku_summaries,
                        &mut decisions,
                    );
                }
            }
            JanriEvent::Chi { actor, .. } | JanriEvent::Pon { actor, .. } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                if ks.apply_live_mjai_event(ev).is_err() {
                    continue;
                }
                tracked_scores = ks.scores;
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();
                for s in 0..p_u8 {
                    if !active_seats[s as usize] {
                        continue;
                    }
                    if s == *actor {
                        let m = ks.legal_v2_actions(s);
                        let legal = if m.is_empty() { V2LegalMask::NOOP_ONLY } else { m };
                        let pa = match_v2_self_action(ks, tail, s, legal);
                        eval_frame(
                            ks,
                            s,
                            legal,
                            false,
                            pa,
                            kyoku_index,
                            &k_label,
                            &mut rings[s as usize],
                            &mut kyoku_summaries,
                            &mut decisions,
                        );
                    } else {
                        eval_frame(
                            ks,
                            s,
                            V2LegalMask::NOOP_ONLY,
                            false,
                            None,
                            kyoku_index,
                            &k_label,
                            &mut rings[s as usize],
                            &mut kyoku_summaries,
                            &mut decisions,
                        );
                    }
                }
            }
            JanriEvent::Daiminkan { actor, .. } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                if ks.apply_live_mjai_event(ev).is_err() {
                    continue;
                }
                tracked_scores = ks.scores;
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();
                for s in 0..p_u8 {
                    if s != *actor && active_seats[s as usize] {
                        eval_frame(
                            ks,
                            s,
                            V2LegalMask::NOOP_ONLY,
                            true,
                            None,
                            kyoku_index,
                            &k_label,
                            &mut rings[s as usize],
                            &mut kyoku_summaries,
                            &mut decisions,
                        );
                    }
                }
            }
            JanriEvent::Ankan { actor, consumed } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                let (Ok((kt, a0)), Ok((_, a1)), Ok((_, a2)), Ok((_, a3))) = (
                    parse_known_tile(&consumed[0]),
                    parse_known_tile(&consumed[1]),
                    parse_known_tile(&consumed[2]),
                    parse_known_tile(&consumed[3]),
                ) else {
                    continue;
                };
                ks.resolve_pending_claims_as_all_pass();
                ks.execute_self_kan_without_auto_resolve_ext(
                    *actor,
                    kt,
                    Some((true, a0 || a1 || a2 || a3)),
                );
                tracked_scores = ks.scores;
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();
                for s in 0..p_u8 {
                    if s == *actor || !active_seats[s as usize] {
                        continue;
                    }
                    let m = ks.legal_v2_actions(s);
                    let legal = if m.is_empty() { V2LegalMask::NOOP_ONLY } else { m };
                    let pa = match_v2_claim_action(ks, tail, *actor, s, kt);
                    eval_frame(
                        ks,
                        s,
                        legal,
                        false,
                        pa,
                        kyoku_index,
                        &k_label,
                        &mut rings[s as usize],
                        &mut kyoku_summaries,
                        &mut decisions,
                    );
                }
            }
            JanriEvent::Kakan { actor, pai, .. } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                let Ok((kt, k_aka)) = parse_known_tile(pai) else {
                    continue;
                };
                ks.resolve_pending_claims_as_all_pass();
                ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((false, k_aka)));
                tracked_scores = ks.scores;
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();
                for s in 0..p_u8 {
                    if s == *actor || !active_seats[s as usize] {
                        continue;
                    }
                    let m = ks.legal_v2_actions(s);
                    let legal = if m.is_empty() { V2LegalMask::NOOP_ONLY } else { m };
                    let pa = match_v2_claim_action(ks, tail, *actor, s, kt);
                    eval_frame(
                        ks,
                        s,
                        legal,
                        false,
                        pa,
                        kyoku_index,
                        &k_label,
                        &mut rings[s as usize],
                        &mut kyoku_summaries,
                        &mut decisions,
                    );
                }
            }
            JanriEvent::Kita { actor, .. } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                ks.resolve_pending_claims_as_all_pass();
                ks.execute_kita_without_auto_resolve(*actor);
                tracked_scores = ks.scores;
                let north = Tile34(30);
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();
                for s in 0..p_u8 {
                    if s == *actor || !active_seats[s as usize] {
                        continue;
                    }
                    let m = ks.legal_v2_actions(s);
                    let legal = if m.is_empty() { V2LegalMask::NOOP_ONLY } else { m };
                    let pa = match_v2_claim_action(ks, tail, *actor, s, north);
                    eval_frame(
                        ks,
                        s,
                        legal,
                        false,
                        pa,
                        kyoku_index,
                        &k_label,
                        &mut rings[s as usize],
                        &mut kyoku_summaries,
                        &mut decisions,
                    );
                }
            }
            _ => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                if ks.apply_live_mjai_event(ev).is_err() {
                    continue;
                }
                tracked_scores = ks.scores;
                if matches!(ev, JanriEvent::EndKyoku | JanriEvent::EndGame) {
                    ks.record_completed_into_history(&mut table_history);
                    for r in &mut rings {
                        r.reset();
                    }
                }
            }
        }
    }

    let summary = finalize_summary(&decisions, &mut kyoku_summaries);
    Ok(JanriReviewReport {
        generation: "v2".to_string(),
        num_players: rules.num_players,
        weights_name: loaded.weights_name.clone(),
        backend: loaded.actual_backend.clone(),
        ruleset_name: ruleset_name.to_string(),
        rank_weights: rules.rank_weights.0,
        reviewed_seat,
        player_names,
        total_kyokus: kyoku_summaries.len(),
        summary,
        kyokus: kyoku_summaries,
        decisions,
    })
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Render a self-contained dark-theme HTML report from [`JanriReviewReport`].
pub fn render_janri_review_html(report: &JanriReviewReport) -> String {
    let mut html = String::with_capacity(16 * 1024);
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Janri Review — {gen} ({ruleset})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0b0f17; color:#e5e7eb; margin:0; padding:24px; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  .sub {{ color:#9ca3af; font-size:13px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:24px; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px; }}
  .card .k {{ color:#9ca3af; font-size:11px; text-transform:uppercase; letter-spacing:.06em; }}
  .card .v {{ font-size:22px; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  table {{ width:100%; border-collapse:collapse; background:#111827; border:1px solid #1f2937; border-radius:10px; overflow:hidden; margin-bottom:24px; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1f2937; text-align:left; vertical-align:top; }}
  th {{ background:#161e2e; color:#9ca3af; font-size:11px; text-transform:uppercase; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
  .optimal {{ background:#064e3b; color:#6ee7b7; }}
  .inaccuracy {{ background:#78350f; color:#fcd34d; }}
  .mistake {{ background:#7c2d12; color:#fdba74; }}
  .blunder {{ background:#7f1d1d; color:#fca5a5; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Janri Local Review Report</h1>
  <div class="sub">Model: <span class="mono">Janri {gen}</span> ({weights}) · Backend: <span class="mono">{backend}</span> · Ruleset: <span class="mono">{ruleset}</span></div>
  <div class="grid">
    <div class="card"><div class="k">Rating</div><div class="v">{rating:.1}</div></div>
    <div class="card"><div class="k">Top-1 Match</div><div class="v">{top1:.1}%</div></div>
    <div class="card"><div class="k">Top-2 Match</div><div class="v">{top2:.1}%</div></div>
    <div class="card"><div class="k">Mean EV Loss</div><div class="v">{ev:.4}</div></div>
    <div class="card"><div class="k">Decisions</div><div class="v">{n}</div></div>
    <div class="card"><div class="k">Mistakes / Blunders</div><div class="v">{m} / {b}</div></div>
  </div>
  <h2>Decisions</h2>
  <table>
    <thead>
      <tr>
        <th>Kyoku</th>
        <th>Turn</th>
        <th>Hand</th>
        <th>Your Move</th>
        <th>Janri Top-1</th>
        <th>-ΔEV</th>
        <th>Severity</th>
      </tr>
    </thead>
    <tbody>
"#,
        gen = escape_html(&report.generation),
        weights = escape_html(&report.weights_name),
        backend = escape_html(&report.backend),
        ruleset = escape_html(&report.ruleset_name),
        rating = report.summary.rating_score,
        top1 = report.summary.top1_match_rate * 100.0,
        top2 = report.summary.top2_match_rate * 100.0,
        ev = report.summary.mean_ev_loss,
        n = report.summary.total_decisions,
        m = report.summary.mistake_count,
        b = report.summary.blunder_count,
    );

    for d in &report.decisions {
        let sev_cls = match d.severity {
            JanriBlunderSeverity::Optimal => "optimal",
            JanriBlunderSeverity::Inaccuracy => "inaccuracy",
            JanriBlunderSeverity::Mistake => "mistake",
            JanriBlunderSeverity::Blunder => "blunder",
        };
        let hand_joined = d.hand_tiles.join("");
        let _ = writeln!(
            html,
            r#"      <tr>
        <td class="mono">{kyoku}</td>
        <td class="mono">{turn}</td>
        <td class="mono">{hand} {melds}</td>
        <td>{player} <span class="mono">({pp:.1}%)</span></td>
        <td>{ai} <span class="mono">({ap:.1}%)</span></td>
        <td class="mono">-{ev:.3}</td>
        <td><span class="badge {cls}">{sev}</span></td>
      </tr>"#,
            kyoku = escape_html(&d.kyoku_label),
            turn = d.turn,
            hand = escape_html(&hand_joined),
            melds = escape_html(&d.melds_str),
            player = escape_html(&d.player_action_label),
            pp = d.player_prob * 100.0,
            ai = escape_html(&d.top_ai_action_label),
            ap = d.top_ai_prob * 100.0,
            ev = d.ev_loss,
            cls = sev_cls,
            sev = d.severity.as_label(),
        );
    }

    html.push_str("    </tbody>\n  </table>\n</div>\n</body>\n</html>\n");
    html
}
