//! Local whole-game Janri (`v1` & `v2-Apex`) replay reviewer over Akagi's recorded
//! 4-player and 3-player Sanma `.mjai.jsonl` history event streams, plus HTML export.

mod html;
mod match_log;
mod v1;
mod v2;

pub use html::render_janri_review_html;

use crate::bot::janri::cache::LoadedJanriEngine;
use crate::bot::janri::akagi_to_janri_event;
use crate::schema::MjaiEvent as AkagiEvent;
use anyhow::{bail, Result};
use janri_core::{DecisionPhase, KyokuState, RulesetConfig};
use janri_nn::{InferenceGatingConfig, ModelGeneration};
use janri_obs::NUM_TILE_TOKENS;
use janri_search::SearchConfig;
use janri_shanten::{MeldInfo, MeldKind, Tile34};
use serde::{Deserialize, Serialize};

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
/// the loaded Janri (`v1` or `v2-Apex`) engine.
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
                bail!("3-player Sanma review requires a Janri v2-Apex 3P checkpoint (current model is Janri v1 4P)");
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
        ModelGeneration::V1 => v1::review_v1(
            &janri_events,
            loaded,
            rules,
            ruleset_name,
            reviewed_seat,
            gating,
            search_cfg,
        ),
        ModelGeneration::V2 => v2::review_v2(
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

// ============================================================================
// Shared formatting, search-alignment, and decision-scoring kernel (`v1` & `v2`)
// ============================================================================

pub(super) fn phase_kind_name(phase: DecisionPhase) -> &'static str {
    match phase {
        DecisionPhase::SelfTurn { .. } => "self_turn",
        DecisionPhase::MeldDiscard { .. } => "meld_discard",
        DecisionPhase::ReachDiscard { .. } => "reach_discard",
        DecisionPhase::KanSelect { .. } => "kan_select",
        DecisionPhase::Claim { .. } => "claim",
        DecisionPhase::Finished => "finished",
    }
}

pub(super) fn hand_to_mjai_tiles(ks: &KyokuState, seat: u8) -> Vec<String> {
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

pub(super) fn format_melds(melds: &[MeldInfo]) -> String {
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

pub(super) fn dora_strs(ks: &KyokuState) -> Vec<String> {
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

pub(super) fn new_kyoku_summary(kyoku_index: usize, kyoku_label: String) -> JanriKyokuReviewSummary {
    JanriKyokuReviewSummary {
        kyoku_index,
        kyoku_label,
        decisions: 0,
        top1_matches: 0,
        mean_ev_loss: 0.0,
        inaccuracies: 0,
        mistakes: 0,
        blunders: 0,
    }
}

/// Align posterior-search candidate scores onto `advs` and sort `legal_acts` in-place
/// (searched candidates first in search order; otherwise `preferred_top` first, then `probs` DESC).
pub(super) fn align_search_and_rank<A: Copy + Eq>(
    legal_acts: &mut [A],
    advs: &mut [f32],
    probs: &[f32],
    search_scores: &[(A, f32)],
    preferred_top: Option<A>,
    index_of: impl Fn(A) -> usize,
    id_of: impl Fn(A) -> u16,
) {
    if !search_scores.is_empty() {
        let raw_max = legal_acts
            .iter()
            .map(|&a| advs[index_of(a)])
            .fold(f32::NEG_INFINITY, f32::max);
        let best_score = search_scores[0].1;
        let mut min_searched = raw_max;
        for &(act, sc) in search_scores {
            let aligned = raw_max + (sc - best_score);
            advs[index_of(act)] = aligned;
            min_searched = min_searched.min(aligned);
        }
        for &a in legal_acts.iter() {
            if !search_scores.iter().any(|&(ca, _)| ca == a) {
                let idx = index_of(a);
                advs[idx] = advs[idx].min(min_searched - 1e-4);
            }
        }
        legal_acts.sort_by(|&a, &b| {
            let pa = search_scores.iter().position(|&(ca, _)| ca == a);
            let pb = search_scores.iter().position(|&(ca, _)| cb_eq(ca, b));
            match (pa, pb) {
                (Some(ia), Some(ib)) => ia.cmp(&ib),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => probs[index_of(b)]
                    .total_cmp(&probs[index_of(a)])
                    .then_with(|| id_of(a).cmp(&id_of(b))),
            }
        });
    } else {
        legal_acts.sort_by(|&a, &b| {
            let a_top = preferred_top.is_some_and(|t| a == t);
            let b_top = preferred_top.is_some_and(|t| b == t);
            b_top
                .cmp(&a_top)
                .then_with(|| probs[index_of(b)].total_cmp(&probs[index_of(a)]))
                .then_with(|| id_of(a).cmp(&id_of(b)))
        });
    }
}

#[inline]
fn cb_eq<A: Eq>(ca: A, b: A) -> bool {
    ca == b
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_reviewed_decision(
    ks: &KyokuState,
    seat: u8,
    kyoku_index: usize,
    kyoku_label: &str,
    rank_probs: [f32; 4],
    expected_utility: f32,
    player_action_label: String,
    player_action_pais: Vec<String>,
    player_prob: f32,
    player_adv: f32,
    top_ai_action_label: String,
    top_ai_action_pais: Vec<String>,
    top_ai_prob: f32,
    is_top1: bool,
    is_top2: bool,
    max_adv: f32,
    candidates: Vec<JanriCandidateReview>,
    search_worlds_evaluated: usize,
    kyoku_summaries: &mut [JanriKyokuReviewSummary],
    decisions: &mut Vec<JanriDecisionReview>,
) {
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

    let p_state = &ks.players[seat as usize];
    decisions.push(JanriDecisionReview {
        decision_index: decisions.len(),
        kyoku_index,
        kyoku_label: kyoku_label.to_string(),
        turn: (p_state.discards.len() as u8).saturating_add(1),
        seat,
        phase_kind: phase_kind_name(ks.phase).to_string(),
        hand_tiles: hand_to_mjai_tiles(ks, seat),
        melds_str: format_melds(&p_state.melds),
        dora_indicators: dora_strs(ks),
        scores: ks.scores,
        rank_probs,
        expected_utility,
        player_action_label,
        player_action_pais,
        player_prob,
        top_ai_action_label,
        top_ai_action_pais,
        top_ai_prob,
        is_top1_match: is_top1,
        is_top2_match: is_top2,
        ev_loss,
        severity,
        candidates,
        search_worlds_evaluated,
    });
}

pub(super) fn finalize_summary(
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
