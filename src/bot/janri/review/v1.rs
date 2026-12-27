//! `Janri v1` (46-action stateless) whole-game replay reviewer.

use super::match_log::{describe_v1_action, match_v1_claim_action, match_v1_self_action};
use super::{
    align_search_and_rank, finalize_summary, new_kyoku_summary, record_reviewed_decision,
    JanriCandidateReview, JanriDecisionReview, JanriKyokuReviewSummary, JanriReviewReport,
};
use crate::bot::janri::cache::LoadedJanriEngine;
use crate::bot::janri::meta::format_kyoku_label;
use anyhow::Result;
use janri_core::{
    Action, DecisionPhase, KyokuState, LegalActionMask, MjaiEvent as JanriEvent, RulesetConfig,
    SeatGameHistory,
};
use janri_nn::{InferenceEngine, InferenceGatingConfig};
use janri_obs::{PublicObs, NUM_TILE_TOKENS};
use janri_search::{PosteriorSearchEngine, SearchConfig};

pub(super) fn review_v1(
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
        let mut search_scores: Vec<(Action, f32)> = Vec::new();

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
                search_scores = s_res
                    .candidates
                    .into_iter()
                    .map(|c| (c.action, c.score))
                    .collect();
            }
            s_res.base_output
        } else {
            engine.forward_single(&pub_obs, None, legal, rules.rank_weights, gating)
        };

        let mut legal_acts: Vec<Action> = legal.iter().collect();
        let mut advs = out.advantages;
        let greedy_top = out.greedy_action(legal);
        align_search_and_rank(
            &mut legal_acts,
            &mut advs,
            &out.probs,
            &search_scores,
            Some(greedy_top),
            |a| a.index(),
            |a| u16::from(a.0),
        );

        let top_ai_act = search_override_top.unwrap_or(legal_acts[0]);
        let is_top1 = player_act == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == player_act);
        let max_adv = legal_acts
            .iter()
            .map(|&a| advs[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);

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

        record_reviewed_decision(
            ks,
            seat,
            kyoku_index,
            kyoku_label,
            out.rank_probabilities_for_players(rules.num_players),
            out.expected_utility,
            player_action_label,
            player_action_pais,
            out.probs[player_act.index()],
            advs[player_act.index()],
            top_ai_action_label,
            top_ai_action_pais,
            out.probs[top_ai_act.index()],
            is_top1,
            is_top2,
            max_adv,
            candidates,
            search_worlds_evaluated,
            kyoku_summaries,
            decisions,
        );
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
                    let k_idx = kyoku_summaries.len();
                    kyoku_summaries.push(new_kyoku_summary(k_idx, k_label));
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
                        if let DecisionPhase::Claim { tile: ct, .. } = ks.phase {
                            for seat in 0..4u8 {
                                if seat == discarder {
                                    continue;
                                }
                                let legal = ks.legal_actions(seat);
                                if let Some(pa) =
                                    match_v1_claim_action(ks, tail, discarder, seat, ct)
                                {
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
