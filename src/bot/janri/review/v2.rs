//! `Janri v2-Apex` (`684`-action stateful `FTT` + `W = 128` `V2RingHistory` +
//! `(w, κ)` `V2RewardCond`) whole-game blind replay reviewer for 4P and 3P Sanma.

use super::match_log::{describe_v2_action, match_v2_claim_action, match_v2_self_action};
use super::{
    align_search_and_rank, finalize_summary, new_kyoku_summary, record_reviewed_decision,
    JanriCandidateReview, JanriDecisionReview, JanriKyokuReviewSummary, JanriReviewReport,
};
use crate::bot::janri::cache::LoadedJanriEngine;
use crate::bot::janri::meta::format_kyoku_label;
use anyhow::Result;
use janri_core::mjai::parse_known_tile;
use janri_core::{
    DecisionPhase, KyokuState, MjaiEvent as JanriEvent, RulesetConfig, SeatGameHistory, V2Action,
    V2DecodedAction, V2LegalMask, V2RewardCond, NUM_V2_ACTIONS,
};
use janri_nn::{
    select_v2_greedy_with_gating, InferenceEngine, InferenceGatingConfig, V2InferenceOutput,
    V2RingHistory, V2_DEFAULT_EVAL_ALPHA,
};
use janri_obs::V2EntityObs;
use janri_search::{PosteriorSearchEngine, SearchConfig};
use janri_shanten::Tile34;

/// Compute calibrated `Janri v2-Apex` action advantages over `legal_acts`:
/// - When `out.oracle_q` is populated (`[684][4_rel][5]`): center `cond.utility_of_v5`
///   around policy expectation `sum_a pi(a|s) Q_u(a)`.
/// - Otherwise (default anti-spoiler blind review): exact unshrunk QRE policy-implied
///   utility advantage `cond.rms_total(p_u8) * V2_DEFAULT_EVAL_ALPHA / mikiri_scale`.
fn compute_v2_apex_advantages(
    legal_acts: &[V2Action],
    out: &V2InferenceOutput,
    cond: V2RewardCond,
    p_u8: u8,
) -> Vec<f32> {
    let mut advs = vec![0.0f32; NUM_V2_ACTIONS];
    if let Some(ref oq) = out.oracle_q {
        let mut q_u = vec![0.0f32; NUM_V2_ACTIONS];
        let mut v_pi = 0.0f32;
        for &a in legal_acts {
            let u = cond.utility_of_v5(&oq.q_actions[a.index()][0], p_u8);
            q_u[a.index()] = u;
            v_pi += out.probs[a.index()] * u;
        }
        for &a in legal_acts {
            advs[a.index()] = q_u[a.index()] - v_pi;
        }
    } else {
        let mean_lp: f32 = legal_acts
            .iter()
            .map(|&a| out.probs[a.index()] * out.masked_log_probs[a.index()].max(-16.0))
            .sum();
        let s14 = 14.0_f32.sqrt();
        let mikiri_scale = if p_u8 == 3 {
            12.0 * s14 / 19.0
        } else {
            9.0 * s14 / 16.0
        };
        let temp_scale = cond.rms_total(p_u8) * V2_DEFAULT_EVAL_ALPHA / mikiri_scale;
        let mut center = 0.0f32;
        for &a in legal_acts {
            let p = out.probs[a.index()];
            let lp = out.masked_log_probs[a.index()].max(-16.0);
            let imp = (lp - mean_lp) * temp_scale;
            advs[a.index()] = imp;
            center += p * imp;
        }
        for &a in legal_acts {
            advs[a.index()] -= center;
        }
    }
    advs
}

pub(super) fn review_v2(
    events: &[JanriEvent],
    loaded: &LoadedJanriEngine,
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
) -> Result<JanriReviewReport> {
    let engine: &InferenceEngine = &loaded.engine;
    let cond = V2RewardCond::from_rules(&rules);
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
            let obs = V2EntityObs::encode(ks, seat, cond, V2_DEFAULT_EVAL_ALPHA, awaiting_dmk);
            let _ = engine.v2_forward_with_ring(ring, &obs, None, legal, cond, true);
            return;
        }

        let player_act = player_action_opt.unwrap();
        let mut search_worlds_evaluated = 0usize;
        let mut search_override_top: Option<V2Action> = None;
        let mut search_scores: Vec<(V2Action, f32)> = Vec::new();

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
                cond,
                V2_DEFAULT_EVAL_ALPHA,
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
            *s_res.base_output
        } else {
            let obs = V2EntityObs::encode(ks, seat, cond, V2_DEFAULT_EVAL_ALPHA, false);
            engine.v2_forward_with_ring(ring, &obs, None, legal, cond, true)
        };

        let mut legal_acts: Vec<V2Action> = legal.iter().collect();
        let mut advs = compute_v2_apex_advantages(&legal_acts, &out, cond, p_u8);
        let gated_top = select_v2_greedy_with_gating(ks, seat, legal, &out, gating);
        align_search_and_rank(
            &mut legal_acts,
            &mut advs,
            &out.probs,
            &search_scores,
            Some(gated_top),
            |a| a.index(),
            |a| a.0,
        );

        let top_ai_act = search_override_top.unwrap_or(gated_top);
        let is_top1 = player_act == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == player_act);
        let max_adv = legal_acts
            .iter()
            .map(|&a| advs[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);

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

    // Evaluate open claim frames across all active non-claimer seats (`Dahai`, `Ankan`, `Kakan`, `Kita`).
    #[allow(clippy::too_many_arguments)]
    let eval_claim_seats = |ks: &KyokuState,
                            claimer: u8,
                            claim_tile: Tile34,
                            tail: &[JanriEvent],
                            kyoku_index: usize,
                            k_label: &str,
                            rings: &mut [V2RingHistory; 4],
                            kyoku_summaries: &mut Vec<JanriKyokuReviewSummary>,
                            decisions: &mut Vec<JanriDecisionReview>| {
        for s in 0..p_u8 {
            if s == claimer || !active_seats[s as usize] {
                continue;
            }
            let m = ks.legal_v2_actions(s);
            let legal = if m.is_empty() {
                V2LegalMask::NOOP_ONLY
            } else {
                m
            };
            let pa = match_v2_claim_action(ks, tail, claimer, s, claim_tile);
            eval_frame(
                ks,
                s,
                legal,
                false,
                pa,
                kyoku_index,
                k_label,
                &mut rings[s as usize],
                kyoku_summaries,
                decisions,
            );
        }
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
                    let k_idx = kyoku_summaries.len();
                    kyoku_summaries.push(new_kyoku_summary(k_idx, k_label));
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
                    let legal = if m.is_empty() {
                        V2LegalMask::NOOP_ONLY
                    } else {
                        m
                    };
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
                eval_claim_seats(
                    ks,
                    *actor,
                    tile,
                    tail,
                    kyoku_index,
                    &k_label,
                    &mut rings,
                    &mut kyoku_summaries,
                    &mut decisions,
                );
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
                        let legal = if m.is_empty() {
                            V2LegalMask::NOOP_ONLY
                        } else {
                            m
                        };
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
                eval_claim_seats(
                    ks,
                    *actor,
                    kt,
                    tail,
                    kyoku_index,
                    &k_label,
                    &mut rings,
                    &mut kyoku_summaries,
                    &mut decisions,
                );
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
                eval_claim_seats(
                    ks,
                    *actor,
                    kt,
                    tail,
                    kyoku_index,
                    &k_label,
                    &mut rings,
                    &mut kyoku_summaries,
                    &mut decisions,
                );
            }
            JanriEvent::Kita { actor, .. } => {
                let Some(ks) = current_kyoku.as_mut() else {
                    continue;
                };
                ks.resolve_pending_claims_as_all_pass();
                ks.execute_kita_without_auto_resolve(*actor);
                tracked_scores = ks.scores;
                let kyoku_index = kyoku_summaries.len().saturating_sub(1);
                let k_label = kyoku_summaries
                    .get(kyoku_index)
                    .map(|k| k.kyoku_label.clone())
                    .unwrap_or_default();
                eval_claim_seats(
                    ks,
                    *actor,
                    Tile34(30),
                    tail,
                    kyoku_index,
                    &k_label,
                    &mut rings,
                    &mut kyoku_summaries,
                    &mut decisions,
                );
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
