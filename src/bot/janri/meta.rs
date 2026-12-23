//! Structured `meta.show` (Overlay / BotShowTile / AutoPlay delay) and
//! `meta.janri` (Janri neural HUD tile) builders for both `Janri v1` and `v2`.

use crate::schema::MjaiEvent as AkagiEvent;
use janri_core::{
    action_to_mjai_response, v2_action_to_mjai_response, Action, KyokuState, LegalActionMask,
    MjaiEvent as JanriEvent, V2Action, V2DecodedAction, V2LegalMask, V2TileFamily,
};
use janri_nn::{InferenceOutput, V2InferenceOutput};
use janri_obs::{PublicObs, NUM_TILE_TOKENS};
use janri_search::{CandidateEval, V2CandidateEval};
use janri_shanten::{compute_shanten_for_players, Tile34};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Posterior rollout search diagnostics surfaced in `meta.janri.search`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriSearchMeta {
    pub triggered: bool,
    pub reason: Option<String>,
    pub worlds: usize,
    pub elapsed_ms: u64,
    pub overrode_greedy: bool,
}

const fn default_num_players_4() -> u8 {
    4
}

/// Full neural telemetry payload serialized into `BotResponse.meta["janri"]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriHudMeta {
    pub generation: String,
    #[serde(default = "default_num_players_4")]
    pub num_players: u8,
    pub weights_name: String,
    pub backend: String,
    pub ruleset: String,
    pub rank_weights: [f32; 4],
    pub hero_seat: u8,
    pub kyoku_label: String,
    pub turn: u8,
    pub shanten: i8,
    pub expected_utility: f32,
    pub rank_probs: [f32; 4],
    pub v_dp: [f32; 4],
    pub policy_entropy: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<JanriSearchMeta>,
    /// Absolute seats for `[Shimocha, Toimen, Kamicha]`.
    pub opp_seats: [u8; 3],
    pub opp_wait_probs: [Vec<f32>; 3],
    pub opp_owns_probs: [Vec<f32>; 3],
    pub opp_danger_probs: [Vec<f32>; 3],
    /// `true` for `Janri v2` direct neural `opp_danger_probs`; `false` for `v1`
    /// genbutsu-masked `opp_wait_probs`.
    pub danger_is_direct: bool,
    /// `Janri v2` 8-class kyoku ending distribution:
    /// `[0: SelfTsumo, 1: SelfRon, 2: SelfDealIn, 3: OppTsumo, 4: LateralRon,
    ///   5: DrawTenpai, 6: DrawNoten, 7: Abortive/Nagashi]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ending_probs: Option<[f32; 8]>,
    /// 34-bit bitmask of tiles currently in hero's closed hand.
    pub hand_tile34_mask: u64,
}

/// Common context describing the active engine & table state for metadata.
pub struct MetaContext<'a> {
    pub weights_name: &'a str,
    pub backend: &'a str,
    pub ruleset: &'a str,
    pub rank_weights: [f32; 4],
    pub hero_seat: u8,
    pub top_k_show: usize,
    pub search_meta: Option<JanriSearchMeta>,
}

pub fn format_kyoku_label(ks: &KyokuState) -> String {
    let wind = match ks.round_wind {
        0 => "E",
        1 => "S",
        2 => "W",
        _ => "N",
    };
    let num = ks.kyoku_idx + 1;
    if ks.honba > 0 {
        format!("{wind}{num}-{h}", h = ks.honba)
    } else {
        format!("{wind}{num}")
    }
}

fn hand_tile34_mask(ks: &KyokuState, seat: u8) -> u64 {
    let counts = &ks.players[seat as usize].hand.counts;
    let mut mask = 0u64;
    for (t, &c) in counts.iter().enumerate() {
        if c > 0 {
            mask |= 1u64 << t;
        }
    }
    mask
}

fn opp_seats_of(hero_seat: u8, num_players: u8) -> [u8; 3] {
    if num_players == 3 {
        let h = hero_seat % 3;
        [(h + 1) % 3, (h + 2) % 3, 3]
    } else {
        [
            (hero_seat + 1) & 3,
            (hero_seat + 2) & 3,
            (hero_seat + 3) & 3,
        ]
    }
}

fn combined_risk_for_tile(
    danger: &[[f32; NUM_TILE_TOKENS]; 3],
    tile: Tile34,
    num_players: u8,
) -> f32 {
    if num_players == 3 && (1..=7).contains(&tile.index()) {
        return 0.0;
    }
    let idx = tile.index();
    let active_opps = (num_players as usize).saturating_sub(1).min(3);
    let mut p_safe = 1.0f32;
    for row in danger.iter().take(active_opps) {
        p_safe *= 1.0 - row[idx].clamp(0.0, 1.0);
    }
    (1.0 - p_safe).clamp(0.0, 1.0)
}

/// Zero out 3-player Sanma absent tiles (`2m..8m`, indices `1..=7`) and dummy
/// `opp == 2` (`rel = 3`) in `AuxHidden` probability matrices (`3 × 34`),
/// matching `janri-nn`'s `ftt_aux_valid_mask` training mask.
fn sanitize_aux_probs_for_players(
    probs: &[[f32; NUM_TILE_TOKENS]; 3],
    num_players: u8,
) -> [Vec<f32>; 3] {
    let mut clean = *probs;
    if num_players == 3 {
        for row in clean.iter_mut().take(2) {
            for t in 1..=7 {
                row[t] = 0.0;
            }
        }
        clean[2] = [0.0; NUM_TILE_TOKENS];
    }
    clean.map(|r| r.to_vec())
}

fn with_lead(lead: &str, rest: &[String]) -> Vec<String> {
    std::iter::once(lead.to_string())
        .chain(rest.iter().cloned())
        .collect()
}

/// Describe a resolved Akagi response as `(label, mjai_type, pais)` for `meta.show`.
pub fn describe_akagi_action(ev: &AkagiEvent) -> (&'static str, &'static str, Vec<String>) {
    match ev {
        AkagiEvent::Dahai { pai, .. } => ("Discard", "dahai", vec![pai.clone()]),
        AkagiEvent::Reach { pai, .. } => ("Riichi", "reach", pai.clone().into_iter().collect()),
        AkagiEvent::Pon { pai, consumed, .. } => ("Pon", "pon", with_lead(pai, consumed)),
        AkagiEvent::Chi { pai, consumed, .. } => ("Chi", "chi", with_lead(pai, consumed)),
        AkagiEvent::Daiminkan { pai, consumed, .. } => {
            ("Kan", "daiminkan", with_lead(pai, consumed))
        }
        AkagiEvent::Ankan { consumed, .. } => ("Ankan", "ankan", consumed.to_vec()),
        AkagiEvent::Kakan { pai, consumed, .. } => ("Kakan", "kakan", with_lead(pai, consumed)),
        AkagiEvent::Hora { actor, target, .. } => {
            if actor == target {
                ("Tsumo", "hora", vec![])
            } else {
                ("Ron", "hora", vec![])
            }
        }
        AkagiEvent::Ryukyoku { .. } => ("Ryukyoku", "ryukyoku", vec![]),
        AkagiEvent::Kita { .. } => ("Kita", "kita", vec!["N".into()]),
        _ => ("Pass", "none", vec![]),
    }
}

fn make_show_item(
    label: &str,
    kind: &str,
    pais: &[String],
    prob: f64,
    color: Option<&str>,
    note: Option<String>,
) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("label".into(), json!(label));
    map.insert("type".into(), json!(kind));
    if pais.iter().any(|p| !p.is_empty()) {
        map.insert("pais".into(), json!(pais));
    }
    map.insert("value".into(), json!(format!("{:.1}%", prob * 100.0)));
    map.insert("prob".into(), json!(prob));
    if let Some(c) = color {
        map.insert("color".into(), json!(c));
    }
    if let Some(n) = note.filter(|s| !s.is_empty()) {
        map.insert("note".into(), json!(n));
    }
    Value::Object(map)
}

fn show_title(gen_label: &str, ctx: &MetaContext<'_>) -> String {
    if let Some(ref s) = ctx.search_meta {
        if s.triggered && s.worlds > 0 {
            return format!("Janri {gen_label} · Search {}w", s.worlds);
        }
    }
    format!("Janri {gen_label} · {}", ctx.backend)
}

/// Build `meta` (`{ show, janri }`) for a `Janri v1` decision.
#[allow(clippy::too_many_arguments)]
pub fn build_v1_meta(
    ks: &KyokuState,
    pub_obs: &PublicObs,
    legal: LegalActionMask,
    out: &InferenceOutput,
    chosen: Action,
    chosen_akagi: &AkagiEvent,
    search_candidates: &[CandidateEval],
    resolved_kan_tile: Option<Tile34>,
    ctx: &MetaContext<'_>,
) -> Value {
    let mut opp_danger = [[0.0f32; NUM_TILE_TOKENS]; 3];
    for opp in 0..3usize {
        for t in 0..NUM_TILE_TOKENS {
            let is_genbutsu = pub_obs.spatial[(76 + opp) * NUM_TILE_TOKENS + t] > 0.5;
            opp_danger[opp][t] = if is_genbutsu {
                0.0
            } else {
                out.opp_wait_probs[opp][t].clamp(0.0, 1.0)
            };
        }
    }

    let mut ranked: Vec<Action> = legal.iter().collect();
    if !search_candidates.is_empty() {
        ranked.sort_by(|&a, &b| {
            let pa = search_candidates.iter().position(|c| c.action == a);
            let pb = search_candidates.iter().position(|c| c.action == b);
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
        ranked.sort_by(|&a, &b| {
            out.probs[b.index()]
                .total_cmp(&out.probs[a.index()])
                .then_with(|| a.0.cmp(&b.0))
        });
    }
    if let Some(pos) = ranked.iter().position(|&a| a == chosen) {
        if pos != 0 {
            ranked.remove(pos);
            ranked.insert(0, chosen);
        }
    }

    let search_overrode = ctx
        .search_meta
        .as_ref()
        .is_some_and(|s| s.overrode_greedy);
    let mut items = Vec::with_capacity(ctx.top_k_show);
    for (idx, act) in ranked.into_iter().take(ctx.top_k_show).enumerate() {
        let ev = if act == chosen {
            chosen_akagi.clone()
        } else {
            let kt = if act == Action::KAN {
                resolved_kan_tile
            } else {
                None
            };
            let jev = action_to_mjai_response(ks, ctx.hero_seat, act, kt);
            super::janri_to_akagi_response(jev, None)
        };
        let (label, kind, pais) = describe_akagi_action(&ev);
        let prob = f64::from(out.probs[act.index()].clamp(0.0, 1.0));
        let color = if idx == 0 {
            Some(if search_overrode { "#f59e0b" } else { "#10b981" })
        } else {
            None
        };

        let mut parts: Vec<String> = Vec::new();
        if let Some(ce) = search_candidates.iter().find(|c| c.action == act) {
            parts.push(format!("EV {:+.2}", ce.mean_rollout_utility));
        } else {
            let adv = out.advantages[act.index()];
            parts.push(format!("Q {:+.2} ({:+.2})", out.expected_utility + adv, adv));
        }
        if !ks.phase.is_kan_select() {
            if let Some((tile, _)) = act.as_discard() {
                let risk = combined_risk_for_tile(&opp_danger, tile, ks.rules.num_players);
                if risk >= 0.005 {
                    parts.push(format!("Risk {:.1}%", risk * 100.0));
                }
            }
        }
        items.push(make_show_item(
            label,
            kind,
            &pais,
            prob,
            color,
            Some(parts.join(" · ")),
        ));
    }

    let hero = &ks.players[ctx.hero_seat as usize];
    let hud = JanriHudMeta {
        generation: "v1".to_string(),
        num_players: ks.rules.num_players,
        weights_name: ctx.weights_name.to_string(),
        backend: ctx.backend.to_string(),
        ruleset: ctx.ruleset.to_string(),
        rank_weights: ctx.rank_weights,
        hero_seat: ctx.hero_seat,
        kyoku_label: format_kyoku_label(ks),
        turn: (hero.discards.len() as u8).saturating_add(1),
        shanten: compute_shanten_for_players(
            &hero.hand.counts,
            hero.melds.len(),
            ks.rules.num_players,
        ),
        expected_utility: out.expected_utility,
        rank_probs: out.rank_probabilities_for_players(ks.rules.num_players),
        v_dp: out.v_dp,
        policy_entropy: out.policy_entropy(legal),
        search: ctx.search_meta.clone(),
        opp_seats: opp_seats_of(ctx.hero_seat, ks.rules.num_players),
        opp_wait_probs: sanitize_aux_probs_for_players(&out.opp_wait_probs, ks.rules.num_players),
        opp_owns_probs: sanitize_aux_probs_for_players(&out.opp_owns_probs, ks.rules.num_players),
        opp_danger_probs: sanitize_aux_probs_for_players(&opp_danger, ks.rules.num_players),
        danger_is_direct: false,
        ending_probs: None,
        hand_tile34_mask: hand_tile34_mask(ks, ctx.hero_seat),
    };

    json!({
        "show": {
            "title": show_title("v1", ctx),
            "items": items,
        },
        "janri": hud,
    })
}

/// Build `meta` (`{ show, janri }`) for a `Janri v2` (`684`-action FTT) decision.
#[allow(clippy::too_many_arguments)]
pub fn build_v2_meta(
    ks: &KyokuState,
    legal: V2LegalMask,
    out: &V2InferenceOutput,
    chosen: V2Action,
    chosen_akagi: &AkagiEvent,
    search_candidates: &[V2CandidateEval],
    ctx: &MetaContext<'_>,
) -> Value {
    let mut ranked: Vec<V2Action> = legal.iter().collect();
    if !search_candidates.is_empty() {
        ranked.sort_by(|&a, &b| {
            let pa = search_candidates.iter().position(|c| c.action == a);
            let pb = search_candidates.iter().position(|c| c.action == b);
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
        ranked.sort_by(|&a, &b| {
            out.probs[b.index()]
                .total_cmp(&out.probs[a.index()])
                .then_with(|| a.0.cmp(&b.0))
        });
    }
    if let Some(pos) = ranked.iter().position(|&a| a == chosen) {
        if pos != 0 {
            ranked.remove(pos);
            ranked.insert(0, chosen);
        }
    }

    let search_overrode = ctx
        .search_meta
        .as_ref()
        .is_some_and(|s| s.overrode_greedy);
    let mut items = Vec::with_capacity(ctx.top_k_show);
    for (idx, act) in ranked.into_iter().take(ctx.top_k_show).enumerate() {
        let ev = if act == chosen {
            chosen_akagi.clone()
        } else {
            v2_action_to_akagi_preview(ks, ctx.hero_seat, act)
        };
        let (label, kind, pais) = describe_akagi_action(&ev);
        let prob = f64::from(out.probs[act.index()].clamp(0.0, 1.0));
        let color = if idx == 0 {
            Some(if search_overrode { "#f59e0b" } else { "#10b981" })
        } else {
            None
        };

        let mut parts: Vec<String> = Vec::new();
        if let Some(V2DecodedAction::Tile { tile, family }) = act.decode() {
            match family {
                V2TileFamily::Tsumogiri
                | V2TileFamily::TsumogiriRed
                | V2TileFamily::RiichiTsumogiri
                | V2TileFamily::RiichiTsumogiriRed => parts.push("摸切".to_string()),
                V2TileFamily::Tedashi
                | V2TileFamily::TedashiRed
                | V2TileFamily::RiichiTedashi
                | V2TileFamily::RiichiTedashiRed => parts.push("手切".to_string()),
                V2TileFamily::PonRed
                | V2TileFamily::ChiLowRed
                | V2TileFamily::ChiMidRed
                | V2TileFamily::ChiHighRed => parts.push("含红五".to_string()),
                _ => {}
            }
            if family.is_discard_or_riichi() {
                let risk =
                    combined_risk_for_tile(&out.opp_danger_probs, tile, ks.rules.num_players);
                if risk >= 0.005 {
                    parts.push(format!("Risk {:.1}%", risk * 100.0));
                }
            }
        }
        if let Some(ce) = search_candidates.iter().find(|c| c.action == act) {
            parts.push(format!("EV {:+.2}", ce.mean_rollout_utility));
        } else if idx == 0 {
            parts.push(format!("E[U] {:+.2}", out.expected_utility));
        }

        items.push(make_show_item(
            label,
            kind,
            &pais,
            prob,
            color,
            Some(parts.join(" · ")),
        ));
    }

    let hero = &ks.players[ctx.hero_seat as usize];
    let hud = JanriHudMeta {
        generation: "v2".to_string(),
        num_players: ks.rules.num_players,
        weights_name: ctx.weights_name.to_string(),
        backend: ctx.backend.to_string(),
        ruleset: ctx.ruleset.to_string(),
        rank_weights: ctx.rank_weights,
        hero_seat: ctx.hero_seat,
        kyoku_label: format_kyoku_label(ks),
        turn: (hero.discards.len() as u8).saturating_add(1),
        shanten: compute_shanten_for_players(
            &hero.hand.counts,
            hero.melds.len(),
            ks.rules.num_players,
        ),
        expected_utility: out.expected_utility,
        rank_probs: out.rank_probabilities_for_players(ks.rules.num_players),
        v_dp: out.v_dp,
        policy_entropy: out.policy_entropy(legal),
        search: ctx.search_meta.clone(),
        opp_seats: opp_seats_of(ctx.hero_seat, ks.rules.num_players),
        opp_wait_probs: sanitize_aux_probs_for_players(&out.opp_wait_probs, ks.rules.num_players),
        opp_owns_probs: sanitize_aux_probs_for_players(&out.opp_owns_probs, ks.rules.num_players),
        opp_danger_probs: sanitize_aux_probs_for_players(
            &out.opp_danger_probs,
            ks.rules.num_players,
        ),
        danger_is_direct: true,
        ending_probs: Some(out.ending_probs),
        hand_tile34_mask: hand_tile34_mask(ks, ctx.hero_seat),
    };

    json!({
        "show": {
            "title": show_title("v2 FTT", ctx),
            "items": items,
        },
        "janri": hud,
    })
}

fn v2_action_to_akagi_preview(ks: &KyokuState, seat: u8, act: V2Action) -> AkagiEvent {
    if let Some(V2DecodedAction::Tile { family, .. }) = act.decode() {
        if family.is_riichi_discard() {
            if let JanriEvent::Dahai { pai, .. } = v2_action_to_mjai_response(ks, seat, act, false)
            {
                return AkagiEvent::Reach {
                    actor: seat,
                    pai: Some(pai),
                };
            }
        }
    }
    let jev = v2_action_to_mjai_response(ks, seat, act, true);
    super::janri_to_akagi_response(jev, None)
}
