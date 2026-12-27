//! Action label formatting and MJAI log action matching (including simultaneous
//! right-censored claim masking) shared across `Janri v1` and `Janri v2-Apex`.

use crate::bot::janri::janri_to_akagi_response;
use crate::bot::janri::meta::describe_akagi_action;
use janri_core::mjai::{decode_mjai_chi, parse_known_tile};
use janri_core::{
    action_to_mjai_response, compute_v2_claim_overridden_seats, v1_action_claim_priority,
    v2_action_claim_priority, v2_action_to_mjai_response, Action, KyokuState, MjaiEvent as JanriEvent,
    V2Action, V2DecodedAction, V2LegalMask, V2TileFamily,
};
use janri_shanten::Tile34;

pub(super) fn describe_v1_action(ks: &KyokuState, seat: u8, act: Action) -> (String, Vec<String>) {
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

pub(super) fn describe_v2_action(ks: &KyokuState, seat: u8, act: V2Action) -> (String, Vec<String>) {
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

pub(super) fn match_v1_self_action(
    tail: &[JanriEvent],
    actor: u8,
    ks: &KyokuState,
) -> Option<Action> {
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

fn pick_discard_or_riichi_v2(
    tile: Tile34,
    tsumogiri: bool,
    is_aka: bool,
    is_riichi: bool,
    legal: V2LegalMask,
) -> V2Action {
    let fam_of = |tsumo: bool| match (is_riichi, tsumo, is_aka) {
        (false, false, false) => V2TileFamily::Tedashi,
        (false, false, true) => V2TileFamily::TedashiRed,
        (false, true, false) => V2TileFamily::Tsumogiri,
        (false, true, true) => V2TileFamily::TsumogiriRed,
        (true, false, false) => V2TileFamily::RiichiTedashi,
        (true, false, true) => V2TileFamily::RiichiTedashiRed,
        (true, true, false) => V2TileFamily::RiichiTsumogiri,
        (true, true, true) => V2TileFamily::RiichiTsumogiriRed,
    };
    let primary = V2Action::from_tile_family(tile, fam_of(tsumogiri));
    if legal.contains(primary) {
        return primary;
    }
    // Post-meld `Chi/Pon` discards logged with `tsumogiri: true` map legally to `Tedashi*` (`last_drawn == None`).
    let alt = V2Action::from_tile_family(tile, fam_of(!tsumogiri));
    if legal.contains(alt) { alt } else { primary }
}

pub(super) fn match_v2_self_action(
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
                    return Some(pick_discard_or_riichi_v2(t, *tsumogiri, is_aka, true, legal));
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
            Some(pick_discard_or_riichi_v2(t, *tsumogiri, is_aka, false, legal))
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

struct ScannedClaimWindow {
    v1_choices: [Action; 4],
    v2_choices: [V2Action; 4],
    post_discard_abort: bool,
}

/// Unified single-pass claim window scanner shared by `v1` and `v2-Apex` local review.
fn scan_claim_window(
    ks: &KyokuState,
    tail: &[JanriEvent],
    discarder: u8,
    ct: Tile34,
) -> ScannedClaimWindow {
    let p_u8 = ks.rules.active_players() as u8;
    let mut v1_choices = [Action::PASS; 4];
    let mut v2_choices = [V2Action::PASS; 4];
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
        let ron_v2 = V2Action::from_tile_family(ct, V2TileFamily::Ron);
        match first_ev {
            JanriEvent::Hora { target, .. } if *target == discarder => {
                let mut scan = cur;
                while scan < tail.len() {
                    match &tail[scan] {
                        JanriEvent::Hora { actor, target, .. }
                            if *target == discarder && *actor != *target =>
                        {
                            let idx = (*actor as usize) & 3;
                            v1_choices[idx] = Action::HORA;
                            v2_choices[idx] = ron_v2;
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
                    .filter(|&s| s != discarder && ks.legal_v2_actions(s).contains(ron_v2))
                    .collect();
                if reason.as_deref() == Some("sanchahou")
                    || (ron_capable.len() == 3 && ks.live_remaining > 0)
                {
                    for s in ron_capable {
                        v1_choices[s as usize] = Action::HORA;
                        v2_choices[s as usize] = ron_v2;
                    }
                } else {
                    post_discard_abort = true;
                }
            }
            JanriEvent::Pon {
                actor, consumed, ..
            } => {
                let idx = (*actor as usize) & 3;
                let own_red = consumed
                    .iter()
                    .any(|s| parse_known_tile(s).is_ok_and(|(_, aka)| aka));
                v1_choices[idx] = Action::PON;
                v2_choices[idx] = V2Action::from_tile_family(
                    ct,
                    if own_red {
                        V2TileFamily::PonRed
                    } else {
                        V2TileFamily::Pon
                    },
                );
            }
            JanriEvent::Daiminkan { actor, .. } => {
                let idx = (*actor as usize) & 3;
                v1_choices[idx] = Action::KAN;
                v2_choices[idx] = V2Action::from_tile_family(ct, V2TileFamily::OpenKan);
            }
            JanriEvent::Chi {
                actor,
                pai,
                consumed,
                ..
            } => {
                let idx = (*actor as usize) & 3;
                let (chi_v1, fam_v2) = if let Ok((_, _, chi_act, pairs)) =
                    decode_mjai_chi(pai, consumed)
                {
                    let own_red = pairs[0].1 || pairs[1].1;
                    let fam = match (chi_act, own_red) {
                        (Action::CHI_LOW, false) => V2TileFamily::ChiLow,
                        (Action::CHI_LOW, true) => V2TileFamily::ChiLowRed,
                        (Action::CHI_MID, false) => V2TileFamily::ChiMid,
                        (Action::CHI_MID, true) => V2TileFamily::ChiMidRed,
                        (Action::CHI_HIGH, false) => V2TileFamily::ChiHigh,
                        (Action::CHI_HIGH, true) => V2TileFamily::ChiHighRed,
                        _ => V2TileFamily::ChiMid,
                    };
                    (chi_act, fam)
                } else {
                    let (p1, a1) = parse_known_tile(&consumed[0]).unwrap_or((ct, false));
                    let (p2, a2) = parse_known_tile(&consumed[1]).unwrap_or((ct, false));
                    let own_red = a1 || a2;
                    let min_p = p1.0.min(p2.0);
                    let max_p = p1.0.max(p2.0);
                    if ct.0 < min_p {
                        (
                            Action::CHI_LOW,
                            if own_red {
                                V2TileFamily::ChiLowRed
                            } else {
                                V2TileFamily::ChiLow
                            },
                        )
                    } else if ct.0 > max_p {
                        (
                            Action::CHI_HIGH,
                            if own_red {
                                V2TileFamily::ChiHighRed
                            } else {
                                V2TileFamily::ChiHigh
                            },
                        )
                    } else {
                        (
                            Action::CHI_MID,
                            if own_red {
                                V2TileFamily::ChiMidRed
                            } else {
                                V2TileFamily::ChiMid
                            },
                        )
                    }
                };
                v1_choices[idx] = chi_v1;
                v2_choices[idx] = V2Action::from_tile_family(ct, fam_v2);
            }
            _ => {}
        }
    }

    ScannedClaimWindow {
        v1_choices,
        v2_choices,
        post_discard_abort,
    }
}

/// Match `seat`'s observed `Janri v1` claim decision, returning `None` when right-censored
/// by another player's higher-priority claim, upstream `Atamahane` head-bump, or abortive draw.
pub(super) fn match_v1_claim_action(
    ks: &KyokuState,
    tail: &[JanriEvent],
    discarder: u8,
    seat: u8,
    ct: Tile34,
) -> Option<Action> {
    let mask = ks.legal_actions(seat);
    if mask.count() <= 1 {
        return mask.iter().next();
    }
    let scanned = scan_claim_window(ks, tail, discarder, ct);
    let p_u8 = ks.rules.active_players() as u8;
    let mut seat_v2_masks: [Option<V2LegalMask>; 4] = [None; 4];
    let mut chosen_prios = [0u8; 4];
    for s in 0..p_u8 {
        if s == discarder {
            continue;
        }
        seat_v2_masks[s as usize] = Some(ks.legal_v2_actions(s));
        chosen_prios[s as usize] = v1_action_claim_priority(scanned.v1_choices[s as usize]);
    }
    let overridden = compute_v2_claim_overridden_seats(
        ks,
        &seat_v2_masks,
        &chosen_prios,
        scanned.post_discard_abort,
    );
    if overridden[seat as usize] {
        return None;
    }

    let my_picked = scanned.v1_choices[seat as usize];
    if mask.contains(my_picked) {
        Some(my_picked)
    } else if mask.contains(Action::PASS) {
        Some(Action::PASS)
    } else {
        mask.iter().next()
    }
}

/// Match `seat`'s observed `Janri v2-Apex` claim decision, returning `None` when right-censored
/// by another player's higher-priority claim, upstream `Atamahane` head-bump, or abortive draw.
pub(super) fn match_v2_claim_action(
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
    let scanned = scan_claim_window(ks, tail, discarder, ct);
    let p_u8 = ks.rules.active_players() as u8;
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
        let picked = scanned.v2_choices[s as usize];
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

    let overridden = compute_v2_claim_overridden_seats(
        ks,
        &seat_masks,
        &chosen_prios,
        scanned.post_discard_abort,
    );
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
