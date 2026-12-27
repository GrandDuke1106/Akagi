//! Bidirectional lossless conversion between Akagi's [`crate::schema::MjaiEvent`]
//! and Janri's [`janri_core::MjaiEvent`] across 4-player and 3-player Sanma.

use crate::schema::MjaiEvent as AkagiEvent;
use janri_core::MjaiEvent as JanriEvent;

fn deltas_to_array4(deltas: &Option<Vec<i32>>) -> Option<[i32; 4]> {
    deltas.as_ref().and_then(|v| {
        if v.len() >= 4 {
            Some([v[0], v[1], v[2], v[3]])
        } else if v.len() == 3 {
            Some([v[0], v[1], v[2], 0])
        } else {
            None
        }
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
                if censor_for_seat.is_some_and(|hero| hero as usize != s) {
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
        } => Some(JanriEvent::Hora {
            actor: *actor,
            target: *target,
            pai: None,
            ura_markers: ura_markers.clone().unwrap_or_default(),
            deltas: deltas_to_array4(deltas),
            scores: None,
        }),
        AkagiEvent::Ryukyoku { deltas } => Some(JanriEvent::Ryukyoku {
            reason: None,
            deltas: deltas_to_array4(deltas),
            scores: None,
        }),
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
