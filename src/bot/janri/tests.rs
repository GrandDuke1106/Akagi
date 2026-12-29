//! Unit tests for Akagi's Janri (`v1` & `v2-Apex`) rulesets, MJAI conversion,
//! 3P Sanma HUD aux masking, and right-censored claim filtering.

use super::*;
use crate::bot::janri::meta::{build_v1_meta, build_v2_meta, MetaContext};
use crate::config::Platform;
use crate::schema::MjaiEvent as AkagiEvent;
use janri_core::{
    KyokuState, MjaiEvent as JanriEvent, RulesetConfig, V2RewardCond,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA,
};
use janri_obs::{PublicObs, V2EntityObs};
use janri_search::SearchConfig;
use std::path::PathBuf;
use std::sync::Arc;

fn make_loaded_smoke(generation: ModelGeneration, num_players: u8, seed: u64) -> LoadedJanriEngine {
    let mut cfg = ModelConfig::tiny_smoke(generation);
    cfg.num_players = num_players;
    let weights = JanriWeights::init(cfg.clone(), seed);
    let engine = InferenceEngine::new_pure_cpu(weights);
    LoadedJanriEngine {
        engine: Arc::new(engine),
        generation,
        v2_arch_version: cfg.v2_arch_version,
        num_players,
        d_model: cfg.d_model,
        num_layers: cfg.num_layers,
        weights_path: PathBuf::from(format!("tiny_{}_{}p.safetensors", generation.as_str(), num_players)),
        weights_name: format!("tiny_{}_{}p.safetensors", generation.as_str(), num_players),
        actual_backend: "pure-cpu".to_string(),
        fallback_reason: None,
        file_size_bytes: 1024,
        mtime_ms: None,
    }
}

#[test]
fn ruleset_resolution_respects_player_count_and_cross_mode_guardrails() {
    let (name_3p, r_3p) = resolve_ruleset_for_players("auto", 3, Platform::Majsoul, None, None);
    assert_eq!(name_3p, "mahjong-soul-sanma");
    assert_eq!(r_3p.num_players, 3);
    assert!(r_3p.is_sanma());

    let (mapped_3p, mr_3p) =
        resolve_ruleset_for_players("tenhou-hanchan", 3, Platform::Tenhou, None, None);
    assert_eq!(mapped_3p, "tenhou-sanma-hanchan");
    assert_eq!(mr_3p.num_players, 3);

    let (mapped_4p, mr_4p) = resolve_ruleset_for_players(
        "mahjong-soul-sanma-marudori",
        4,
        Platform::Majsoul,
        None,
        None,
    );
    assert_eq!(mapped_4p, "mahjong-soul");
    assert_eq!(mr_4p.num_players, 4);

    let (ml_name, ml_rules) =
        resolve_ruleset_for_players("m-league", 4, Platform::Majsoul, None, None);
    assert_eq!(ml_name, "m-league");
    assert!((ml_rules.point_bonus_per_10k - 0.50).abs() < 1e-6);
}

#[test]
fn sanma_events_kita_hud_masking_and_v2_apex_review_work_cleanly() {
    let loaded = make_loaded_smoke(ModelGeneration::V2, 3, 42);
    assert_eq!(loaded.v2_arch_version, 3);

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
        AkagiEvent::confirmed_game(Some(vec![35000, 35000, 35000]), Some(vec![1, 2, 3])),
    ];

    // Bidirectional Kita conversion.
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

    // Verify 3P Sanma HUD meta: 4-slot v_dp, Some(predicted_score_delta_10k), and zeroed 2m..8m / opp2 aux probs!
    let rules_3p = RulesetConfig::mahjong_soul_sanma_hanchan();
    let cond_3p = V2RewardCond::from_rules(&rules_3p);
    let Some(JanriEvent::StartKyoku {
        bakaze,
        kyoku,
        honba,
        kyotaku,
        oya,
        dora_marker,
        scores,
        tehais,
    }) = akagi_to_janri_event(&events[1], Some(0))
    else {
        panic!("expected StartKyoku");
    };
    let mut ks = KyokuState::from_start_kyoku_mjai(
        rules_3p,
        &bakaze,
        kyoku,
        honba,
        kyotaku,
        oya,
        &dora_marker,
        scores,
        [35_000, 35_000, 35_000, 0],
        &tehais,
    )
    .unwrap();
    ks.apply_live_mjai_event(&akagi_to_janri_event(&events[2], Some(0)).unwrap())
        .unwrap();
    let legal = ks.legal_v2_actions(0);
    let obs = V2EntityObs::encode(&ks, 0, cond_3p, V2_DEFAULT_EVAL_ALPHA, false);
    let mut ring = loaded.engine.v2_new_ring();
    let out = loaded
        .engine
        .v2_forward_with_ring(&mut ring, &obs, None, legal, cond_3p, true);
    let chosen = out.greedy_action(legal);
    let ctx = MetaContext {
        weights_name: &loaded.weights_name,
        backend: &loaded.actual_backend,
        ruleset: "mahjong-soul-sanma",
        rank_weights: rules_3p.rank_weights.0,
        hero_seat: 0,
        top_k_show: 5,
        search_meta: None,
    };
    let meta_val = build_v2_meta(
        &ks,
        legal,
        &out,
        chosen,
        &AkagiEvent::Kita {
            actor: 0,
            pai: Some("N".into()),
        },
        &[],
        &ctx,
    );
    let hud: JanriHudMeta = serde_json::from_value(meta_val["janri"].clone()).unwrap();
    assert_eq!(hud.v_dp.len(), 4);
    assert!(hud.predicted_score_delta_10k.is_some());
    for opp in 0..2 {
        for dead_t in 1..=7 {
            assert_eq!(hud.opp_wait_probs[opp][dead_t], 0.0);
            assert_eq!(hud.opp_owns_probs[opp][dead_t], 0.0);
            assert_eq!(hud.opp_danger_probs[opp][dead_t], 0.0);
        }
    }
    assert!(hud.opp_danger_probs[2].iter().all(|&v| v == 0.0));

    let report = review_mjai_events(
        &events,
        &loaded,
        rules_3p,
        "mahjong-soul-sanma",
        Some(0),
        InferenceGatingConfig::default(),
        None,
    )
    .expect("3p Sanma v2-Apex review succeeds");
    assert_eq!(report.num_players, 3);
    assert_eq!(report.total_kyokus, 1);
    assert!(report.decisions.len() >= 2);
    assert_eq!(report.decisions[0].player_action_label, "Kita N");
    for d in &report.decisions {
        assert_eq!(d.rank_probs[3], 0.0);
        let sum3 = d.rank_probs[0] + d.rank_probs[1] + d.rank_probs[2];
        assert!((sum3 - 1.0).abs() < 1e-4);
        assert_eq!(d.turn, 1);
    }

    // Exercise gated V2 posterior rollout search with V2RewardCond on 3P Sanma.
    let scfg = SearchConfig {
        force_trigger: true,
        top_k_candidates: 2,
        horizon_decisions: 2,
        sampler: janri_search::BeliefSamplerConfig {
            num_worlds: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let searched = review_mjai_events(
        &events,
        &loaded,
        rules_3p,
        "mahjong-soul-sanma",
        Some(0),
        InferenceGatingConfig {
            deal_in_risk_penalty: 0.25,
            enable_all_last_minogashi_gate: true,
        },
        Some(&scfg),
    )
    .expect("3p Sanma v2-Apex gated search review succeeds");
    assert!(
        searched
            .decisions
            .iter()
            .any(|d| d.search_worlds_evaluated > 0)
    );
}

#[test]
fn v1_and_v2_review_both_mask_right_censored_chi_when_preempted_by_pon() {
    let loaded_v1 = make_loaded_smoke(ModelGeneration::V1, 4, 77);
    let loaded_v2 = make_loaded_smoke(ModelGeneration::V2, 4, 99);

    // Also verify V1 HUD meta preserves `predicted_score_delta_10k == None` and `v_dp: [f32; 4]`.
    {
        let rules_4p = RulesetConfig::mahjong_soul_hanchan();
        let tehais: [[String; 13]; 4] = std::array::from_fn(|_| {
            [
                "1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "S", "W",
            ]
            .map(str::to_string)
        });
        let mut ks = KyokuState::from_start_kyoku_mjai(
            rules_4p,
            "E",
            1,
            0,
            0,
            0,
            "1m",
            Some([25_000; 4]),
            [25_000; 4],
            &tehais,
        )
        .unwrap();
        ks.apply_live_mjai_event(&JanriEvent::Tsumo {
            actor: 0,
            pai: "N".into(),
        })
        .unwrap();
        let legal = ks.legal_actions(0);
        let pub_obs = PublicObs::encode(&ks, 0);
        let out = loaded_v1.engine.forward_single(
            &pub_obs,
            None,
            legal,
            rules_4p.rank_weights,
            InferenceGatingConfig::default(),
        );
        let chosen = out.greedy_action(legal);
        let ctx = MetaContext {
            weights_name: &loaded_v1.weights_name,
            backend: &loaded_v1.actual_backend,
            ruleset: "mahjong-soul",
            rank_weights: rules_4p.rank_weights.0,
            hero_seat: 0,
            top_k_show: 5,
            search_meta: None,
        };
        let meta_v1 = build_v1_meta(
            &ks,
            &pub_obs,
            legal,
            &out,
            chosen,
            &AkagiEvent::Dahai {
                actor: 0,
                pai: "N".into(),
                tsumogiri: true,
            },
            &[],
            None,
            &ctx,
        );
        let hud_v1: JanriHudMeta = serde_json::from_value(meta_v1["janri"].clone()).unwrap();
        assert_eq!(hud_v1.generation, "v1");
        assert!(hud_v1.predicted_score_delta_10k.is_none());
    }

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

    for loaded in [&loaded_v1, &loaded_v2] {
        // Test with M-League rules (`point_bonus_per_10k = 0.50`) to exercise non-zero `κ` conditioning too!
        let r_seat1 = review_mjai_events(
            &events,
            loaded,
            RulesetConfig::m_league(),
            "m-league",
            Some(1),
            InferenceGatingConfig::default(),
            None,
        )
        .expect("seat 1 review succeeds");
        assert_eq!(
            r_seat1.decisions.len(),
            0,
            "({}) right-censored Chi preempted by Pon must NOT be scored as a Pass decision",
            loaded.generation.as_str()
        );

        let r_seat3 = review_mjai_events(
            &events,
            loaded,
            RulesetConfig::m_league(),
            "m-league",
            Some(3),
            InferenceGatingConfig::default(),
            None,
        )
        .expect("seat 3 review succeeds");
        assert_eq!(r_seat3.decisions.len(), 1);
        assert_eq!(r_seat3.decisions[0].player_action_label, "Pass");
    }
}
