//! End-to-end integration tests for Akagi's built-in in-process Janri (`v1` & `v2`)
//! neural engine, posterior search, `.safetensors` hot-reload, and local game review.

use akagi::bot::janri::{
    build as build_janri_bot, get_or_load_engine, probe_engine_status, render_janri_review_html,
    resolve_ruleset, review_mjai_events,
};
use akagi::config::{AppConfig, JanriBackend, Platform};
use akagi::schema::MjaiEvent;
use janri_nn::{InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration, SafetensorsDtype};
use std::path::Path;
use std::sync::Arc;
use tempfile::TempDir;
use tokio::sync::{broadcast, RwLock};

fn vec_str(tiles: &[&str]) -> Vec<String> {
    tiles.iter().map(|s| (*s).to_string()).collect()
}

fn valid_four_hands() -> Vec<Vec<String>> {
    vec![
        vec_str(&[
            "1m", "2m", "3m", "4m", "5m", "6m", "2p", "3p", "4p", "6s", "7s", "8s", "E",
        ]),
        vec_str(&[
            "1m", "2m", "3m", "7m", "8m", "9m", "1p", "2p", "3p", "4s", "5s", "6s", "S",
        ]),
        vec_str(&[
            "4m", "5mr", "6m", "7m", "8m", "9m", "5p", "6p", "7p", "1s", "2s", "3s", "W",
        ]),
        vec_str(&[
            "1p", "2p", "3p", "5pr", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "5sr", "N",
        ]),
    ]
}

fn start_game_event(hero_seat: u8) -> MjaiEvent {
    MjaiEvent::StartGame {
        names: vec_str(&["Alice", "Bob", "Carol", "Dave"]),
        kyoku_first: Some(0),
        aka_flag: Some(true),
        id: Some(hero_seat),
        num_players: 4,
        game_meta: None,
    }
}

fn start_kyoku_event(kyoku: u8, oya: u8) -> MjaiEvent {
    MjaiEvent::StartKyoku {
        bakaze: "E".into(),
        dora_marker: "9s".into(),
        kyoku,
        honba: 0,
        kyotaku: 0,
        oya,
        scores: vec![25_000, 25_000, 25_000, 25_000],
        tehais: valid_four_hands(),
        num_players: 4,
        catch_up: 0,
    }
}

#[tokio::test]
async fn janri_v1_smoke_session_and_meta() {
    let dir = TempDir::new().unwrap();
    let weights_path = dir.path().join("janri_v1_smoke.safetensors");
    let weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 42);
    weights
        .save_safetensors(&weights_path, SafetensorsDtype::F32, false)
        .unwrap();

    let mut cfg = AppConfig::default();
    cfg.bot.janri.weights_path = weights_path.to_string_lossy().into_owned();
    cfg.bot.janri.backend = JanriBackend::PureCpu;
    cfg.bot.janri.ruleset = "mahjong-soul".into();
    cfg.bot.janri.search_worlds = 0;

    let shared_cfg = Arc::new(RwLock::new(cfg));
    let (notify_tx, _notify_rx) = broadcast::channel(16);

    // 3-player mode must be rejected cleanly.
    assert!(
        build_janri_bot(0, 3, shared_cfg.clone(), notify_tx.clone())
            .await
            .is_err()
    );

    let mut runner = build_janri_bot(0, 4, shared_cfg, notify_tx).await.unwrap();

    let resp = runner
        .react(&[
            start_game_event(0),
            start_kyoku_event(1, 0),
            MjaiEvent::Tsumo {
                actor: 0,
                pai: "P".into(),
            },
        ])
        .await
        .unwrap();

    assert!(
        !matches!(resp.action, MjaiEvent::None),
        "expected a legal self-turn action from Janri v1, got None"
    );

    let meta = resp.meta.expect("Janri v1 must emit structured meta");
    let show_items = meta["show"]["items"]
        .as_array()
        .expect("meta.show.items must be an array");
    assert!(!show_items.is_empty());
    assert!(show_items[0]["prob"].is_f64());
    assert!(show_items[0]["type"].is_string());

    let janri = &meta["janri"];
    assert_eq!(janri["generation"], "v1");
    assert_eq!(janri["ruleset"], "mahjong-soul");
    assert_eq!(janri["danger_is_direct"], false);
    assert!(janri.get("ending_probs").is_none());
    assert!(janri.get("predicted_score_delta_10k").is_none());
    assert_eq!(janri["v_dp"].as_array().unwrap().len(), 4);
    assert_eq!(janri["rank_probs"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn janri_v2_ftt_ring_search_and_hot_reload() {
    let dir = TempDir::new().unwrap();
    let weights_path = dir.path().join("janri_hot_reload.safetensors");
    let v2_weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 99);
    v2_weights
        .save_safetensors(&weights_path, SafetensorsDtype::F32, true)
        .unwrap();

    let mut cfg = AppConfig::default();
    cfg.bot.janri.weights_path = weights_path.to_string_lossy().into_owned();
    cfg.bot.janri.backend = JanriBackend::PureCpu;
    cfg.bot.janri.ruleset = "tenhou-hanchan".into();
    cfg.bot.janri.search_worlds = 4;
    cfg.bot.janri.search_depth = 1;
    cfg.bot.janri.search_budget_ms = 2000;
    cfg.bot.janri.search_force = true;
    cfg.bot.janri.deal_in_penalty = 0.2;
    cfg.bot.janri.minogashi_gate = true;

    let shared_cfg = Arc::new(RwLock::new(cfg.clone()));
    let (notify_tx, _notify_rx) = broadcast::channel(16);

    let mut runner = build_janri_bot(0, 4, shared_cfg, notify_tx).await.unwrap();

    // Multi-event batch: passive opponent discards followed by hero's turn.
    let resp1 = runner
        .react(&[
            start_game_event(0),
            start_kyoku_event(1, 1),
            MjaiEvent::Tsumo {
                actor: 1,
                pai: "?".into(),
            },
            MjaiEvent::Dahai {
                actor: 1,
                pai: "9p".into(),
                tsumogiri: true,
            },
            MjaiEvent::Tsumo {
                actor: 2,
                pai: "?".into(),
            },
            MjaiEvent::Dahai {
                actor: 2,
                pai: "F".into(),
                tsumogiri: true,
            },
            MjaiEvent::Tsumo {
                actor: 3,
                pai: "?".into(),
            },
            MjaiEvent::Dahai {
                actor: 3,
                pai: "C".into(),
                tsumogiri: true,
            },
            MjaiEvent::Tsumo {
                actor: 0,
                pai: "P".into(),
            },
        ])
        .await
        .unwrap();

    assert!(!matches!(resp1.action, MjaiEvent::None));
    let meta1 = resp1.meta.expect("Janri v2 must emit meta");
    assert_eq!(meta1["janri"]["generation"], "v2");
    assert_eq!(meta1["janri"]["danger_is_direct"], true);
    assert_eq!(meta1["janri"]["v_dp"].as_array().unwrap().len(), 4);
    assert!(meta1["janri"]["predicted_score_delta_10k"].is_number());
    assert_eq!(
        meta1["janri"]["ending_probs"].as_array().unwrap().len(),
        8
    );
    assert_eq!(meta1["janri"]["search"]["triggered"], true);
    assert!(meta1["janri"]["search"]["worlds"].as_u64().unwrap() > 0);

    // Cross-kyoku transition: verifies V2RingHistory reset & SeatGameHistory update.
    let resp2 = runner
        .react(&[
            MjaiEvent::Ryukyoku {
                deltas: Some(vec![0, 0, 0, 0]),
            },
            MjaiEvent::EndKyoku,
            start_kyoku_event(2, 0),
            MjaiEvent::Tsumo {
                actor: 0,
                pai: "F".into(),
            },
        ])
        .await
        .unwrap();

    assert!(!matches!(resp2.action, MjaiEvent::None));
    let meta2 = resp2.meta.expect("round 2 must emit meta");
    assert_eq!(meta2["janri"]["generation"], "v2");
    assert_eq!(meta2["janri"]["kyoku_label"], "E2");

    let v2_status = probe_engine_status(&cfg.bot.janri).await;
    assert!(v2_status.loaded);
    assert_eq!(v2_status.generation.as_deref(), Some("v2"));
    assert_eq!(v2_status.v2_arch_version, Some(3));

    // Hot-reload test: overwrite the exact same file with a V1 smoke checkpoint
    // (different byte length + newer mtime) and verify cache refreshes immediately.
    let v1_weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 7);
    v1_weights
        .save_safetensors(&weights_path, SafetensorsDtype::F32, false)
        .unwrap();

    let status = probe_engine_status(&cfg.bot.janri).await;
    assert!(status.loaded, "hot-reloaded checkpoint should load cleanly");
    assert_eq!(status.generation.as_deref(), Some("v1"));
    assert_eq!(status.v2_arch_version, None);
}

#[tokio::test]
async fn janri_local_review_v1_and_v2_and_html() {
    let dir = TempDir::new().unwrap();
    let v1_path = dir.path().join("review_v1.safetensors");
    let v2_path = dir.path().join("review_v2.safetensors");

    JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 11)
        .save_safetensors(&v1_path, SafetensorsDtype::F32, false)
        .unwrap();
    JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 22)
        .save_safetensors(&v2_path, SafetensorsDtype::F32, false)
        .unwrap();

    let stream = vec![
        start_game_event(0),
        start_kyoku_event(1, 0),
        MjaiEvent::Tsumo {
            actor: 0,
            pai: "P".into(),
        },
        MjaiEvent::Dahai {
            actor: 0,
            pai: "P".into(),
            tsumogiri: true,
        },
        MjaiEvent::Tsumo {
            actor: 1,
            pai: "F".into(),
        },
        MjaiEvent::Dahai {
            actor: 1,
            pai: "F".into(),
            tsumogiri: true,
        },
        MjaiEvent::Tsumo {
            actor: 2,
            pai: "C".into(),
        },
        MjaiEvent::Dahai {
            actor: 2,
            pai: "C".into(),
            tsumogiri: true,
        },
        MjaiEvent::Tsumo {
            actor: 3,
            pai: "9s".into(),
        },
        MjaiEvent::Dahai {
            actor: 3,
            pai: "9s".into(),
            tsumogiri: true,
        },
        MjaiEvent::Ryukyoku {
            deltas: Some(vec![0, 0, 0, 0]),
        },
        MjaiEvent::EndKyoku,
        MjaiEvent::end_game(),
    ];

    let (rname, rules) = resolve_ruleset("mahjong-soul", Platform::Majsoul, None, None);

    for (path, expected_gen) in [(&v1_path, "v1"), (&v2_path, "v2")] {
        let mut cfg = AppConfig::default().bot.janri;
        cfg.weights_path = path.to_string_lossy().into_owned();
        cfg.backend = JanriBackend::PureCpu;
        let loaded = get_or_load_engine(&cfg, None).await.unwrap();

        let report = review_mjai_events(
            &stream,
            &loaded,
            rules,
            rname,
            Some(0),
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();

        assert_eq!(report.generation, expected_gen);
        assert_eq!(report.total_kyokus, 1);
        assert!(
            report.summary.total_decisions >= 1,
            "{expected_gen} review should evaluate at least 1 decision"
        );

        let html = render_janri_review_html(&report);
        assert!(html.contains("Janri Local Review Report"));
        assert!(html.contains(expected_gen));
    }
}

#[tokio::test]
async fn janri_real_v1_weights_cpu_and_cuda_if_present() {
    let real_path = Path::new("/home/john/Janri/models/janri_v1_ppo.safetensors");
    if !real_path.is_file() {
        return;
    }

    let mut cpu_cfg = AppConfig::default().bot.janri;
    cpu_cfg.weights_path = real_path.to_string_lossy().into_owned();
    cpu_cfg.backend = JanriBackend::PureCpu;
    let cpu_status = probe_engine_status(&cpu_cfg).await;
    assert!(
        cpu_status.loaded,
        "PureCpu failed on real v1 weights: {:?}",
        cpu_status.error
    );
    assert_eq!(cpu_status.generation.as_deref(), Some("v1"));

    let mut cuda_cfg = cpu_cfg.clone();
    cuda_cfg.backend = JanriBackend::CudaBf16;
    let cuda_status = probe_engine_status(&cuda_cfg).await;
    assert!(
        cuda_status.loaded,
        "CudaBf16 (or graceful PureCpu fallback) failed on real v1 weights: {:?}",
        cuda_status.error
    );
    assert_eq!(cuda_status.generation.as_deref(), Some("v1"));
}
