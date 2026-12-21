//! Live stateful `JanriBot` (`impl BotRunner`) supporting both `Janri v1`
//! (46-action stateless + 2-step `KanSelect` + speculative `Reach` preview) and
//! `Janri v2` (684-action stateful `FTT` + `W = 128` `V2RingHistory` +
//! cross-kyoku `SeatGameHistory` + atomic `Riichi` + blind posterior search).

use crate::bot::janri::cache::{get_or_load_engine_for_players, LoadedJanriEngine};
use crate::bot::janri::meta::{build_v1_meta, build_v2_meta, JanriSearchMeta, MetaContext};
use crate::bot::janri::{
    akagi_to_janri_event, build_search_config, janri_to_akagi_response,
    resolve_ruleset_for_players,
};
use crate::bot::runner::BotRunner;
use crate::bot::types::BotResponse;
use crate::config::{AppConfig, Platform};
use crate::event_bus::NotifyBus;
use crate::schema::{GameMeta, MjaiEvent as AkagiEvent};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use janri_core::mjai::parse_known_tile;
use janri_core::{
    action_to_mjai_response, classify_v2_mjai_frame_emission, v2_action_to_mjai_response, Action,
    DecisionPhase, KyokuState, MjaiEvent as JanriEvent, RankWeights, RulesetConfig,
    SeatGameHistory, V2Action, V2DecodedAction, V2LegalMask, V2MjaiFrameDisposition, V2TileFamily,
};
use janri_nn::{
    InferenceGatingConfig, ModelGeneration, V2RingHistory, V2_DEFAULT_EVAL_ALPHA,
};
use janri_obs::{PublicObs, V2EntityObs};
use janri_search::{PosteriorSearchEngine, SearchConfig};
use janri_shanten::Tile34;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::RwLock;

/// Construct a live in-process [`JanriBot`] for a 4-player or 3-player Sanma
/// game seated at `actor_id`, pre-warming/validating the cached `.safetensors` engine.
pub async fn build(
    actor_id: u8,
    num_players: u8,
    config: Arc<RwLock<AppConfig>>,
    notify_tx: NotifyBus,
) -> Result<Box<dyn BotRunner>> {
    if num_players != 4 && num_players != 3 {
        bail!("Janri supports 4-player and 3-player Sanma games (got {num_players}p)");
    }
    let (janri_cfg, platform) = {
        let cfg = config.read().await;
        (cfg.bot.janri.clone(), cfg.platform.kind)
    };
    let loaded = get_or_load_engine_for_players(&janri_cfg, num_players, Some(&notify_tx)).await?;
    let (ruleset_name, rules) =
        resolve_ruleset_for_players(&janri_cfg.ruleset, num_players, platform, None, None);

    let live = JanriLiveState::new(actor_id, num_players, ruleset_name, rules, loaded);
    Ok(Box::new(JanriBot {
        seat: actor_id,
        num_players,
        config,
        notify_tx,
        state: Arc::new(Mutex::new(live)),
    }))
}

/// In-process `BotRunner` backed by Janri's `v1` or `v2` neural engine.
pub struct JanriBot {
    seat: u8,
    num_players: u8,
    config: Arc<RwLock<AppConfig>>,
    notify_tx: NotifyBus,
    state: Arc<Mutex<JanriLiveState>>,
}

struct JanriLiveState {
    hero_seat: u8,
    num_players: u8,
    ruleset_name: &'static str,
    rules: RulesetConfig,
    rank_weights: RankWeights,
    tracked_scores: [i32; 4],
    table_history: [SeatGameHistory; 4],
    kyoku: Option<KyokuState>,
    game_meta: Option<GameMeta>,
    engine: LoadedJanriEngine,
    v2_ring: Option<V2RingHistory>,
    v2_pending_frames: Vec<(V2EntityObs, V2LegalMask)>,
    v2_pending_riichi_dahai: Option<JanriEvent>,
}

impl JanriLiveState {
    fn new(
        hero_seat: u8,
        num_players: u8,
        ruleset_name: &'static str,
        rules: RulesetConfig,
        engine: LoadedJanriEngine,
    ) -> Self {
        let mut tracked_scores = [rules.start_score; 4];
        if rules.is_sanma() {
            tracked_scores[3] = 0;
        }
        Self {
            hero_seat,
            num_players,
            ruleset_name,
            rules,
            rank_weights: rules.rank_weights,
            tracked_scores,
            table_history: [SeatGameHistory::default(); 4],
            kyoku: None,
            game_meta: None,
            engine,
            v2_ring: None,
            v2_pending_frames: Vec::with_capacity(16),
            v2_pending_riichi_dahai: None,
        }
    }

    fn reset_v2_kyoku(&mut self) {
        if let Some(ref mut ring) = self.v2_ring {
            ring.reset();
        }
        self.v2_pending_frames.clear();
        self.v2_pending_riichi_dahai = None;
    }

    fn reset_game(
        &mut self,
        hero_seat: Option<u8>,
        num_players: u8,
        ruleset_name: &'static str,
        rules: RulesetConfig,
        game_meta: Option<GameMeta>,
    ) {
        self.num_players = num_players;
        let max_seats = rules.active_players() as u8;
        if let Some(seat) = hero_seat {
            if seat < max_seats {
                self.hero_seat = seat;
            }
        }
        self.ruleset_name = ruleset_name;
        self.rules = rules;
        self.rank_weights = rules.rank_weights;
        self.tracked_scores = [rules.start_score; 4];
        if rules.is_sanma() {
            self.tracked_scores[3] = 0;
        }
        self.table_history = [SeatGameHistory::default(); 4];
        self.kyoku = None;
        self.game_meta = game_meta;
        self.reset_v2_kyoku();
    }

    fn maybe_swap_engine(&mut self, fresh: LoadedJanriEngine) {
        let same_ptr = Arc::ptr_eq(&self.engine.engine, &fresh.engine);
        if same_ptr || fresh.num_players != self.num_players {
            return;
        }
        if self.num_players == 3 && fresh.generation == ModelGeneration::V1 {
            return;
        }
        let can_swap_now =
            self.kyoku.is_none() || self.engine.generation == fresh.generation;
        if can_swap_now {
            if self.engine.generation != fresh.generation
                || self.engine.d_model != fresh.d_model
                || self.engine.num_layers != fresh.num_layers
            {
                self.v2_ring = None;
                self.v2_pending_frames.clear();
                self.v2_pending_riichi_dahai = None;
            }
            self.engine = fresh;
        }
    }

    fn update_ruleset(&mut self, spec: &str, platform: Platform) {
        let (name, rules) = resolve_ruleset_for_players(
            spec,
            self.num_players,
            platform,
            self.game_meta.as_ref(),
            None,
        );
        self.ruleset_name = name;
        self.rules = rules;
        self.rank_weights = rules.rank_weights;
        if let Some(ref mut ks) = self.kyoku {
            ks.rules = rules;
        }
    }

    fn ingest_janri_event(&mut self, ev: &JanriEvent, passive_only: bool) -> Result<()> {
        let max_seats = self.rules.active_players() as u8;
        match ev {
            JanriEvent::StartGame { id, .. } => {
                if let Some(seat) = *id {
                    if seat < max_seats {
                        self.hero_seat = seat;
                    }
                }
                self.tracked_scores = [self.rules.start_score; 4];
                if self.rules.is_sanma() {
                    self.tracked_scores[3] = 0;
                }
                self.table_history = [SeatGameHistory::default(); 4];
                self.kyoku = None;
                self.reset_v2_kyoku();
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
                if let Some(prev) = self.kyoku.as_mut() {
                    prev.record_completed_into_history(&mut self.table_history);
                }
                let mut ks = KyokuState::from_start_kyoku_mjai(
                    self.rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    self.tracked_scores,
                    tehais,
                )?;
                ks.table_history = self.table_history;
                self.tracked_scores = ks.scores;
                self.kyoku = Some(ks);
                self.reset_v2_kyoku();
            }
            JanriEvent::Reach { .. } => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
            }
            JanriEvent::Tsumo { .. }
            | JanriEvent::Dahai { .. }
            | JanriEvent::Chi { .. }
            | JanriEvent::Pon { .. }
            | JanriEvent::Daiminkan { .. }
            | JanriEvent::Ankan { .. }
            | JanriEvent::Kakan { .. }
            | JanriEvent::Kita { .. } => {
                self.v2_pending_riichi_dahai = None;
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
                if self.engine.generation == ModelGeneration::V2 {
                    self.capture_v2_emitted_frame_if_needed(ev, passive_only);
                }
            }
            JanriEvent::ReachAccepted { scores, deltas, .. }
            | JanriEvent::Hora { scores, deltas, .. }
            | JanriEvent::Ryukyoku { scores, deltas, .. } => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                } else if let Some(sc) = scores {
                    self.tracked_scores = *sc;
                    if self.rules.is_sanma() {
                        self.tracked_scores[3] = 0;
                    }
                } else if let Some(d) = deltas {
                    for (dst, &dv) in self
                        .tracked_scores
                        .iter_mut()
                        .take(self.rules.active_players())
                        .zip(d.iter())
                    {
                        *dst += dv;
                    }
                }
            }
            JanriEvent::None => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
            }
            JanriEvent::Dora { .. } => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
            }
            JanriEvent::EndKyoku => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                    ks.record_completed_into_history(&mut self.table_history);
                }
                self.reset_v2_kyoku();
            }
            JanriEvent::EndGame => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                    ks.record_completed_into_history(&mut self.table_history);
                }
                self.kyoku = None;
                self.reset_v2_kyoku();
            }
        }
        Ok(())
    }

    fn capture_v2_emitted_frame_if_needed(&mut self, ev: &JanriEvent, passive_only: bool) {
        if self.hero_seat >= self.rules.active_players() as u8 {
            return;
        }
        if classify_v2_mjai_frame_emission(self.hero_seat, ev) != V2MjaiFrameDisposition::EmitFrame
        {
            return;
        }
        let Some(ks) = self.kyoku.as_mut() else {
            return;
        };
        if ks.players[self.hero_seat as usize].unknown_tiles > 0 {
            return;
        }

        let awaiting_dmk =
            matches!(ev, JanriEvent::Daiminkan { actor, .. } if *actor != self.hero_seat);
        if awaiting_dmk {
            let obs = V2EntityObs::encode(
                ks,
                self.hero_seat,
                self.rank_weights,
                V2_DEFAULT_EVAL_ALPHA,
                true,
            );
            self.v2_pending_frames.push((obs, V2LegalMask::NOOP_ONLY));
            return;
        }

        let saved_phase = ks.phase;
        let restored_claim = match ev {
            JanriEvent::Dahai { actor, pai, .. }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                parse_known_tile(pai)
                    .ok()
                    .map(|(tile, is_aka)| DecisionPhase::Claim {
                        discarder: *actor,
                        tile,
                        is_aka,
                        is_kakan: false,
                        is_ankan: false,
                        is_kita: false,
                    })
            }
            JanriEvent::Ankan { actor, consumed }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                parse_known_tile(&consumed[0])
                    .ok()
                    .map(|(tile, _)| DecisionPhase::Claim {
                        discarder: *actor,
                        tile,
                        is_aka: false,
                        is_kakan: false,
                        is_ankan: true,
                        is_kita: false,
                    })
            }
            JanriEvent::Kakan { actor, pai, .. }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                parse_known_tile(pai)
                    .ok()
                    .map(|(tile, is_aka)| DecisionPhase::Claim {
                        discarder: *actor,
                        tile,
                        is_aka,
                        is_kakan: true,
                        is_ankan: false,
                        is_kita: false,
                    })
            }
            JanriEvent::Kita { actor, .. }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                Some(DecisionPhase::Claim {
                    discarder: *actor,
                    tile: Tile34(30),
                    is_aka: false,
                    is_kakan: false,
                    is_ankan: false,
                    is_kita: true,
                })
            }
            _ => None,
        };

        if let Some(claim_ph) = restored_claim {
            ks.phase = claim_ph;
        }
        let mask = if passive_only {
            V2LegalMask::NOOP_ONLY
        } else {
            match ev {
                JanriEvent::Chi { actor, .. } | JanriEvent::Pon { actor, .. }
                    if *actor != self.hero_seat =>
                {
                    V2LegalMask::NOOP_ONLY
                }
                _ if restored_claim.is_some() => V2LegalMask::NOOP_ONLY,
                _ => {
                    let m = ks.legal_v2_actions(self.hero_seat);
                    if m.is_empty() {
                        V2LegalMask::NOOP_ONLY
                    } else {
                        m
                    }
                }
            }
        };
        let obs = V2EntityObs::encode(
            ks,
            self.hero_seat,
            self.rank_weights,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        ks.phase = saved_phase;
        self.v2_pending_frames.push((obs, mask));
    }

    fn flush_all_v2_passive(&mut self) {
        if self.engine.generation != ModelGeneration::V2 || self.v2_pending_frames.is_empty() {
            self.v2_pending_frames.clear();
            return;
        }
        let pending = std::mem::take(&mut self.v2_pending_frames);
        let engine = Arc::clone(&self.engine.engine);
        let ring = self.v2_ring.get_or_insert_with(|| engine.v2_new_ring());
        for (obs, mask) in &pending {
            let _ = engine.v2_forward_with_ring(ring, obs, None, *mask, self.rank_weights, true);
        }
    }

    fn is_hero_actionable(&self, ks: &KyokuState) -> bool {
        if self.hero_seat >= ks.rules.active_players() as u8 {
            return false;
        }
        let hero_player = &ks.players[self.hero_seat as usize];
        if hero_player.unknown_tiles > 0 {
            return false;
        }
        match ks.phase {
            DecisionPhase::SelfTurn { actor } if actor == self.hero_seat => {
                hero_player.hand.total_tiles() % 3 == 2
            }
            DecisionPhase::ReachDiscard { actor }
            | DecisionPhase::MeldDiscard { actor }
            | DecisionPhase::KanSelect { actor } => actor == self.hero_seat,
            DecisionPhase::Claim { discarder, .. } => {
                discarder != self.hero_seat
                    && ks.claim_responses[self.hero_seat as usize].is_none()
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_batch(
        &mut self,
        events: &[AkagiEvent],
        platform: Platform,
        ruleset_spec: &str,
        gating: InferenceGatingConfig,
        search_cfg: Option<&SearchConfig>,
        top_k_show: usize,
    ) -> Result<BotResponse> {
        if events.is_empty() {
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        }

        let last_idx = events.len() - 1;
        for (i, akagi_ev) in events.iter().enumerate() {
            let is_passive = i < last_idx;
            if let AkagiEvent::StartGame {
                id,
                num_players,
                game_meta,
                ..
            } = akagi_ev
            {
                let np = if *num_players == 3 { 3 } else { 4 };
                let (rname, rules) =
                    resolve_ruleset_for_players(ruleset_spec, np, platform, game_meta.as_ref(), None);
                self.reset_game(*id, np, rname, rules, game_meta.clone());
                continue;
            }
            if let Some(jev) = akagi_to_janri_event(akagi_ev, Some(self.hero_seat)) {
                self.ingest_janri_event(&jev, is_passive)?;
            }
        }

        // Non-decision tail events close or postpone a decision; never emit a move.
        let last = &events[last_idx];
        let waits_for_rinshan = matches!(
            last,
            AkagiEvent::Daiminkan { actor, .. }
                | AkagiEvent::Ankan { actor, .. }
                | AkagiEvent::Kakan { actor, .. }
                | AkagiEvent::Kita { actor, .. }
                if *actor == self.hero_seat
        );
        let non_decision_tail = matches!(
            last,
            AkagiEvent::StartGame { .. }
                | AkagiEvent::StartKyoku { .. }
                | AkagiEvent::ReachAccepted { .. }
                | AkagiEvent::Dora { .. }
                | AkagiEvent::Hora { .. }
                | AkagiEvent::Ryukyoku { .. }
                | AkagiEvent::EndKyoku
                | AkagiEvent::EndGame { .. }
                | AkagiEvent::None
        ) || waits_for_rinshan;

        if non_decision_tail {
            self.flush_all_v2_passive();
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        }

        match self.engine.generation {
            ModelGeneration::V1 => self.decide_v1(gating, search_cfg, top_k_show),
            ModelGeneration::V2 => self.decide_v2(gating, search_cfg, top_k_show),
        }
    }

    fn decide_v1(
        &mut self,
        gating: InferenceGatingConfig,
        search_cfg: Option<&SearchConfig>,
        top_k_show: usize,
    ) -> Result<BotResponse> {
        let Some(ks) = self.kyoku.as_ref() else {
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        };
        if !self.is_hero_actionable(ks) {
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        }

        let legal = ks.legal_actions(self.hero_seat);
        if legal.is_empty()
            || (matches!(ks.phase, DecisionPhase::Claim { .. })
                && legal.count() == 1
                && legal.contains(Action::PASS))
        {
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        }

        let engine = &self.engine.engine;
        let pub_obs = PublicObs::encode(ks, self.hero_seat);
        let started = Instant::now();
        let (chosen, base_out, search_cands, search_meta) = if let Some(scfg) = search_cfg {
            let res = PosteriorSearchEngine::search_or_greedy(
                engine,
                ks,
                self.hero_seat,
                self.rank_weights,
                gating,
                scfg,
            );
            let greedy = res.base_output.greedy_action(legal);
            let triggered = res.num_worlds_evaluated > 0;
            let sm = JanriSearchMeta {
                triggered,
                reason: res.trigger_reason.map(|r| format!("{r:?}")),
                worlds: res.num_worlds_evaluated,
                elapsed_ms: started.elapsed().as_millis() as u64,
                overrode_greedy: triggered && res.chosen_action != greedy,
            };
            (res.chosen_action, res.base_output, res.candidates, Some(sm))
        } else {
            let out = engine.forward_single(&pub_obs, None, legal, self.rank_weights, gating);
            let act = out.greedy_action(legal);
            (act, out, Vec::new(), None)
        };

        // Two-step `KanSelect` micro-state resolution when >= 2 self-kan candidates exist.
        let mut resolved_kan_tile: Option<Tile34> = None;
        if chosen == Action::KAN
            && !matches!(ks.phase, DecisionPhase::Claim { .. })
            && ks.kan_candidates_mask(self.hero_seat).count_ones() >= 2
        {
            let mut ks2 = ks.clone();
            if ks2.apply_action(self.hero_seat, Action::KAN) {
                let legal2 = ks2.legal_actions(self.hero_seat);
                if !legal2.is_empty() {
                    let pub2 = PublicObs::encode(&ks2, self.hero_seat);
                    let out2 =
                        engine.forward_single(&pub2, None, legal2, self.rank_weights, gating);
                    resolved_kan_tile = out2.greedy_action(legal2).as_kan_tile();
                }
            }
        }

        // Speculative Riichi declaration discard preview (`Reach { pai: Some(...) }`)
        // without mutating live `ks`, so both manual HUD and AutoPlay know the exact tile.
        let mut reach_discard_pai: Option<String> = None;
        if chosen == Action::REACH && matches!(ks.phase, DecisionPhase::SelfTurn { .. }) {
            let mut ks_reach = ks.clone();
            if ks_reach.apply_action(self.hero_seat, Action::REACH) {
                let legal_rd = ks_reach.legal_actions(self.hero_seat);
                if !legal_rd.is_empty() {
                    let pub_rd = PublicObs::encode(&ks_reach, self.hero_seat);
                    let out_rd =
                        engine.forward_single(&pub_rd, None, legal_rd, self.rank_weights, gating);
                    let rd_act = out_rd.greedy_action(legal_rd);
                    if let JanriEvent::Dahai { pai, .. } =
                        action_to_mjai_response(&ks_reach, self.hero_seat, rd_act, None)
                    {
                        reach_discard_pai = Some(pai);
                    }
                }
            }
        }

        let jev = action_to_mjai_response(ks, self.hero_seat, chosen, resolved_kan_tile);
        let akagi_action = janri_to_akagi_response(jev, reach_discard_pai);

        let ctx = MetaContext {
            weights_name: &self.engine.weights_name,
            backend: &self.engine.actual_backend,
            ruleset: self.ruleset_name,
            rank_weights: self.rank_weights.0,
            hero_seat: self.hero_seat,
            top_k_show,
            search_meta,
        };
        let meta = build_v1_meta(
            ks,
            &pub_obs,
            legal,
            &base_out,
            chosen,
            &akagi_action,
            &search_cands,
            resolved_kan_tile,
            &ctx,
        );

        Ok(BotResponse {
            action: akagi_action,
            meta: Some(meta),
        })
    }

    fn decide_v2(
        &mut self,
        gating: InferenceGatingConfig,
        search_cfg: Option<&SearchConfig>,
        top_k_show: usize,
    ) -> Result<BotResponse> {
        let Some(ks) = self.kyoku.as_ref() else {
            self.v2_pending_frames.clear();
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        };

        // Direct step-2 response if a caller explicitly fed a bare `Reach` after atomic Riichi.
        if ks.phase
            == (DecisionPhase::ReachDiscard {
                actor: self.hero_seat,
            })
        {
            if let Some(dahai_ev) = self.v2_pending_riichi_dahai.take() {
                return Ok(BotResponse {
                    action: janri_to_akagi_response(dahai_ev, None),
                    meta: None,
                });
            }
        }

        let pending = std::mem::take(&mut self.v2_pending_frames);
        let actionable = self.is_hero_actionable(ks);
        let engine = Arc::clone(&self.engine.engine);
        let ring = self.v2_ring.get_or_insert_with(|| engine.v2_new_ring());

        if !actionable {
            for (obs, mask) in &pending {
                let _ =
                    engine.v2_forward_with_ring(ring, obs, None, *mask, self.rank_weights, true);
            }
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        }

        // Flush all strictly-preceding passive frames before Hero's active decision frame.
        let prior_count = pending.len().saturating_sub(1);
        for (obs, mask) in pending.iter().take(prior_count) {
            let _ = engine.v2_forward_with_ring(ring, obs, None, *mask, self.rank_weights, true);
        }

        let legal = ks.legal_v2_actions(self.hero_seat);
        let trivial_claim_pass = matches!(ks.phase, DecisionPhase::Claim { .. })
            && legal.count() == 1
            && legal.contains(V2Action::PASS);
        if legal.is_empty() || legal == V2LegalMask::NOOP_ONLY || trivial_claim_pass {
            if let Some((last_obs, last_mask)) = pending.last() {
                let _ = engine.v2_forward_with_ring(
                    ring,
                    last_obs,
                    None,
                    *last_mask,
                    self.rank_weights,
                    true,
                );
            }
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        }

        let started = Instant::now();
        let (chosen, base_out, search_cands, search_meta) = if let Some(scfg) = search_cfg {
            let res = PosteriorSearchEngine::search_v2_with_ring(
                &engine,
                ring,
                ks,
                self.hero_seat,
                legal,
                false,
                self.rank_weights,
                V2_DEFAULT_EVAL_ALPHA,
                scfg,
            );
            let greedy = select_v2_greedy_with_gating(ks, self.hero_seat, legal, &res.base_output, gating);
            let triggered = res.num_worlds_evaluated > 0;
            let sm = JanriSearchMeta {
                triggered,
                reason: res.trigger_reason.map(|r| format!("{r:?}")),
                worlds: res.num_worlds_evaluated,
                elapsed_ms: started.elapsed().as_millis() as u64,
                overrode_greedy: triggered && res.chosen_action != greedy,
            };
            let picked = if triggered { res.chosen_action } else { greedy };
            (picked, res.base_output, res.candidates, Some(sm))
        } else {
            let root_obs = pending.last().map(|(o, _)| *o).unwrap_or_else(|| {
                V2EntityObs::encode(
                    ks,
                    self.hero_seat,
                    self.rank_weights,
                    V2_DEFAULT_EVAL_ALPHA,
                    false,
                )
            });
            let out =
                engine.v2_forward_with_ring(ring, &root_obs, None, legal, self.rank_weights, true);
            let act = select_v2_greedy_with_gating(ks, self.hero_seat, legal, &out, gating);
            (act, Box::new(out), Vec::new(), None)
        };

        let mut akagi_action =
            janri_to_akagi_response(v2_action_to_mjai_response(ks, self.hero_seat, chosen, true), None);

        if let Some(V2DecodedAction::Tile { family, .. }) = chosen.decode() {
            if family.is_riichi_discard() {
                let followup = v2_action_to_mjai_response(ks, self.hero_seat, chosen, false);
                let pai = match &followup {
                    JanriEvent::Dahai { pai, .. } => Some(pai.clone()),
                    _ => None,
                };
                self.v2_pending_riichi_dahai = Some(followup);
                akagi_action = AkagiEvent::Reach {
                    actor: self.hero_seat,
                    pai,
                };
            }
        }

        let ctx = MetaContext {
            weights_name: &self.engine.weights_name,
            backend: &self.engine.actual_backend,
            ruleset: self.ruleset_name,
            rank_weights: self.rank_weights.0,
            hero_seat: self.hero_seat,
            top_k_show,
            search_meta,
        };
        let meta = build_v2_meta(
            ks,
            legal,
            &base_out,
            chosen,
            &akagi_action,
            &search_cands,
            &ctx,
        );

        Ok(BotResponse {
            action: akagi_action,
            meta: Some(meta),
        })
    }
}

fn select_v2_greedy_with_gating(
    ks: &KyokuState,
    hero_seat: u8,
    legal: V2LegalMask,
    out: &janri_nn::V2InferenceOutput,
    gating: InferenceGatingConfig,
) -> V2Action {
    if gating.deal_in_risk_penalty <= 0.0 && !gating.enable_all_last_minogashi_gate {
        return out.greedy_action(legal);
    }
    let p_cnt = ks.rules.active_players();
    let p_u8 = p_cnt as u8;
    let round_num = ks.round_wind * p_u8 + ks.kyoku_idx;
    let is_all_last = round_num >= ks.rules.base_rounds.saturating_sub(1);
    let (cur_ranks, _) = ks.rules.settle_final_game(ks.scores, ks.kyotaku);
    let is_last_place = (hero_seat as usize) < p_cnt && cur_ranks[hero_seat as usize] == p_u8 - 1;
    let active_opps = p_cnt.saturating_sub(1).min(3);

    let mut best_act = legal.first_action().unwrap_or(V2Action::NOOP);
    let mut best_score = f32::NEG_INFINITY;
    for act in legal.iter() {
        let mut score = out.masked_log_probs[act.index()];
        if let Some(V2DecodedAction::Tile { tile, family }) = act.decode() {
            if family.is_discard_or_riichi() && gating.deal_in_risk_penalty > 0.0 {
                let mut p_safe = 1.0f32;
                for opp_d in out.opp_danger_probs.iter().take(active_opps) {
                    p_safe *= 1.0 - opp_d[tile.index()].clamp(0.0, 1.0);
                }
                let risk = (1.0 - p_safe).clamp(0.0, 1.0);
                score -= gating.deal_in_risk_penalty * risk;
            } else if family == V2TileFamily::Ron
                && gating.enable_all_last_minogashi_gate
                && is_all_last
                && is_last_place
                && legal.contains(V2Action::PASS)
            {
                let mut sim = ks.clone();
                if sim.apply_action(hero_seat, Action::HORA) {
                    if let Some(janri_core::KyokuOutcome::Hora { ref wins, .. }) = sim.outcome {
                        let mut post_scores = ks.scores;
                        for &(_, _, _, deltas) in wins {
                            for s in 0..p_cnt {
                                post_scores[s] += deltas[s];
                            }
                        }
                        let (post_ranks, _) = ks.rules.settle_final_game(post_scores, 0);
                        if post_ranks[hero_seat as usize] == p_u8 - 1 {
                            score -= 100.0;
                        }
                    }
                }
            }
        }
        if score > best_score {
            best_score = score;
            best_act = act;
        }
    }
    best_act
}

#[async_trait]
impl BotRunner for JanriBot {
    async fn react(&mut self, events: &[AkagiEvent]) -> Result<BotResponse> {
        if self.num_players != 4 && self.num_players != 3 {
            return Ok(BotResponse {
                action: AkagiEvent::None,
                meta: None,
            });
        }
        let (janri_cfg, platform) = {
            let cfg = self.config.read().await;
            (cfg.bot.janri.clone(), cfg.platform.kind)
        };
        if let Ok(fresh) =
            get_or_load_engine_for_players(&janri_cfg, self.num_players, Some(&self.notify_tx))
                .await
        {
            let mut guard = self.state.lock().expect("janri live state lock poisoned");
            guard.maybe_swap_engine(fresh);
            guard.update_ruleset(&janri_cfg.ruleset, platform);
        }

        let search_cfg = build_search_config(&janri_cfg);
        let gating = InferenceGatingConfig {
            deal_in_risk_penalty: janri_cfg.deal_in_penalty.max(0.0),
            enable_all_last_minogashi_gate: janri_cfg.minogashi_gate,
        };
        let top_k_show = janri_cfg.effective_top_k_show();
        let ruleset_spec = janri_cfg.ruleset.clone();
        let events_owned = events.to_vec();
        let state = Arc::clone(&self.state);

        tokio::task::spawn_blocking(move || {
            let mut guard = state.lock().expect("janri live state lock poisoned");
            guard.process_batch(
                &events_owned,
                platform,
                &ruleset_spec,
                gating,
                search_cfg.as_ref(),
                top_k_show,
            )
        })
        .await
        .context("janri inference task panicked")?
    }

    async fn reset(&mut self) -> Result<()> {
        let (janri_cfg, platform) = {
            let cfg = self.config.read().await;
            (cfg.bot.janri.clone(), cfg.platform.kind)
        };
        let (rname, rules) =
            resolve_ruleset_for_players(&janri_cfg.ruleset, self.num_players, platform, None, None);
        let mut guard = self.state.lock().expect("janri live state lock poisoned");
        guard.reset_game(Some(self.seat), self.num_players, rname, rules, None);
        Ok(())
    }
}
