//! Process-wide cached [`janri_nn::InferenceEngine`] with automatic `.safetensors`
//! `mtime`/size hot-reloading and graceful CUDA → Pure-CPU fallback.

use crate::config::{JanriBackend, JanriConfig};
use crate::event_bus::NotifyBus;
use crate::schema::Notification;
use anyhow::{bail, Context, Result};
use janri_nn::{InferenceEngine, JanriWeights, ModelGeneration};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::info;
#[cfg(feature = "janri-libtorch")]
use tracing::warn;

/// Key uniquely identifying a loaded engine instance in the process cache.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheKey {
    canonical_path: PathBuf,
    file_len: u64,
    mtime: Option<SystemTime>,
    requested_backend: JanriBackend,
    cuda_device: usize,
}

/// Shared handle to a loaded Janri inference engine plus its metadata.
#[derive(Clone)]
pub struct LoadedJanriEngine {
    pub engine: Arc<InferenceEngine>,
    pub generation: ModelGeneration,
    pub v2_arch_version: u32,
    pub num_players: u8,
    pub d_model: usize,
    pub num_layers: usize,
    pub weights_path: PathBuf,
    pub weights_name: String,
    pub actual_backend: String,
    pub fallback_reason: Option<String>,
    pub file_size_bytes: u64,
    pub mtime_ms: Option<i64>,
}

struct CachedEntry {
    key: CacheKey,
    loaded: LoadedJanriEngine,
}

/// Up to 2 live checkpoints kept resident simultaneously so alternating 4P and
/// 3P Sanma sessions (or probing both slots in Settings) never evict each other.
const MAX_CACHED_ENGINES: usize = 2;

static ENGINE_CACHE: OnceLock<Mutex<Vec<CachedEntry>>> = OnceLock::new();

fn cache_lock() -> &'static Mutex<Vec<CachedEntry>> {
    ENGINE_CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(MAX_CACHED_ENGINES)))
}

/// IPC status snapshot returned by `janri_engine_status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JanriEngineStatus {
    pub libtorch_compiled: bool,
    pub resolved_path: String,
    pub file_exists: bool,
    pub file_size_bytes: Option<u64>,
    pub mtime_ms: Option<i64>,
    pub loaded: bool,
    pub generation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_arch_version: Option<u32>,
    pub model_num_players: Option<u8>,
    pub d_model: Option<usize>,
    pub num_layers: Option<usize>,
    pub active_backend: Option<String>,
    pub fallback_reason: Option<String>,
    pub error: Option<String>,
    /// Optional 3-player Sanma dedicated checkpoint status when `weights_path_3p` is set.
    pub configured_3p: bool,
    pub resolved_path_3p: String,
    pub loaded_3p: bool,
    pub generation_3p: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2_arch_version_3p: Option<u32>,
    pub model_num_players_3p: Option<u8>,
    pub d_model_3p: Option<usize>,
    pub num_layers_3p: Option<usize>,
    pub file_size_bytes_3p: Option<u64>,
    pub error_3p: Option<String>,
}

#[derive(Default)]
struct SanmaSlotStatus {
    configured: bool,
    resolved_path: String,
    loaded: bool,
    generation: Option<String>,
    v2_arch_version: Option<u32>,
    model_num_players: Option<u8>,
    d_model: Option<usize>,
    num_layers: Option<usize>,
    file_size_bytes: Option<u64>,
    error: Option<String>,
}

impl JanriEngineStatus {
    fn unloaded(
        libtorch_compiled: bool,
        resolved_path: String,
        file_exists: bool,
        file_size_bytes: Option<u64>,
        mtime_ms: Option<i64>,
        error: String,
        s3: SanmaSlotStatus,
    ) -> Self {
        Self {
            libtorch_compiled,
            resolved_path,
            file_exists,
            file_size_bytes,
            mtime_ms,
            loaded: false,
            generation: None,
            v2_arch_version: None,
            model_num_players: None,
            d_model: None,
            num_layers: None,
            active_backend: None,
            fallback_reason: None,
            error: Some(error),
            configured_3p: s3.configured,
            resolved_path_3p: s3.resolved_path,
            loaded_3p: s3.loaded,
            generation_3p: s3.generation,
            v2_arch_version_3p: s3.v2_arch_version,
            model_num_players_3p: s3.model_num_players,
            d_model_3p: s3.d_model,
            num_layers_3p: s3.num_layers,
            file_size_bytes_3p: s3.file_size_bytes,
            error_3p: s3.error,
        }
    }
}

fn system_time_to_ms(t: Option<SystemTime>) -> Option<i64> {
    t.and_then(|st| st.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
}

fn file_fingerprint(path: &Path) -> Result<(PathBuf, u64, Option<SystemTime>)> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("Janri weights file not found: {}", path.display()))?;
    if !meta.is_file() {
        bail!("Janri weights path is not a file: {}", path.display());
    }
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok((canonical, meta.len(), meta.modified().ok()))
}

fn instantiate_engine(
    weights: JanriWeights,
    backend: JanriBackend,
    cuda_device: usize,
) -> (InferenceEngine, String, Option<String>) {
    match backend {
        JanriBackend::PureCpu => (
            InferenceEngine::new_pure_cpu(weights),
            "pure-cpu".to_string(),
            None,
        ),
        JanriBackend::TorchCpu => {
            #[cfg(feature = "janri-libtorch")]
            {
                match InferenceEngine::from_weights_on_device(weights.clone(), false, 0, false) {
                    Ok(eng) => (eng, "torch-cpu".to_string(), None),
                    Err(e) => {
                        let reason = format!("LibTorch CPU init failed ({e:#}); using Pure-CPU");
                        warn!("{reason}");
                        (
                            InferenceEngine::new_pure_cpu(weights),
                            "pure-cpu (fallback)".to_string(),
                            Some(reason),
                        )
                    }
                }
            }
            #[cfg(not(feature = "janri-libtorch"))]
            {
                let reason =
                    "Binary built without janri-libtorch feature; using Pure-CPU".to_string();
                (
                    InferenceEngine::new_pure_cpu(weights),
                    "pure-cpu (fallback)".to_string(),
                    Some(reason),
                )
            }
        }
        JanriBackend::CudaFp32 | JanriBackend::CudaBf16 => {
            let use_bf16 = backend == JanriBackend::CudaBf16;
            #[cfg(feature = "janri-libtorch")]
            {
                match InferenceEngine::from_weights_on_device(
                    weights.clone(),
                    true,
                    cuda_device,
                    use_bf16,
                ) {
                    Ok(eng) => {
                        let label = if use_bf16 {
                            format!("cuda:{cuda_device} (bf16)")
                        } else {
                            format!("cuda:{cuda_device} (fp32)")
                        };
                        (eng, label, None)
                    }
                    Err(e) => {
                        let reason = format!(
                            "CUDA device {cuda_device} init failed ({e:#}); fell back to Pure-CPU"
                        );
                        warn!("{reason}");
                        (
                            InferenceEngine::new_pure_cpu(weights),
                            "pure-cpu (fallback)".to_string(),
                            Some(reason),
                        )
                    }
                }
            }
            #[cfg(not(feature = "janri-libtorch"))]
            {
                let _ = (cuda_device, use_bf16);
                let reason =
                    "Binary built without janri-libtorch feature; using Pure-CPU".to_string();
                (
                    InferenceEngine::new_pure_cpu(weights),
                    "pure-cpu (fallback)".to_string(),
                    Some(reason),
                )
            }
        }
    }
}

fn validate_loaded_for_players(loaded: &LoadedJanriEngine, expected_players: u8) -> Result<()> {
    if expected_players == 3 {
        if loaded.generation == ModelGeneration::V1 {
            bail!(
                "3-player Sanma requires a Janri v2-Apex FTT checkpoint, but '{}' is Janri v1 (4P-only). Configure a 3P v2 .safetensors file in Bots → Janri settings.",
                loaded.weights_name
            );
        }
        if loaded.num_players != 3 {
            bail!(
                "3-player Sanma requires a 3P Janri v2-Apex checkpoint (num_players=3), but '{}' was trained for {}P. Configure 3P Weights File in Bots → Janri settings.",
                loaded.weights_name,
                loaded.num_players
            );
        }
    } else if expected_players == 4 && loaded.num_players == 3 {
        bail!(
            "4-player match requires a 4P Janri checkpoint (num_players=4), but '{}' is a 3P Sanma checkpoint.",
            loaded.weights_name
        );
    }
    Ok(())
}

fn load_engine_from_resolved_path(
    resolved: &Path,
    backend: JanriBackend,
    cuda_device: usize,
) -> Result<LoadedJanriEngine> {
    if resolved.as_os_str().is_empty() {
        bail!("Janri weights_path is empty — select a .safetensors checkpoint in Bots settings");
    }
    let (canonical_path, file_len, mtime) = file_fingerprint(resolved)?;
    let key = CacheKey {
        canonical_path: canonical_path.clone(),
        file_len,
        mtime,
        requested_backend: backend,
        cuda_device,
    };

    {
        let mut guard = cache_lock().lock().expect("janri cache lock poisoned");
        if let Some(pos) = guard.iter().position(|e| e.key == key) {
            let entry = guard.remove(pos);
            let loaded = entry.loaded.clone();
            guard.push(entry);
            return Ok(loaded);
        }
    }

    let weights = JanriWeights::load_safetensors(&canonical_path).with_context(|| {
        format!(
            "failed to load Janri weights from {}",
            canonical_path.display()
        )
    })?;
    let model_cfg = weights.config.clone();
    let generation = model_cfg.generation;
    let v2_arch_version = model_cfg.v2_arch_version;
    let model_num_players = model_cfg.num_players;
    let d_model = model_cfg.d_model;
    let num_layers = model_cfg.num_layers;

    let (engine, actual_backend, fallback_reason) =
        instantiate_engine(weights, backend, cuda_device);
    let weights_name = canonical_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("janri.safetensors")
        .to_string();

    info!(
        weights = %canonical_path.display(),
        generation = generation.as_str(),
        v2_arch_version,
        num_players = model_num_players,
        d_model,
        num_layers,
        backend = %actual_backend,
        "loaded Janri inference engine"
    );

    let loaded = LoadedJanriEngine {
        engine: Arc::new(engine),
        generation,
        v2_arch_version,
        num_players: model_num_players,
        d_model,
        num_layers,
        weights_path: canonical_path,
        weights_name,
        actual_backend,
        fallback_reason,
        file_size_bytes: file_len,
        mtime_ms: system_time_to_ms(mtime),
    };

    let mut guard = cache_lock().lock().expect("janri cache lock poisoned");
    guard.retain(|e| e.loaded.weights_path != loaded.weights_path);
    if guard.len() >= MAX_CACHED_ENGINES {
        guard.remove(0);
    }
    guard.push(CachedEntry {
        key,
        loaded: loaded.clone(),
    });
    Ok(loaded)
}

/// Synchronously fetch or hot-reload the cached 4-player Janri engine.
pub fn get_or_load_engine_blocking(cfg: &JanriConfig) -> Result<LoadedJanriEngine> {
    get_or_load_engine_for_players_blocking(cfg, 4)
}

/// Synchronously fetch or hot-reload the cached Janri engine for `num_players` (`4` or `3`),
/// validating that the loaded checkpoint matches the requested player count.
pub fn get_or_load_engine_for_players_blocking(
    cfg: &JanriConfig,
    num_players: u8,
) -> Result<LoadedJanriEngine> {
    let resolved = cfg.resolve_weights_path_for(num_players);
    let loaded = load_engine_from_resolved_path(&resolved, cfg.backend, cfg.cuda_device)?;
    validate_loaded_for_players(&loaded, num_players)?;
    Ok(loaded)
}

/// Async wrapper around [`get_or_load_engine_blocking`] (4-player slot).
pub async fn get_or_load_engine(
    cfg: &JanriConfig,
    notify_tx: Option<&NotifyBus>,
) -> Result<LoadedJanriEngine> {
    get_or_load_engine_for_players(cfg, 4, notify_tx).await
}

/// Async wrapper around [`get_or_load_engine_for_players_blocking`] running on
/// Tokio's blocking thread pool so weight loading / CUDA init never stalls capture.
pub async fn get_or_load_engine_for_players(
    cfg: &JanriConfig,
    num_players: u8,
    notify_tx: Option<&NotifyBus>,
) -> Result<LoadedJanriEngine> {
    let cfg_owned = cfg.clone();
    let loaded = tokio::task::spawn_blocking(move || {
        get_or_load_engine_for_players_blocking(&cfg_owned, num_players)
    })
    .await
    .context("janri engine load task panicked")??;
    if let (Some(tx), Some(reason)) = (notify_tx, &loaded.fallback_reason) {
        let _ = tx.send(
            Notification::warn("Janri backend fallback")
                .body(reason.clone())
                .id("janri-backend-fallback"),
        );
    }
    Ok(loaded)
}

async fn probe_sanma_slot(cfg: &JanriConfig) -> SanmaSlotStatus {
    let configured = !cfg.weights_path_3p.trim().is_empty();
    if !configured {
        return SanmaSlotStatus::default();
    }
    let resolved = cfg.resolve_weights_path_for(3);
    let resolved_path = resolved.to_string_lossy().into_owned();
    let mut s3 = SanmaSlotStatus {
        configured: true,
        resolved_path: resolved_path.clone(),
        ..SanmaSlotStatus::default()
    };
    match std::fs::metadata(&resolved) {
        Ok(m) if m.is_file() => {
            s3.file_size_bytes = Some(m.len());
            let cfg_3p = cfg.clone();
            match tokio::task::spawn_blocking(move || {
                get_or_load_engine_for_players_blocking(&cfg_3p, 3)
            })
            .await
            {
                Ok(Ok(l3)) => {
                    s3.loaded = true;
                    s3.generation = Some(l3.generation.as_str().to_string());
                    s3.v2_arch_version =
                        (l3.generation == ModelGeneration::V2).then_some(l3.v2_arch_version);
                    s3.model_num_players = Some(l3.num_players);
                    s3.d_model = Some(l3.d_model);
                    s3.num_layers = Some(l3.num_layers);
                    s3.file_size_bytes = Some(l3.file_size_bytes);
                }
                Ok(Err(e)) => s3.error = Some(format!("{e:#}")),
                Err(e) => s3.error = Some(format!("3p probe panicked: {e}")),
            }
        }
        _ => {
            s3.error = Some(format!("3P weights file not found: {resolved_path}"));
        }
    }
    s3
}

/// Probe and warm the configured Janri checkpoint(s) for the Bots UI status badge.
pub async fn probe_engine_status(cfg: &JanriConfig) -> JanriEngineStatus {
    let libtorch_compiled = cfg!(feature = "janri-libtorch");
    let resolved = cfg.resolve_weights_path();
    let resolved_str = resolved.to_string_lossy().into_owned();
    let s3 = probe_sanma_slot(cfg).await;

    if resolved.as_os_str().is_empty() {
        return JanriEngineStatus::unloaded(
            libtorch_compiled,
            resolved_str,
            false,
            None,
            None,
            "Weights path is empty".to_string(),
            s3,
        );
    }

    let meta = match std::fs::metadata(&resolved) {
        Ok(m) if m.is_file() => m,
        _ => {
            return JanriEngineStatus::unloaded(
                libtorch_compiled,
                resolved_str.clone(),
                false,
                None,
                None,
                format!("Weights file not found: {resolved_str}"),
                s3,
            );
        }
    };

    let file_size_bytes = Some(meta.len());
    let mtime_ms = system_time_to_ms(meta.modified().ok());
    let cfg_main = cfg.clone();
    let probe_res = tokio::task::spawn_blocking(move || {
        let path = cfg_main.resolve_weights_path();
        load_engine_from_resolved_path(&path, cfg_main.backend, cfg_main.cuda_device)
    })
    .await;

    match probe_res {
        Ok(Ok(loaded)) => JanriEngineStatus {
            libtorch_compiled,
            resolved_path: loaded.weights_path.to_string_lossy().into_owned(),
            file_exists: true,
            file_size_bytes: Some(loaded.file_size_bytes),
            mtime_ms: loaded.mtime_ms,
            loaded: true,
            generation: Some(loaded.generation.as_str().to_string()),
            v2_arch_version: (loaded.generation == ModelGeneration::V2)
                .then_some(loaded.v2_arch_version),
            model_num_players: Some(loaded.num_players),
            d_model: Some(loaded.d_model),
            num_layers: Some(loaded.num_layers),
            active_backend: Some(loaded.actual_backend),
            fallback_reason: loaded.fallback_reason,
            error: None,
            configured_3p: s3.configured,
            resolved_path_3p: s3.resolved_path,
            loaded_3p: s3.loaded,
            generation_3p: s3.generation,
            v2_arch_version_3p: s3.v2_arch_version,
            model_num_players_3p: s3.model_num_players,
            d_model_3p: s3.d_model,
            num_layers_3p: s3.num_layers,
            file_size_bytes_3p: s3.file_size_bytes,
            error_3p: s3.error,
        },
        Ok(Err(e)) => JanriEngineStatus::unloaded(
            libtorch_compiled,
            resolved_str,
            true,
            file_size_bytes,
            mtime_ms,
            format!("{e:#}"),
            s3,
        ),
        Err(e) => JanriEngineStatus::unloaded(
            libtorch_compiled,
            resolved_str,
            true,
            file_size_bytes,
            mtime_ms,
            format!("probe panicked: {e}"),
            s3,
        ),
    }
}
