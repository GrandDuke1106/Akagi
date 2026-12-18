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

static ENGINE_CACHE: OnceLock<Mutex<Option<CachedEntry>>> = OnceLock::new();

fn cache_lock() -> &'static Mutex<Option<CachedEntry>> {
    ENGINE_CACHE.get_or_init(|| Mutex::new(None))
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
    pub d_model: Option<usize>,
    pub num_layers: Option<usize>,
    pub active_backend: Option<String>,
    pub fallback_reason: Option<String>,
    pub error: Option<String>,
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
                let reason = "Binary built without janri-libtorch feature; using Pure-CPU".to_string();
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
                let reason = "Binary built without janri-libtorch feature; using Pure-CPU".to_string();
                (
                    InferenceEngine::new_pure_cpu(weights),
                    "pure-cpu (fallback)".to_string(),
                    Some(reason),
                )
            }
        }
    }
}

/// Synchronously fetch or hot-reload the cached Janri engine.
pub fn get_or_load_engine_blocking(cfg: &JanriConfig) -> Result<LoadedJanriEngine> {
    let resolved = cfg.resolve_weights_path();
    if resolved.as_os_str().is_empty() {
        bail!("Janri weights_path is empty — select a .safetensors checkpoint in Bots settings");
    }
    let (canonical_path, file_len, mtime) = file_fingerprint(&resolved)?;
    let key = CacheKey {
        canonical_path: canonical_path.clone(),
        file_len,
        mtime,
        requested_backend: cfg.backend,
        cuda_device: cfg.cuda_device,
    };

    {
        let guard = cache_lock().lock().expect("janri cache lock poisoned");
        if let Some(entry) = guard.as_ref() {
            if entry.key == key {
                return Ok(entry.loaded.clone());
            }
        }
    }

    let weights = JanriWeights::load_safetensors(&canonical_path)
        .with_context(|| format!("failed to load Janri weights from {}", canonical_path.display()))?;
    let model_cfg = weights.config.clone();
    let generation = model_cfg.generation;
    let d_model = model_cfg.d_model;
    let num_layers = model_cfg.num_layers;

    let (engine, actual_backend, fallback_reason) =
        instantiate_engine(weights, cfg.backend, cfg.cuda_device);
    let weights_name = canonical_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("janri.safetensors")
        .to_string();

    info!(
        weights = %canonical_path.display(),
        generation = generation.as_str(),
        d_model,
        num_layers,
        backend = %actual_backend,
        "loaded Janri inference engine"
    );

    let loaded = LoadedJanriEngine {
        engine: Arc::new(engine),
        generation,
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
    *guard = Some(CachedEntry {
        key,
        loaded: loaded.clone(),
    });
    Ok(loaded)
}

/// Async wrapper around [`get_or_load_engine_blocking`] running on Tokio's
/// blocking thread pool so weight loading / CUDA init never stalls capture.
pub async fn get_or_load_engine(
    cfg: &JanriConfig,
    notify_tx: Option<&NotifyBus>,
) -> Result<LoadedJanriEngine> {
    let cfg_owned = cfg.clone();
    let loaded = tokio::task::spawn_blocking(move || get_or_load_engine_blocking(&cfg_owned))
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

/// Probe and warm the configured Janri checkpoint for the Bots UI status badge.
pub async fn probe_engine_status(cfg: &JanriConfig) -> JanriEngineStatus {
    let libtorch_compiled = cfg!(feature = "janri-libtorch");
    let resolved = cfg.resolve_weights_path();
    let resolved_str = resolved.to_string_lossy().into_owned();

    if resolved.as_os_str().is_empty() {
        return JanriEngineStatus {
            libtorch_compiled,
            resolved_path: resolved_str,
            file_exists: false,
            file_size_bytes: None,
            mtime_ms: None,
            loaded: false,
            generation: None,
            d_model: None,
            num_layers: None,
            active_backend: None,
            fallback_reason: None,
            error: Some("Weights path is empty".to_string()),
        };
    }

    let meta = match std::fs::metadata(&resolved) {
        Ok(m) if m.is_file() => m,
        _ => {
            return JanriEngineStatus {
                libtorch_compiled,
                resolved_path: resolved_str.clone(),
                file_exists: false,
                file_size_bytes: None,
                mtime_ms: None,
                loaded: false,
                generation: None,
                d_model: None,
                num_layers: None,
                active_backend: None,
                fallback_reason: None,
                error: Some(format!("Weights file not found: {resolved_str}")),
            };
        }
    };

    let file_size_bytes = Some(meta.len());
    let mtime_ms = system_time_to_ms(meta.modified().ok());

    match get_or_load_engine(cfg, None).await {
        Ok(loaded) => JanriEngineStatus {
            libtorch_compiled,
            resolved_path: loaded.weights_path.to_string_lossy().into_owned(),
            file_exists: true,
            file_size_bytes: Some(loaded.file_size_bytes),
            mtime_ms: loaded.mtime_ms,
            loaded: true,
            generation: Some(loaded.generation.as_str().to_string()),
            d_model: Some(loaded.d_model),
            num_layers: Some(loaded.num_layers),
            active_backend: Some(loaded.actual_backend),
            fallback_reason: loaded.fallback_reason,
            error: None,
        },
        Err(e) => JanriEngineStatus {
            libtorch_compiled,
            resolved_path: resolved_str,
            file_exists: true,
            file_size_bytes,
            mtime_ms,
            loaded: false,
            generation: None,
            d_model: None,
            num_layers: None,
            active_backend: None,
            fallback_reason: None,
            error: Some(format!("{e:#}")),
        },
    }
}
