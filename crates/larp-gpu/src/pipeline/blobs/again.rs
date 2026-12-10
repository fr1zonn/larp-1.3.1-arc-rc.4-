//! Compiled pipelines asked of the driver again, and kept when it has compiled them better.
//!
//! Intel's driver compiles a pipeline twice. What `Create*PipelineState` returns is a first
//! compile; D3D12's background threads (`D3D Background Thread 0..5`, idle priority) compile
//! the pipelines in use once more and put the result in their place. Measured on an Arc B580
//! (driver 32.0.101.9175), by GPU time per call: the hair strands then take 0.26 of the time,
//! the ped skinning and the f16 matrix products 0.41. It took five cores from 6 to 25 minutes
//! in the world, and the next run began with the first compiles again, as [`super::pipeline`]
//! keeps a pipeline's blob once, when it is made.
//!
//! Here each pipeline in use is asked for its blob again by a sweep, and an entry whose blob
//! changed is replaced. `LARP_PIPELINE_BLOBS_AGAIN=0|1` decides; unset, on an Intel card under
//! Windows only.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12PipelineState;

/// The time between the end of a sweep and the next.
const PAUSE: Duration = Duration::from_secs(60);

/// A pipeline in use and the hash of the blob kept for it.
struct Watched {
    pso: ID3D12PipelineState,
    label: String,
    kept: [u8; 16],
}

static WATCHED: Mutex<Option<HashMap<String, Watched>>> = Mutex::new(None);
static INTEL: AtomicBool = AtomicBool::new(false);

/// Told once when the device is made: whether it is an Intel card.
pub(crate) fn set_intel(intel: bool) {
    INTEL.store(intel, Relaxed);
}

fn on() -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    ASKED
        .get_or_init(|| match std::env::var("LARP_PIPELINE_BLOBS_AGAIN").ok().as_deref().map(str::trim) {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        })
        .unwrap_or_else(|| INTEL.load(Relaxed) && !crate::host::on_wine())
}

pub(super) fn hash(blob: &[u8]) -> [u8; 16] {
    blake3::hash(blob).as_bytes()[..16].try_into().unwrap_or_default()
}

/// The pipeline `name` was made for use: its blob is asked for again from now on.
pub(super) fn watch(name: &str, label: String, pso: &ID3D12PipelineState) {
    if !on() || super::store().is_none_or(|store| store.entries.is_none()) {
        return;
    }
    let Ok(blob) = super::cached_blob(pso) else { return };
    let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    watched
        .get_or_insert_default()
        .insert(name.to_owned(), Watched { pso: pso.clone(), label, kept: hash(&blob) });
    drop(watched);
    static SWEEPER: OnceLock<()> = OnceLock::new();
    SWEEPER.get_or_init(|| {
        let spawned = std::thread::Builder::new().name("larp-pipeline-again".into()).spawn(|| {
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            }
            loop {
                std::thread::sleep(PAUSE);
                sweep();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "pipeline blobs: no thread to ask for them again");
        }
    });
}

/// Asks each pipeline in use for its blob and replaces the entries of those that changed.
fn sweep() {
    let Some(store) = super::store() else { return };
    let began = Instant::now();
    let all: Vec<(String, ID3D12PipelineState, [u8; 16])> = {
        let watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        watched.iter().flatten().map(|(name, w)| (name.clone(), w.pso.clone(), w.kept)).collect()
    };
    let (mut changed, mut bytes) = (0u32, 0usize);
    for (name, pso, kept) in &all {
        let Ok(blob) = super::cached_blob(pso) else { continue };
        bytes += blob.len();
        let now = hash(&blob);
        if blob.is_empty() || now == *kept {
            continue;
        }
        changed += 1;
        let label = {
            let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
            watched.as_mut().and_then(|w| w.get_mut(name)).map(|w| {
                w.kept = now;
                w.label.clone()
            })
        };
        tracing::debug!(
            name,
            pipeline = label.unwrap_or_default(),
            bytes = blob.len(),
            "pipeline blobs: the driver compiled a pipeline again, its entry is replaced"
        );
        super::keep(store, name, blob, true);
    }
    tracing::info!(
        pipelines = all.len(),
        changed,
        mb = bytes >> 20,
        ms = began.elapsed().as_millis() as u64,
        "pipeline blobs: the pipelines in use asked again for what the driver compiled"
    );
}
