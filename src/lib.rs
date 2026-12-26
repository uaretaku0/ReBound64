//! ReBound64: real-time software path tracing engine built on `wgpu`.
//!
//! Core components:
//! - [`SceneBuilder`] / [`Tree64Data`] — sparse 5-level 64-Tree with local plane cells.
//! - [`TracerEngine`] — wavefront path tracer with ray binning, decoupled shadow rays,
//!   world-space radiance cache, ReSTIR GI, and SVGF denoising.
//! - [`Camera`] — right-handed orbit camera with previous-frame reprojection matrix.
//! - [`RenderConfig`] — per-frame pipeline toggles and bounce budget.
//! - [`LightState`] / [`LightPreset`] — dynamic area light and color presets.
//! - [`FrameStats`] — GPU pass timings, ray counts, and cache hit rate.

pub mod builder_64tree;
pub mod camera;
pub mod gpu_types;
pub mod renderer;
pub mod scene;

pub use builder_64tree::{SceneBuilder, Tree64Data, build_tree64};
pub use camera::OrbitCamera;
pub use gpu_types::{CACHE_ACCUM_BYTES, CACHE_CAPACITY, CACHE_META_BYTES, CACHE_RAD_BYTES, MAX_BOUNCES};
pub use renderer::{
    FrameConfig, FrameStats, GpuPassTimings, HardwareInfo, LightPreset, LightState, RenderConfig,
    Renderer, TracerEngine,
};
pub use scene::{LIGHT_CENTER, LIGHT_EMISSION, LIGHT_HALF_EXTENTS, LIGHT_INTENSITY};

pub type Camera = OrbitCamera;
