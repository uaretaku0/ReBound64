use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::builder_64tree::Tree64Data;
use crate::camera::OrbitCamera;
use crate::gpu_types::{
    AtrousUniforms, BIN_COUNT, BounceUniforms, CACHE_ACCUM_BYTES, CACHE_CAPACITY,
    CACHE_META_BYTES, CACHE_RAD_BYTES, COUNTER_CACHE_HITS, COUNTER_CACHE_QUERIES,
    COUNTER_LIVE_BASE, COUNTER_SHADOW_BASE, COUNTERS_U32_COUNT, FLAG_BINNING_ENABLED,
    FLAG_CACHE_ENABLED, FLAG_RESTIR_ENABLED, FLAG_RT_MODE, FLAG_SVGF_ENABLED, FrameUniforms,
    HitRecord, INDIRECT_SLOT_COUNT, MAX_TOTAL_BOUNCES, RayGeo, RayState, Reservoir, ShadowRay,
    WORLD_SIZE,
};
use crate::scene::{LIGHT_CENTER, LIGHT_EMISSION, LIGHT_HALF_EXTENTS, LIGHT_INTENSITY};

const TYPES_WGSL: &str = include_str!("../shaders/types.wgsl");
const CACHE_TYPES_WGSL: &str = include_str!("../shaders/cache_types.wgsl");
const TRAVERSAL_WGSL: &str = include_str!("../shaders/traversal.wgsl");
const COMPACT_SUBGROUP_WGSL: &str = include_str!("../shaders/compact_subgroup.wgsl");
const COMPACT_FALLBACK_WGSL: &str = include_str!("../shaders/compact_fallback.wgsl");

const PREPARE_WGSL: &str = include_str!("../shaders/00_prepare_indirect.wgsl");
const PRIMARY_WGSL: &str = include_str!("../shaders/01_primary.wgsl");
const BINNING_WGSL: &str = include_str!("../shaders/02_binning.wgsl");
const INTERSECT_WGSL: &str = include_str!("../shaders/03_intersect.wgsl");
const INTERSECT_DIAG_WGSL: &str = include_str!("../shaders/03_intersect_diag.wgsl");
const SHADOW_WGSL: &str = include_str!("../shaders/03b_shadow_anyhit.wgsl");
const SHADE_WGSL: &str = include_str!("../shaders/04_shade.wgsl");
const SHADE_MISS_WGSL: &str = include_str!("../shaders/04_shade_miss.wgsl");
const SHADE_DIAG_WGSL: &str = include_str!("../shaders/04_shade_diag.wgsl");
const RCACHE_WGSL: &str = include_str!("../shaders/radiance_cache.wgsl");
const RESTIR_WGSL: &str = include_str!("../shaders/05_restir_gi.wgsl");
const ACCUM_WGSL: &str = include_str!("../shaders/05_accumulate.wgsl");
const SVGF_TEMPORAL_WGSL: &str = include_str!("../shaders/06_svgf_temporal.wgsl");
const SVGF_ATROUS_WGSL: &str = include_str!("../shaders/06_svgf_atrous.wgsl");
const DISPLAY_WGSL: &str = include_str!("../shaders/display.wgsl");

const ATROUS_PASSES: usize = 4;
const ATROUS_STEPS: [u32; ATROUS_PASSES] = [1, 2, 4, 8];

// Timestamp layout (128 x u64 = 1024 bytes):
// [0, 1]   = 01_primary
// [2, 3]   = 05_accumulate / 04_shade_diag
// [4, 5]   = display
// [6, 7]   = 03_intersect_diag
// [8, 9]   = radiance_cache_resolve
// [10, 11] = restir_temporal
// [12, 13] = restir_spatial
// [14, 15] = svgf_temporal
// [16..24] = svgf_atrous 0..3 (2 each)
// Bounce b in 0..6, base = 24 + b * 14 (max 107 < 128).
const TIMESTAMP_COUNT: u32 = 128;
const TS_SLOTS: usize = 3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct DisplayUniforms {
    debug_mode: u32,
    apply_gamma: u32,
    exposure: f32,
    _pad: f32,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LightPreset {
    #[default]
    WarmWhite,
    CoolDaylight,
    NeonSunset,
}

impl LightPreset {
    pub fn from_index(idx: usize) -> Self {
        match idx % 3 {
            1 => Self::CoolDaylight,
            2 => Self::NeonSunset,
            _ => Self::WarmWhite,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::WarmWhite => Self::CoolDaylight,
            Self::CoolDaylight => Self::NeonSunset,
            Self::NeonSunset => Self::WarmWhite,
        }
    }

    pub fn color(self) -> Vec3 {
        match self {
            Self::WarmWhite => LIGHT_EMISSION,
            Self::CoolDaylight => Vec3::new(10.5, 13.0, 16.5),
            Self::NeonSunset => Vec3::new(18.0, 7.2, 12.2),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::WarmWhite => "Warm",
            Self::CoolDaylight => "Daylight",
            Self::NeonSunset => "Sunset",
        }
    }
}

/// Dynamic area-light state uploaded every frame via uniforms (zero scene rebake).
#[derive(Copy, Clone, Debug)]
pub struct LightState {
    pub position: Vec3,
    pub half_extents: Vec3,
    pub direction: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub preset: LightPreset,
    pub animated: bool,
    pub time_sec: f32,
    pub dirty_frames: u32,
}

impl Default for LightState {
    fn default() -> Self {
        Self {
            position: LIGHT_CENTER,
            half_extents: LIGHT_HALF_EXTENTS,
            direction: Vec3::NEG_Y,
            color: LIGHT_EMISSION,
            intensity: LIGHT_INTENSITY,
            preset: LightPreset::WarmWhite,
            animated: false,
            time_sec: 0.0,
            dirty_frames: 0,
        }
    }
}

impl LightState {
    pub fn reset(&mut self) {
        let preset = self.preset;
        *self = Self::default();
        self.set_preset(preset);
    }

    pub fn set_preset(&mut self, preset: LightPreset) {
        if self.preset != preset {
            self.preset = preset;
            self.color = preset.color();
            self.dirty_frames = 28;
        }
    }

    pub fn cycle_preset(&mut self) {
        self.set_preset(self.preset.next());
    }

    pub fn toggle_animation(&mut self) {
        self.animated = !self.animated;
        self.dirty_frames = self.dirty_frames.max(20);
        if self.animated {
            self.update_orbit_pose();
        }
    }

    pub fn set_time(&mut self, t: f32) {
        self.time_sec = t;
        self.update_orbit_pose();
        self.dirty_frames = self.dirty_frames.max(20);
    }

    pub fn advance(&mut self, dt_sec: f32) {
        if self.animated {
            self.time_sec += dt_sec;
            self.update_orbit_pose();
        }
        if self.dirty_frames > 0 {
            self.dirty_frames -= 1;
        }
    }

    fn update_orbit_pose(&mut self) {
        // Smooth figure-8 / pendulum glide strictly beneath the ceiling and inside [0.8, 9.2] x [0.6, 9.6].
        let t = self.time_sec;
        let x = 5.0 + 2.15 * (t * 0.95).sin();
        let y = 8.15;
        let z = 4.65 + 1.05 * (t * 1.90).sin();
        self.position = Vec3::new(x, y, z);
        self.direction = Vec3::new(5.0 - x, -5.5, 4.65 - z).normalize_or(Vec3::NEG_Y);
    }

    pub fn is_dynamic(&self) -> bool {
        self.animated || self.dirty_frames > 0
    }

    pub fn cache_min_alpha(&self) -> f32 {
        if self.is_dynamic() { 0.15 } else { 0.05 }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct FrameConfig {
    pub debug_mode: u32,
    pub max_bounces: usize,
    pub bin_enabled: bool,
    pub cache_enabled: bool,
    pub restir_enabled: bool,
    pub svgf_enabled: bool,
    pub rt_mode: bool,
}

/// Public library aliases.
pub type RenderConfig = FrameConfig;
pub type FrameStats = GpuPassTimings;
pub type TracerEngine = Renderer;

#[derive(Copy, Clone, Debug, Default)]
pub struct GpuPassTimings {
    pub primary_ms: f64,
    pub bin_ms: f64,
    pub isect_ms: f64,
    pub shade_ms: f64,
    pub shadow_ms: f64,
    pub rcache_ms: f64,
    pub restir_ms: f64,
    pub svgf_ms: f64,
    pub accum_ms: f64,
    pub display_ms: f64,
    pub total_rays: u64,
    pub secondary_rays: u64,
    pub shadow_rays: u64,
    pub cache_hits: u64,
    pub cache_queries: u64,
    pub valid: bool,
}

impl GpuPassTimings {
    pub fn total_ms(&self) -> f64 {
        self.primary_ms
            + self.bin_ms
            + self.isect_ms
            + self.shade_ms
            + self.shadow_ms
            + self.rcache_ms
            + self.restir_ms
            + self.svgf_ms
            + self.accum_ms
            + self.display_ms
    }

    pub fn grays_per_sec(&self) -> f64 {
        let ms = self.total_ms();
        if ms <= 1e-6 {
            return 0.0;
        }
        (self.total_rays as f64) / (ms * 1e-3 * 1e9)
    }

    pub fn cache_hit_pct(&self) -> f64 {
        if self.cache_queries == 0 {
            return 0.0;
        }
        (self.cache_hits as f64 / self.cache_queries as f64) * 100.0
    }
}

pub struct HardwareInfo {
    pub adapter_name: String,
    pub backend: String,
    pub has_subgroup: bool,
    pub has_f16: bool,
    pub has_timestamps: bool,
    pub max_storage_buffers: u32,
}

enum SlotState {
    Free,
    Copied { cfg: FrameConfig, total_bounces: usize, is_diag: bool },
    Mapping {
        rx_ts: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        rx_cnt: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        cfg: FrameConfig,
        total_bounces: usize,
        is_diag: bool,
    },
}

struct TimestampProfiler {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    ts_readback: [wgpu::Buffer; TS_SLOTS],
    cnt_readback: [wgpu::Buffer; TS_SLOTS],
    slot_state: [SlotState; TS_SLOTS],
    slot_write: usize,
    ns_per_tick: f64,
    latest: GpuPassTimings,
}

impl TimestampProfiler {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("pass_timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: TIMESTAMP_COUNT,
        });
        let ts_bytes = (TIMESTAMP_COUNT as u64) * 8;
        let cnt_bytes = (COUNTERS_U32_COUNT as u64) * 4;
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts_resolve"),
            size: ts_bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ts_readback = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("ts_readback_{i}")),
                size: ts_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let cnt_readback = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cnt_readback_{i}")),
                size: cnt_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        Self {
            query_set,
            resolve_buf,
            ts_readback,
            cnt_readback,
            slot_state: std::array::from_fn(|_| SlotState::Free),
            slot_write: 0,
            ns_per_tick: queue.get_timestamp_period() as f64,
            latest: GpuPassTimings::default(),
        }
    }

    fn decode(&self, t: &[u64], c: &[u32], cfg: FrameConfig, total_bounces: usize, is_diag: bool) -> GpuPassTimings {
        let to_ms = |a: usize, b: usize| t[b].saturating_sub(t[a]) as f64 * self.ns_per_tick * 1e-6;
        if is_diag {
            return GpuPassTimings {
                primary_ms: to_ms(0, 1),
                isect_ms: to_ms(6, 7),
                shade_ms: to_ms(2, 3),
                display_ms: to_ms(4, 5),
                total_rays: c[COUNTER_LIVE_BASE] as u64,
                valid: true,
                ..Default::default()
            };
        }

        let primary_ms = to_ms(0, 1);
        let display_ms = to_ms(4, 5);
        let rcache_ms = if cfg.cache_enabled { to_ms(8, 9) } else { 0.0 };
        let use_rt_post = cfg.rt_mode && (cfg.debug_mode == 0 || cfg.debug_mode == 8);
        let accum_ms = if !use_rt_post { to_ms(2, 3) } else { 0.0 };
        let restir_ms = if use_rt_post && cfg.restir_enabled {
            to_ms(10, 11) + to_ms(12, 13)
        } else if use_rt_post {
            to_ms(10, 11)
        } else {
            0.0
        };
        let mut svgf_ms = 0.0;
        if use_rt_post {
            svgf_ms += to_ms(14, 15);
            if cfg.svgf_enabled && cfg.debug_mode != 8 {
                for i in 0..ATROUS_PASSES {
                    svgf_ms += to_ms(16 + i * 2, 17 + i * 2);
                }
            }
        }

        let mut bin_ms = 0.0;
        let mut isect_ms = 0.0;
        let mut shade_ms = 0.0;
        let mut shadow_ms = 0.0;
        let mut live_total = 0u64;
        let mut secondary_total = 0u64;
        let mut shadow_total = 0u64;

        for b in 0..total_bounces {
            let base = 24 + b * 14;
            if b >= 1 && cfg.bin_enabled {
                bin_ms += to_ms(base, base + 1) + to_ms(base + 2, base + 3) + to_ms(base + 4, base + 5);
            }
            isect_ms += to_ms(base + 6, base + 7);
            shade_ms += to_ms(base + 8, base + 9) + to_ms(base + 12, base + 13);
            shadow_ms += to_ms(base + 10, base + 11);
            live_total += c[COUNTER_LIVE_BASE + b] as u64;
            if b >= 1 {
                secondary_total += c[COUNTER_LIVE_BASE + b] as u64;
            }
            shadow_total += c[COUNTER_SHADOW_BASE + b] as u64;
        }

        GpuPassTimings {
            primary_ms,
            bin_ms,
            isect_ms,
            shade_ms,
            shadow_ms,
            rcache_ms,
            restir_ms,
            svgf_ms,
            accum_ms,
            display_ms,
            total_rays: live_total + shadow_total,
            secondary_rays: secondary_total,
            shadow_rays: shadow_total,
            cache_hits: c[COUNTER_CACHE_HITS] as u64,
            cache_queries: c[COUNTER_CACHE_QUERIES] as u64,
            valid: true,
        }
    }

    fn can_record(&self) -> bool {
        matches!(self.slot_state[self.slot_write], SlotState::Free)
    }

    fn try_read_ready(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in 0..TS_SLOTS {
            if let SlotState::Copied { cfg, total_bounces, is_diag } = self.slot_state[slot] {
                let (tx_ts, rx_ts) = std::sync::mpsc::channel();
                self.ts_readback[slot].slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_ts.send(r);
                });
                let (tx_cnt, rx_cnt) = std::sync::mpsc::channel();
                self.cnt_readback[slot].slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_cnt.send(r);
                });
                self.slot_state[slot] = SlotState::Mapping { rx_ts, rx_cnt, cfg, total_bounces, is_diag };
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);

        let mut finished: Option<GpuPassTimings> = None;
        for slot in 0..TS_SLOTS {
            let ready = match &self.slot_state[slot] {
                SlotState::Mapping { rx_ts, rx_cnt, cfg, total_bounces, is_diag } => {
                    match (rx_ts.try_recv(), rx_cnt.try_recv()) {
                        (Ok(Ok(())), Ok(Ok(()))) => Some((true, *cfg, *total_bounces, *is_diag)),
                        (Err(std::sync::mpsc::TryRecvError::Empty), _)
                        | (_, Err(std::sync::mpsc::TryRecvError::Empty)) => None,
                        _ => Some((false, *cfg, *total_bounces, *is_diag)),
                    }
                }
                _ => None,
            };
            if let Some((ok, cfg, total_bounces, is_diag)) = ready {
                if ok {
                    let mut t_arr = [0u64; TIMESTAMP_COUNT as usize];
                    let mut c_arr = [0u32; COUNTERS_U32_COUNT];
                    {
                        let td = self.ts_readback[slot].slice(..).get_mapped_range().expect("map ts");
                        t_arr.copy_from_slice(bytemuck::cast_slice(&td));
                        let cd = self.cnt_readback[slot].slice(..).get_mapped_range().expect("map cnt");
                        c_arr.copy_from_slice(bytemuck::cast_slice(&cd));
                    }
                    finished = Some(self.decode(&t_arr, &c_arr, cfg, total_bounces, is_diag));
                }
                self.ts_readback[slot].unmap();
                self.cnt_readback[slot].unmap();
                self.slot_state[slot] = SlotState::Free;
            }
        }
        if let Some(res) = finished {
            self.latest = res;
        }
    }

    fn resolve_and_schedule(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        counters_buf: &wgpu::Buffer,
        cfg: FrameConfig,
        total_bounces: usize,
        is_diag: bool,
    ) {
        let slot = self.slot_write;
        if !matches!(self.slot_state[slot], SlotState::Free) {
            return;
        }
        encoder.resolve_query_set(&self.query_set, 0..TIMESTAMP_COUNT, &self.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.ts_readback[slot], 0, (TIMESTAMP_COUNT as u64) * 8);
        encoder.copy_buffer_to_buffer(counters_buf, 0, &self.cnt_readback[slot], 0, (COUNTERS_U32_COUNT as u64) * 4);
        self.slot_state[slot] = SlotState::Copied { cfg, total_bounces, is_diag };
        self.slot_write = (self.slot_write + 1) % TS_SLOTS;
    }

    fn pass_writes(&self, begin: u32, end: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        }
    }

    fn render_writes(&self, begin: u32, end: u32) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        }
    }

    fn wait_and_read_last(&mut self, device: &wgpu::Device) -> GpuPassTimings {
        let last = (self.slot_write + TS_SLOTS - 1) % TS_SLOTS;
        let SlotState::Copied { cfg, total_bounces, is_diag } = self.slot_state[last] else {
            return self.latest;
        };
        let (tx_ts, rx_ts) = std::sync::mpsc::channel();
        self.ts_readback[last].slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_ts.send(r);
        });
        let (tx_cnt, rx_cnt) = std::sync::mpsc::channel();
        self.cnt_readback[last].slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_cnt.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let (Ok(Ok(())), Ok(Ok(()))) = (rx_ts.recv(), rx_cnt.recv()) {
            let mut t_arr = [0u64; TIMESTAMP_COUNT as usize];
            let mut c_arr = [0u32; COUNTERS_U32_COUNT];
            {
                let td = self.ts_readback[last].slice(..).get_mapped_range().expect("map ts");
                t_arr.copy_from_slice(bytemuck::cast_slice(&td));
                let cd = self.cnt_readback[last].slice(..).get_mapped_range().expect("map cnt");
                c_arr.copy_from_slice(bytemuck::cast_slice(&cd));
            }
            self.latest = self.decode(&t_arr, &c_arr, cfg, total_bounces, is_diag);
        }
        self.ts_readback[last].unmap();
        self.cnt_readback[last].unmap();
        self.slot_state[last] = SlotState::Free;
        self.latest
    }
}

#[allow(dead_code)]
struct ScreenResources {
    width: u32,
    height: u32,
    queue_geo: [wgpu::Buffer; 2],
    queue_state: [wgpu::Buffer; 2],
    hit_queue: wgpu::Buffer,
    miss_queue: wgpu::Buffer,
    shadow_queue: wgpu::Buffer,
    diag_hits: wgpu::Buffer,
    ray_bin_keys: wgpu::Buffer,
    sorted_indices: wgpu::Buffer,
    frame_diff_dir: wgpu::Buffer,
    frame_gi_rad: wgpu::Buffer,
    frame_spec_rad: wgpu::Buffer,
    frame_emission: wgpu::Buffer,
    gi_hit_pos: wgpu::Buffer,
    gi_hit_norm: wgpu::Buffer,
    demod_gi_out: wgpu::Buffer,
    gbuf_pos_t: [wgpu::Buffer; 2],
    gbuf_mat: [wgpu::Buffer; 2],
    res_ping: [wgpu::Buffer; 2],
    res_mid: wgpu::Buffer,
    svgf_diff: [wgpu::Buffer; 2],
    svgf_hist: [wgpu::Buffer; 2],
    spec_stab: [wgpu::Buffer; 2],
    atrous_tmp: [wgpu::Buffer; 2],
    accum_buf: wgpu::Buffer,
    debug_bin_ids: wgpu::Buffer,
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,

    primary_bg: [wgpu::BindGroup; 2],
    bin_bg: [wgpu::BindGroup; MAX_TOTAL_BOUNCES],
    isect_sorted_bg: [wgpu::BindGroup; MAX_TOTAL_BOUNCES],
    isect_unsorted_bg: [wgpu::BindGroup; MAX_TOTAL_BOUNCES],
    isect_diag_bg: wgpu::BindGroup,
    shadow_bg: [wgpu::BindGroup; MAX_TOTAL_BOUNCES],
    shade_bg: [[wgpu::BindGroup; MAX_TOTAL_BOUNCES]; 2],
    miss_bg: [wgpu::BindGroup; MAX_TOTAL_BOUNCES],
    shade_diag_bg: wgpu::BindGroup,
    restir_bg: [wgpu::BindGroup; 2],
    svgf_temporal_bg: [wgpu::BindGroup; 2],
    atrous_bg: [[wgpu::BindGroup; ATROUS_PASSES]; 2],
    accum_bg: wgpu::BindGroup,
    display_bg: wgpu::BindGroup,
}

#[allow(dead_code)]
pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: Option<wgpu::Surface<'static>>,
    pub surface_config: Option<wgpu::SurfaceConfiguration>,
    pub surface_format: wgpu::TextureFormat,
    pub hw: HardwareInfo,

    uniform_buf: wgpu::Buffer,
    display_uniform_buf: wgpu::Buffer,
    bounce_sorted_bufs: [wgpu::Buffer; MAX_TOTAL_BOUNCES],
    bounce_unsorted_bufs: [wgpu::Buffer; MAX_TOTAL_BOUNCES],
    atrous_uniform_bufs: [wgpu::Buffer; ATROUS_PASSES],
    nodes_buf: wgpu::Buffer,
    cell_geo_buf: wgpu::Buffer,
    cell_mat_buf: wgpu::Buffer,
    counters_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    bin_counts_buf: wgpu::Buffer,
    bin_offsets_buf: wgpu::Buffer,
    bin_cursors_buf: wgpu::Buffer,
    cache_meta_buf: wgpu::Buffer,
    cache_rad_buf: wgpu::Buffer,
    cache_accum_buf: wgpu::Buffer,
    _bn_tex: wgpu::Texture,
    bn_view: wgpu::TextureView,

    primary_bgl: wgpu::BindGroupLayout,
    bin_bgl: wgpu::BindGroupLayout,
    isect_bgl: wgpu::BindGroupLayout,
    isect_diag_bgl: wgpu::BindGroupLayout,
    shadow_bgl: wgpu::BindGroupLayout,
    shade_bgl: wgpu::BindGroupLayout,
    miss_bgl: wgpu::BindGroupLayout,
    shade_diag_bgl: wgpu::BindGroupLayout,
    restir_bgl: wgpu::BindGroupLayout,
    svgf_temporal_bgl: wgpu::BindGroupLayout,
    atrous_bgl: wgpu::BindGroupLayout,
    accum_bgl: wgpu::BindGroupLayout,
    display_bgl: wgpu::BindGroupLayout,

    prepare_bg: [wgpu::BindGroup; MAX_TOTAL_BOUNCES],
    rcache_bg: wgpu::BindGroup,

    prepare_bin_isect_pipe: wgpu::ComputePipeline,
    prepare_shade_miss_pipe: wgpu::ComputePipeline,
    prepare_shadow_pipe: wgpu::ComputePipeline,
    primary_pipe: wgpu::ComputePipeline,
    bin_hist_pipe: wgpu::ComputePipeline,
    bin_scan_pipe: wgpu::ComputePipeline,
    bin_scatter_pipe: wgpu::ComputePipeline,
    isect_pipe: wgpu::ComputePipeline,
    isect_diag_pipe: wgpu::ComputePipeline,
    shadow_pipe: wgpu::ComputePipeline,
    shade_pipe: wgpu::ComputePipeline,
    miss_pipe: wgpu::ComputePipeline,
    shade_diag_pipe: wgpu::ComputePipeline,
    rcache_pipe: wgpu::ComputePipeline,
    restir_temp_pipe: wgpu::ComputePipeline,
    restir_spat_pipe: wgpu::ComputePipeline,
    svgf_temp_pipe: wgpu::ComputePipeline,
    atrous_pipe: wgpu::ComputePipeline,
    accum_pipe: wgpu::ComputePipeline,
    display_pipe: wgpu::RenderPipeline,

    screen: ScreenResources,
    profiler: Option<TimestampProfiler>,

    pub active_res: u32,
    pub cell_size: f32,
    pub frame_index: u32,
    pub accum_count: u32,
    pub start_time: Instant,
    pub last_frame_time: Instant,
    pub light: LightState,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_compute_pipe(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("pl_{label}")),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        })),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn compile_wgsl(device: &wgpu::Device, label: &str, source: String) -> wgpu::ShaderModule {
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
    });
    let info = pollster::block_on(module.get_compilation_info());
    let mut had_err = false;
    for msg in info.messages {
        if matches!(msg.message_type, wgpu::CompilationMessageType::Error) {
            had_err = true;
            eprintln!("[WGSL {label}] line {:?}: {}", msg.location.map(|l| l.line_number), msg.message);
        }
    }
    if let Some(err) = pollster::block_on(guard.pop()) {
        panic!("WGSL shader '{label}' failed validation (had_info={had_err}): {err}");
    }
    module
}

fn is_diag_mode(debug_mode: u32) -> bool {
    (1..=5).contains(&debug_mode) || debug_mode == 7
}

fn generate_blue_noise_rgba8() -> Vec<u8> {
    // Deterministic toroidal 64x64 Void-and-Cluster rank mask (Ulichney 1993, sigma = 1.9).
    const N: usize = 64;
    const TOTAL: usize = N * N;
    const R: i32 = 7;
    const INV_2SIG2: f32 = 1.0 / (2.0 * 1.9 * 1.9);

    let mut state: u32 = 0x5EED_64B1;
    let mut next_u32 = || -> u32 {
        state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
        (word >> 22) ^ word
    };

    let mut kernel = [0.0f32; (2 * R as usize + 1) * (2 * R as usize + 1)];
    for ky in -R..=R {
        for kx in -R..=R {
            let d2 = (kx * kx + ky * ky) as f32;
            kernel[((ky + R) as usize) * 15 + ((kx + R) as usize)] = (-d2 * INV_2SIG2).exp();
        }
    }

    let splat = |energy: &mut [f32; TOTAL], idx: usize, sign: f32| {
        let cx = (idx & 63) as i32;
        let cy = (idx >> 6) as i32;
        for ky in -R..=R {
            let ny = ((cy + ky) & 63) as usize;
            let row = ny * N;
            let krow = ((ky + R) as usize) * 15;
            for kx in -R..=R {
                let nx = ((cx + kx) & 63) as usize;
                energy[row + nx] += sign * kernel[krow + ((kx + R) as usize)];
            }
        }
    };

    // Step 0: seed ~10% random ones.
    let target_ones = TOTAL / 10;
    let mut base_mask = [false; TOTAL];
    let mut base_energy = [0.0f32; TOTAL];
    let mut placed = 0usize;
    while placed < target_ones {
        let i = (next_u32() as usize) & (TOTAL - 1);
        if !base_mask[i] {
            base_mask[i] = true;
            splat(&mut base_energy, i, 1.0);
            placed += 1;
        }
    }

    // Step 1: relax initial binary pattern.
    for _ in 0..512 {
        let mut max_i = 0usize;
        let mut max_e = f32::NEG_INFINITY;
        for i in 0..TOTAL {
            if base_mask[i] && base_energy[i] > max_e {
                max_e = base_energy[i];
                max_i = i;
            }
        }
        base_mask[max_i] = false;
        splat(&mut base_energy, max_i, -1.0);

        let mut min_i = 0usize;
        let mut min_e = f32::INFINITY;
        for i in 0..TOTAL {
            if !base_mask[i] && base_energy[i] < min_e {
                min_e = base_energy[i];
                min_i = i;
            }
        }
        base_mask[min_i] = true;
        splat(&mut base_energy, min_i, 1.0);
        if min_i == max_i {
            break;
        }
    }

    let mut ranks = [0u16; TOTAL];

    // Step 2: rank initial ones downward (tightest cluster first).
    {
        let mut m = base_mask;
        let mut e = base_energy;
        for r in (0..target_ones).rev() {
            let mut max_i = 0usize;
            let mut max_e = f32::NEG_INFINITY;
            for i in 0..TOTAL {
                if m[i] && e[i] > max_e {
                    max_e = e[i];
                    max_i = i;
                }
            }
            m[max_i] = false;
            splat(&mut e, max_i, -1.0);
            ranks[max_i] = r as u16;
        }
    }

    // Step 3: rank remaining pixels upward (largest void first).
    {
        let mut m = base_mask;
        let mut e = base_energy;
        for r in target_ones..TOTAL {
            let mut min_i = 0usize;
            let mut min_e = f32::INFINITY;
            for i in 0..TOTAL {
                if !m[i] && e[i] < min_e {
                    min_e = e[i];
                    min_i = i;
                }
            }
            m[min_i] = true;
            splat(&mut e, min_i, 1.0);
            ranks[min_i] = r as u16;
        }
    }

    // Pack 4 decorrelated toroidal rotations/flips into Rgba8Unorm (16 KB).
    let sample = |x: usize, y: usize| -> u8 {
        ((ranks[(y & 63) * N + (x & 63)] as u32 * 255) / (TOTAL as u32 - 1)) as u8
    };
    let mut out = vec![0u8; TOTAL * 4];
    for y in 0..N {
        for x in 0..N {
            let o = (y * N + x) * 4;
            out[o] = sample(x, y);
            out[o + 1] = sample(y + 17, 63 - x + 23);
            out[o + 2] = sample(63 - x + 11, y + 37);
            out[o + 3] = sample(63 - y + 41, x + 13);
        }
    }
    out
}

fn be(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buf.as_entire_binding() }
}

impl Renderer {
    /// Creates a headless engine instance for offscreen rendering, benchmarks, or custom texture readback.
    pub fn new_headless(width: u32, height: u32, tree: &Tree64Data) -> Self {
        Self::create_inner(None, width, height, tree)
    }

    /// Creates an engine instance attached to a `wgpu::SurfaceTarget`.
    pub fn new_with_target(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        tree: &Tree64Data,
    ) -> Self {
        Self::create_inner(Some(target.into()), width, height, tree)
    }

    fn create_inner(
        target: Option<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        tree: &Tree64Data,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = target.map(|t| instance.create_surface(t).expect("surface"));
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface.as_ref(),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("no suitable GPU adapter found");

        let info = adapter.get_info();
        let avail = adapter.features();
        let has_subgroup = avail.contains(wgpu::Features::SUBGROUP);
        let has_f16 = avail.contains(wgpu::Features::SHADER_F16);
        let has_timestamps = avail.contains(wgpu::Features::TIMESTAMP_QUERY);

        let mut required_features = wgpu::Features::empty();
        if has_subgroup { required_features |= wgpu::Features::SUBGROUP; }
        if has_f16 { required_features |= wgpu::Features::SHADER_F16; }
        if has_timestamps { required_features |= wgpu::Features::TIMESTAMP_QUERY; }

        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::default();
        required_limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size.min(1024 * 1024 * 1024);
        required_limits.max_buffer_size = adapter_limits.max_buffer_size.min(1024 * 1024 * 1024);
        required_limits.max_storage_buffers_per_shader_stage = adapter_limits.max_storage_buffers_per_shader_stage.min(32);

        assert!(
            required_limits.max_storage_buffers_per_shader_stage >= 20,
            "GPU supports only {} storage buffers per stage (need >= 20)",
            required_limits.max_storage_buffers_per_shader_stage
        );

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rebound64_device"),
            required_features,
            required_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .expect("failed to request GPU device");

        let (surface_config, surface_format) = if let Some(ref surf) = surface {
            let caps = surf.get_capabilities(&adapter);
            let format = caps.formats.iter().copied().find(|f| f.has_srgb_suffix()).unwrap_or(caps.formats[0]);
            let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
                wgpu::PresentMode::Immediate
            } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
                wgpu::PresentMode::Mailbox
            } else {
                wgpu::PresentMode::AutoVsync
            };
            let cfg = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width,
                height,
                present_mode,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surf.configure(&device, &cfg);
            (Some(cfg), format)
        } else {
            (None, wgpu::TextureFormat::Rgba8UnormSrgb)
        };

        let hw = HardwareInfo {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            has_subgroup,
            has_f16,
            has_timestamps,
            max_storage_buffers: adapter_limits.max_storage_buffers_per_shader_stage,
        };

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_uniforms"),
            size: size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let display_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display_uniforms"),
            size: size_of::<DisplayUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bounce_sorted_bufs: [wgpu::Buffer; MAX_TOTAL_BOUNCES] = std::array::from_fn(|b| {
            let bu = BounceUniforms { bounce: b as u32, use_sorted: u32::from(b >= 1), bin_enabled: u32::from(b >= 1), _pad: 0 };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("bounce_sorted_{b}")),
                contents: bytemuck::bytes_of(&bu),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        let bounce_unsorted_bufs: [wgpu::Buffer; MAX_TOTAL_BOUNCES] = std::array::from_fn(|b| {
            let bu = BounceUniforms { bounce: b as u32, use_sorted: 0, bin_enabled: 0, _pad: 0 };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("bounce_unsorted_{b}")),
                contents: bytemuck::bytes_of(&bu),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        let atrous_uniform_bufs: [wgpu::Buffer; ATROUS_PASSES] = std::array::from_fn(|i| {
            let au = AtrousUniforms {
                step_size: ATROUS_STEPS[i],
                is_final: u32::from(i + 1 == ATROUS_PASSES),
                _pad0: 0,
                _pad1: 0,
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("atrous_u_{i}")),
                contents: bytemuck::bytes_of(&au),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });

        let nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nodes_64tree"),
            contents: bytemuck::cast_slice(&tree.nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_geo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cell_geo"),
            contents: bytemuck::cast_slice(&tree.cell_geo),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cell_mat"),
            contents: bytemuck::cast_slice(&tree.cell_mat),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let counters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wavefront_counters"),
            size: (COUNTERS_U32_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("indirect_args"),
            size: (INDIRECT_SLOT_COUNT * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let bin_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bin_counts"),
            size: (BIN_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bin_offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bin_offsets"),
            size: (BIN_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bin_cursors_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bin_cursors"),
            size: (BIN_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let cache_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cache_meta"),
            size: CACHE_META_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cache_rad_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cache_rad"),
            size: CACHE_RAD_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cache_accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cache_accum"),
            size: CACHE_ACCUM_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bn_data = generate_blue_noise_rgba8();
        let bn_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blue_noise_64x64"),
            size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &bn_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bn_data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(64 * 4), rows_per_image: Some(64) },
            wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        );
        let bn_view = bn_tex.create_view(&wgpu::TextureViewDescriptor::default());

        {
            let mut enc = device.create_command_encoder(&Default::default());
            enc.clear_buffer(&cache_meta_buf, 0, None);
            enc.clear_buffer(&cache_rad_buf, 0, None);
            enc.clear_buffer(&cache_accum_buf, 0, None);
            queue.submit(std::iter::once(enc.finish()));
        }

        // Bind group layouts.
        let prepare_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_00_prepare"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });
        let primary_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_01_primary"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, false), storage_entry(2, false),
                storage_entry(3, false), storage_entry(4, false), storage_entry(5, false), storage_entry(6, false),
                storage_entry(7, false), storage_entry(8, false),
                storage_entry(9, false), storage_entry(10, false),
                storage_entry(11, false), storage_entry(12, false),
            ],
        });
        let bin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_02_binning"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, true), storage_entry(3, true),
                storage_entry(4, false), storage_entry(5, false), storage_entry(6, false), storage_entry(7, false), storage_entry(8, false),
            ],
        });
        let isect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_03_intersect"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, true),
                storage_entry(6, false), storage_entry(7, false), storage_entry(8, false),
            ],
        });
        let isect_diag_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_03_intersect_diag"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, false),
            ],
        });
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_03b_shadow"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, true),
                storage_entry(6, false), storage_entry(7, false), storage_entry(8, false), storage_entry(9, false),
            ],
        });
        let bn_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let shade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_04_shade"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, true),
                storage_entry(6, false), storage_entry(7, false), storage_entry(8, false),
                storage_entry(9, false), storage_entry(10, false), storage_entry(11, false), storage_entry(12, false),
                storage_entry(13, false), storage_entry(14, false),
                storage_entry(15, false), storage_entry(16, false),
                storage_entry(17, false), storage_entry(18, false),
                storage_entry(19, false), storage_entry(20, true), storage_entry(21, false),
                bn_tex_entry(22),
            ],
        });
        let miss_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_04_miss"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true),
                storage_entry(5, false), storage_entry(6, false), storage_entry(7, false),
            ],
        });
        let out_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let shade_diag_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_04_shade_diag"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, true), storage_entry(2, true), storage_entry(3, true),
                storage_entry(4, true), storage_entry(5, true),
                storage_entry(6, false), storage_entry(7, true),
                out_tex_entry(8),
            ],
        });
        let rcache_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rcache"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, false), storage_entry(2, false), storage_entry(3, false),
            ],
        });
        let restir_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_05_restir"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true),
                storage_entry(5, true), storage_entry(6, true), storage_entry(7, true), storage_entry(8, true),
                storage_entry(9, false), storage_entry(10, false), storage_entry(11, false),
                bn_tex_entry(12),
            ],
        });
        let svgf_temporal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_06_svgf_temporal"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true),
                storage_entry(5, true), storage_entry(6, true), storage_entry(7, true), storage_entry(8, true),
                storage_entry(9, true), storage_entry(10, true), storage_entry(11, true),
                storage_entry(12, false), storage_entry(13, false), storage_entry(14, false),
                out_tex_entry(15),
            ],
        });
        let atrous_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_06_atrous"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, true), storage_entry(6, true),
                storage_entry(7, false),
                out_tex_entry(8),
            ],
        });
        let accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_05_accum"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, true),
                storage_entry(6, false),
                out_tex_entry(7),
            ],
        });
        let display_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_display"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let compact_src = if has_subgroup { COMPACT_SUBGROUP_WGSL } else { COMPACT_FALLBACK_WGSL };

        let prepare_mod = compile_wgsl(&device, "00_prepare_indirect", format!("{TYPES_WGSL}\n{PREPARE_WGSL}"));
        let primary_mod = compile_wgsl(&device, "01_primary", format!("{TYPES_WGSL}\n{PRIMARY_WGSL}"));
        let bin_mod = compile_wgsl(&device, "02_binning", format!("{TYPES_WGSL}\n{BINNING_WGSL}"));
        let isect_mod = compile_wgsl(&device, "03_intersect", format!("{TYPES_WGSL}\n{INTERSECT_WGSL}\n{TRAVERSAL_WGSL}\n{compact_src}"));
        let isect_diag_mod = compile_wgsl(&device, "03_intersect_diag", format!("{TYPES_WGSL}\n{INTERSECT_DIAG_WGSL}\n{TRAVERSAL_WGSL}"));
        let shadow_mod = compile_wgsl(&device, "03b_shadow_anyhit", format!("{TYPES_WGSL}\n{CACHE_TYPES_WGSL}\n{SHADOW_WGSL}\n{TRAVERSAL_WGSL}"));
        let shade_mod = compile_wgsl(&device, "04_shade", format!("{TYPES_WGSL}\n{CACHE_TYPES_WGSL}\n{SHADE_WGSL}\n{compact_src}"));
        let miss_mod = compile_wgsl(&device, "04_shade_miss", format!("{TYPES_WGSL}\n{SHADE_MISS_WGSL}"));
        let shade_diag_mod = compile_wgsl(&device, "04_shade_diag", format!("{TYPES_WGSL}\n{CACHE_TYPES_WGSL}\n{SHADE_DIAG_WGSL}\n{TRAVERSAL_WGSL}"));
        let rcache_mod = compile_wgsl(&device, "radiance_cache", format!("{TYPES_WGSL}\n{CACHE_TYPES_WGSL}\n{RCACHE_WGSL}"));
        let restir_mod = compile_wgsl(&device, "05_restir_gi", format!("{TYPES_WGSL}\n{RESTIR_WGSL}"));
        let svgf_temp_mod = compile_wgsl(&device, "06_svgf_temporal", format!("{TYPES_WGSL}\n{SVGF_TEMPORAL_WGSL}"));
        let atrous_mod = compile_wgsl(&device, "06_svgf_atrous", format!("{TYPES_WGSL}\n{SVGF_ATROUS_WGSL}"));
        let accum_mod = compile_wgsl(&device, "05_accumulate", format!("{TYPES_WGSL}\n{ACCUM_WGSL}"));
        let display_mod = compile_wgsl(&device, "display", DISPLAY_WGSL.to_string());

        let prepare_bin_isect_pipe = make_compute_pipe(&device, "prep_bin_isect", &prepare_bgl, &prepare_mod, "prepare_bin_isect");
        let prepare_shade_miss_pipe = make_compute_pipe(&device, "prep_shade_miss", &prepare_bgl, &prepare_mod, "prepare_shade_miss");
        let prepare_shadow_pipe = make_compute_pipe(&device, "prep_shadow", &prepare_bgl, &prepare_mod, "prepare_shadow");
        let primary_pipe = make_compute_pipe(&device, "01_primary", &primary_bgl, &primary_mod, "main");
        let bin_hist_pipe = make_compute_pipe(&device, "02_bin_hist", &bin_bgl, &bin_mod, "bin_histogram");
        let bin_scan_pipe = make_compute_pipe(&device, "02_bin_scan", &bin_bgl, &bin_mod, "bin_prefix_sum");
        let bin_scatter_pipe = make_compute_pipe(&device, "02_bin_scatter", &bin_bgl, &bin_mod, "bin_scatter");
        let isect_pipe = make_compute_pipe(&device, "03_intersect", &isect_bgl, &isect_mod, "main");
        let isect_diag_pipe = make_compute_pipe(&device, "03_intersect_diag", &isect_diag_bgl, &isect_diag_mod, "main");
        let shadow_pipe = make_compute_pipe(&device, "03b_shadow_anyhit", &shadow_bgl, &shadow_mod, "main");
        let shade_pipe = make_compute_pipe(&device, "04_shade", &shade_bgl, &shade_mod, "main");
        let miss_pipe = make_compute_pipe(&device, "04_shade_miss", &miss_bgl, &miss_mod, "main");
        let shade_diag_pipe = make_compute_pipe(&device, "04_shade_diag", &shade_diag_bgl, &shade_diag_mod, "main");
        let rcache_pipe = make_compute_pipe(&device, "radiance_cache", &rcache_bgl, &rcache_mod, "main");
        let restir_temp_pipe = make_compute_pipe(&device, "restir_temporal", &restir_bgl, &restir_mod, "restir_temporal");
        let restir_spat_pipe = make_compute_pipe(&device, "restir_spatial", &restir_bgl, &restir_mod, "restir_spatial");
        let svgf_temp_pipe = make_compute_pipe(&device, "06_svgf_temporal", &svgf_temporal_bgl, &svgf_temp_mod, "main");
        let atrous_pipe = make_compute_pipe(&device, "06_svgf_atrous", &atrous_bgl, &atrous_mod, "main");
        let accum_pipe = make_compute_pipe(&device, "05_accumulate", &accum_bgl, &accum_mod, "main");

        let display_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_display"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pl_display"),
                bind_group_layouts: &[Some(&display_bgl)],
                immediate_size: 0,
            })),
            vertex: wgpu::VertexState { module: &display_mod, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &display_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState { format: surface_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let prepare_bg = std::array::from_fn(|b| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_prep_{b}")),
                layout: &prepare_bgl,
                entries: &[be(0, &bounce_unsorted_bufs[b]), be(1, &counters_buf), be(2, &indirect_args_buf), be(3, &bin_counts_buf)],
            })
        });
        let rcache_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_rcache"),
            layout: &rcache_bgl,
            entries: &[be(0, &uniform_buf), be(1, &cache_meta_buf), be(2, &cache_rad_buf), be(3, &cache_accum_buf)],
        });

        let screen = Self::create_screen_resources(
            &device, &queue, width, height,
            &uniform_buf, &display_uniform_buf, &bounce_sorted_bufs, &bounce_unsorted_bufs, &atrous_uniform_bufs,
            &nodes_buf, &cell_geo_buf, &cell_mat_buf, &counters_buf, &bin_counts_buf, &bin_offsets_buf, &bin_cursors_buf,
            &cache_meta_buf, &cache_rad_buf, &cache_accum_buf, &bn_view,
            &primary_bgl, &bin_bgl, &isect_bgl, &isect_diag_bgl, &shadow_bgl, &shade_bgl, &miss_bgl, &shade_diag_bgl,
            &restir_bgl, &svgf_temporal_bgl, &atrous_bgl, &accum_bgl, &display_bgl,
        );
        let profiler = has_timestamps.then(|| TimestampProfiler::new(&device, &queue));

        Self {
            device, queue, surface, surface_config, surface_format, hw,
            uniform_buf, display_uniform_buf, bounce_sorted_bufs, bounce_unsorted_bufs, atrous_uniform_bufs,
            nodes_buf, cell_geo_buf, cell_mat_buf, counters_buf, indirect_args_buf, bin_counts_buf, bin_offsets_buf, bin_cursors_buf,
            cache_meta_buf, cache_rad_buf, cache_accum_buf, _bn_tex: bn_tex, bn_view,
            primary_bgl, bin_bgl, isect_bgl, isect_diag_bgl, shadow_bgl, shade_bgl, miss_bgl, shade_diag_bgl,
            restir_bgl, svgf_temporal_bgl, atrous_bgl, accum_bgl, display_bgl,
            prepare_bg, rcache_bg,
            prepare_bin_isect_pipe, prepare_shade_miss_pipe, prepare_shadow_pipe, primary_pipe,
            bin_hist_pipe, bin_scan_pipe, bin_scatter_pipe, isect_pipe, isect_diag_pipe, shadow_pipe,
            shade_pipe, miss_pipe, shade_diag_pipe, rcache_pipe, restir_temp_pipe, restir_spat_pipe,
            svgf_temp_pipe, atrous_pipe, accum_pipe, display_pipe,
            screen, profiler,
            active_res: tree.active_res,
            cell_size: tree.cell_size,
            frame_index: 0,
            accum_count: 0,
            start_time: Instant::now(),
            last_frame_time: Instant::now(),
            light: LightState::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_screen_resources(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        uniform_buf: &wgpu::Buffer,
        display_uniform_buf: &wgpu::Buffer,
        bounce_sorted_bufs: &[wgpu::Buffer; MAX_TOTAL_BOUNCES],
        bounce_unsorted_bufs: &[wgpu::Buffer; MAX_TOTAL_BOUNCES],
        atrous_uniform_bufs: &[wgpu::Buffer; ATROUS_PASSES],
        nodes_buf: &wgpu::Buffer,
        cell_geo_buf: &wgpu::Buffer,
        cell_mat_buf: &wgpu::Buffer,
        counters_buf: &wgpu::Buffer,
        bin_counts_buf: &wgpu::Buffer,
        bin_offsets_buf: &wgpu::Buffer,
        bin_cursors_buf: &wgpu::Buffer,
        cache_meta_buf: &wgpu::Buffer,
        cache_rad_buf: &wgpu::Buffer,
        cache_accum_buf: &wgpu::Buffer,
        bn_view: &wgpu::TextureView,
        primary_bgl: &wgpu::BindGroupLayout,
        bin_bgl: &wgpu::BindGroupLayout,
        isect_bgl: &wgpu::BindGroupLayout,
        isect_diag_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        shade_bgl: &wgpu::BindGroupLayout,
        miss_bgl: &wgpu::BindGroupLayout,
        shade_diag_bgl: &wgpu::BindGroupLayout,
        restir_bgl: &wgpu::BindGroupLayout,
        svgf_temporal_bgl: &wgpu::BindGroupLayout,
        atrous_bgl: &wgpu::BindGroupLayout,
        accum_bgl: &wgpu::BindGroupLayout,
        display_bgl: &wgpu::BindGroupLayout,
    ) -> ScreenResources {
        let px = (width as u64) * (height as u64);
        let mk = |label: &str, bytes: u64, dst: bool| {
            let mut usage = wgpu::BufferUsages::STORAGE;
            if dst { usage |= wgpu::BufferUsages::COPY_DST; }
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes.max(32), usage, mapped_at_creation: false })
        };

        let queue_geo = [mk("queue_a_geo", px * size_of::<RayGeo>() as u64, false), mk("queue_b_geo", px * size_of::<RayGeo>() as u64, false)];
        let queue_state = [mk("queue_a_state", px * size_of::<RayState>() as u64, false), mk("queue_b_state", px * size_of::<RayState>() as u64, false)];
        let hit_queue = mk("hit_queue", px * size_of::<HitRecord>() as u64, false);
        let miss_queue = mk("miss_queue", px * 4, false);
        let shadow_queue = mk("shadow_queue", px * 2 * size_of::<ShadowRay>() as u64, false); // room for split dielectric highlights
        let diag_hits = mk("diag_hits", px * size_of::<HitRecord>() as u64, false);
        let ray_bin_keys = mk("ray_bin_keys", px * 4, false);
        let sorted_indices = mk("sorted_indices", px * 4, false);
        let frame_diff_dir = mk("frame_diff_dir", px * 16, false);
        let frame_gi_rad = mk("frame_gi_rad", px * 16, false);
        let frame_spec_rad = mk("frame_spec_rad", px * 16, false);
        let frame_emission = mk("frame_emission", px * 16, false);
        let gi_hit_pos = mk("gi_hit_pos", px * 16, false);
        let gi_hit_norm = mk("gi_hit_norm", px * 16, false);
        let demod_gi_out = mk("demod_gi_out", px * 16, false);
        let gbuf_pos_t = [mk("gbuf_pos_0", px * 16, true), mk("gbuf_pos_1", px * 16, true)];
        let gbuf_mat = [mk("gbuf_mat_0", px * 16, true), mk("gbuf_mat_1", px * 16, true)];
        let res_ping = [mk("res_0", px * size_of::<Reservoir>() as u64, true), mk("res_1", px * size_of::<Reservoir>() as u64, true)];
        let res_mid = mk("res_mid", px * size_of::<Reservoir>() as u64, false);
        let svgf_diff = [mk("svgf_diff_0", px * 16, true), mk("svgf_diff_1", px * 16, true)];
        let svgf_hist = [mk("svgf_hist_0", px * 16, true), mk("svgf_hist_1", px * 16, true)];
        let spec_stab = [mk("spec_stab_0", px * 16, true), mk("spec_stab_1", px * 16, true)];
        let atrous_tmp = [mk("atrous_tmp_0", px * 16, false), mk("atrous_tmp_1", px * 16, false)];
        let accum_buf = mk("accum_buf", px * 16, true);
        let debug_bin_ids = mk("debug_bin_ids", px * 4, false);

        // Zero temporal ping-pong buffers cleanly on startup/resize.
        {
            let mut enc = device.create_command_encoder(&Default::default());
            for i in 0..2 {
                enc.clear_buffer(&gbuf_pos_t[i], 0, None);
                enc.clear_buffer(&gbuf_mat[i], 0, None);
                enc.clear_buffer(&res_ping[i], 0, None);
                enc.clear_buffer(&svgf_diff[i], 0, None);
                enc.clear_buffer(&svgf_hist[i], 0, None);
                enc.clear_buffer(&spec_stab[i], 0, None);
            }
            enc.clear_buffer(&accum_buf, 0, None);
            queue.submit(std::iter::once(enc.finish()));
        }

        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr_output"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let primary_bg = std::array::from_fn(|cur| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_01_primary_{cur}")),
                layout: primary_bgl,
                entries: &[
                    be(0, uniform_buf), be(1, &queue_geo[0]), be(2, &queue_state[0]),
                    be(3, &frame_diff_dir), be(4, &frame_gi_rad), be(5, &frame_spec_rad), be(6, &frame_emission),
                    be(7, &gi_hit_pos), be(8, &gi_hit_norm),
                    be(9, &gbuf_pos_t[cur]), be(10, &gbuf_mat[cur]),
                    be(11, &debug_bin_ids), be(12, counters_buf),
                ],
            })
        });
        let bin_bg = std::array::from_fn(|b| {
            let src = b % 2;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_02_bin_{b}")),
                layout: bin_bgl,
                entries: &[
                    be(0, uniform_buf), be(1, &bounce_sorted_bufs[b]), be(2, &queue_geo[src]), be(3, counters_buf),
                    be(4, &ray_bin_keys), be(5, bin_counts_buf), be(6, bin_offsets_buf), be(7, bin_cursors_buf), be(8, &sorted_indices),
                ],
            })
        });
        let isect_sorted_bg = std::array::from_fn(|b| {
            let src = b % 2;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_03_isect_s_{b}")),
                layout: isect_bgl,
                entries: &[
                    be(0, uniform_buf), be(1, &bounce_sorted_bufs[b]), be(2, nodes_buf), be(3, cell_geo_buf),
                    be(4, &queue_geo[src]), be(5, &sorted_indices), be(6, &hit_queue), be(7, &miss_queue), be(8, counters_buf),
                ],
            })
        });
        let isect_unsorted_bg = std::array::from_fn(|b| {
            let src = b % 2;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_03_isect_u_{b}")),
                layout: isect_bgl,
                entries: &[
                    be(0, uniform_buf), be(1, &bounce_unsorted_bufs[b]), be(2, nodes_buf), be(3, cell_geo_buf),
                    be(4, &queue_geo[src]), be(5, &sorted_indices), be(6, &hit_queue), be(7, &miss_queue), be(8, counters_buf),
                ],
            })
        });
        let isect_diag_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_03_isect_diag"),
            layout: isect_diag_bgl,
            entries: &[be(0, uniform_buf), be(1, nodes_buf), be(2, cell_geo_buf), be(3, &queue_geo[0]), be(4, &diag_hits)],
        });
        let shadow_bg = std::array::from_fn(|b| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_03b_shadow_{b}")),
                layout: shadow_bgl,
                entries: &[
                    be(0, uniform_buf), be(1, &bounce_unsorted_bufs[b]), be(2, nodes_buf), be(3, cell_geo_buf),
                    be(4, &shadow_queue), be(5, counters_buf), be(6, &frame_diff_dir), be(7, &frame_gi_rad),
                    be(8, &frame_spec_rad), be(9, cache_accum_buf),
                ],
            })
        });
        let shade_bg = std::array::from_fn(|cur| {
            std::array::from_fn(|b| {
                let src = b % 2;
                let dst = 1 - src;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("bg_04_shade_{cur}_{b}")),
                    layout: shade_bgl,
                    entries: &[
                        be(0, uniform_buf), be(1, &bounce_unsorted_bufs[b]), be(2, cell_mat_buf),
                        be(3, &queue_geo[src]), be(4, &queue_state[src]), be(5, &hit_queue),
                        be(6, &queue_geo[dst]), be(7, &queue_state[dst]), be(8, &shadow_queue),
                        be(9, &frame_diff_dir), be(10, &frame_gi_rad), be(11, &frame_spec_rad), be(12, &frame_emission),
                        be(13, &gi_hit_pos), be(14, &gi_hit_norm), be(15, &gbuf_pos_t[cur]), be(16, &gbuf_mat[cur]),
                        be(17, &debug_bin_ids), be(18, counters_buf), be(19, cache_meta_buf), be(20, cache_rad_buf), be(21, cache_accum_buf),
                        wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(bn_view) },
                    ],
                })
            })
        });
        let miss_bg = std::array::from_fn(|b| {
            let src = b % 2;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_04_miss_{b}")),
                layout: miss_bgl,
                entries: &[
                    be(0, &bounce_unsorted_bufs[b]), be(1, &queue_geo[src]), be(2, &queue_state[src]),
                    be(3, &miss_queue), be(4, counters_buf), be(5, &frame_gi_rad), be(6, &frame_spec_rad), be(7, &frame_emission),
                ],
            })
        });
        let shade_diag_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_04_shade_diag"),
            layout: shade_diag_bgl,
            entries: &[
                be(0, uniform_buf), be(1, nodes_buf), be(2, cell_geo_buf), be(3, cell_mat_buf),
                be(4, &queue_geo[0]), be(5, &diag_hits), be(6, cache_meta_buf), be(7, cache_rad_buf),
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&hdr_view) },
            ],
        });
        let restir_bg = std::array::from_fn(|cur| {
            let prev = 1 - cur;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_05_restir_{cur}")),
                layout: restir_bgl,
                entries: &[
                    be(0, uniform_buf),
                    be(1, &gbuf_pos_t[cur]), be(2, &gbuf_mat[cur]), be(3, &gbuf_pos_t[prev]), be(4, &gbuf_mat[prev]),
                    be(5, &gi_hit_pos), be(6, &gi_hit_norm), be(7, &frame_gi_rad), be(8, &res_ping[prev]),
                    be(9, &res_mid), be(10, &res_ping[cur]), be(11, &demod_gi_out),
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(bn_view) },
                ],
            })
        });
        let svgf_temporal_bg = std::array::from_fn(|cur| {
            let prev = 1 - cur;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bg_06_svgf_temp_{cur}")),
                layout: svgf_temporal_bgl,
                entries: &[
                    be(0, uniform_buf),
                    be(1, &gbuf_pos_t[cur]), be(2, &gbuf_mat[cur]), be(3, &gbuf_pos_t[prev]), be(4, &gbuf_mat[prev]),
                    be(5, &frame_diff_dir), be(6, &demod_gi_out), be(7, &frame_spec_rad), be(8, &frame_emission),
                    be(9, &svgf_diff[prev]), be(10, &svgf_hist[prev]), be(11, &spec_stab[prev]),
                    be(12, &svgf_diff[cur]), be(13, &svgf_hist[cur]), be(14, &spec_stab[cur]),
                    wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                ],
            })
        });
        let atrous_bg = std::array::from_fn(|cur| {
            std::array::from_fn(|i| {
                let (inp, outp) = match i {
                    0 => (&svgf_diff[cur], &atrous_tmp[0]),
                    1 => (&atrous_tmp[0], &atrous_tmp[1]),
                    2 => (&atrous_tmp[1], &atrous_tmp[0]),
                    _ => (&atrous_tmp[0], &atrous_tmp[1]),
                };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("bg_06_atrous_{cur}_{i}")),
                    layout: atrous_bgl,
                    entries: &[
                        be(0, uniform_buf), be(1, &atrous_uniform_bufs[i]),
                        be(2, &gbuf_pos_t[cur]), be(3, &gbuf_mat[cur]),
                        be(4, inp), be(5, &spec_stab[cur]), be(6, &frame_emission), be(7, outp),
                        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                    ],
                })
            })
        });
        let accum_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_05_accum"),
            layout: accum_bgl,
            entries: &[
                be(0, uniform_buf),
                be(1, &frame_diff_dir), be(2, &frame_gi_rad), be(3, &frame_spec_rad), be(4, &frame_emission),
                be(5, &debug_bin_ids), be(6, &accum_buf),
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&hdr_view) },
            ],
        });
        let display_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_display"),
            layout: display_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                be(1, display_uniform_buf),
            ],
        });

        ScreenResources {
            width, height, queue_geo, queue_state, hit_queue, miss_queue, shadow_queue, diag_hits,
            ray_bin_keys, sorted_indices, frame_diff_dir, frame_gi_rad, frame_spec_rad, frame_emission,
            gi_hit_pos, gi_hit_norm, demod_gi_out, gbuf_pos_t, gbuf_mat, res_ping, res_mid,
            svgf_diff, svgf_hist, spec_stab, atrous_tmp, accum_buf, debug_bin_ids, hdr_tex, hdr_view,
            primary_bg, bin_bg, isect_sorted_bg, isect_unsorted_bg, isect_diag_bg, shadow_bg,
            shade_bg, miss_bg, shade_diag_bg, restir_bg, svgf_temporal_bg, atrous_bg, accum_bg, display_bg,
        }
    }

    pub fn reset_accumulation(&mut self) {
        self.accum_count = 0;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 || (width == self.screen.width && height == self.screen.height) {
            return;
        }
        self.reconfigure_surface(width, height);
    }

    pub fn reconfigure_surface(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let (Some(surf), Some(cfg)) = (&self.surface, &mut self.surface_config) {
            cfg.width = width;
            cfg.height = height;
            surf.configure(&self.device, cfg);
        }
        if width != self.screen.width || height != self.screen.height {
            self.screen = Self::create_screen_resources(
                &self.device, &self.queue, width, height,
                &self.uniform_buf, &self.display_uniform_buf, &self.bounce_sorted_bufs, &self.bounce_unsorted_bufs, &self.atrous_uniform_bufs,
                &self.nodes_buf, &self.cell_geo_buf, &self.cell_mat_buf, &self.counters_buf, &self.bin_counts_buf, &self.bin_offsets_buf, &self.bin_cursors_buf,
                &self.cache_meta_buf, &self.cache_rad_buf, &self.cache_accum_buf, &self.bn_view,
                &self.primary_bgl, &self.bin_bgl, &self.isect_bgl, &self.isect_diag_bgl, &self.shadow_bgl, &self.shade_bgl, &self.miss_bgl, &self.shade_diag_bgl,
                &self.restir_bgl, &self.svgf_temporal_bgl, &self.atrous_bgl, &self.accum_bgl, &self.display_bgl,
            );
            self.accum_count = 0;
        }
    }

    pub fn size(&self) -> (u32, u32) { (self.screen.width, self.screen.height) }

    pub fn gpu_timings(&self) -> GpuPassTimings {
        self.profiler.as_ref().map(|p| p.latest).unwrap_or_default()
    }

    fn upload_uniforms(&mut self, camera: &mut OrbitCamera, cfg: FrameConfig) -> usize {
        let cur_slot = (self.frame_index as usize) & 1;
        let w = self.screen.width;
        let h = self.screen.height;
        let aspect = w as f32 / h.max(1) as f32;
        let vp = camera.view_proj(aspect);
        let prev_vp = if camera.has_prev { camera.prev_view_proj } else { vp };
        camera.prev_view_proj = vp;
        camera.has_prev = true;

        self.accum_count = self.accum_count.saturating_add(1);
        let (cam_pos, cam_right, cam_up, cam_fwd) = camera.basis();
        let mut flags = 0u32;
        if cfg.bin_enabled { flags |= FLAG_BINNING_ENABLED; }
        if cfg.cache_enabled { flags |= FLAG_CACHE_ENABLED; }
        if cfg.restir_enabled { flags |= FLAG_RESTIR_ENABLED; }
        if cfg.svgf_enabled { flags |= FLAG_SVGF_ENABLED; }
        if cfg.rt_mode { flags |= FLAG_RT_MODE; }

        let uniforms = FrameUniforms {
            view_proj: vp.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            cam_pos: cam_pos.extend(1.0).to_array(),
            cam_right: cam_right.extend(0.0).to_array(),
            cam_up: cam_up.extend(0.0).to_array(),
            cam_fwd: cam_fwd.extend(0.0).to_array(),
            light_pos: self.light.position.extend(self.light.intensity).to_array(),
            light_size: self.light.half_extents.extend(self.start_time.elapsed().as_secs_f32()).to_array(),
            light_color: self.light.color.extend(self.light.cache_min_alpha()).to_array(),
            light_dir: self.light.direction.extend(if self.light.is_dynamic() { 1.0 } else { 0.0 }).to_array(),
            params0: [w, h, self.active_res, cfg.debug_mode],
            params1: [self.frame_index, flags, cfg.max_bounces as u32, self.accum_count],
            params2: [WORLD_SIZE, self.cell_size, (camera.fov_y_radians * 0.5).tan(), aspect],
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let du = DisplayUniforms {
            debug_mode: cfg.debug_mode,
            apply_gamma: u32::from(!self.surface_format.has_srgb_suffix()),
            exposure: 1.0,
            _pad: 0.0,
        };
        self.queue.write_buffer(&self.display_uniform_buf, 0, bytemuck::bytes_of(&du));
        self.frame_index = self.frame_index.wrapping_add(1);
        cur_slot
    }

    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        cur_slot: usize,
        cfg: FrameConfig,
        record_timestamps: bool,
    ) -> usize {
        let w = self.screen.width;
        let h = self.screen.height;
        let wg_x = w.div_ceil(8);
        let wg_y = h.div_ceil(8);
        let ray_groups_64 = (w * h).div_ceil(64);
        let prof = self.profiler.as_ref().filter(|_| record_timestamps);
        let is_diag = is_diag_mode(cfg.debug_mode);
        let total_bounces = if cfg.rt_mode && !is_diag {
            (cfg.max_bounces + 2).min(MAX_TOTAL_BOUNCES)
        } else {
            cfg.max_bounces.clamp(1, MAX_TOTAL_BOUNCES)
        };

        encoder.clear_buffer(&self.counters_buf, 0, None);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("01_primary"),
                timestamp_writes: prof.map(|p| p.pass_writes(0, 1)),
            });
            pass.set_pipeline(&self.primary_pipe);
            pass.set_bind_group(0, &self.screen.primary_bg[cur_slot], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if is_diag {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("03_intersect_diag"),
                    timestamp_writes: prof.map(|p| p.pass_writes(6, 7)),
                });
                pass.set_pipeline(&self.isect_diag_pipe);
                pass.set_bind_group(0, &self.screen.isect_diag_bg, &[]);
                pass.dispatch_workgroups(ray_groups_64, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("04_shade_diag"),
                    timestamp_writes: prof.map(|p| p.pass_writes(2, 3)),
                });
                pass.set_pipeline(&self.shade_diag_pipe);
                pass.set_bind_group(0, &self.screen.shade_diag_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        } else {
            for b in 0..total_bounces {
                let ts_base = (24 + b * 14) as u32;
                let slot_bin_args = ((b * 4 + 0) * 16) as u64;
                let slot_isect_args = ((b * 4 + 1) * 16) as u64;
                let slot_shade_args = ((b * 4 + 2) * 16) as u64;
                let slot_shadow_args = ((b * 4 + 3) * 16) as u64;
                let slot_miss_args = ((24 + b) * 16) as u64;

                if b >= 1 {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prep_bin_isect"), timestamp_writes: None });
                        pass.set_pipeline(&self.prepare_bin_isect_pipe);
                        pass.set_bind_group(0, &self.prepare_bg[b], &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    if cfg.bin_enabled {
                        {
                            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("02_bin_hist"), timestamp_writes: prof.map(|p| p.pass_writes(ts_base, ts_base + 1)) });
                            pass.set_pipeline(&self.bin_hist_pipe);
                            pass.set_bind_group(0, &self.screen.bin_bg[b], &[]);
                            pass.dispatch_workgroups_indirect(&self.indirect_args_buf, slot_bin_args);
                        }
                        {
                            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("02_bin_scan"), timestamp_writes: prof.map(|p| p.pass_writes(ts_base + 2, ts_base + 3)) });
                            pass.set_pipeline(&self.bin_scan_pipe);
                            pass.set_bind_group(0, &self.screen.bin_bg[b], &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                        {
                            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("02_bin_scatter"), timestamp_writes: prof.map(|p| p.pass_writes(ts_base + 4, ts_base + 5)) });
                            pass.set_pipeline(&self.bin_scatter_pipe);
                            pass.set_bind_group(0, &self.screen.bin_bg[b], &[]);
                            pass.dispatch_workgroups_indirect(&self.indirect_args_buf, slot_bin_args);
                        }
                    }
                }

                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("03_intersect"), timestamp_writes: prof.map(|p| p.pass_writes(ts_base + 6, ts_base + 7)) });
                    pass.set_pipeline(&self.isect_pipe);
                    let bg = if b >= 1 && cfg.bin_enabled { &self.screen.isect_sorted_bg[b] } else { &self.screen.isect_unsorted_bg[b] };
                    pass.set_bind_group(0, bg, &[]);
                    if b == 0 {
                        pass.dispatch_workgroups(ray_groups_64, 1, 1);
                    } else {
                        pass.dispatch_workgroups_indirect(&self.indirect_args_buf, slot_isect_args);
                    }
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prep_shade_miss"), timestamp_writes: None });
                    pass.set_pipeline(&self.prepare_shade_miss_pipe);
                    pass.set_bind_group(0, &self.prepare_bg[b], &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("04_shade"), timestamp_writes: prof.map(|p| p.pass_writes(ts_base + 8, ts_base + 9)) });
                    pass.set_pipeline(&self.shade_pipe);
                    pass.set_bind_group(0, &self.screen.shade_bg[cur_slot][b], &[]);
                    pass.dispatch_workgroups_indirect(&self.indirect_args_buf, slot_shade_args);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prep_shadow"), timestamp_writes: None });
                    pass.set_pipeline(&self.prepare_shadow_pipe);
                    pass.set_bind_group(0, &self.prepare_bg[b], &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("03b_shadow_anyhit"), timestamp_writes: prof.map(|p| p.pass_writes(ts_base + 10, ts_base + 11)) });
                    pass.set_pipeline(&self.shadow_pipe);
                    pass.set_bind_group(0, &self.screen.shadow_bg[b], &[]);
                    pass.dispatch_workgroups_indirect(&self.indirect_args_buf, slot_shadow_args);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("04_shade_miss"), timestamp_writes: prof.map(|p| p.pass_writes(ts_base + 12, ts_base + 13)) });
                    pass.set_pipeline(&self.miss_pipe);
                    pass.set_bind_group(0, &self.screen.miss_bg[b], &[]);
                    pass.dispatch_workgroups_indirect(&self.indirect_args_buf, slot_miss_args);
                }
            }

            if cfg.cache_enabled {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("radiance_cache_resolve"),
                    timestamp_writes: prof.map(|p| p.pass_writes(8, 9)),
                });
                pass.set_pipeline(&self.rcache_pipe);
                pass.set_bind_group(0, &self.rcache_bg, &[]);
                pass.dispatch_workgroups((CACHE_CAPACITY as u32).div_ceil(256), 1, 1);
            }

            let use_rt_post = cfg.rt_mode && (cfg.debug_mode == 0 || cfg.debug_mode == 8);
            if use_rt_post {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir_temporal"),
                        timestamp_writes: prof.map(|p| p.pass_writes(10, 11)),
                    });
                    pass.set_pipeline(&self.restir_temp_pipe);
                    pass.set_bind_group(0, &self.screen.restir_bg[cur_slot], &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                if cfg.restir_enabled {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir_spatial"),
                        timestamp_writes: prof.map(|p| p.pass_writes(12, 13)),
                    });
                    pass.set_pipeline(&self.restir_spat_pipe);
                    pass.set_bind_group(0, &self.screen.restir_bg[cur_slot], &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("06_svgf_temporal"),
                        timestamp_writes: prof.map(|p| p.pass_writes(14, 15)),
                    });
                    pass.set_pipeline(&self.svgf_temp_pipe);
                    pass.set_bind_group(0, &self.screen.svgf_temporal_bg[cur_slot], &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                if cfg.svgf_enabled && cfg.debug_mode != 8 {
                    for i in 0..ATROUS_PASSES {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("06_svgf_atrous"),
                            timestamp_writes: prof.map(|p| p.pass_writes((16 + i * 2) as u32, (17 + i * 2) as u32)),
                        });
                        pass.set_pipeline(&self.atrous_pipe);
                        pass.set_bind_group(0, &self.screen.atrous_bg[cur_slot][i], &[]);
                        pass.dispatch_workgroups(wg_x, wg_y, 1);
                    }
                }
            } else {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("05_accumulate"),
                    timestamp_writes: prof.map(|p| p.pass_writes(2, 3)),
                });
                pass.set_pipeline(&self.accum_pipe);
                pass.set_bind_group(0, &self.screen.accum_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("display"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: prof.map(|p| p.render_writes(4, 5)),
                multiview_mask: None,
            });
            pass.set_pipeline(&self.display_pipe);
            pass.set_bind_group(0, &self.screen.display_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        total_bounces
    }

    /// Renders one frame into any caller-provided `wgpu::TextureView` (for custom engines/compositors).
    pub fn render_to_texture(
        &mut self,
        camera: &mut OrbitCamera,
        cfg: FrameConfig,
        target_view: &wgpu::TextureView,
    ) {
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.last_frame_time).as_secs_f32().clamp(0.0, 0.1);
        self.last_frame_time = now;
        if self.light.animated {
            self.light.advance(dt);
            if !cfg.rt_mode {
                self.accum_count = 0;
            }
        } else if self.light.dirty_frames > 0 {
            self.light.dirty_frames -= 1;
        }
        if let Some(ref mut prof) = self.profiler {
            prof.try_read_ready(&self.device);
        }
        let cur_slot = self.upload_uniforms(camera, cfg);
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame_encoder") });
        let record_ts = self.profiler.as_ref().is_some_and(TimestampProfiler::can_record);
        let is_diag = is_diag_mode(cfg.debug_mode);
        let total_b = self.encode_passes(&mut encoder, target_view, cur_slot, cfg, record_ts);
        if record_ts {
            if let Some(ref mut prof) = self.profiler {
                prof.resolve_and_schedule(&mut encoder, &self.counters_buf, cfg, total_b, is_diag);
            }
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    pub fn render_frame(&mut self, camera: &mut OrbitCamera, cfg: FrameConfig) -> bool {
        let surface = self.surface.as_ref().expect("window surface required");
        let output = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => return true,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Validation => return false,
        };
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_to_texture(camera, cfg, &view);
        self.queue.present(output);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_headless_capture(
        &mut self,
        camera: &mut OrbitCamera,
        cfg: FrameConfig,
        prewarm_cache_frames: u32,
        orbit_frames: u32,
        capture_path: Option<&Path>,
        spp: u32,
        warmup_frames: u32,
        measure_frames: u32,
    ) -> (GpuPassTimings, (u8, u8, u8), f64) {
        let w = self.screen.width;
        let h = self.screen.height;
        let target_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless_target"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: self.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let is_diag = is_diag_mode(cfg.debug_mode);

        // Start orbit sweep cleanly on the left side of the open Cornell room so motion stays well-framed.
        if orbit_frames > 0 {
            camera.yaw = -0.30;
            camera.has_prev = false;
        }

        // Optional world-space cache prewarm.
        if prewarm_cache_frames > 0 && cfg.cache_enabled {
            let warm_cfg = FrameConfig { debug_mode: 0, max_bounces: cfg.max_bounces.max(2), ..cfg };
            for i in 0..prewarm_cache_frames {
                let s = self.upload_uniforms(camera, warm_cfg);
                let mut enc = self.device.create_command_encoder(&Default::default());
                self.encode_passes(&mut enc, &target_view, s, warm_cfg, false);
                self.queue.submit(std::iter::once(enc.finish()));
                if i % 8 == 7 { let _ = self.device.poll(wgpu::PollType::wait_indefinitely()); }
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }

        let mut acc = GpuPassTimings::default();
        let mut count = 0u32;

        if orbit_frames > 0 {
            // Sweep yaw across the open front of the room (-0.30 -> +0.30 rad) and capture mid-motion.
            let yaw_step = (0.60 / (orbit_frames as f32)).min(0.035);
            self.reset_accumulation();
            for i in 0..orbit_frames {
                camera.yaw += yaw_step;
                if self.light.animated {
                    self.light.advance(0.08);
                }
                let s = self.upload_uniforms(camera, cfg);
                let mut enc = self.device.create_command_encoder(&Default::default());
                let record_ts = self.profiler.is_some() && i + 8 >= orbit_frames;
                let tb = self.encode_passes(&mut enc, &target_view, s, cfg, record_ts);
                if record_ts {
                    if let Some(ref mut prof) = self.profiler {
                        prof.resolve_and_schedule(&mut enc, &self.counters_buf, cfg, tb, is_diag);
                    }
                }
                self.queue.submit(std::iter::once(enc.finish()));
                if record_ts {
                    if let Some(ref mut prof) = self.profiler {
                        let t = prof.wait_and_read_last(&self.device);
                        if t.valid {
                            acc.primary_ms += t.primary_ms; acc.bin_ms += t.bin_ms; acc.isect_ms += t.isect_ms;
                            acc.shade_ms += t.shade_ms; acc.shadow_ms += t.shadow_ms; acc.rcache_ms += t.rcache_ms;
                            acc.restir_ms += t.restir_ms; acc.svgf_ms += t.svgf_ms; acc.accum_ms += t.accum_ms;
                            acc.display_ms += t.display_ms; acc.total_rays += t.total_rays; acc.secondary_rays += t.secondary_rays;
                            acc.shadow_rays += t.shadow_rays; acc.cache_hits += t.cache_hits; acc.cache_queries += t.cache_queries;
                            count += 1;
                        }
                    }
                } else {
                    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                }
            }
        } else {
            // Static warmup + timing benchmark + optional multi-SPP capture.
            self.reset_accumulation();
            for _ in 0..warmup_frames {
                if self.light.animated {
                    self.light.advance(0.06);
                }
                let s = self.upload_uniforms(camera, cfg);
                let mut enc = self.device.create_command_encoder(&Default::default());
                self.encode_passes(&mut enc, &target_view, s, cfg, false);
                self.queue.submit(std::iter::once(enc.finish()));
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

            for _ in 0..measure_frames.max(1) {
                if self.light.animated {
                    self.light.advance(0.06);
                }
                let s = self.upload_uniforms(camera, cfg);
                let mut enc = self.device.create_command_encoder(&Default::default());
                let record_ts = self.profiler.is_some();
                let tb = self.encode_passes(&mut enc, &target_view, s, cfg, record_ts);
                if record_ts {
                    if let Some(ref mut prof) = self.profiler {
                        prof.resolve_and_schedule(&mut enc, &self.counters_buf, cfg, tb, is_diag);
                    }
                }
                self.queue.submit(std::iter::once(enc.finish()));
                if let Some(ref mut prof) = self.profiler {
                    let t = prof.wait_and_read_last(&self.device);
                    if t.valid {
                        acc.primary_ms += t.primary_ms; acc.bin_ms += t.bin_ms; acc.isect_ms += t.isect_ms;
                        acc.shade_ms += t.shade_ms; acc.shadow_ms += t.shadow_ms; acc.rcache_ms += t.rcache_ms;
                        acc.restir_ms += t.restir_ms; acc.svgf_ms += t.svgf_ms; acc.accum_ms += t.accum_ms;
                        acc.display_ms += t.display_ms; acc.total_rays += t.total_rays; acc.secondary_rays += t.secondary_rays;
                        acc.shadow_rays += t.shadow_rays; acc.cache_hits += t.cache_hits; acc.cache_queries += t.cache_queries;
                        count += 1;
                    }
                } else {
                    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                }
            }

            if capture_path.is_some() && !is_diag && spp > 0 && !cfg.rt_mode {
                self.reset_accumulation();
                for i in 0..spp {
                    let s = self.upload_uniforms(camera, cfg);
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    self.encode_passes(&mut enc, &target_view, s, cfg, false);
                    self.queue.submit(std::iter::once(enc.finish()));
                    if i % 8 == 7 { let _ = self.device.poll(wgpu::PollType::wait_indefinitely()); }
                }
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            }
        }

        if count > 0 {
            let inv = 1.0 / count as f64;
            acc.primary_ms *= inv; acc.bin_ms *= inv; acc.isect_ms *= inv; acc.shade_ms *= inv;
            acc.shadow_ms *= inv; acc.rcache_ms *= inv; acc.restir_ms *= inv; acc.svgf_ms *= inv;
            acc.accum_ms *= inv; acc.display_ms *= inv;
            acc.total_rays /= count as u64; acc.secondary_rays /= count as u64;
            acc.shadow_rays /= count as u64; acc.cache_hits /= count as u64; acc.cache_queries /= count as u64;
            acc.valid = true;
        }

        // Read back frame.
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = (w * 4).div_ceil(align) * align;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture_readback"),
            size: (padded_bpr as u64) * (h as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &target_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded_bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(std::iter::once(enc.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().expect("readback map");
        let mapped = slice.get_mapped_range().expect("readback range");
        let is_bgra = matches!(self.surface_format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);

        let mut sum_luma = 0.0f64;
        let mut center_rgb = (0u8, 0u8, 0u8);
        let mut out_bmp = capture_path.map(|p| {
            let mut bw = BufWriter::new(File::create(p).expect("create BMP"));
            let row_stride = (w * 3).div_ceil(4) * 4;
            let img_size = row_stride * h;
            bw.write_all(b"BM").unwrap();
            bw.write_all(&(54 + img_size).to_le_bytes()).unwrap();
            bw.write_all(&0u32.to_le_bytes()).unwrap();
            bw.write_all(&54u32.to_le_bytes()).unwrap();
            bw.write_all(&40u32.to_le_bytes()).unwrap();
            bw.write_all(&w.to_le_bytes()).unwrap();
            bw.write_all(&h.to_le_bytes()).unwrap();
            bw.write_all(&1u16.to_le_bytes()).unwrap();
            bw.write_all(&24u16.to_le_bytes()).unwrap();
            bw.write_all(&0u32.to_le_bytes()).unwrap();
            bw.write_all(&img_size.to_le_bytes()).unwrap();
            bw.write_all(&2835u32.to_le_bytes()).unwrap();
            bw.write_all(&2835u32.to_le_bytes()).unwrap();
            bw.write_all(&0u32.to_le_bytes()).unwrap();
            bw.write_all(&0u32.to_le_bytes()).unwrap();
            bw
        });
        let row_pad = ((w * 3).div_ceil(4) * 4 - w * 3) as usize;
        let pad_bytes = [0u8; 4];
        for y_rev in 0..h {
            let y = h - 1 - y_rev;
            let rs = (y * padded_bpr) as usize;
            let row = &mapped[rs..rs + (w * 4) as usize];
            for x in 0..w {
                let off = (x * 4) as usize;
                let (r, g, b) = if is_bgra { (row[off + 2], row[off + 1], row[off]) } else { (row[off], row[off + 1], row[off + 2]) };
                sum_luma += 0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64;
                if x == w / 2 && y == h / 2 { center_rgb = (r, g, b); }
                if let Some(ref mut bw) = out_bmp { bw.write_all(&[b, g, r]).unwrap(); }
            }
            if let Some(ref mut bw) = out_bmp { if row_pad > 0 { bw.write_all(&pad_bytes[..row_pad]).unwrap(); } }
        }
        if let Some(ref mut bw) = out_bmp { bw.flush().unwrap(); }
        drop(mapped);
        readback.unmap();
        (acc, center_rgb, sum_luma / ((w as f64) * (h as f64)))
    }
}
