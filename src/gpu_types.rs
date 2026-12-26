use bytemuck::{Pod, Zeroable};

pub const TREE_CAPACITY: u32 = 1024;
pub const WORLD_SIZE: f32 = 10.0;
pub const LEAF_FLAG: u32 = 0x8000_0000;
pub const PLANE_D_MAX: f32 = 0.875;
pub const MAX_BOUNCES: usize = 4;
pub const MAX_TOTAL_BOUNCES: usize = 6; // max_bounces + up to 2 specular continuation bounces
pub const BIN_COUNT: usize = 256;

/// Spatial Hash Radiance Cache capacity (2^20 = 1,048,576 slots, 56 MB persistent).
pub const CACHE_CAPACITY: usize = 1 << 20;
pub const CACHE_META_BYTES: u64 = (CACHE_CAPACITY as u64) * 8;
pub const CACHE_RAD_BYTES: u64 = (CACHE_CAPACITY as u64) * 16;
pub const CACHE_ACCUM_BYTES: u64 = (CACHE_CAPACITY as u64) * 32;

pub const COARSE_INSIDE_FLAG: u32 = 1 << 16;
pub const COARSE_EMISSIVE_FLAG: u32 = 1 << 17;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct Node64 {
    pub mask_lo: u32,
    pub mask_hi: u32,
    pub child_ptr: u32,
    pub coarse_sdf: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CellGeo {
    pub packed_normal_d: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CellMat {
    pub albedo_roughness: u32,
    pub emission_metallic: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RayGeo {
    pub orig_tmin: [f32; 4],
    pub dir_tmax: [f32; 4],
}

/// 24-byte ray state payload (SoA: Shade & Miss Resolve only).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RayState {
    pub pixel_idx: u32,
    pub throughput_rg: u32,
    pub throughput_b_flags: u32, // low16: f16(b), high16: flags (spec/diff/ext_used)
    pub rng_state: u32,
    pub pdf_prev: f32,
    pub parent_cache_slot: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct HitRecord {
    pub t: f32,
    pub cell_index: u32,
    pub normal_oct: u32,
    pub ray_id: u32,
}

/// 48-byte decoupled shadow ray (SoA ShadowQueue -> 03b_shadow_anyhit.wgsl).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShadowRay {
    pub orig_tmax: [f32; 4],
    pub dir_contrib_rg: [f32; 4],
    pub payload: [u32; 4], // x = pixel_idx, y = f16(sb, ib), z = cache_slot | (channel << 28), w = f16(ir, ig)
}

/// 48-byte ReSTIR GI reservoir per pixel.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct Reservoir {
    pub sample_pos_m: [f32; 4],     // xyz = bounce-1 hit pos, w = M
    pub sample_norm_wsum: [f32; 4], // xyz = bounce-1 hit normal, w = w_sum
    pub sample_rad_w: [f32; 4],     // xyz = outgoing radiance L_o at hit, w = W
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub light_pos: [f32; 4],    // xyz = center, w = intensity
    pub light_size: [f32; 4],   // xyz = half_extents, w = elapsed_time
    pub light_color: [f32; 4],  // xyz = RGB emission, w = cache_min_alpha
    pub light_dir: [f32; 4],    // xyz = emission normal, w = is_dynamic_light (0/1)
    pub params0: [u32; 4], // x = width, y = height, z = active_res, w = debug_mode
    pub params1: [u32; 4], // x = frame_index, y = flags, z = max_bounces, w = accum_count
    pub params2: [f32; 4], // x = world_size, y = cell_size, z = tan_half_fov, w = aspect
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BounceUniforms {
    pub bounce: u32,
    pub use_sorted: u32,
    pub bin_enabled: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct AtrousUniforms {
    pub step_size: u32,
    pub is_final: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Layout of `counters` buffer (32 x u32 = 128 bytes):
/// - [0..=6]:   live_count[b]
/// - [8..=13]:  hit_count[b]
/// - [16..=21]: miss_count[b]
/// - [24..=29]: shadow_count[b]
/// - [30]:      cache_hits
/// - [31]:      cache_queries
pub const COUNTERS_U32_COUNT: usize = 32;
pub const COUNTER_LIVE_BASE: usize = 0;
pub const COUNTER_SHADOW_BASE: usize = 24;
pub const COUNTER_CACHE_HITS: usize = 30;
pub const COUNTER_CACHE_QUERIES: usize = 31;

/// Layout of `indirect_args` buffer (32 slots x 16 bytes = 512 bytes):
/// - slot b*4 + 0: bin args (b in 0..6)
/// - slot b*4 + 1: isect args
/// - slot b*4 + 2: shade args
/// - slot b*4 + 3: shadow args
/// - slot 24 + b:  miss args
pub const INDIRECT_SLOT_COUNT: usize = 32;

pub const FLAG_BINNING_ENABLED: u32 = 1 << 1;
pub const FLAG_CACHE_ENABLED: u32 = 1 << 2;
pub const FLAG_RESTIR_ENABLED: u32 = 1 << 3;
pub const FLAG_SVGF_ENABLED: u32 = 1 << 4;
pub const FLAG_RT_MODE: u32 = 1 << 5; // 1 = Real-Time (ReSTIR + SVGF + Specular Cont.), 0 = Reference PT

#[inline]
pub fn pack_oct12(n: glam::Vec3) -> (u32, u32) {
    let n = n.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let mut ox = n.x / l1.max(1e-8);
    let mut oy = n.y / l1.max(1e-8);
    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    let ix = ((ox * 0.5 + 0.5).clamp(0.0, 1.0) * 4095.0).round() as u32;
    let iy = ((oy * 0.5 + 0.5).clamp(0.0, 1.0) * 4095.0).round() as u32;
    (ix & 0x0FFF, iy & 0x0FFF)
}

#[cfg(test)]
#[inline]
pub fn unpack_oct12(packed: u32) -> glam::Vec3 {
    let ix = (packed & 0x0FFF) as f32 / 4095.0;
    let iy = ((packed >> 12) & 0x0FFF) as f32 / 4095.0;
    let ox = ix * 2.0 - 1.0;
    let oy = iy * 2.0 - 1.0;
    let oz = 1.0 - ox.abs() - oy.abs();
    let (mut x, mut y) = (ox, oy);
    if oz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        x = (1.0 - oy.abs()) * sx;
        y = (1.0 - ox.abs()) * sy;
    }
    glam::Vec3::new(x, y, oz).normalize_or_zero()
}

#[inline]
pub fn pack_cell_geo(normal: glam::Vec3, d_local_cells: f32) -> CellGeo {
    let (ox, oy) = pack_oct12(normal);
    let qd = ((d_local_cells / PLANE_D_MAX).clamp(-1.0, 1.0) * 127.0).round() as i8;
    let d_bits = (qd as u8) as u32;
    CellGeo {
        packed_normal_d: ox | (oy << 12) | (d_bits << 24),
    }
}

#[cfg(test)]
#[inline]
pub fn unpack_plane_d(packed: u32) -> f32 {
    let d_byte = ((packed >> 24) & 0xFF) as u8;
    let d_i8 = d_byte as i8;
    (d_i8 as f32 / 127.0) * PLANE_D_MAX
}

#[inline]
pub fn pack_rgba8(rgb: glam::Vec3, a: f32) -> u32 {
    let r = (rgb.x.clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (rgb.y.clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (rgb.z.clamp(0.0, 1.0) * 255.0).round() as u32;
    let a = (a.clamp(0.0, 1.0) * 255.0).round() as u32;
    r | (g << 8) | (b << 16) | (a << 24)
}

#[inline]
pub fn pack_emission_metallic(emission: glam::Vec3, metallic: f32) -> u32 {
    let m = (metallic.clamp(0.0, 1.0) * 255.0).round() as u32;
    let r = emission.x.max(0.0);
    let g = emission.y.max(0.0);
    let b = emission.z.max(0.0);
    let max_c = r.max(g).max(b);
    if max_c <= 1e-6 {
        return m << 24;
    }

    let mut exp = max_c.log2().floor() as i32;
    exp = exp.clamp(-15, 47);
    let mut scale = ((5 - exp) as f32).exp2();
    let mut rq = (r * scale).round() as i32;
    let mut gq = (g * scale).round() as i32;
    let mut bq = (b * scale).round() as i32;
    if rq.max(gq).max(bq) >= 64 && exp < 47 {
        exp += 1;
        scale *= 0.5;
        rq = (r * scale).round() as i32;
        gq = (g * scale).round() as i32;
        bq = (b * scale).round() as i32;
    }
    let rq = rq.clamp(0, 63) as u32;
    let gq = gq.clamp(0, 63) as u32;
    let bq = bq.clamp(0, 63) as u32;
    let biased_exp = (exp + 16).clamp(1, 63) as u32;
    rq | (gq << 6) | (bq << 12) | (biased_exp << 18) | (m << 24)
}

#[inline]
pub fn pack_coarse_sdf(sdf_cells: f32, has_emissive: bool) -> u32 {
    let dist_q = (sdf_cells.abs() * 16.0).round().clamp(0.0, 65535.0) as u32;
    let mut flags = 0u32;
    if sdf_cells < 0.0 {
        flags |= COARSE_INSIDE_FLAG;
    }
    if has_emissive {
        flags |= COARSE_EMISSIVE_FLAG;
    }
    dist_q | flags
}
