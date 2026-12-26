use glam::{Vec2, Vec3};

pub const LIGHT_CENTER: Vec3 = Vec3::new(5.0, 8.64, 4.65);
pub const LIGHT_HALF_EXTENTS: Vec3 = Vec3::new(1.55, 0.08, 1.15);
pub const LIGHT_EMISSION: Vec3 = Vec3::new(14.0, 12.2, 9.6);
pub const LIGHT_INTENSITY: f32 = 1.0;

#[derive(Copy, Clone, Debug)]
pub struct Material {
    pub albedo: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub emission: Vec3,
}

impl Material {
    #[inline]
    pub fn is_emissive(&self) -> bool {
        self.emission.x > 1e-4 || self.emission.y > 1e-4 || self.emission.z > 1e-4
    }
}

#[inline]
fn sd_box(p: Vec3, half_ext: Vec3) -> f32 {
    let q = p.abs() - half_ext;
    q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
}

#[inline]
fn sd_round_box(p: Vec3, half_ext: Vec3, radius: f32) -> f32 {
    sd_box(p, half_ext - Vec3::splat(radius)) - radius
}

#[inline]
fn sd_sphere(p: Vec3, radius: f32) -> f32 {
    p.length() - radius
}

#[inline]
fn sd_torus(p: Vec3, major: f32, minor: f32) -> f32 {
    let q = Vec2::new(Vec2::new(p.x, p.z).length() - major, p.y);
    q.length() - minor
}

#[inline]
fn sd_cylinder(p: Vec3, radius: f32, half_height: f32) -> f32 {
    let d = Vec2::new(Vec2::new(p.x, p.z).length() - radius, p.y.abs() - half_height);
    d.x.max(d.y).min(0.0) + d.max(Vec2::ZERO).length()
}

#[inline]
fn rot_y(p: Vec3, cos_a: f32, sin_a: f32) -> Vec3 {
    Vec3::new(p.x * cos_a - p.z * sin_a, p.y, p.x * sin_a + p.z * cos_a)
}

#[inline]
fn rot_x(p: Vec3, cos_a: f32, sin_a: f32) -> Vec3 {
    Vec3::new(p.x, p.y * cos_a - p.z * sin_a, p.y * sin_a + p.z * cos_a)
}

#[inline]
fn sd_arch_back_ribs(p: Vec3) -> f32 {
    // Architectural recessed ribs and central ring emblem along the back wall.
    let mut d = f32::MAX;
    for i in -3..=3 {
        let rx = 5.0 + i as f32 * 1.1;
        let rib = sd_round_box(p - Vec3::new(rx, 4.7, 0.72), Vec3::new(0.11, 3.6, 0.14), 0.04);
        d = d.min(rib);
    }
    let frame = sd_torus(
        Vec3::new(p.x - 5.0, p.z - 0.74, p.y - 5.0),
        2.15,
        0.16,
    );
    d.min(frame)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ObjId {
    Floor,
    Ceiling,
    LeftWallRed,
    RightWallGreen,
    BackWall,
    LightPanel,
    LightFrame,
    TallBox,
    ShortBox,
    Plinth,
    ChromeSphere,
    CeramicSphere,
    GoldTorus,
    BackRibs,
}

#[inline]
fn eval_scene(p: Vec3) -> (f32, ObjId) {
    // Open-front Cornell room strictly inside [0, 10]^3.
    // Interior cavity: x in [0.8, 9.2], y in [0.6, 8.8], z in [0.6, 9.6]
    let mut best_d = sd_box(p - Vec3::new(5.0, 0.4, 5.0), Vec3::new(4.6, 0.2, 4.6));
    let mut best_id = ObjId::Floor;

    let d_ceil = sd_box(p - Vec3::new(5.0, 9.0, 5.0), Vec3::new(4.6, 0.2, 4.6));
    if d_ceil < best_d {
        best_d = d_ceil;
        best_id = ObjId::Ceiling;
    }

    let d_left = sd_box(p - Vec3::new(0.6, 4.7, 5.0), Vec3::new(0.2, 4.5, 4.6));
    if d_left < best_d {
        best_d = d_left;
        best_id = ObjId::LeftWallRed;
    }

    let d_right = sd_box(p - Vec3::new(9.4, 4.7, 5.0), Vec3::new(0.2, 4.5, 4.6));
    if d_right < best_d {
        best_d = d_right;
        best_id = ObjId::RightWallGreen;
    }

    let d_back = sd_box(p - Vec3::new(5.0, 4.7, 0.4), Vec3::new(4.6, 4.5, 0.2));
    if d_back < best_d {
        best_d = d_back;
        best_id = ObjId::BackWall;
    }

    // Back wall architectural ribs & central halo ring.
    let d_ribs = sd_arch_back_ribs(p);
    if d_ribs < best_d {
        best_d = d_ribs;
        best_id = ObjId::BackRibs;
    }

    // Recessed dark bezel around ceiling lamp.
    let d_frame_outer = sd_round_box(
        p - Vec3::new(5.0, 8.74, 4.65),
        Vec3::new(1.74, 0.09, 1.34),
        0.03,
    );
    let d_frame_cut = sd_box(p - Vec3::new(5.0, 8.66, 4.65), Vec3::new(1.50, 0.16, 1.10));
    let d_frame = d_frame_outer.max(-d_frame_cut);
    if d_frame < best_d {
        best_d = d_frame;
        best_id = ObjId::LightFrame;
    }

    // Emissive area light panel.
    let d_light = sd_box(p - LIGHT_CENTER, LIGHT_HALF_EXTENTS);
    if d_light < best_d {
        best_d = d_light;
        best_id = ObjId::LightPanel;
    }

    // Tall rotated beveled box (left-rear).
    // 23 deg around Y: cos = 0.92050485, sin = 0.39073113
    let p_tall = rot_y(p - Vec3::new(3.15, 2.85, 3.05), 0.92050485, 0.39073113);
    let d_tall = sd_round_box(p_tall, Vec3::new(1.05, 2.25, 1.05), 0.07);
    if d_tall < best_d {
        best_d = d_tall;
        best_id = ObjId::TallBox;
    }

    // Short rotated beveled box (right-front).
    // -20 deg around Y: cos = 0.93969262, sin = -0.34202014
    let p_short = rot_y(p - Vec3::new(6.85, 1.70, 5.55), 0.93969262, -0.34202014);
    let d_short = sd_round_box(p_short, Vec3::new(1.15, 1.10, 1.15), 0.06);
    if d_short < best_d {
        best_d = d_short;
        best_id = ObjId::ShortBox;
    }

    // Ceramic glossy sphere perched on top of the short box (box top = y 2.80).
    let d_ceramic = sd_sphere(p - Vec3::new(6.85, 3.75, 5.55), 0.95);
    if d_ceramic < best_d {
        best_d = d_ceramic;
        best_id = ObjId::CeramicSphere;
    }

    // Low stepped cylindrical plinth (left-front).
    let d_plinth_base = sd_cylinder(p - Vec3::new(3.0, 0.78, 6.2), 1.45, 0.18);
    let d_plinth_top = sd_cylinder(p - Vec3::new(3.0, 1.06, 6.2), 1.18, 0.10);
    let d_plinth = d_plinth_base.min(d_plinth_top);
    if d_plinth < best_d {
        best_d = d_plinth;
        best_id = ObjId::Plinth;
    }

    // Large smooth chrome mirror sphere on the plinth (plinth top = y 1.16).
    let d_chrome = sd_sphere(p - Vec3::new(3.0, 2.51, 6.2), 1.35);
    if d_chrome < best_d {
        best_d = d_chrome;
        best_id = ObjId::ChromeSphere;
    }

    // Floating tilted brushed-gold torus (high center).
    // Rotated by 56 deg around X, then -28 deg around Y.
    let mut p_tor = p - Vec3::new(5.15, 5.45, 4.35);
    p_tor = rot_y(p_tor, 0.88294759, -0.46947156);
    p_tor = rot_x(p_tor, 0.55919290, 0.82903757);
    let d_torus = sd_torus(p_tor, 1.12, 0.28);
    if d_torus < best_d {
        best_d = d_torus;
        best_id = ObjId::GoldTorus;
    }

    (best_d, best_id)
}

#[inline]
pub fn scene_sdf(p: Vec3) -> f32 {
    eval_scene(p).0
}

#[inline]
pub fn scene_normal(p: Vec3, eps: f32) -> Vec3 {
    // Tetrahedron central gradient (4 SDF evaluations, exact for planes/spheres).
    let k0 = Vec3::new(1.0, -1.0, -1.0);
    let k1 = Vec3::new(-1.0, -1.0, 1.0);
    let k2 = Vec3::new(-1.0, 1.0, -1.0);
    let k3 = Vec3::new(1.0, 1.0, 1.0);
    let g = k0 * scene_sdf(p + k0 * eps)
        + k1 * scene_sdf(p + k1 * eps)
        + k2 * scene_sdf(p + k2 * eps)
        + k3 * scene_sdf(p + k3 * eps);
    g.normalize_or(Vec3::Y)
}

#[inline]
pub fn scene_material(p: Vec3) -> Material {
    let (_, id) = eval_scene(p);
    match id {
        ObjId::Floor => {
            // Architectural checkerboard tiles for checking albedo sharpness under SVGF.
            let tx = (p.x * 1.25).floor() as i32;
            let tz = (p.z * 1.25).floor() as i32;
            let check = (tx + tz) & 1 == 0;
            let gx = ((p.x * 1.25).fract() - 0.5).abs();
            let gz = ((p.z * 1.25).fract() - 0.5).abs();
            let grout = gx > 0.482 || gz > 0.482;
            let albedo = if grout {
                Vec3::new(0.26, 0.25, 0.24)
            } else if check {
                Vec3::new(0.76, 0.74, 0.70)
            } else {
                Vec3::new(0.62, 0.60, 0.57)
            };
            Material {
                albedo,
                roughness: if grout { 0.88 } else { 0.62 },
                metallic: 0.0,
                emission: Vec3::ZERO,
            }
        }
        ObjId::Ceiling => Material {
            albedo: Vec3::new(0.78, 0.76, 0.72),
            roughness: 0.90,
            metallic: 0.0,
            emission: Vec3::ZERO,
        },
        ObjId::LeftWallRed => Material {
            albedo: Vec3::new(0.72, 0.14, 0.12),
            roughness: 0.85,
            metallic: 0.0,
            emission: Vec3::ZERO,
        },
        ObjId::RightWallGreen => Material {
            albedo: Vec3::new(0.14, 0.58, 0.20),
            roughness: 0.85,
            metallic: 0.0,
            emission: Vec3::ZERO,
        },
        ObjId::BackWall => Material {
            albedo: Vec3::new(0.76, 0.74, 0.71),
            roughness: 0.88,
            metallic: 0.0,
            emission: Vec3::ZERO,
        },
        ObjId::BackRibs => Material {
            albedo: Vec3::new(0.46, 0.47, 0.50),
            roughness: 0.55,
            metallic: 0.25,
            emission: Vec3::ZERO,
        },
        ObjId::LightFrame => Material {
            albedo: Vec3::new(0.10, 0.10, 0.11),
            roughness: 0.40,
            metallic: 0.85,
            emission: Vec3::ZERO,
        },
        ObjId::LightPanel => Material {
            albedo: Vec3::new(1.0, 0.95, 0.86),
            roughness: 0.10,
            metallic: 0.0,
            emission: LIGHT_EMISSION,
        },
        ObjId::TallBox => Material {
            albedo: Vec3::new(0.80, 0.77, 0.71),
            roughness: 0.72,
            metallic: 0.0,
            emission: Vec3::ZERO,
        },
        ObjId::ShortBox => Material {
            albedo: Vec3::new(0.30, 0.48, 0.56),
            roughness: 0.46,
            metallic: 0.05,
            emission: Vec3::ZERO,
        },
        ObjId::Plinth => Material {
            albedo: Vec3::new(0.24, 0.25, 0.28),
            roughness: 0.38,
            metallic: 0.35,
            emission: Vec3::ZERO,
        },
        ObjId::ChromeSphere => Material {
            albedo: Vec3::new(0.95, 0.96, 0.98),
            roughness: 0.05,
            metallic: 1.0,
            emission: Vec3::ZERO,
        },
        ObjId::CeramicSphere => Material {
            albedo: Vec3::new(0.86, 0.42, 0.16),
            roughness: 0.16,
            metallic: 0.0,
            emission: Vec3::ZERO,
        },
        ObjId::GoldTorus => Material {
            albedo: Vec3::new(0.96, 0.76, 0.34),
            roughness: 0.18,
            metallic: 0.95,
            emission: Vec3::ZERO,
        },
    }
}
