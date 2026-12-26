use glam::{Mat4, Vec3};

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_radians: f32,
    pub prev_view_proj: Mat4,
    pub has_prev: bool,
}

impl OrbitCamera {
    pub fn new() -> Self {
        Self {
            target: Vec3::new(5.0, 4.1, 4.6),
            yaw: 0.18,
            pitch: 0.14,
            distance: 9.8,
            fov_y_radians: 48.0_f32.to_radians(),
            prev_view_proj: Mat4::IDENTITY,
            has_prev: false,
        }
    }

    pub fn position(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let dir = Vec3::new(self.yaw.sin() * cp, self.pitch.sin(), self.yaw.cos() * cp);
        self.target + dir * self.distance
    }

    pub fn basis(&self) -> (Vec3, Vec3, Vec3, Vec3) {
        let pos = self.position();
        let fwd = (self.target - pos).normalize_or(Vec3::NEG_Z);
        let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(fwd).normalize_or(Vec3::Y);
        (pos, right, up, fwd)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let (eye, right, up, fwd) = self.basis();
        let view = Mat4::from_cols(
            glam::Vec4::new(right.x, up.x, -fwd.x, 0.0),
            glam::Vec4::new(right.y, up.y, -fwd.y, 0.0),
            glam::Vec4::new(right.z, up.z, -fwd.z, 0.0),
            glam::Vec4::new(-right.dot(eye), -up.dot(eye), fwd.dot(eye), 1.0),
        );
        // Right-handed perspective projection for wgpu depth [0, 1].
        let f = 1.0 / (self.fov_y_radians * 0.5).tan();
        let z_near = 0.05_f32;
        let z_far = 100.0_f32;
        let r = z_far / (z_near - z_far);
        let proj = Mat4::from_cols(
            glam::Vec4::new(f / aspect.max(0.01), 0.0, 0.0, 0.0),
            glam::Vec4::new(0.0, f, 0.0, 0.0),
            glam::Vec4::new(0.0, 0.0, r, -1.0),
            glam::Vec4::new(0.0, 0.0, r * z_near, 0.0),
        );
        proj * view
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0055;
        self.pitch = (self.pitch + dy * 0.0055).clamp(-1.35, 1.35);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let (_, right, up, _) = self.basis();
        let scale = self.distance * 0.0016;
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, delta: f32) {
        let factor = (-delta * 0.10).exp();
        self.distance = (self.distance * factor).clamp(1.8, 28.0);
    }
}
