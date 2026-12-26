use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use rebound64::{
    CACHE_ACCUM_BYTES, CACHE_CAPACITY, CACHE_META_BYTES, CACHE_RAD_BYTES, Camera, LightPreset,
    MAX_BOUNCES, RenderConfig, SceneBuilder, TracerEngine, Tree64Data,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const MODE_NAMES: [&str; 9] = [
    "Final RT",
    "Smooth Normals",
    "DDA Step Heatmap",
    "Vector Cell Wireframe",
    "Material Albedo",
    "Linear Depth",
    "Ray Binning Coherence",
    "Spatial Hash Radiance Cache",
    "SVGF Variance & Disocclusion",
];

struct CliArgs {
    res: u32,
    width: u32,
    height: u32,
    cfg: RenderConfig,
    spp: u32,
    prewarm_cache: u32,
    orbit_frames: u32,
    animate_light: bool,
    light_preset: LightPreset,
    light_time: Option<f32>,
    capture: Option<PathBuf>,
    bench_frames: u32,
}

fn parse_args() -> CliArgs {
    let mut out = CliArgs {
        res: 512,
        width: 1280,
        height: 720,
        cfg: RenderConfig {
            debug_mode: 0,
            max_bounces: 2,
            bin_enabled: true,
            cache_enabled: true,
            restir_enabled: true,
            svgf_enabled: true,
            rt_mode: true,
        },
        spp: 64,
        prewarm_cache: 0,
        orbit_frames: 0,
        animate_light: false,
        light_preset: LightPreset::WarmWhite,
        light_time: None,
        capture: None,
        bench_frames: 24,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--res" => out.res = args.next().unwrap().parse().expect("invalid --res"),
            "--width" => out.width = args.next().unwrap().parse().expect("invalid --width"),
            "--height" => out.height = args.next().unwrap().parse().expect("invalid --height"),
            "--mode" => {
                let m: u32 = args.next().unwrap().parse().expect("invalid --mode");
                out.cfg.debug_mode = m.saturating_sub(1).min(8);
            }
            "--bounces" => {
                let b: usize = args.next().unwrap().parse().expect("invalid --bounces");
                out.cfg.max_bounces = b.clamp(1, MAX_BOUNCES);
            }
            "--spp" => out.spp = args.next().unwrap().parse().expect("invalid --spp"),
            "--prewarm-cache" => {
                out.prewarm_cache = args.next().unwrap().parse().expect("invalid --prewarm-cache");
            }
            "--orbit-frames" => {
                out.orbit_frames = args.next().unwrap().parse().expect("invalid --orbit-frames");
            }
            "--animate-light" => out.animate_light = true,
            "--light-preset" => {
                let idx: usize = args.next().unwrap().parse().expect("invalid --light-preset");
                out.light_preset = LightPreset::from_index(idx);
            }
            "--light-time" => {
                out.light_time = Some(args.next().unwrap().parse().expect("invalid --light-time"));
            }
            "--no-bin" => out.cfg.bin_enabled = false,
            "--no-cache" => out.cfg.cache_enabled = false,
            "--no-restir" => out.cfg.restir_enabled = false,
            "--no-svgf" => out.cfg.svgf_enabled = false,
            "--ref" => out.cfg.rt_mode = false,
            "--capture" => out.capture = Some(PathBuf::from(args.next().unwrap())),
            "--bench-frames" => {
                out.bench_frames = args.next().unwrap().parse().expect("invalid --bench-frames");
            }
            _ => eprintln!("Unknown argument: {arg}"),
        }
    }
    out
}

fn print_banner(tree: &Tree64Data, engine: &TracerEngine) {
    let cache_mb = (CACHE_META_BYTES + CACHE_RAD_BYTES + CACHE_ACCUM_BYTES) as f64 / (1024.0 * 1024.0);
    println!("=== ReBound64 — Software Wavefront Path Tracer ===");
    println!(
        "GPU: {} ({}) | SUBGROUP={} | SHADER_F16={} | TIMESTAMP_QUERY={} | maxStorageBufs={}",
        engine.hw.adapter_name,
        engine.hw.backend,
        engine.hw.has_subgroup,
        engine.hw.has_f16,
        engine.hw.has_timestamps,
        engine.hw.max_storage_buffers,
    );
    println!(
        "Scene: {}^3 (cell {:.2} cm) | nodes={} | cells={} | scene_VRAM={:.2} MB | cache={} slots ({:.0} MB) | build={:.1} ms",
        tree.active_res,
        tree.cell_size * 100.0,
        tree.nodes.len(),
        tree.cell_geo.len(),
        tree.vram_bytes() as f64 / (1024.0 * 1024.0),
        CACHE_CAPACITY,
        cache_mb,
        tree.build_ms,
    );
    println!(
        "Controls: LMB orbit | RMB/MMB pan | Scroll zoom | 1-9 modes | Space light anim | L light color | P RT/Ref | T ReSTIR | V SVGF | C Cache | N Bin | [ ] B=1-4 | R reset | Esc quit"
    );
}

fn apply_light_cli(engine: &mut TracerEngine, cli: &CliArgs) {
    engine.light.set_preset(cli.light_preset);
    if let Some(t) = cli.light_time {
        engine.light.set_time(t);
    }
    if cli.animate_light {
        engine.light.animated = true;
        engine.light.dirty_frames = engine.light.dirty_frames.max(24);
        if cli.light_time.is_none() {
            engine.light.set_time(0.0);
        }
    }
}

struct App {
    tree: Tree64Data,
    cli: CliArgs,
    window: Option<Arc<Window>>,
    engine: Option<TracerEngine>,
    camera: Camera,
    cfg: RenderConfig,
    lmb_down: bool,
    rmb_down: bool,
    mmb_down: bool,
    last_cursor: Option<(f64, f64)>,
    fps_timer: Instant,
    fps_frames: u32,
}

impl App {
    fn new(tree: Tree64Data, cli: CliArgs) -> Self {
        let cfg = cli.cfg;
        Self {
            tree,
            cli,
            window: None,
            engine: None,
            camera: Camera::new(),
            cfg,
            lmb_down: false,
            rmb_down: false,
            mmb_down: false,
            last_cursor: None,
            fps_timer: Instant::now(),
            fps_frames: 0,
        }
    }

    fn reset_accum(&mut self) {
        if let Some(ref mut eng) = self.engine {
            eng.reset_accumulation();
        }
    }

    fn update_title(&self) {
        let (Some(win), Some(eng)) = (&self.window, &self.engine) else {
            return;
        };
        let elapsed = self.fps_timer.elapsed().as_secs_f64().max(1e-6);
        let fps = self.fps_frames as f64 / elapsed;
        let (w, h) = eng.size();
        let mode_label = MODE_NAMES[self.cfg.debug_mode as usize];
        let onoff = |v: bool| if v { "ON" } else { "OFF" };
        let rt_tag = if self.cfg.rt_mode { "RT" } else { "Ref" };
        let t = eng.gpu_timings();
        let gpu_str = if t.valid {
            format!(
                " | {:.2}ms ({:.2} GR/s) [p {:.2}/b {:.2}/i {:.2}/sh {:.2}/sd {:.2}/rc {:.2}/rs {:.2}/sv {:.2}/d {:.2}] Hit:{:.0}%",
                t.total_ms(),
                t.grays_per_sec(),
                t.primary_ms,
                t.bin_ms,
                t.isect_ms,
                t.shade_ms,
                t.shadow_ms,
                t.rcache_ms,
                t.restir_ms,
                t.svgf_ms,
                t.display_ms,
                t.cache_hit_pct(),
            )
        } else {
            String::new()
        };
        win.set_title(&format!(
            "ReBound64 [{} | {}:{} | B={} | SPP={} | Light:{}/{} | ReSTIR:{} SVGF:{} Cache:{} Bin:{}] {}x{} {:.0}FPS{}",
            rt_tag,
            self.cfg.debug_mode + 1,
            mode_label,
            self.cfg.max_bounces,
            eng.accum_count,
            eng.light.preset.name(),
            if eng.light.animated { "ANIM" } else { "HOLD" },
            onoff(self.cfg.restir_enabled),
            onoff(self.cfg.svgf_enabled),
            onoff(self.cfg.cache_enabled),
            onoff(self.cfg.bin_enabled),
            w,
            h,
            fps,
            gpu_str,
        ));
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("ReBound64")
            .with_inner_size(LogicalSize::new(self.cli.width, self.cli.height));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let mut engine = TracerEngine::new_with_target(window.clone(), size.width.max(1), size.height.max(1), &self.tree);
        apply_light_cli(&mut engine, &self.cli);
        print_banner(&self.tree, &engine);
        self.window = Some(window);
        self.engine = Some(engine);
        self.fps_timer = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(ref mut eng) = self.engine {
                    eng.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.lmb_down = down,
                    MouseButton::Right => self.rmb_down = down,
                    MouseButton::Middle => self.mmb_down = down,
                    _ => {}
                }
                if !down {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cur = (position.x, position.y);
                if self.lmb_down || self.rmb_down || self.mmb_down {
                    if let Some((lx, ly)) = self.last_cursor {
                        let dx = (cur.0 - lx) as f32;
                        let dy = (cur.1 - ly) as f32;
                        if dx.abs() > 0.0 || dy.abs() > 0.0 {
                            if self.lmb_down {
                                self.camera.rotate(dx, dy);
                            } else {
                                self.camera.pan(dx, dy);
                            }
                            if !self.cfg.rt_mode {
                                self.reset_accum();
                            }
                        }
                    }
                    self.last_cursor = Some(cur);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.05,
                };
                if scroll.abs() > 0.0 {
                    self.camera.zoom(scroll);
                    if !self.cfg.rt_mode {
                        self.reset_accum();
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed {
                    return;
                }
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape => event_loop.exit(),
                        KeyCode::Digit1 => { self.cfg.debug_mode = 0; self.reset_accum(); }
                        KeyCode::Digit2 => self.cfg.debug_mode = 1,
                        KeyCode::Digit3 => self.cfg.debug_mode = 2,
                        KeyCode::Digit4 => self.cfg.debug_mode = 3,
                        KeyCode::Digit5 => self.cfg.debug_mode = 4,
                        KeyCode::Digit6 => self.cfg.debug_mode = 5,
                        KeyCode::Digit7 => { self.cfg.debug_mode = 6; self.reset_accum(); }
                        KeyCode::Digit8 => self.cfg.debug_mode = 7,
                        KeyCode::Digit9 => self.cfg.debug_mode = 8,
                        KeyCode::Space => {
                            if let Some(ref mut eng) = self.engine {
                                eng.light.toggle_animation();
                                if !self.cfg.rt_mode {
                                    eng.reset_accumulation();
                                }
                                println!(
                                    "Light Animation: {}",
                                    if eng.light.animated { "ON" } else { "PAUSED" }
                                );
                            }
                        }
                        KeyCode::KeyL => {
                            if let Some(ref mut eng) = self.engine {
                                eng.light.cycle_preset();
                                if !self.cfg.rt_mode {
                                    eng.reset_accumulation();
                                }
                                println!("Light Color: {}", eng.light.preset.name());
                            }
                        }
                        KeyCode::KeyP => {
                            self.cfg.rt_mode = !self.cfg.rt_mode;
                            self.reset_accum();
                            println!(
                                "Mode: {}",
                                if self.cfg.rt_mode { "Real-Time (ReSTIR + SVGF)" } else { "Reference PT (Welford Accum)" }
                            );
                        }
                        KeyCode::KeyT => {
                            self.cfg.restir_enabled = !self.cfg.restir_enabled;
                            println!("ReSTIR GI: {}", if self.cfg.restir_enabled { "ON" } else { "OFF" });
                        }
                        KeyCode::KeyV => {
                            self.cfg.svgf_enabled = !self.cfg.svgf_enabled;
                            println!("SVGF Denoiser: {}", if self.cfg.svgf_enabled { "ON" } else { "OFF" });
                        }
                        KeyCode::KeyC => {
                            self.cfg.cache_enabled = !self.cfg.cache_enabled;
                            if !self.cfg.rt_mode {
                                self.reset_accum();
                            }
                            println!("Radiance Cache: {}", if self.cfg.cache_enabled { "ON" } else { "OFF" });
                        }
                        KeyCode::KeyN => {
                            self.cfg.bin_enabled = !self.cfg.bin_enabled;
                            if !self.cfg.rt_mode {
                                self.reset_accum();
                            }
                            println!("Spatial-Directional Binning: {}", if self.cfg.bin_enabled { "ON" } else { "OFF" });
                        }
                        KeyCode::BracketLeft => {
                            if self.cfg.max_bounces > 1 {
                                self.cfg.max_bounces -= 1;
                                if !self.cfg.rt_mode {
                                    self.reset_accum();
                                }
                                println!("Max bounces: {}", self.cfg.max_bounces);
                            }
                        }
                        KeyCode::BracketRight => {
                            if self.cfg.max_bounces < MAX_BOUNCES {
                                self.cfg.max_bounces += 1;
                                if !self.cfg.rt_mode {
                                    self.reset_accum();
                                }
                                println!("Max bounces: {}", self.cfg.max_bounces);
                            }
                        }
                        KeyCode::KeyR => {
                            self.camera = Camera::new();
                            if let Some(ref mut eng) = self.engine {
                                eng.light.reset();
                                eng.reset_accumulation();
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let needs_reconfig = self
                    .engine
                    .as_mut()
                    .is_some_and(|eng| eng.render_frame(&mut self.camera, self.cfg));
                if needs_reconfig {
                    if let (Some(win), Some(eng)) = (&self.window, &mut self.engine) {
                        let s = win.inner_size();
                        eng.reconfigure_surface(s.width, s.height);
                    }
                }
                self.fps_frames += 1;
                if self.fps_timer.elapsed().as_secs_f64() >= 0.4 {
                    self.update_title();
                    self.fps_timer = Instant::now();
                    self.fps_frames = 0;
                }
                if let Some(ref win) = self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref win) = self.window {
            win.request_redraw();
        }
    }
}

fn main() {
    let cli = parse_args();
    let tree = SceneBuilder::new().resolution(cli.res).build();

    if let Some(capture_path) = cli.capture.clone() {
        let mut engine = TracerEngine::new_headless(cli.width, cli.height, &tree);
        apply_light_cli(&mut engine, &cli);
        print_banner(&tree, &engine);
        let mut cam = Camera::new();
        let prewarm = if cli.prewarm_cache > 0 {
            cli.prewarm_cache
        } else if (cli.cfg.debug_mode == 7 || cli.cfg.rt_mode) && cli.cfg.cache_enabled {
            24
        } else {
            0
        };
        let (t, center_rgb, avg_luma) = engine.render_headless_capture(
            &mut cam,
            cli.cfg,
            prewarm,
            cli.orbit_frames,
            Some(&capture_path),
            cli.spp,
            8,
            cli.bench_frames,
        );
        let onoff = |v: bool| if v { "ON" } else { "OFF" };
        println!(
            "Captured {} ({}x{}, {}, mode {} {}, B={}, SPP={}, orbit={}, light={}/{} t={:.2}s, ReSTIR={}, SVGF={}, Cache={}, Bin={}) | avg_luma={:.2} | center_rgb={:?}",
            capture_path.display(),
            cli.width, cli.height,
            if cli.cfg.rt_mode { "RT" } else { "Ref" },
            cli.cfg.debug_mode + 1,
            MODE_NAMES[cli.cfg.debug_mode as usize],
            cli.cfg.max_bounces,
            cli.spp,
            cli.orbit_frames,
            engine.light.preset.name(),
            if engine.light.animated { "ANIM" } else { "HOLD" },
            engine.light.time_sec,
            onoff(cli.cfg.restir_enabled),
            onoff(cli.cfg.svgf_enabled),
            onoff(cli.cfg.cache_enabled),
            onoff(cli.cfg.bin_enabled),
            avg_luma, center_rgb,
        );
        if t.valid {
            let total = t.total_ms();
            println!(
                "GPU: total={:.3} ms ({:.1} FPS, {:.3} GR/s) | prim={:.3} bin={:.3} isect={:.3} shade={:.3} shad={:.3} rcache={:.3} restir={:.3} svgf={:.3} accum={:.3} disp={:.3} | rays={} (sec={}, sh={}) | cache_hit={:.1}%",
                total, 1000.0 / total.max(1e-4), t.grays_per_sec(),
                t.primary_ms, t.bin_ms, t.isect_ms, t.shade_ms, t.shadow_ms,
                t.rcache_ms, t.restir_ms, t.svgf_ms, t.accum_ms, t.display_ms,
                t.total_rays, t.secondary_rays, t.shadow_rays, t.cache_hit_pct(),
            );
        }
        return;
    }

    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::new(tree, cli);
    event_loop.run_app(&mut app).expect("event loop error");
}
