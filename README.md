\# ReBound64



\*\*Real-time software Path Tracing in Rust (`wgpu`) вЂ” zero hardware RT cores required.\*\*



\[!\[Language: Rust](https://img.shields.io/badge/language-Rust-orange.svg)](https://www.rust-lang.org/)

\[!\[Graphics: wgpu 31](https://img.shields.io/badge/graphics-wgpu%2031%20(Vulkan%2FDX12%2FMetal)-blue.svg)](https://wgpu.rs/)

\[!\[Hardware RT: None](https://img.shields.io/badge/hardware%20RT%20cores-0%20required-brightgreen.svg)](#why-rebound64-the-silicon-problem)

\[!\[License: MIT / Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-purple.svg)](#license)



\*\*ReBound64\*\* is a ground-up, real-time software ray tracing engine and embeddable Rust library engineered to bring dynamic multi-bounce Global Illumination (GI), area-light soft shadows, and crisp glossy reflections to GPUs \*\*without dedicated ray tracing hardware\*\* (AMD RDNA 1 / RX 5700 XT, GCN / RX 580, NVIDIA GTX 1660 Super / Pascal / Turing non-RTX, Intel Arc, Apple Silicon, and iGPUs).



Instead of fighting triangle BVH pointer-chasing and register spilling in compute shaders, ReBound64 replaces triangle soups with a \*\*pointerless Sparse 64-Tree of smooth Vector Plane-Bricks\*\*, driven by an on-GPU \*\*Wavefront Path Tracing\*\* pipeline with \*\*256-Bin LDS Ray Sorting\*\*, a decoupled \*\*Any-Hit Shadow Pass\*\*, a persistent \*\*World-Space Spatial Hash Radiance Cache\*\*, \*\*ReSTIR GI\*\*, \*\*Void-and-Cluster Blue Noise\*\*, and an albedo-demodulated \*\*SVGF\*\* denoiser.



<!-- Tip: Drag \& drop a 10вЂ“15s .mp4 clip of orbiting + Space (moving light) + L (Sunset) + T/V toggles right here on GitHub! -->

!\[ReBound64 Dynamic Sunset Path Tracing](assets/sunset\_preview.png)



\---



\## Table of Contents



1\. \[Why ReBound64? (The Silicon Problem)](#1-why-rebound64-the-silicon-problem)

2\. \[Highlights \& Feature Matrix](#2-highlights--feature-matrix)

3\. \[Visual Showcase \& 9 Live Debug Modes](#3-visual-showcase--9-live-debug-modes)

4\. \[Deep Architecture Breakdown](#4-deep-architecture-breakdown)

&#x20;  - \[4.1 Sparse 64-Tree \& Smooth Vector Plane-Bricks](#41-sparse-64-tree--smooth-vector-plane-bricks)

&#x20;  - \[4.2 Fixed-Exponent Traversal \& 4-Register Stack](#42-fixed-exponent-traversal--4-register-stack)

&#x20;  - \[4.3 Wavefront Path Tracing \& SoA Memory Layout](#43-wavefront-path-tracing--soa-memory-layout)

&#x20;  - \[4.4 256-Bin LDS Spatial-Directional Ray Binning](#44-256-bin-lds-spatial-directional-ray-binning)

&#x20;  - \[4.5 Decoupled Any-Hit Shadows \& Physically Based Shading](#45-decoupled-any-hit-shadows--physically-based-shading)

&#x20;  - \[4.6 Persistent World-Space Spatial Hash Radiance Cache](#46-persistent-world-space-spatial-hash-radiance-cache)

&#x20;  - \[4.7 ReSTIR GI (Spatiotemporal Reservoir Resampling)](#47-restir-gi-spatiotemporal-reservoir-resampling)

&#x20;  - \[4.8 SVGF Denoiser \& Spatiotemporal Blue Noise](#48-svgf-denoiser--spatiotemporal-blue-noise)

&#x20;  - \[4.9 Live Dynamic Lighting (Zero Baking)](#49-live-dynamic-lighting-zero-baking)

5\. \[Complete Codebase \& Shader Map](#5-complete-codebase--shader-map)

6\. \[Benchmarks \& GPU Profiling (AMD RX 5700 XT)](#6-benchmarks--gpu-profiling-amd-rx-5700-xt)

7\. \[Quick Start, Controls \& CLI Reference](#7-quick-start-controls--cli-reference)

8\. \[Using `rebound64` as a Library (Game Engine Integration)](#8-using-rebound64-as-a-library-game-engine-integration)

9\. \[Verification \& Unit Tests](#9-verification--unit-tests)

10\. \[Roadmap \& Contributing](#10-roadmap--contributing)

11\. \[Academic References](#11-academic-references)

12\. \[License](#12-license)



\---



\## 1. Why ReBound64? (The Silicon Problem)



Hardware ray tracing units (RT Cores / Ray Accelerators) do not perform magic math вЂ” they mitigate \*\*three silicon-level bottlenecks\*\* that kill naive software ray tracers on general-purpose compute GPUs:



| Hardware Bottleneck | RX 580 (GCN 4) | RX 5700 XT (RDNA 1) | GTX 1660 Super (Turing) | How ReBound64 Solves It in Code |

|---|---|---|---|---|

| \*\*Wave / Warp Divergence\*\* | Wave64 (harsh penalty on branch divergence) | Wave32 (2Г— better coherence) | Warp32 + Independent Thread Scheduling | \*\*Wavefront queues\*\* + \*\*256-bin LDS Ray Binning\*\* + \*\*Subgroup Compaction\*\* |

| \*\*VGPR Pressure \& Stack Spilling\*\* | Small register file per wave | Larger file, but deep BVH stack still drops occupancy | Spills deep stacks to slow Local Memory | \*\*5-level 64-Tree\*\* в†’ entire traversal stack fits in \*\*4 `u32` registers (16 bytes)\*\* |

| \*\*Cache Thrashing \& Bandwidth\*\* | No full data L1, 256 GB/s | L0 + L1 + L2 + 128 KB LDS/WGP | 336 GB/s GDDR6, dual INT32/FP32 | \*\*Pointerless 64-bit masks\*\*, strict \*\*SoA buffers\*\*, `CellMat` isolated from `Intersect` |

| \*\*Shader Occupancy in Shading\*\* | Megakernels stall at 10вЂ“20% occupancy | Inline shadow rays crush wave occupancy | Heavy BRDF + traversal bloats registers | \*\*Decoupled `03b\_shadow\_anyhit.wgsl`\*\* вЂ” `04\_shade` has \*\*zero\*\* tree bindings |



By designing every data structure and shader pass around GPU cache lines, hardware `popcount`, subgroup wave ballots, and LDS shared memory, ReBound64 achieves \*\*112вЂ“175 FPS at 720p\*\* (full `B=2` Path Tracing + ReSTIR + SVGF + Radiance Cache) on a 2019 \*\*AMD Radeon RX 5700 XT\*\* (even under a \~111 W power cap).



\---



\## 2. Highlights \& Feature Matrix



\* \*\*Zero "Minecraft" Voxel Staircasing:\*\* Every active leaf cell packs a smooth local surface plane (12+12-bit octahedral normal + 8-bit signed plane offset) in just \*\*4 bytes\*\* вЂ” spheres, tori, and beveled geometry render with razor-sharp curved silhouettes and mirror reflections.

\* \*\*Compact Memory Footprint:\*\* A `512Ві` scene (1.95 cm spatial resolution, \*\*3,400,329 active vector cells\*\*) fits in just \*\*41.68 MB VRAM\*\* (plus \*\*56 MB\*\* persistent Radiance Cache and \*\*16 KB\*\* Blue Noise texture). Supports up to \*\*`1024Ві`\*\* resolution out of the box (`--res 1024`).

\* \*\*100% GPU-Driven Wavefront Loop:\*\* Zero CPU readbacks during bounce execution вЂ” workgroup counts are computed on-GPU via `00\_prepare\_indirect.wgsl` and launched with `dispatch\_workgroups\_indirect`.

\* \*\*Graceful Hardware Feature Detection:\*\* Automatically leverages Vulkan/DX12 `SUBGROUP` ballots (1 atomic per wave), `SHADER\_F16`, and `TIMESTAMP\_QUERY` (80-slot per-pass GPU profiler), with clean fallback shaders when `SUBGROUP` is unavailable.

\* \*\*Real-Time Clean Output While Orbiting \& Animating:\*\* Combines \*\*Spatiotemporal Blue Noise\*\* (64Г—64 Void-and-Cluster + Owen-scrambled Sobol), \*\*ReSTIR GI\*\*, \*\*pre-temporal 3Г—3 firefly suppression\*\*, and \*\*albedo-demodulated SVGF\*\* with separated specular clamping and cached mirror-to-matte reflections.

\* \*\*True Dynamic Lighting:\*\* Press `Space` to fly the area light across the room and `L` to cycle presets (`Warm` в†’ `Daylight` в†’ `Sunset`) вЂ” soft shadows, color bleeding, and world-space Radiance Cache adapt continuously in real time with zero pre-baking.

\* \*\*Standalone Single Binary:\*\* All 20 WGSL shaders are embedded at compile time via `include\_str!`; zero external shader files needed at runtime.

\* \*\*Clean `winit`-Free Engine Library (`src/lib.rs`):\*\* Ready for headless rendering, custom `wgpu::SurfaceTarget`, or offscreen `render\_to\_texture` integration into external Rust/Bevy engines.



\---



\## 3. Visual Showcase \& 9 Live Debug Modes



Press keys \*\*`1`вЂ“`9`\*\* at any time to inspect the internal pipeline live:



| Mode | Name | What It Visualizes |

|---|---|---|

| \*\*`1`\*\* | \*\*Final RT / Reference PT\*\* | Full Path Traced output (`P` toggles Real-Time ReSTIR+SVGF vs Reference Welford PT Accumulation) |

| \*\*`2`\*\* | \*\*Smooth Normals\*\* | Decoded 12+12-bit octahedral world-space normals from `CellGeo` (verifies zero voxel staircasing) |

| \*\*`3`\*\* | \*\*DDA Step Heatmap\*\* | Per-pixel 64-Tree traversal step count (blue = fast open hit, warm = grazing silhouettes) |

| \*\*`4`\*\* | \*\*Vector Cell Wireframe\*\* | Gold `4Г—4Г—4` leaf bricks \& cyan `1Г—1Г—1` vector cells overlaid on smooth normals |

| \*\*`5`\*\* | \*\*Material Albedo\*\* | Raw decoded `CellMat` albedo integrity check (verifies zero holes or seams) |

| \*\*`6`\*\* | \*\*Linear Depth\*\* | Clean linear primary hit depth across curved and flat geometry |

| \*\*`7`\*\* | \*\*Ray Binning Coherence\*\* | 1st-bounce ray bin IDs (`4Г—4` octahedral direction bins + Morton spatial sectors) |

| \*\*`8`\*\* | \*\*Spatial Hash Radiance Cache\*\* | Live 3D world-space irradiance cells (`E\_dir + E\_ind`) and adaptive LOD (`14 cm в†’ 28 cm`) boundaries |

| \*\*`9`\*\* | \*\*SVGF Variance \& Disocclusion\*\* | Live per-pixel variance heatmap and freshly disoccluded silhouette boundaries while orbiting |



\*(Optional gallery вЂ” rename or adjust filenames in `assets/` to match your captures)\*:



| Final Real-Time RT (`Mode 1`, Warm) | DDA Step Heatmap (`Mode 3`) | SVGF Variance \& Disocclusion (`Mode 9`) |

|---|---|---|

| !\[Final RT](assets/warm\_rt.png) | !\[DDA Heatmap](assets/heatmap.png) | !\[SVGF Variance](assets/variance.png) |



\---



\## 4. Deep Architecture Breakdown



```text

в”Њв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”ђ

в”‚                           ReBound64 GPU FRAME PIPELINE                                 в”‚

в””в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”



&#x20; \[01\_primary.wgsl]  (R2 Subpixel Jitter, Primary Ray Gen, Clear Frame Channels)

&#x20;         в”‚

&#x20;         в–ј  Queue\_A (RayGeo 32B + RayState 20B)

&#x20; в”Њв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ BOUNCE LOOP (b = 0 .. max\_bounces - 1) в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”ђ

&#x20; в”‚                                                                                      в”‚

&#x20; в”‚  if b >= 1 \&\& Binning ON:                                                            в”‚

&#x20; в”‚     \[02\_binning.wgsl]  в”Ђв”Ђв–є 256-Bin LDS Histogram в”Ђв–є Prefix Sum в”Ђв–є Coherent Scatter   в”‚

&#x20; в”‚            в”‚                                                                         в”‚

&#x20; в”‚            в–ј                                                                         в”‚

&#x20; в”‚  \[03\_intersect.wgsl]   в”Ђв”Ђв–є 64-Tree DDA + Smooth Plane Hit (Zero CellMat Binding!)    в”‚

&#x20; в”‚            в”‚               Subgroup Ballot Compaction (1 atomic / wave)              в”‚

&#x20; в”‚            в”њв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв–є \[04\_shade\_miss.wgsl] (Sky / Environment)         в”‚

&#x20; в”‚            в–ј  HitQueue                                                               в”‚

&#x20; в”‚  \[04\_shade.wgsl]       в”Ђв”Ђв–є Heitz GGX VNDF + Cosine Diffuse + Russian Roulette        в”‚

&#x20; в”‚            в”‚               Specular Continuation (+2) + Cached Mirror-to-Matte       в”‚

&#x20; в”‚            в”‚               Zero Tree Traversal! Writes Diffuse/Spec/Emission/GI      в”‚

&#x20; в”‚            в”њв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв–є ShadowQueue в”Ђв”Ђв–є \[03b\_shadow\_anyhit.wgsl]         в”‚

&#x20; в”‚            в”‚                                        (Any-Hit Early Exit + Cache E\_dirв”‚

&#x20; в”‚            в–ј  Queue\_B (Ping-Pong) + \[00\_prepare\_indirect.wgsl]                       в”‚

&#x20; в””в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”

&#x20;         в”‚

&#x20;         в–ј

&#x20; \[radiance\_cache.wgsl]    в”Ђв”Ђв–є 1M-Slot Spatial Hash Resolve (Adaptive EMA + Stale Evict)

&#x20;         в”‚

&#x20;         в–ј

&#x20; в”Њв”Ђ Real-Time Mode (Default) в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”ђ   в”Њв”Ђ Reference PT Mode (Key P) в”Ђв”Ђв”Ђв”Ђв”Ђв”ђ

&#x20; в”‚  \[05\_restir\_gi.wgsl]   Temporal + Spatial GI   в”‚   в”‚  \[05\_accumulate.wgsl]           в”‚

&#x20; в”‚          в”‚             (Clamped Jacobian)      в”‚   в”‚  Welford f32 Running Average    в”‚

&#x20; в”‚          в–ј                                     в”‚   в””в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”

&#x20; в”‚  \[06\_svgf\_temporal.wgsl]                       в”‚                   в”‚

&#x20; в”‚    вЂў Ping-Pong G-Buffer Reprojection           в”‚                   в”‚

&#x20; в”‚    вЂў Fused 3Г—3 Median/2nd-Max Firefly Suppress в”‚                   в”‚

&#x20; в”‚    вЂў Moments (L, LВІ) + New-Pixel Var Boost     в”‚                   в”‚

&#x20; в”‚          в”‚                                     в”‚                   в”‚

&#x20; в”‚          в–ј                                     в”‚                   в”‚

&#x20; в”‚  \[06\_svgf\_atrous.wgsl]                         в”‚                   в”‚

&#x20; в”‚    вЂў 4Г— 3Г—3 Tent ГЂ-Trous (step 1, 2, 4, 8)     в”‚                   в”‚

&#x20; в”‚    вЂў Strictly Albedo-Demodulated Diffuse       в”‚                   в”‚

&#x20; в”‚    вЂў Separate 3Г—3 Clamped Specular Stabilizer  в”‚                   в”‚

&#x20; в””в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”                   в”‚

&#x20;         в”‚                                                            в”‚

&#x20;         в””в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”¬в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”

&#x20;                                        в–ј

&#x20;                                 \[display.wgsl]

&#x20;               Final = FilteredDiffuse \* Albedo + Specular + Emission

&#x20;                            ACES Filmic Tone Mapping в†’ sRGB

```



\---



\### 4.1 Sparse 64-Tree \& Smooth Vector Plane-Bricks



A classic octree (`2Г—2Г—2`) requires \*\*10 levels\*\* to address a `1024Ві` grid, causing up to 10 dependent memory fetches per step. ReBound64 uses a \*\*Sparse 64-Tree\*\* (`4Г—4Г—4` branching factor per level):



\* \*\*Tree Capacity:\*\* 4 internal levels + `4Г—4Г—4` leaf bricks = `4вЃµ = 1024Ві` total addressable cells (default active scene: `512Ві`, i.e., \*\*1.95 cm\*\* per cell inside a `\[0, 10]Ві` meters room).

\* \*\*Pointerless Child Addressing:\*\* All 64 children of a node fit into a single 64-bit occupancy bitmask (`mask\_lo: u32`, `mask\_hi: u32`). Child index lookup takes \*\*3 branchless ALU instructions\*\* using hardware `popcount` (`v\_bcnt\_u32\_b32` on AMD, `POPC` on NVIDIA):



```wgsl

let bit\_idx   = (z << 4u) | (y << 2u) | x;

let is\_hi     = bit\_idx >= 32u;

let local\_bit = bit\_idx \& 31u;

let word      = select(node.mask\_lo, node.mask\_hi, is\_hi);

let occupied  = ((word >> local\_bit) \& 1u) != 0u;



let lower\_mask  = (1u << local\_bit) - 1u;

let offset      = select(

&#x20;   countOneBits(node.mask\_lo \& lower\_mask),

&#x20;   countOneBits(node.mask\_lo) + countOneBits(node.mask\_hi \& lower\_mask),

&#x20;   is\_hi

);

let child\_index = (node.child\_ptr \& 0x7FFFFFFFu) + offset;

```



\#### Strict SoA Scene Memory Layout (`gpu\_types.rs` / `types.wgsl`)



| Struct | Size | Fields | Read By |

|---|---:|---|---|

| \*\*`Node64`\*\* | \*\*16 B\*\* | `mask\_lo: u32`, `mask\_hi: u32`, `child\_ptr: u32` (bit 31 = leaf flag), `coarse\_sdf: u32` | `03\_intersect`, `03b\_shadow\_anyhit` |

| \*\*`CellGeo`\*\* | \*\*4 B\*\* | Packed `u32`: \*\*12+12-bit Octahedral Normal\*\* (< 0.1В° error) + \*\*8-bit signed plane offset `d`\*\* | `03\_intersect` (never touched by `04\_shade`) |

| \*\*`CellMat`\*\* | \*\*8 B\*\* | `albedo\_roughness: u32` (RGBA8) + `emission\_metallic: u32` (RGB6E6 HDR + metallic) | `04\_shade` (never bound in `03\_intersect`!) |



\#### Smooth Local Plane Intersection

When a ray enters an occupied `1Г—1Г—1` leaf cell, instead of hitting the cube faces, it intersects the \*\*analytic smooth plane\*\* stored in `CellGeo`:



$$t = -\\frac{\\mathbf{o}\_{\\text{local}} \\cdot \\mathbf{N} + d}{\\mathbf{dir} \\cdot \\mathbf{N}}$$



If $t$ falls inside the cell interval $\[t\_{\\text{enter}}, t\_{\\text{exit}}]$ (with a small epsilon slack for high-curvature grazing angles), the hit is accepted with exact smooth surface normal $\\mathbf{N}$.



\#### Scene Builder \& VRAM Budget (`512Ві` Default Scene)

`builder\_64tree.rs` performs parallel top-down construction using \*\*1-Lipschitz SDF culling\*\* (skipping empty subtrees before descending) and exact cube-plane intersection tests:



| Resource | Count / Resolution | VRAM Footprint |

|---|---|---:|

| Internal `Node64` array | 180,983 nodes | \~2.76 MB |

| Leaf Bricks (`4Г—4Г—4` masks) | 170,239 bricks | \~1.30 MB |

| Active Vector Cells (`CellGeo` + `CellMat`) | 3,400,329 cells | \~37.62 MB |

| \*\*Total Scene Geometry \& Materials\*\* | \*\*`512Ві` (1.95 cm cells)\*\* | \*\*41.68 MB\*\* |

| Persistent Spatial Hash Radiance Cache | 1,048,576 slots (8 MB meta + 16 MB `f16` + 32 MB atomics) | \*\*56.00 MB\*\* |

| Void-and-Cluster Blue Noise Texture | `64 Г— 64` `Rgba8Unorm` (4 decorrelated channels) | \*\*16 KB\*\* |



\---



\### 4.2 Fixed-Exponent Traversal \& 4-Register Stack



Implemented in `shaders/traversal.wgsl` following the fixed-exponent insight of \*\*Laine \& Karras (2010)\*\*:

\* Traversal coordinates are normalized to \*\*`\[1.0, 2.0)`\*\* where IEEE-754 `f32` has a \*\*constant exponent\*\* and strictly linear mantissa bits.

\* Ascending the tree upon exiting a `4Г—4Г—4` node requires no divisions or floating-point rounding вЂ” only an integer \*\*`XOR` + `countLeadingZeros`\*\* on the mantissa bits to find the exact highest changed bit and pop directly to the target level.

\* Because the 64-Tree has only 4 internal levels, the traversal stack is just \*\*`array<u32, 4>` (16 bytes)\*\* вЂ” guaranteed to live in fast VGPR registers with zero scratch-memory spilling on RX 580, RDNA 1, and GTX 1660 Super.



\---



\### 4.3 Wavefront Path Tracing \& SoA Memory Layout



Instead of a monolithic megakernel, ReBound64 separates every phase into dedicated high-occupancy compute kernels communicating through ping-pong \*\*Structure-of-Arrays (SoA)\*\* queues:



| Buffer Struct | Size | Contents | Purpose |

|---|---:|---|---|

| \*\*`RayGeo`\*\* | \*\*32 B\*\* | `orig\_tmin: vec4<f32>`, `dir\_tmax: vec4<f32>` | Exactly half a cache line; sole ray input to `03\_intersect` |

| \*\*`RayState`\*\* | \*\*20 B\*\* | `pixel\_idx`, packed `2Г—f16` RGB throughput + flags, `rng\_state`, `pdf\_prev`, `parent\_cache\_slot` | Read only by `04\_shade` \& `04\_shade\_miss` |

| \*\*`HitRecord`\*\* | \*\*16 B\*\* | `t`, `cell\_index`, `normal\_oct`, `ray\_id` | Compact intersection payload |

| \*\*`ShadowRay`\*\* | \*\*48 B\*\* | `origin`, `dir`, `t\_max`, `pixel\_idx`, packed `f16` contribution, cache payload | Decoupled input to `03b\_shadow\_anyhit` |



\#### Subgroup Ballot Compaction (`compact\_subgroup.wgsl` / `compact\_fallback.wgsl`)

Global `atomicAdd` per thread destroys memory controller throughput. When `SUBGROUP` is available (Vulkan / DX12), ReBound64 uses Naga 31's `subgroupBallot` + `subgroupBroadcastFirst` to elect a single leader lane per Wave32/Wave64 and issue \*\*1 global atomic per wave\*\* for hit queues, miss queues, secondary rays, and shadow rays (with an automatic atomic fallback shader if `SUBGROUP` is unsupported).



\---



\### 4.4 256-Bin LDS Spatial-Directional Ray Binning



For secondary bounces (`bounce >= 1`), rays scatter incoherently across the room. `02\_binning.wgsl` sorts active rays into \*\*256 coherent bins\*\* entirely in on-chip workgroup shared memory (\*\*LDS\*\*):



\* \*\*8-Bit Bin Key (`0..255`):\*\*

&#x20; \* Bits `0..3`: `4Г—4` Octahedral quantized ray direction.

&#x20; \* Bits `4..7`: Top 4 bits of the 3D Morton code (Z-order curve) of the ray origin.

\* \*\*3-Pass LDS Sort:\*\*

&#x20; 1. `bin\_histogram` вЂ” per-workgroup 256-bin histogram in 1 KB LDS.

&#x20; 2. `bin\_prefix\_sum` вЂ” HillisвЂ“Steele exclusive scan in LDS.

&#x20; 3. `bin\_scatter` вЂ” workgroup block reservation (1 global atomic per bin per workgroup instead of per thread).

\* \*\*Measured Impact:\*\* Reduces secondary intersection time (`isect s`) by \*\*в€’7.9% to в€’8.7%\*\* even on the tiny 41.7 MB scene that fits comfortably in RDNA 1's L2 cache, and saves additional time in `04\_shade` via coherent material fetches (with substantially larger gains on `1024Ві` scenes or smaller-cache GPUs like RX 580). Toggle live with \*\*`N`\*\*.



\---



\### 4.5 Decoupled Any-Hit Shadows \& Physically Based Shading



\* \*\*Decoupled Shadow Queue (`03b\_shadow\_anyhit.wgsl`):\*\* `04\_shade.wgsl` binds \*\*zero\*\* geometry buffers (`Node64` / `CellGeo`). It emits NEE shadow rays into `ShadowQueue`, which `03b\_shadow\_anyhit.wgsl` traces via `trace\_anyhit\_64tree` вЂ” exiting on the \*\*very first occupied leaf cell\*\* without solving closest hit or touching `CellMat`. Decoupling slashed `04\_shade` time by \*\*4.5Г—\*\* (`8.93 ms в†’ 1.91 ms` at 720p `B=4`, `19.22 ms в†’ 4.30 ms` at 1080p `B=4`).

\* \*\*Physically Based BRDF (`04\_shade.wgsl`):\*\*

&#x20; \* \*\*Heitz (2018) GGX VNDF\*\* importance sampling for glossy and metallic surfaces (chrome sphere, brushed gold torus, ceramic sphere).

&#x20; \* \*\*Cosine-weighted hemisphere sampling\*\* for diffuse surfaces.

&#x20; \* \*\*Next Event Estimation (NEE)\*\* with \*\*Power-Heuristic Multiple Importance Sampling (MIS)\*\* toward the area softbox.

&#x20; \* \*\*Russian Roulette\*\* path termination after bounce 1.

&#x20; \* \*\*Specular Continuation (`+2` bounces):\*\* Smooth mirrors (`roughness < 0.15` or metallic `< 0.20`) receive extra bounce budget so chrome and gold stay alive even at `B=1`.

&#x20; \* \*\*Cached Mirror-to-Matte Reflections:\*\* When a smooth mirror ray hits a matte diffuse surface, it directly evaluates cached `(E\_dir + E\_ind)` from the Radiance Cache instead of spawning noisy shadow/diffuse sub-rays вЂ” making reflections inside the chrome sphere completely smooth at 1 SPP while saving `0.5вЂ“1.2 ms` in `shad`.

&#x20; \* \*\*Demodulated Rough Dielectric Routing:\*\* High-roughness dielectric reflections (`roughness >= 0.30 \&\& metallic < 0.70`) route into the albedo-demodulated diffuse channel for clean ГЂ-Trous filtering while preserving crisp highlights on metals and ceramics.

&#x20; \* \*\*Firefly Clamping:\*\* Luminance-preserving secondary contribution clamp (`<= 10.0`) suppresses caustic outliers.



\---



\### 4.6 Persistent World-Space Spatial Hash Radiance Cache



Implemented in `cache\_types.wgsl` + `radiance\_cache.wgsl`:

\* \*\*1,048,576 slots\*\* (56 MB VRAM) with \*\*8-step linear probing\*\* and a nonzero \*\*32-bit key fingerprint\*\* to prevent hash collisions.

\* \*\*Adaptive Camera-Distance LOD:\*\* Cell size scales dynamically as `0.14 m Г— 2^lod` based on distance to the camera, paired with `3Г—3` octahedral normal quantization.

\* \*\*Persistent Multi-Bounce Feedback:\*\* Stores both incoming direct (`E\_dir`, fed by `03b\_shadow\_anyhit` including occluded hit counts for accurate penumbras) and indirect (`E\_ind`, fed back via `RayState.parent\_cache\_slot`) diffuse irradiance.

\* \*\*Fast Resolve (`\~0.195 ms` for 1M slots, 100.0% hit rate):\*\* Fixed-point atomic frame accumulators resolve end-of-frame via adaptive EMA (`alpha = max(1/n, min\_alpha)`), with automatic stale-slot eviction after 240 unused frames and an off-screen `lod + 1` fallback so reflected ceilings never turn black.

\* \*\*Never resets on camera rotation\*\* вЂ” the world stays lit while you orbit freely.



\---



\### 4.7 ReSTIR GI (Spatiotemporal Reservoir Resampling)



Implemented in `shaders/05\_restir\_gi.wgsl` over the diffuse 1st bounce + Radiance Cache:

\* \*\*Ping-Pong Per-Pixel Reservoirs:\*\* Store hit position, normal, cached outgoing radiance, running weight sum `w\_sum`, sample count `M`, and unbiased final weight `W`.

\* \*\*Temporal Reuse:\*\* Reprojects previous-frame reservoir via `prev\_view\_proj` with strict normal/plane validation (`M` capped at `20.0` static / `6.0` moving light, with proportional `w\_sum \*= cap / M` energy-preserving scaling).

\* \*\*Spatial Reuse:\*\* Samples \*\*5 neighbors\*\* within a `16 px` radius with geometric similarity checks (`dot(N) > 0.9`, tangent-plane distance) and a \*\*solid-angle Jacobian\*\* clamped to `\[0.1, 10.0]` (`M` capped at `40.0` static / `16.0` moving light). Toggle live with \*\*`T`\*\*.



\---



\### 4.8 SVGF Denoiser \& Spatiotemporal Blue Noise



\* \*\*True Void-and-Cluster Blue Noise (`renderer.rs` + `types.wgsl`):\*\* At startup, ReBound64 generates a deterministic toroidal \*\*64Г—64 Void-and-Cluster\*\* texture (Ulichney 1993, `Rgba8Unorm`, 4 decorrelated channels, 16 KB) and pairs it with \*\*Owen-scrambled 2D Sobol\*\* (`sobol\_2d\_owen`) for GI, NEE, and ReSTIR sampling вЂ” replacing low-frequency white-noise flickering with uniform high-frequency error that SVGF eliminates cleanly.

\* \*\*Temporal Accumulation \& Firefly Suppression (`06\_svgf\_temporal.wgsl`):\*\*

&#x20; \* Ping-pong G-Buffer (`gbuf\_pos\_t`, `gbuf\_mat`) reprojection with strict normal (`> 0.9`) and tangent-plane disocclusion tests.

&#x20; \* \*\*Fused 3Г—3 Pre-Temporal Firefly Suppressor:\*\* Exact median + 2nd-max neighborhood clamp over geometrically compatible neighbors \*before\* history and moment `(L, LВІ)` integration, plus a glossy specular outlier guard.

&#x20; \* \*\*Disocclusion Variance Boost:\*\* Freshly revealed pixels (`hist\_len < 4`) compute spatial `3Г—3` variance immediately so newly exposed areas never flash with raw noise while orbiting.

\* \*\*ГЂ-Trous Wavelet Filter (`06\_svgf\_atrous.wgsl`):\*\*

&#x20; \* \*\*4 iterations\*\* (`step = 1, 2, 4, 8`, effective receptive field `В±15 px`) using a fast `3Г—3` tent kernel (`\[0.25, 0.5, 0.25]`, 32 neighbor taps/px total вЂ” \*\*2.23Г— faster\*\* than 5Г—5 ГЂ-Trous).

&#x20; \* Operates \*\*strictly on albedo-demodulated diffuse irradiance\*\* (`irradiance / max(albedo, 0.03)`) with three edge-stopping weights: normal ($\\max(0, N\_p \\cdot N\_q)^{128}$), tangent-plane depth, and luminance variance ($\\sqrt{\\text{Var}}$). Floor tile grout lines and sharp box edges remain razor sharp.

&#x20; \* \*\*Separated Specular Channel:\*\* Smooth chrome/gold reflections bypass wide diffuse blurring and use tight `3Г—3` neighborhood-clamped temporal stabilization.

&#x20; \* \*\*Final Composite (`display.wgsl`):\*\* `filtered\_diffuse \* albedo + stabilized\_specular + emission` в†’ \*\*ACES Filmic Tone Mapping\*\* в†’ sRGB. Toggle live with \*\*`V`\*\*.



\---



\### 4.9 Live Dynamic Lighting (Zero Baking)



All light parameters (`light\_pos`, `light\_size`, `light\_color`, `light\_dir`, `cache\_min\_alpha`, `is\_dynamic\_light`) are passed via `FrameUniforms`:

\* Press \*\*`Space`\*\* to toggle continuous area-light motion under the ceiling (the recessed ceiling housing dims to `0.015Г—`, while an analytic moving softbox casts live soft shadows and shifting red/green color bleeding across the entire room).

\* Press \*\*`L`\*\* to cycle color temperature presets: \*\*Warm\*\* в†’ \*\*Daylight\*\* в†’ \*\*Neon Sunset\*\*.

\* When the light moves or changes color, the engine automatically raises Radiance Cache `min\_alpha` (`0.05 в†’ 0.15`) and shortens ReSTIR/SVGF temporal caps (`M: 6/16`, `max\_hist: 8`, `min\_alpha: 0.25`) so shadows and GI flow instantaneously with zero ghosting.



\---



\## 5. Complete Codebase \& Shader Map



```text

ReBound64/

в”њв”Ђв”Ђ Cargo.toml                        # rebound64 crate metadata \& release LTO profile

в”њв”Ђв”Ђ Cargo.lock                        # Locked reproducible Rust dependencies

в”њв”Ђв”Ђ LICENSE-MIT / LICENSE-APACHE      # Dual MIT / Apache-2.0 licenses

в”њв”Ђв”Ђ src/                              # 7 Rust source modules

в”‚   в”њв”Ђв”Ђ lib.rs                        # Public winit-free library facade (TracerEngine, SceneBuilder, etc.)

в”‚   в”њв”Ђв”Ђ main.rs                       # Thin winit 0.30 interactive shell, hotkeys, HUD title, CLI runner

в”‚   в”њв”Ђв”Ђ renderer.rs                   # wgpu 31 pipeline, 80-slot TimestampQuery profiler, Blue Noise gen, headless BMP capture

в”‚   в”њв”Ђв”Ђ builder\_64tree.rs             # Parallel 1-Lipschitz top-down 64-Tree builder + CPU traversal unit tests

в”‚   в”њв”Ђв”Ђ scene.rs                      # Analytic Cornell room scene (\[0, 10]Ві, beveled boxes, chrome/ceramic spheres, gold torus, ribbed arch)

в”‚   в”њв”Ђв”Ђ gpu\_types.rs                  # Exact #\[repr(C)] SoA structs (Node64, CellGeo, CellMat, RayGeo, RayState, HitRecord, ShadowRay)

в”‚   в””в”Ђв”Ђ camera.rs                     # Orbit/pan/zoom camera + prev\_view\_proj for temporal reprojection

в””в”Ђв”Ђ shaders/                          # 20 WGSL compute \& display shaders (embedded via include\_str!)

&#x20;   в”њв”Ђв”Ђ types.wgsl                    # Shared structs, constants, octahedral/RGB6E6/f16 packing, Owen-scrambled Sobol

&#x20;   в”њв”Ђв”Ђ cache\_types.wgsl              # Isolated atomic<u32> Spatial Hash Radiance Cache structs

&#x20;   в”њв”Ђв”Ђ traversal.wgsl                # 64-Tree 4-register Laine \& Karras DDA + trace\_anyhit\_64tree

&#x20;   в”њв”Ђв”Ђ compact\_subgroup.wgsl         # Subgroup ballot/broadcastFirst wave compaction (1 atomic/wave)

&#x20;   в”њв”Ђв”Ђ compact\_fallback.wgsl         # Portable atomic compaction fallback when SUBGROUP is unavailable

&#x20;   в”њв”Ђв”Ђ 00\_prepare\_indirect.wgsl      # GPU-side IndirectDispatchArgs calculation \& bin counter reset

&#x20;   в”њв”Ђв”Ђ 01\_primary.wgsl               # R2 jittered primary ray generation \& frame buffer clear

&#x20;   в”њв”Ђв”Ђ 02\_binning.wgsl               # 256-bin LDS Spatial-Directional Ray Binning (histogram, scan, scatter)

&#x20;   в”њв”Ђв”Ђ 03\_intersect.wgsl             # Pure Wavefront geometry intersection kernel (zero CellMat binding)

&#x20;   в”њв”Ђв”Ђ 03\_intersect\_diag.wgsl        # Primary diagnostic intersection kernel for Modes 2вЂ“6 \& 8

&#x20;   в”њв”Ђв”Ђ 03b\_shadow\_anyhit.wgsl        # Decoupled Any-Hit NEE shadow queue pass + Radiance Cache E\_dir feed

&#x20;   в”њв”Ђв”Ђ 04\_shade.wgsl                 # GGX VNDF + NEE/MIS + Russian Roulette + Specular Continuation + Cache read/write

&#x20;   в”њв”Ђв”Ђ 04\_shade\_miss.wgsl            # Escaped ray environment/sky resolution

&#x20;   в”њв”Ђв”Ђ 04\_shade\_diag.wgsl            # Diagnostic visualizer (Normals, Heatmap, Wireframe, Albedo, Depth, Cache Mode 8)

&#x20;   в”њв”Ђв”Ђ radiance\_cache.wgsl           # 1M-slot Spatial Hash Radiance Cache EMA resolve \& stale eviction

&#x20;   в”њв”Ђв”Ђ 05\_restir\_gi.wgsl             # Temporal + Spatial ReSTIR GI reservoir resampling

&#x20;   в”њв”Ђв”Ђ 05\_accumulate.wgsl            # Welford f32 running-average accumulator (Reference PT mode) \& Mode 7 output

&#x20;   в”њв”Ђв”Ђ 06\_svgf\_temporal.wgsl         # G-Buffer reprojection, 3Г—3 firefly suppressor, variance moments

&#x20;   в”њв”Ђв”Ђ 06\_svgf\_atrous.wgsl           # 4-pass 3Г—3 tent ГЂ-Trous filter + separated specular stabilizer

&#x20;   в””в”Ђв”Ђ display.wgsl                  # Diffuse\*Albedo + Specular + Emission composite + ACES Filmic tone mapping

```



\---



\## 6. Benchmarks \& GPU Profiling (AMD RX 5700 XT)



\*\*Test Rig:\*\* AMD Radeon RX 5700 XT (RDNA 1, Vulkan, `SUBGROUP=true`, `SHADER\_F16=true`, `TIMESTAMP\_QUERY=true`, \~111 W power cap), \*\*`512Ві` scene\*\* (180,983 nodes В· 170,239 leaf bricks В· 3,400,329 vector cells В· \*\*41.68 MB\*\* geometry + \*\*56 MB\*\* persistent cache, \~0.82 s CPU build).



\### Interactive Real-Time Window Performance (Continuous Boost Clocks)



| Mode \& Configuration | Resolution | GPU Frame Time | Live FPS | Pass Breakdown (ms) |

|---|---|---:|---:|---|

| \*\*Mode 1: Full RT (`B=2`, ReSTIR+SVGF+Cache+Bin ON)\*\* | `1280Г—720` | \*\*5.06 вЂ“ 8.45 ms\*\* | \*\*112 вЂ“ 175 FPS\*\* | `p 0.43` В· `b 0.10вЂ“0.18` В· `i 1.40вЂ“2.56` В· `sh 0.47вЂ“0.85` В· `sd 0.79вЂ“1.78` В· `rc 0.19` В· `rs 0.62вЂ“0.94` В· `sv 1.03вЂ“1.49` В· `d 0.03` |

| \*\*Mode 9: SVGF Variance \& Disocclusion (`B=2`)\*\* | `1280Г—720` | \*\*7.21 ms\*\* | \*\*130 FPS\*\* | `i 2.76` В· `sh 0.87` В· `sd 1.89` В· `rc 0.20` В· `sv 0.47` |

| \*\*Mode 1: Reference PT (`B=3`, Cache+Bin ON, `SPP=3132`)\*\* | `1280Г—720` | \*\*5.87 вЂ“ 7.30 ms\*\* | \*\*129 вЂ“ 139 FPS\*\* | `i 2.79вЂ“3.42` В· `sh 0.80вЂ“0.90` В· `sd 1.58вЂ“2.21` В· `rc 0.19` |

| \*\*Mode 8: Spatial Hash Radiance Cache View\*\* | `1280Г—720` | \*\*2.44 ms\*\* | \*\*409 FPS\*\* | `i 2.05` В· `sh 0.22` |

| \*\*Mode 3 / Mode 6: DDA Heatmap / Linear Depth\*\* | `1280Г—720` | \*\*1.32 вЂ“ 1.37 ms\*\* | \*\*611 вЂ“ 613 FPS\*\* | `i 1.00вЂ“1.12` (primary traversal only) |

| \*\*Phase 1 Shaded Preview (Primary + Reflection)\*\* | `1280Г—720` | \*\*1.04 ms\*\* | \*\*717 FPS\*\* | `p 0.07` В· `i 0.61` В· `s 0.34` В· `d 0.03` (>1.5 GRays/s) |



\*(Interactive frame times vary slightly with how much of the viewport the open Cornell box fills.)\*



\### Headless Deterministic Benchmark Suite (Phase 5 Final, Exact Timestamp Queries)



\*(Note: short headless runs clock lower than sustained interactive loads, giving conservative apples-to-apples comparisons across all passes.)\*



| Scenario (`Cache: ON`, `ReSTIR: ON`, `SVGF: ON`, `Bin: ON`) | Total ms | FPS | `prim` | `bin` | `isect` | `shade` | `shad` | `rcache` | `restir` | `svgf` | `Hit%` | `avg\_luma` |

|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

| \*\*720p `B=1` Static (Warm)\*\* | \*\*10.94\*\* | \*\*91.4\*\* | 0.40 | 0.07 | 2.52 | 0.61 | 3.07 | 0.19 | 0.42 | 3.63 | 100.0% | 88.94 |

| \*\*720p `B=2` Static (Warm)\*\* | \*\*21.67\*\* | \*\*46.2\*\* | 0.41 | 0.49 | 6.91 | 2.52 | 5.14 | 0.20 | 2.35 | 3.63 | 100.0% | 101.35 |

| \*\*720p `B=2` Continuous Orbit (`orbit=20`)\*\* | \*\*21.56\*\* | \*\*46.4\*\* | 0.41 | 0.49 | 6.84 | 2.50 | 5.10 | 0.20 | 2.35 | 3.67 | 100.0% | 92.91 |

| \*\*720p `B=2` Moving Light (Warm)\*\* | \*\*20.91\*\* | \*\*47.8\*\* | 0.41 | 0.48 | 6.88 | 2.51 | 4.45 | 0.20 | 2.33 | 3.63 | 100.0% | 97.24 |

| \*\*720p `B=2` Moving Light (Daylight)\*\* | \*\*21.11\*\* | \*\*47.4\*\* | 0.41 | 0.49 | 6.88 | 2.50 | 4.65 | 0.20 | 2.33 | 3.63 | 100.0% | 98.35 |

| \*\*720p `B=2` Static (Neon Sunset)\*\* | \*\*21.69\*\* | \*\*46.1\*\* | 0.41 | 0.49 | 6.92 | 2.53 | 5.14 | 0.20 | 2.35 | 3.63 | 100.0% | 88.63 |

| \*\*1080p `B=1` Static (Warm)\*\* | \*\*22.53\*\* | \*\*44.4\*\* | 0.90 | 0.11 | 4.88 | 1.31 | 7.14 | 0.20 | 0.95 | 7.00 | 100.0% | 88.79 |

| \*\*1080p `B=2` Static (Warm)\*\* | \*\*46.89\*\* | \*\*21.3\*\* | 0.90 | 1.03 | 14.35 | 5.16 | 10.92 | 0.20 | 5.85 | 8.44 | 100.0% | 101.79 |

| \*\*720p Reference PT `B=4` (128 SPP, Cache OFF)\*\* | \*\*19.03\*\* | \*\*52.6\*\* | 0.41 | 0.66 | 8.89 | 1.84 | 6.91 | 0.00 | 0.00 | 0.00 | вЂ” | 106.97 |



\### Architectural Optimization Wins (Measured on RX 5700 XT)



\* \*\*Decoupling NEE Shadows (`03b\_shadow\_anyhit.wgsl`):\*\* `04\_shade` dropped \*\*4.5Г—\*\* (`8.93 в†’ 1.91 ms` at 720p `B=4`, `19.22 в†’ 4.30 ms` at 1080p `B=4`).

\* \*\*LDS 256-Bin Ray Sorting (`02\_binning.wgsl`):\*\* Secondary `isect s` sped up by \*\*в€’7.9% to в€’8.7%\*\* (`в€’0.59 ms` @ 720p `B=4`, `в€’1.37 ms` @ 1080p `B=4`) with bit-exact luma parity.

\* \*\*Radiance Cache Multi-Bounce (`B=2 + Cache ON` vs `B=4 + Cache OFF`):\*\* \*\*+30.2% FPS\*\* at 720p (`в€’4.30 ms`) and \*\*+26.7% FPS\*\* at 1080p (`в€’8.24 ms`) with lower wall/ceiling variance.

\* \*\*3Г—3 Tent ГЂ-Trous SVGF (vs 5Г—5 ГЂ-Trous):\*\* \*\*2.23Г— faster\*\* (`6.79 в†’ 3.05 ms` at 720p, `15.60 в†’ 7.00 ms` at 1080p) at identical `В±15 px` receptive field.

\* \*\*Cached Mirror-to-Matte Reflections:\*\* Eliminated noisy mirror shadow rays (`в€’0.5 to в€’1.2 ms` in `shad`) while making chrome sphere reflections completely noise-free at 1 SPP.



\### Community GPU Benchmarks (PRs Welcome!)



> \*\*Have an AMD RX 580, RX 570, Vega 56, NVIDIA GTX 1660 Super, GTX 1060, RTX, Intel Arc, Apple Silicon, or iGPU?\*\*  

> Run `cargo run --release -- --width 1280 --height 720 --bounces 2 --bench-frames 200` (and note your interactive window FPS) and \*\*open a PR\*\* to add your GPU below!



| GPU | Architecture | Backend | 720p `B=2` Interactive FPS | 720p `B=2` Headless (ms / FPS) | 720p `B=1` Headless (ms / FPS) | Contributor |

|---|---|---|---:|---:|---:|---|

| \*\*AMD Radeon RX 5700 XT\*\* (\~111 W cap) | RDNA 1 (No RT) | Vulkan | \*\*112 вЂ“ 175 FPS\*\* | 21.67 ms (46.2) | 10.94 ms (91.4) | Author |

| \*Your GPU here!\* | \*GCN / Turing / Pascal / Arc / Metal\* | \*Vulkan / DX12 / Metal\* | \*вЂ”\* | \*вЂ”\* | \*вЂ”\* | \*Open a PR!\* |



\---



\## 7. Quick Start, Controls \& CLI Reference



\### Option A: Prebuilt Binary (Windows x64)

Download `ReBound64-v0.1.0-windows-x64.zip` from the \*\*\[Releases](https://github.com/<YOUR\_USERNAME>/ReBound64/releases)\*\* tab, extract `rebound64.exe`, and run it directly вЂ” no Rust toolchain or external shader folder needed.



\### Option B: Build from Source (Windows / Linux / macOS)

Requires \*\*Rust (stable)\*\* and a Vulkan, DX12, or Metal GPU:



```bash

git clone \[https://github.com/](https://github.com/)<YOUR\_USERNAME>/ReBound64.git

cd ReBound64

cargo run --release

```



\### Interactive Controls



| Key / Input | Action |

|---|---|

| `LMB Drag` | Orbit camera around scene |

| `RMB Drag` / `MMB Drag` | Pan camera |

| `Mouse Wheel` | Zoom in / out |

| `Space` | Toggle live moving area light (watch shadows \& Color Bleeding flow in real time) |

| `L` | Cycle light color preset (`Warm` в†’ `Daylight` в†’ `Sunset`) |

| `1` вЂ“ `9` | Switch visualization mode (`1` Final RT В· `2` Normals В· `3` DDA Heatmap В· `4` Wireframe В· `5` Albedo В· `6` Depth В· `7` Binning Coherence В· `8` Radiance Cache В· `9` SVGF Variance) |

| `P` | Toggle \*\*Real-Time Mode\*\* (ReSTIR + SVGF) vs \*\*Reference PT Accumulation\*\* |

| `T` | Toggle \*\*ReSTIR GI\*\* ON / OFF |

| `V` | Toggle \*\*SVGF Denoiser\*\* ON / OFF |

| `C` | Toggle \*\*World-Space Spatial Hash Radiance Cache\*\* ON / OFF |

| `N` | Toggle \*\*256-Bin LDS Ray Binning\*\* ON / OFF |

| `\[` / `]` | Decrease / Increase bounce depth (`1` вЂ“ `4`) |

| `R` | Reset camera \& light to default |

| `Esc` | Quit |



\### CLI Reference



```bash

\# Example: 1080p, 512Ві scene, 2 bounces, animated Neon Sunset light

cargo run --release -- --res 512 --width 1920 --height 1080 --bounces 2 --animate-light --light-preset 2



\# Example: Ultra-dense 1024Ві scene (\~1 cm cells)

cargo run --release -- --res 1024 --width 1280 --height 720 --bounces 1



\# Example: Headless benchmark + mid-motion orbit capture

cargo run --release -- --width 1280 --height 720 --bounces 2 --orbit-frames 20 --bench-frames 60 --capture orbit\_rt.bmp

```



| Flag | Values / Default | Description |

|---|---|---|

| `--res <N>` | `64 \\| 128 \\| 256 \\| 512 \\| 1024` (`512`) | Active 64-Tree grid resolution inside `\[0, 10]Ві` |

| `--width <px>` / `--height <px>` | e.g. `1280` / `720` | Viewport or headless capture dimensions |

| `--mode <1..9>` | `1..9` (`1`) | Initial render / debug visualization mode |

| `--bounces <1..4>` | `1..4` (`2`) | Maximum diffuse path bounce depth |

| `--spp <N>` | integer | Target samples per pixel for headless Reference PT captures |

| `--prewarm-cache <N>` | integer | Number of warmup frames to populate the Radiance Cache before capture/benchmark |

| `--orbit-frames <N>` | integer | Sweep camera yaw across `N` continuous frames to test temporal stability in motion |

| `--bench-frames <N>` | integer | Run `N` headless frames and print detailed per-pass GPU `TimestampQuery` timings |

| `--capture <path.bmp>` | file path | Render headlessly and save the final frame as a `.bmp` image |

| `--ref` | flag | Start in Reference Path Tracing accumulation mode (disables ReSTIR/SVGF) |

| `--no-restir` | flag | Disable ReSTIR GI |

| `--no-svgf` | flag | Disable SVGF denoiser |

| `--no-cache` | flag | Disable World-Space Spatial Hash Radiance Cache |

| `--no-bin` | flag | Disable 256-bin LDS Spatial-Directional Ray Binning |

| `--animate-light` | flag | Start with the area light moving continuously |

| `--light-preset <0\\|1\\|2>` | `0` Warm В· `1` Daylight В· `2` Sunset | Select initial light color preset |

| `--light-time <sec>` | float | Lock moving light to a specific deterministic timestamp for captures |



\---



\## 8. Using `rebound64` as a Library (Game Engine Integration)



The core engine in \*\*`src/lib.rs`\*\* has \*\*zero dependency on `winit`\*\* and cleanly exports:



\* `TracerEngine` вЂ” core `wgpu` renderer (`new\_headless`, `new\_with\_target` for any `wgpu::SurfaceTarget`, `render\_to\_texture` for offscreen/engine integration).

\* `SceneBuilder` вЂ” parallel 64-Tree scene compiler (`builder\_64tree.rs`).

\* `Camera` вЂ” orbit/pan/zoom camera with previous-frame matrix tracking (`prev\_view\_proj`).

\* `RenderConfig` вЂ” per-frame toggles (mode, bounces, ReSTIR, SVGF, Cache, Binning, RT/Ref).

\* `LightState` \& `LightPreset` вЂ” uniform-driven dynamic area light state.

\* `FrameStats` вЂ” structured GPU `TimestampQuery` timings (`prim`, `bin`, `isect`, `shade`, `shad`, `rcache`, `restir`, `svgf`, `disp`, `GRays/s`, `cache\_hit%`).



\### Hybrid Game Engine Workflow (Bevy / Custom Rasterizer)

In a full game, you don't need to ray-trace primary animated characters or UI:

1\. Rasterize primary geometry into your engine's G-Buffer (`depth`, `normal`, `albedo`, `roughness/metallic`, `motion vectors`).

2\. Feed static/semi-static level geometry into ReBound64's `64-Tree` (`41.7 MB` at `512Ві`).

3\. Use ReBound64's Wavefront secondary bounce + Spatial Hash Radiance Cache + ReSTIR GI + SVGF as a drop-in \*\*open-source software Lumen equivalent\*\* running on GTX 1660 / RX 580 / RDNA 1 hardware.



\---



\## 9. Verification \& Unit Tests



Run the release test suite to verify bit-exact packing and CPU-vs-analytical 64-Tree traversal accuracy:



```bash

cargo test --release

```



Included automated tests:

\* `test\_oct\_and\_plane\_packing\_roundtrip` вЂ” verifies 12+12-bit octahedral normal + 8-bit plane offset precision in `CellGeo`.

\* `test\_emission\_packing\_roundtrip` вЂ” verifies RGB6E6 HDR emission + metallic packing in `CellMat`.

\* `test\_tree64\_traversal\_matches\_analytical\_sdf` вЂ” compares CPU mirror `64-Tree` DDA + plane-brick traversal directly against the exact analytical scene SDF.



\---



\## 10. Roadmap \& Contributing



PRs, hardware benchmarks, and architectural ideas are very welcome! High-impact areas to contribute:



\- \[ ] \*\*`.gltf` / `.obj` в†’ Sparse 64-Tree Voxelizer\*\* вЂ” bake triangle meshes into smooth `CellGeo` Plane-Bricks to run \*\*Crytek Sponza\*\*, Bistro, and real indie game levels.

\- \[ ] \*\*Dynamic Geometry Updates\*\* вЂ” incremental GPU/CPU `64-Tree` branch rebuilds and TLAS-style instancing for moving rigid bodies.

\- \[ ] \*\*External Raster G-Buffer Ingestion\*\* вЂ” accept external depth/normal/albedo/motion textures for hybrid integration with Bevy or custom renderers.

\- \[ ] \*\*Half-Res / Checkerboard Secondary Pass\*\* вЂ” push `1920Г—1080 B=2` past 60 FPS on GTX 1660 Super and RX 580.

\- \[ ] \*\*`Texture2D<Rgba16Float>` SVGF Buffers\*\* вЂ” leverage GPU 2D texture caches for faster ГЂ-Trous and temporal neighborhood taps.

\- \[ ] \*\*GitHub Actions Multi-Platform Release CI\*\* вЂ” automated release builds for Windows x64, Linux x64, and macOS Apple Silicon.



\---



\## 11. Academic References



ReBound64 builds directly on foundational real-time ray tracing research:

\* \*\*Laine \& Karras (2010)\*\* вЂ” \*Efficient Sparse Voxel Octrees\* (fixed-exponent `\[1.0, 2.0)` traversal \& bit-trail ascend).

\* \*\*Laine, Karras \& Aila (2013)\*\* вЂ” \*Megakernels Considered Harmful: Wavefront Path Tracing on GPUs\*.

\* \*\*Heitz (2018)\*\* вЂ” \*Sampling the GGX Distribution of Visible Normals (VNDF)\*.

\* \*\*Schied et al. (2017)\*\* вЂ” \*Spatiotemporal Variance-Guided Filtering (SVGF)\*.

\* \*\*Ouyang et al. (2021)\*\* вЂ” \*ReSTIR GI: Path Resampling for Real-Time Path Tracing\*.

\* \*\*Binder et al. / MГјller et al. (2021)\*\* вЂ” \*World-Space Spatial Hash Radiance Caching\*.

\* \*\*Ulichney (1993)\*\* вЂ” \*The Void-and-Cluster Method for Dither Array Generation\* (blue noise).



\---



\## 12. License



Dual-licensed under either of:

\* \*\*MIT License\*\* (\[LICENSE-MIT](LICENSE-MIT))

\* \*\*Apache License, Version 2.0\*\* (\[LICENSE-APACHE](LICENSE-APACHE))



at your option.




