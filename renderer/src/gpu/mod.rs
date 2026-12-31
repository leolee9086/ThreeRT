//! Headless wgpu backend: uploads the scene once, accumulates path-traced samples, reads back HDR.

use crate::heap::{Heap, Live, Section, Stream, Table};
use crate::scene::Scene;
use anyhow::{anyhow, Result};

/// 宿主的设备构造入口。实现必须使用传入的适配器并满足原有特性与限制。
pub type DeviceFactory = fn(&wgpu::Adapter, &wgpu::DeviceDescriptor<'_>) -> Result<(wgpu::Device, wgpu::Queue)>;
use web_time::Instant;
use wgpu::util::DeviceExt;


mod compiler;
mod effects;
mod textures_blas;
#[cfg(test)]
mod tests;

pub use compiler::*;
pub use effects::*;
pub use textures_blas::*;
use compiler::{guard_room, KernelMaker, ModuleCache, PipelineMap};
use effects::{gpu_particle_source, grid_texture, particle_source, GpuParticleSystemGpu, ParticleSystemGpu};
use textures_blas::BLAS_BATCH_TRIS;

/// The uploaded texture pages of a texture set (texpack.rs).
struct Pages {
    /// `texpack::set_key` of the set.
    key: u64,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    info: std::sync::Arc<Vec<[f32; 4]>>,
    /// Stream textures by name: where their pixels go (`Gpu::write_stream`).
    streams: Vec<(String, crate::texpack::Place)>,
    /// Where each texture is and what the pages have free (`Gpu::place_texture`).
    atlas: crate::texpack::Atlas,
    /// By slot: the texture's key, its size and whether it wraps (what `texpack::set_key` is made of).
    keys: Vec<(String, u32, u32, bool)>,
}

/// What `Gpu::place_texture` did to the pages.
pub struct PagesEdit {
    /// The texture's slot: its index among the scene's textures, its rows in `tex_info`.
    pub slot: i32,
    /// Every texture's rows as they are now, where a texture was placed.
    pub info: Option<std::sync::Arc<Vec<[f32; 4]>>>,
    /// The pages' view, where they are another texture now (they grew): bind groups hold the old one's.
    pub view: Option<wgpu::TextureView>,
}

#[cfg(dlss)]
pub(crate) type DlssSdk = std::sync::Arc<std::sync::Mutex<dlss_wgpu::DlssSdk>>;

/// Execution tier selected from the adapter's capabilities (`Gpu::tier`; `GpuOptions::tier` / `THREERT_TIER`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineTier {
    /// Hardware ray queries with native per-stage storage-buffer headroom (>= 16): binds `KernelBufs::reservoirs` and
    /// compiles native-only live passes (`live/layout.rs`).
    Native,
    /// Browser-compatible baseline (WebGPU's 8 storage buffers a stage, software BVH, `wasm32`, `THREERT_MERGED=1`, or
    /// `THREERT_TIER=web`).
    WebCompat,
}

impl PipelineTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::WebCompat => "web-compat",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "native" => Some(Self::Native),
            "web" | "web-compat" | "compat" => Some(Self::WebCompat),
            "auto" | "" => None,
            _ => None,
        }
    }
}

/// 场景无关管线集。只依赖设备能力，场景和输出尺寸在绘制时传入。
#[derive(Clone)]
pub(crate) struct SceneIndependentPipelines {
    skin: wgpu::ComputePipeline,
    pub(crate) post: std::sync::Arc<crate::live::Passes>,
    pub(crate) main: wgpu::ComputePipeline,
    surface: wgpu::ComputePipeline,
    basic: wgpu::ComputePipeline,
    pub(crate) passes: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
}

// 常规三角面仍可有玻璃、遮罩、清漆、镜面、IES、实例、顶点色和自发光。
// 按能力上界编译一次，不为每个场景/材质组合编译；未知能力默认走完整版。
const SURFACE_VIEW: u32 = F_MASKED | F_COVERAGE | F_TEX | F_GLASS | F_COAT | F_MIRROR | F_INST
    | F_TINT | F_UNLIT | F_BACKGROUND | F_VCOLOR | F_LISTS | F_IGLASS | F_DEFORM;
// 标准 PBR 仍支持遮罩、透射、实例与环境背景；有附加材质或灯光特性时提升到上一级。
const BASIC_VIEW: u32 = F_MASKED | F_TEX | F_GLASS | F_INST | F_BACKGROUND;

impl SceneIndependentPipelines {
    pub(crate) fn paths(&self, features: u32) -> &wgpu::ComputePipeline {
        if features & !BASIC_VIEW == 0 { &self.basic }
        else if features & !SURFACE_VIEW == 0 { &self.surface }
        else { &self.main }
    }

    pub(crate) fn pass(&self, features: u32, name: &str) -> &wgpu::ComputePipeline {
        let entry = if name == "finish" && features & !BASIC_VIEW == 0 { "basic_finish" } else { name };
        &self.passes[entry]
    }
}
impl Gpu {
    pub(crate) fn scene_independent(&self) -> Option<&SceneIndependentPipelines> { self.scene_independent.as_ref() }
    /// 构造期间准备一次，窗口和无头任务共用相同的入口集。
    fn prepare_scene_independent(&mut self) -> Result<()> {
        if !self.hwrt { return Err(anyhow!("场景无关管线集需要硬件光线查询")); }
        let v = KernelVariant { runtime_view: true, native_tier: self.is_native_tier(), subgroups: self.subgroups,
            merged: self.merged, whole_tables: self.whole_tables, guard: loop_guard_of(false),
            ..KernelVariant::new(true, self.switches, F_INTERIOR) };
        let module = compiler::builtin_module(&self.device, &self.source, &v, "scene-independent");
        // 内部介质栈和额外 ray query 即便运行时未命中也会占用寄存器。
        let surface_module = compiler::builtin_module(&self.device, &self.source, &KernelVariant { features: 0, ..v }, "surface-view");
        let mut entries = vec!["main", "surface", "basic"];
        if !self.merged { entries.extend(["finish", "basic_finish"]); }
        entries.extend(["media_train", "direct", "guides", "surface_guides", "first_hit", "media_composite", "cache_resolve"]);
        if self.is_native_tier() { entries.extend(["direct_temporal", "indirect_temporal", "indirect_spatial"]); }
        let cache = self.cache();
        let make = |entry: &'static str| {
            let t = Instant::now();
            let (shader, function, mask) = match entry {
                "basic" => (&surface_module, "main", BASIC_VIEW),
                "surface" => (&surface_module, "main", SURFACE_VIEW),
                "basic_finish" => (&surface_module, "finish", BASIC_VIEW),
                _ => (&module, entry, u32::MAX),
            };
            let constants = [("LIVE", 1.0), ("FEAT", mask as f64)];
            let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&self.pipeline_layout),
                module: shader, entry_point: Some(function),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() }, cache,
            });
            if std::env::var_os("THREERT_GPU_TIMING").is_some() { eprintln!("scene_independent_pipeline={entry} create_us={}", t.elapsed().as_micros()); }
            (entry, pipeline)
        };
        // 用有界的线程池并行驱动编译，不拿设备目录锁，不阻塞窗口。
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
        let mut passes: std::collections::HashMap<_, _> = pool.install(|| entries.into_iter().par_bridge().map(make).collect());
        let main = passes.remove("main").expect("scene-independent main");
        let surface = passes.remove("surface").expect("scene-independent surface");
        let basic = passes.remove("basic").expect("scene-independent basic");
        // 发光面与蒙皮可在任何编辑中出现；不能等第一个使用者触发编译。
        self.emitter_fill_pipeline();
        self.weigh_pipelines();
        let skin = self.create_skin_pipeline();
        // 后处理布局只依赖设备能力，不等首个场景，也不在视口重建时重新编译。
        let post = std::sync::Arc::new(crate::live::Passes::new(self));
        self.scene_independent = Some(SceneIndependentPipelines { main, surface, basic, passes, skin, post });
        Ok(())
    }
}
pub struct Gpu {
    scene_independent: Option<SceneIndependentPipelines>,
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    /// GPU timestamp queries are available (used for adaptive samples per frame in the viewer).
    pub timestamps: bool,
    /// Runtime pipeline tier (`Native` vs `WebCompat`).
    pub tier: PipelineTier,
    /// Subgroup intrinsics enabled on this device (`wgpu::Features::SUBGROUP`).
    pub subgroups: bool,
    /// Per-stage storage-buffer limit granted to this device.
    pub max_stage_storage_buffers: u32,
    #[cfg(dlss)]
    pub(crate) dlss_sdk: Option<DlssSdk>,
    /// NGX reported DLSS Ray Reconstruction on this device (with `dlss_sdk`).
    #[cfg(dlss)]
    pub(crate) dlss_rr: bool,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    /// The kernel reads its seven typed tables from the tables' buffer whole, not from views of their sections
    /// (`GpuOptions::table_views`; merged.rs `TABLE_VIEWS`).
    pub whole_tables: bool,
    /// The kernel's switches this device was opened with (`KernelSwitches`): they are in `source`.
    pub switches: KernelSwitches,
    /// The approximations a live view's kernel takes (`A_*`): the options' (`GpuOptions::approx`) unless a view asked
    /// for others (`set_approx`).
    pub approx: u32,
    approx_default: u32,
    /// Compiled pipelines kept between runs (`GpuOptions::pipeline_cache`), where the backend has such a cache.
    pipeline_cache: Option<std::sync::Arc<crate::pipeline_cache::PipelineCache>>,
    // 仅约束共享队列的加速结构提交/回读与宿主绘制，不覆盖着色器编译和 CPU 建场。
    transfer_gate: std::sync::Arc<std::sync::Mutex<()>>,
    /// Kernel source (hardware or software traversal spliced in); scenes with material functions get their own module.
    source: std::sync::Arc<String>,
    /// 场景无关管线集与通用模块独立，通用绘制及后台预热共享此设备级实例。
    base_kernel: std::sync::Arc<compiler::BaseKernel>,
    /// The merged binding layout (merged.rs): a browser's, where a stage has eight storage buffers. Natively with
    /// THREERT_MERGED=1 (software traversal, the device held to eight too).
    pub merged: bool,
    /// By (material-function code hash, the features that change the source: `KernelVariant::flags`).
    modules: ModuleCache,
    pipeline_layout: wgpu::PipelineLayout,
    /// Kernel variants by (feature mask, material-function code hash, LIVE): `FEAT` compiles out the features a scene
    /// does not use (they cost registers even when idle); `LIVE` = one fresh sample per dispatch for the viewport.
    pipelines: PipelineMap<(u32, u64, bool, u32)>,
    /// The kernels being made on another thread (`warm_kernel`): by (features, functions' hash, approximations).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    warming: std::sync::Arc<std::sync::Mutex<std::collections::HashSet<(u32, u64, u32)>>>,
    layout: wgpu::BindGroupLayout,
    /// Group 1, the live viewport's: the radiance cache (`CacheBuffers`) and what the live passes read of a trace
    /// (`KernelBufs`). Offline renders bind `no_live` (a one-entry cache).
    pub live_layout: wgpu::BindGroupLayout,
    pub no_live: wgpu::BindGroup,
    /// `no_live`'s buffers (the merged layout: an offline kernel's source is written for their lengths).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    no_live_bufs: KernelBufs,
    /// Binding 19 of scenes without density grids (one cell), and the grid pass's bind group layout (grid_sim.wgsl).
    no_grid_view: wgpu::TextureView,
    grid_layout: wgpu::BindGroupLayout,
    /// The pass that fills runs of the light list from their triangles (emitter_fill.wgsl), made when first needed.
    fill: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// The passes that make the emitters' weights again (emitter_weights.wgsl), made when first needed.
    weigh: std::sync::OnceLock<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 8])>,
    /// Hardware ray queries (Metal / Vulkan RT). Software BVH traversal otherwise.
    pub hwrt: bool,
    /// Last uploaded texture pages, reused while the scene's texture set is unchanged (live edits re-upload often).
    pages: std::sync::Mutex<Option<Pages>>,
    /// The last picture of each stream texture (`write_stream`), kept for pages that are packed again.
    streams: std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<image::RgbaImage>>>,
    /// The translucency pass (hardware RT): group 2's layout (translucent.wgsl), the kernel layout with it, and its
    /// pipelines (`translucent`, `volume_train`) by the kernel's variant key.
    tl_layout: Option<wgpu::BindGroupLayout>,
    tl_pipeline_layout: Option<wgpu::PipelineLayout>,
    /// Its group 1: `live_layout` without `finish`'s records, which the pass does not read (with them its three groups
    /// are one buffer past Metal's 29 a stage), and `no_live` made for it.
    pub tl_live_layout: Option<wgpu::BindGroupLayout>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    no_live_tl: Option<wgpu::BindGroup>,
    tl_pipelines: PipelineMap<(u32, u64, bool, u32), TranslucentPipelines>,
    /// The kernel's passes beside `main` (`kernel_pass`) by kernel variant and entry point.
    kernel_passes: PipelineMap<(u32, u64, &'static str, u32)>,
    /// The procedural blobs of the last upload (`upload_procs`).
    proc_cache: std::sync::Mutex<Option<ProcCache>>,
    /// The last upload's procedural BLASes by geometry hash (read-only once built; another upload may share them), with
    /// the bytes Metal allocated for each (0 where unknown).
    proc_blases: std::sync::Mutex<std::collections::HashMap<[u8; 32], (wgpu::Blas, u64)>>,
}

/// Where the last upload's procedural blobs are on the GPU: a rebuild with the same geometries (`ProcLayout::key`)
/// copies them from there, GPU to GPU, instead of sending them again. Read-only: every upload owns its buffer (a scene
/// being replaced, or another room's on a render node, may still be reading the one it came from).
struct ProcCache {
    key: Vec<[u8; 32]>,
    buf: wgpu::Buffer,
    offset: u64,
    bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub struct Params {
    pub cam_pos: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub size: [u32; 4],
    pub counts: [u32; 4],
    pub env: [f32; 4],
    pub misc: [f32; 4],
    pub sky_color: [f32; 4],
    pub counts2: [u32; 4],   // directional lights (first in the light list), -, -, -
    pub time: [f32; 4],      // scene time (s), wetness, rain, -
    pub fog: [f32; 4],       // density at fog height (1/m), height falloff (1/m), fog height (m), start distance (m)
    pub fog_color: [f32; 4], // ambient inscattering radiance rgb, max opacity
    pub vol: [f32; 4],       // volumetric scattering albedo (0 = off), phase anisotropy, extinction scale in range, -
    pub vol2: [f32; 4],      // volumetric albedo tint rgb, range (m, 0 = unlimited)
    pub jitter: [f32; 4],    // live: this frame's sub-pixel jitter x, y (every camera ray's); ray tracing off (1); the lights a camera hit resamples in a pass of their own (1: `direct`)
    pub cache: [f32; 4],     // live radiance cache (1 = on), history cap in samples, history cap in frames, -
    pub motion: [f32; 4],    // live motion vectors: 1 = on; `render --signals`; software traversal's units: the top tree's root, their count (bits)
    /// Light LOD (live; `emitter_lod`): reference position, d0 (0 = off).
    pub light_lod: [f32; 4],
    /// x: the emitters' power as the CPU last built their table (not read by the kernel);
    /// y: live emitter cull radius (lib.rs emitter_lod; 0 = off); z: the cull's reach inside the view cone (0 = none).
    pub emit_power: [f32; 4],
    /// Live emitter cull's view cone (lib.rs `EmitterCull`): the forward direction it was built for (xyz), the cosine
    /// of its half-angle (w).
    pub lod_view: [f32; 4],
    /// Light tree (`ltree`): -, its entry count (bits: the first moving emitter's entry), the probability of picking
    /// a moving emitter (their share of power), candidates at camera hits (0 = off).
    pub ltree: [f32; 4],
    /// Procedural geometry (F_PROC; scene::proc_data): -, object count, first record in `instances`, -.
    pub procs: [u32; 4],
    /// The sky's aerial perspective (F_AERIAL; `scene::aerial_params`): density multiple, Rayleigh scale, Mie scale, -.
    pub aerial: [f32; 4],
    /// 正 w 为纯色背景，零为天球，负值编码天球曝光增益。
    pub background: [f32; 4],
    /// The live light tiles (pathtrace.wgsl "Light tiles"; live/frame.rs): 1 with the last frame's lists (0: none
    /// this frame), tiles a row, the grid's offset when they were built (x | y << 16), candidates a
    /// vertex the camera sees takes from its list beside the uniform ones (`live::LIST_CANDIDATES`; half past it).
    pub ltile: [u32; 4],
    /// The traced size the lists were built at, -, -.
    pub ltile2: [u32; 4],
    /// The camera the lists were built under (the last frame's): position (w = tan(fov / 2)), forward (w = aspect),
    /// right, up. A camera hit reads the list of the tile it was seen in then.
    pub lt_cam: [[f32; 4]; 4],
    /// Each table's first vec4 in the tables' heap (`heap::Table`'s order; `Uploaded::place`).
    pub table_first: [[u32; 4]; 3],
    /// Each stream's first word in the words' heap (`heap::Stream`'s order): the environment's CDF, the procedural
    /// data, the vertex colours, the instances' rows; the triangles' indices, their rows. Then the first vertex that
    /// moves (the previous positions count from it). 最后一项是相机独立框段。
    pub word_first: [[u32; 4]; 2],
    /// The merged layout (`KernelBufs::place`): each of group 1's vec4 sections' first vec4 in the tail of its one
    /// buffer (the cache's values, the specular rays, the motion vectors, the direct light; the light lists), and
    /// the last four's lengths. As written: zeros (the kernel asks the buffers).
    pub live_first: [[u32; 4]; 2],
    pub live_len: [u32; 4],
    /// 矩形窗洞：中心与混合概率、两条正交半轴及长度的倒数平方。
    pub aperture: [[f32; 4]; 3],
    pub film_window: [u32; 4],
    pub camera_clip: [f32; 4],
    /// 能力位、近似设置、固定传感器、首跳自发光（位 0 分层，1 写可见性，2 可读历史）。
    pub execution: [u32; 4],
    /// 静态介质：实际模式、位图相对词偏移、实例目录长度、预检建议模式。
    /// 预检本身不授予早停权，交互内核默认读取模式 0。
    pub interior_contact: [u32; 4],
}

/// A vertex's bytes (`indexed::Vertex`): the stride the acceleration structures read positions by.
const VERTEX_STRIDE: u64 = crate::indexed::VERTEX_BYTES as u64;

/// Room the live view's in-place geometry edits grow into (live/edits.rs `edit_geometry`), past the scene's own data:
/// triangles (verts, attrs, BLAS vertices), kernel records and TLAS instances (and a row a record: what an edit
/// places has one section), object-table entries, procedural words.
/// Only scenes with editable geometry (procedural meshes, `own_blas` meshes) under hardware RT get any: a quarter of
/// what they have, at least a minimum; `THREERT_EDIT_RESERVE` scales it (0: none). Past it an edit rebuilds the scene.
#[derive(Clone, Copy, Default, Debug)]
pub struct EditRoom {
    pub tris: usize,
    pub records: usize,
    pub objects: usize,
    pub proc_words: usize,
}

impl EditRoom {
    fn reserve() -> f64 {
        std::env::var("THREERT_EDIT_RESERVE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0)
    }

    /// Whether the scene gets room (`for_scene`): editable geometry under hardware RT, or under software traversal
    /// with units (`hwrt` true for them too: `lib.rs prepare`).
    pub fn editable(scene: &Scene, hwrt: bool) -> bool {
        hwrt && Self::reserve() > 0.0 && (!scene.procs.is_empty() || scene.retained.has_own_instances())
    }

    /// `units`: software traversal with units, whose room does not grow (hardware traversal's does, from nothing): a
    /// scene of theirs without editable geometry still gets records and object entries, for instances of the meshes
    /// it has (a mesh it has not rebuilds the scene: no triangles).
    pub(crate) fn for_scene(scene: &Scene, tris: usize, records: usize, hwrt: bool, units: bool) -> EditRoom {
        let k = Self::reserve();
        let (procs, meshes) = (!scene.procs.is_empty(), scene.retained.has_own_instances());
        let part = |n: usize, min: usize| ((n as f64 * 0.25 * k) as usize).max((min as f64 * k) as usize);
        if !Self::editable(scene, hwrt || units) {
            return if units && k > 0.0 {
                EditRoom { records: part(records, 1024), objects: part(scene.objects.len() / scene.object_stride(), 1024), ..EditRoom::default() }
            } else {
                EditRoom::default()
            };
        }
        let blob_words = scene.proc_layout.as_ref().map_or(0, |l| l.head.len() + l.blob_words);
        EditRoom {
            tris: if meshes { part(tris, 1 << 16) } else { 0 },
            records: part(records, 1024),
            objects: part(scene.objects.len() / scene.object_stride(), 1024),
            proc_words: if procs { part(blob_words, 1 << 20) } else { 0 },
        }
    }
}

/// A procedural BLAS an edit made, to be built with its commit's TLAS (`Gpu::proc_blas`, `TopBuild`): kept by its
/// blob's hash for reuse once built (`bytes`: its size).
pub struct PendingProc {
    hash: [u8; 32],
    blas: wgpu::Blas,
    boxes: wgpu::Buffer,
    size: wgpu::BlasAABBGeometrySizeDescriptor,
    bytes: u64,
}

/// What a commit's edits leave to build above the triangles (live/edits.rs `commit`): each writes its data and notes
/// here what is to build, and the commit builds once at its end (`Gpu::build_top`).
#[derive(Default)]
pub struct TopBuild {
    /// Instances (hardware traversal's TLAS instances, software traversal's units) moved, came or went.
    pub instances: bool,
    /// Instanced meshes' BLASes: new meshes, a skinned model's new pose. (Software traversal: their trees are written
    /// by then; the top tree is made over their bounds.)
    pub meshes: Vec<u32>,
    /// Procedural BLASes an edit made.
    pub procs: Vec<PendingProc>,
}

impl TopBuild {
    pub fn any(&self) -> bool {
        self.instances || !self.meshes.is_empty() || !self.procs.is_empty()
    }
}

/// The build entries of instanced meshes' BLASes over their pool triangles as they are now.
fn mesh_entries<'a>(accel: &'a Accel, meshes: &[u32]) -> Vec<wgpu::BlasBuildEntry<'a>> {
    meshes
        .iter()
        .map(|&m| {
            let (parts, sizes) = &accel.mesh_geo[m as usize];
            debug_assert!(!accel.packed[m as usize], "a compacted BLAS is not built again (mesh {m}): `Gpu::renew_mesh`");
            wgpu::BlasBuildEntry {
                blas: &accel.meshes[m as usize],
                geometry: wgpu::BlasGeometries::TriangleGeometries(
                    sizes
                        .iter()
                        .zip(parts)
                        .map(|(size, &(first, _))| wgpu::BlasTriangleGeometry {
                            size,
                            vertex_buffer: &accel.vertices,
                            first_vertex: accel.mesh_verts[m as usize].0,
                            vertex_stride: VERTEX_STRIDE,
                            index_buffer: Some(&accel.indices),
                            first_index: Some(accel.index_first + first * 3),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        })
                        .collect(),
                ),
            }
        })
        .collect()
}

/// The acceleration structure's binding in the scene's group (trace_hw.wgsl `acc`): the last, after every buffer.
const ACC_BINDING: u32 = 19;

/// What the kernel's bind group layouts follow: the device's traversal and binding layout, and whether group 1 has
/// the loop guard's count (`guard_room`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayoutShape {
    pub hwrt: bool,
    pub native_tier: bool,
    pub merged: bool,
    /// No views of the tables' sections (`Gpu::whole_tables`).
    pub whole_tables: bool,
    pub guard: bool,
}

fn layout_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
}
fn storage_buffer(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }
}
const UNIFORM_BUFFER: wgpu::BindingType = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
fn float_texture(view_dimension: wgpu::TextureViewDimension) -> wgpu::BindingType {
    wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false }
}
const ACCELERATION_STRUCTURE: wgpu::BindingType = wgpu::BindingType::AccelerationStructure { vertex_return: false };

/// The entries of the kernel's bind group layouts, the one place they are written: group 0 (the scene), group 1
/// (what the kernel writes), group 2 (the translucency pass's; hardware traversal). A test holds them to what every
/// variant of the kernel's source declares (`the_kernels_layouts_are_its_declarations`).
pub(crate) fn kernel_layout_entries(shape: LayoutShape) -> [Vec<wgpu::BindGroupLayoutEntry>; 3] {
    use crate::merged::{DEFERRED_BINDING, FIRST_BINDING, GUARD_BINDING, LISTS_BINDING, LIVE_BINDING, RESERVOIRS_BINDING, TABLE_VIEWS};
    let LayoutShape { hwrt, native_tier, merged, whole_tables, guard } = shape;
    let (read, write) = (storage_buffer(true), storage_buffer(false));
    // Group 0: the parameters; the vertices; the tables' heap, the words' heap; the previous frame's vertices of
    // those that move; the texture pages and their sampler, the environment, the density grids' atlas
    // (a 1-cell texture in scenes without grids, whose kernel does not read it); the accumulation buffer.
    let mut scene = vec![
        layout_entry(0, UNIFORM_BUFFER),
        layout_entry(1, read),
        layout_entry(4, read),
        layout_entry(5, read),
        layout_entry(6, read),
        layout_entry(7, float_texture(wgpu::TextureViewDimension::D2Array)),
        layout_entry(8, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        layout_entry(9, float_texture(wgpu::TextureViewDimension::D2)),
        layout_entry(10, float_texture(wgpu::TextureViewDimension::D3)),
        layout_entry(11, write),
    ];
    // Software traversal's trees: their leaves' triangles, their nodes.
    if !hwrt {
        scene.push(layout_entry(2, read));
        scene.push(layout_entry(3, read));
    }
    // The tables the kernel reads at every hit or light, bound again as typed views of their sections (the merged
    // layout has no binding for them, nor has a device that reads them from the buffer whole).
    if !merged && !whole_tables {
        scene.extend(TABLE_VIEWS.iter().map(|&(_, b)| layout_entry(b, read)));
    }
    if hwrt {
        scene.push(layout_entry(ACC_BINDING, ACCELERATION_STRUCTURE));
    }
    // Group 1: merged, the one buffer (`heap::Live`, the loop guard's count in it); as written, the radiance cache's three, the light tiles' lists, the specular rays, the motion vectors, the
    // direct light, the pixels left for `finish`, a frame's camera hits, and the loop guard's count where a kernel of
    // this device may have the guard (one without it does not name the binding).
    let mut live = vec![];
    if merged {
        live.push(layout_entry(LIVE_BINDING, write));
    } else {
        live.extend([1, 2, 3, 5, 6, 7].map(|b| layout_entry(b, write)));
        live.push(layout_entry(LISTS_BINDING, read));
        live.push(layout_entry(DEFERRED_BINDING, write));
        live.push(layout_entry(FIRST_BINDING, write));
        if native_tier {
            live.push(layout_entry(RESERVOIRS_BINDING, write));
        }
        if guard {
            live.push(layout_entry(GUARD_BINDING, write));
        }
    }
    // Group 2: the translucent particles' acceleration structure, the pass's parameters, its image, the volume
    // training points and their count, the image at reduced scale.
    let translucent = if hwrt { vec![layout_entry(0, ACCELERATION_STRUCTURE), layout_entry(1, UNIFORM_BUFFER), layout_entry(2, write), layout_entry(3, write), layout_entry(4, write), layout_entry(5, write)] } else { vec![] };
    [scene, live, translucent]
}


/// What the scene bind group holds besides `Uploaded`'s buffers (`Gpu::rebind_scene` makes it again).
pub struct BindParts {
    pub nodes: wgpu::Buffer,
    /// Software traversal: the trees' leaf triangles (`indexed::Leaf`: pathtrace.wgsl `leaves`), with room for an
    /// edit's. (Hardware traversal: unbound, of no triangle.)
    pub leaves: wgpu::Buffer,
    pub tex_view: wgpu::TextureView,
    pub env_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    /// The density grids' atlas (binding 19), or the one-cell texture of a scene without grids.
    pub grid_view: wgpu::TextureView,
}

/// What the scene's bind group is made of (`Gpu::scene_bind_group`).
struct SceneBuffers<'a> {
    params: &'a wgpu::Buffer,
    vertices: &'a wgpu::Buffer,
    heap: &'a Heap<Table>,
    words: &'a Heap<Stream>,
    prev_vertices: &'a wgpu::Buffer,
    accum: &'a wgpu::Buffer,
    parts: &'a BindParts,
    accel: Option<&'a Accel>,
}

/// The scene's buffers a particle pass writes (particles.wgsl, gpu_particles.wgsl: bindings 2 to 6; the objects'
/// section of the tables as a buffer of its own). The pass's bind group holds them: one replaced, the group is made
/// again (`Gpu::rebind_scene`).
struct ParticleTargets<'a> {
    vertices: &'a wgpu::Buffer,
    prev_vertices: &'a wgpu::Buffer,
    heap: &'a Heap<Table>,
}

fn buffer_entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

/// A particle pass's bind group: its `own` buffers at their bindings, and the scene's it writes.
fn particle_bind_group(d: &wgpu::Device, pipeline: &wgpu::ComputePipeline, label: &str, own: &[(u32, &wgpu::Buffer)], t: &ParticleTargets) -> wgpu::BindGroup {
    let mut entries: Vec<wgpu::BindGroupEntry> = own.iter().map(|(binding, b)| buffer_entry(*binding, b)).collect();
    entries.extend([buffer_entry(2, t.vertices), buffer_entry(3, t.prev_vertices), wgpu::BindGroupEntry { binding: 5, resource: t.heap.binding(Table::Objects) }]);
    d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: &pipeline.get_bind_group_layout(0), entries: &entries })
}

pub struct Uploaded {
    pub bg: wgpu::BindGroup,
    pub bg_parts: BindParts,
    /// The scene's tables (heap.rs): materials, lights, emitters, objects, instances, media and the rest, each a
    /// section that edits write in place (`Heap::write`) and grow (`Heap::grow`, then `Gpu::rebind_scene`).
    pub heap: Heap<Table>,
    /// The trace's samples, a `Pixel` a pixel: the view's buffer (a live view's targets', an offline render's own:
    /// `accum_buffer`). A handle of it here, for the scene's bind group, where the kernel's layout has it;
    /// `Gpu::set_accum` gives it another (a view of another size).
    pub accum: wgpu::Buffer,
    pub params: wgpu::Buffer,
    /// Kernel specialisation for this scene (`Gpu::pipeline`).
    pub kernel: Kernel,
    /// The vertices (indexed.rs `Vertex`): a record of 48 bytes each; and those that move as they were the previous
    /// frame, whole records too (a copy on the GPU has no stride). What the kernel reads (bindings 1 and 6).
    pub vertices: wgpu::Buffer,
    pub prev_vertices: wgpu::Buffer,
    pub accel: Option<Accel>,
    /// Software traversal's units (units.rs), when the scene has any: what `accel` is to hardware traversal. Their
    /// trees are in the node buffer (`bg_parts.nodes`).
    pub units: Option<crate::units::Units>,
    /// The particle pass, when the scene has particle systems (hardware RT).
    pub particles: Option<ParticleGpu>,
    pub gpu_particles: Option<GpuParticlesGpu>,
    /// The skinning pass, when meshes of the scene deform (hardware RT).
    pub skin: Option<SkinGpu>,
    pub fills: EmitterFills,
    /// The density grids (the atlas the kernel reads, the grid programs' pass), when the scene has any.
    pub grids: Option<GridsGpu>,
    /// Each medium's node (the media table's order).
    /// The scene has vertex colours (F_VCOLOR): three words per triangle in `words`, the edit room's included.
    pub vcolors: bool,
    pub media_nodes: Vec<u32>,
    /// Per medium: its node is hidden (`set_medium_hidden`). The live view runs no media pass while all are.
    pub media_hidden: std::cell::RefCell<Vec<bool>>,
    /// Room for in-place geometry edits (`EditRoom`), and the scene's 32-bit arrays (heap.rs `Stream`: the
    /// environment's CDF, the procedural region, the vertex colours), with the CDF's length and the region's words
    /// in use (the room follows them).
    pub room: EditRoom,
    pub words: Heap<Stream>,
    pub cdf_words: usize,
    pub region_words: usize,
    /// The environment map (`put_env` replaces it: a dynamic sky's sun moved, another sky).
    pub env_tex: wgpu::Texture,
    /// Translucent particles' acceleration structures and pass resources (hardware RT).
    pub translucent: Option<Translucent>,
}

/// Runs of the light list the GPU takes again from their triangles (emitter_fill.wgsl; lib.rs `EmitterRuns`): the
/// runs, the pass's bind group, and its dispatch (the runs' count, the longest's length).
pub struct EmitterFill {
    runs: wgpu::Buffer,
    bg: wgpu::BindGroup,
    count: u32,
    longest: u32,
}

/// What the emitter weight passes keep between runs (emitter_weights.wgsl): their parameters, the tree's levels (sent
/// again when the tree is another: `tree`, its nodes and `LightTree::structure`) with each level's node count, and
/// the blocks' sums.
pub struct EmitterWeights {
    params: wgpu::Buffer,
    levels: wgpu::Buffer,
    blocks: wgpu::Buffer,
    counts: Vec<u32>,
    tree: (usize, u32),
}

/// A scene's fill a frame: of the particles' emitters, after their passes. None where the scene has no such
/// emitters.
#[derive(Default)]
pub struct EmitterFills {
    pub particles: Option<EmitterFill>,
}

/// The particle pass of a scene (shaders/particles.wgsl with its particle functions): pipeline, bind group, the
/// per-frame parameters and the system table's size.
pub struct ParticleGpu {
    pipeline: wgpu::ComputePipeline,
    /// The BLAS build's timestamps (`STAMP_WGSL`).
    stamp: (wgpu::ComputePipeline, wgpu::BindGroup),
    bg: wgpu::BindGroup,
    params: wgpu::Buffer,
    /// The system table (`ParticleSystemGpu`) and each system's node (pivot updates when it moves).
    table: wgpu::Buffer,
    /// The pass's own buffer besides: the last frame's vertices.
    last: wgpu::Buffer,
    nodes: Vec<u32>,
    systems: u32,
    max_count: u32,
    /// Not run yet: the first run's motion vectors are zero (no last frame).
    fresh: std::cell::Cell<bool>,
    /// The systems' own meshes (`scene::ParticleSystem::mesh`): each one's BLAS is built again after the pass.
    meshes: Vec<u32>,
    /// Per system: its particle count, whether the translucency pass draws it, and its state when hidden or shown in
    /// place (`set_particles_hidden`): `Shown`; `Collapse` (this frame's pass collapses its quads), `Collapsed` (zero
    /// its count next frame), `Idle`; `Showing` (this frame's pass is its first: no motion vectors), `ShowRan` (clear
    /// that next frame).
    counts: Vec<u32>,
    translucent: Vec<bool>,
    hidden: std::cell::RefCell<Vec<Hidden>>,
    /// Per system: whether it is light-sampled (`emitter_area > 0 && !translucent`), its object slot (`power`), and
    /// for `spark_burst` its `(life, period)` window so an idle burst does not clamp the whole frame's temporal history.
    spark_window: Vec<(bool, u32, Option<(f32, f32)>)>,
    customs: std::cell::RefCell<Vec<[f32; 4]>>,
}

/// A particle system's state as hidden in place (`ParticleGpu::hidden`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Hidden {
    Shown,
    Collapse,
    Collapsed,
    Idle,
    Showing,
    ShowRan,
}

/// Volume training points per frame at most (translucent.wgsl `volume_train`).
pub const VOLUME_TRAIN_CAP: u32 = 8192;

/// Translucent particles (`transparent` materials; hardware RT): their own BLAS + TLAS over their vertices, which the
/// particle pass writes (`vertices` from `first_vertex`, three a triangle), from triangle `first` in the kernel's
/// tables; the translucency pass's parameters and volume training points (translucent.wgsl).
pub struct Translucent {
    pub tlas: wgpu::Tlas,
    /// The systems' meshes (`scene::ParticleSystem::mesh`), an instance of the TLAS each: their BLASes are built with
    /// the other particle meshes' after the pass (`Gpu::build_particles`).
    meshes: Vec<u32>,
    pub params: wgpu::Buffer,
    pub points: wgpu::Buffer,
    pub count: wgpu::Buffer,
}

impl Uploaded {
    /// The light table as it is now, and its groups' spheres (lib.rs `light_groups`).
    pub fn put_lights(&self, q: &wgpu::Queue, lights: &[crate::scene::GpuLight],retained:&crate::scene::Retained) {
        self.heap.write(q, Table::Lights, 0, bytemuck::cast_slice(&retained.light_data(lights)));
        self.heap.write(q, Table::LightGroups, 0, bytemuck::cast_slice(&crate::light_groups(lights)));
    }

    /// Where the kernel finds each table and stream (`Params::table_first`, `word_first`): written with the
    /// parameters, every time (a section that grew moves those after it).
    pub fn place(&self, p: &mut Params) {
        let first = self.heap.firsts();
        p.table_first = std::array::from_fn(|k| std::array::from_fn(|j| first.get(k * 4 + j).copied().unwrap_or(0)));
        let first = self.words.firsts();
        for (k, at) in first.iter().enumerate().take(6) {
            p.word_first[k / 4][k % 4] = *at;
        }
        // 保留 [1].z 的原有语义。前面的段扩容后，框表也会随之移动。
        p.word_first[1][3] = first[Stream::CameraClips.index()];
    }
}


pub const A_GLASS_SHADOWS: u32 = 1;
pub const A_MEDIA_SHADOWS: u32 = 2;
pub const A_CUTOUT_PATHS: u32 = 4;
pub const A_CUTOUT_EMITTERS: u32 = 8;
pub const A_FAR_EMITTERS: u32 = 16;
pub const A_CUTOUT_DEEP: u32 = 32;
/// Live variance-reduction & primary-glass pass (`pathtrace.wgsl` `A_PATH_REG`): normal-map mip variance roughness
/// compensation, secondary-bounce roughness floor, clear-glass primary chain with deterministic outer Fresnel
/// reflection split, and cross-frame reservoir / joint-guide specular reuse.
pub const A_PATH_REG: u32 = 64;
/// 支持的全部近似位；不等于默认启用的位。
pub const A_LIVE: u32 = 127;
pub const A_DEFAULT: u32 = A_LIVE & !A_GLASS_SHADOWS;

// Kernel features (`override FEAT` in pathtrace.wgsl).
pub const F_MASKED: u32 = 1;
pub const F_COVERAGE: u32 = 1 << 23;
/// A particle system's mesh among the instances (`scene::INST_PARTICLES`): a hit on one has its particle's object.
pub const F_PART: u32 = 1024;
pub const F_FOG: u32 = 64;
pub const F_VOLUME: u32 = 128;
pub const F_TEX: u32 = 256;
pub const F_FUNC: u32 = 512;
// (1024: the emitter-reservoir experiment, removed 2026-11-13.)
pub const F_GLASS: u32 = 2048;
pub const F_COAT: u32 = 4096;
/// A material that can be a mirror alone (`mirror_possible`; pathtrace.wgsl's of the name): a live frame's first
/// pass follows what it shows, and the kernel has the code for it.
pub const F_MIRROR: u32 = 8192;
/// The scene has instances (scene::Instance): TLAS instances with their record as custom data, shaded from
/// model-space triangles through their `instances` record.
pub const F_INST: u32 = 16384;
/// Bounded participating media (`VolumeMesh`; pathtrace.wgsl `media_track`): compiled out where no scene has one.
pub const F_MEDIA: u32 = 32768;
/// Opaque particles: the kernel's emitter handling for them (nominal areas, emission not light-sampled), compiled out
/// elsewhere.
pub const F_PEMIT: u32 = 65536;
/// Homogeneous media (`VolumeMesh` `homogeneous`, water): the live kernel's analytic attenuation of paths and shadow
/// rays through them (pathtrace.wgsl `media_homogeneous`), compiled out elsewhere (it cost a scene with other media
/// 0.6 ms).
pub const F_HMEDIA: u32 = 131072;
/// Procedural geometry (`ProceduralMesh`; pathtrace.wgsl `proc_*`): AABB candidates in every ray query, its hits'
/// own surface path. Compiled out where no scene has any (`THREERT_FEATURES_ON` forces it in, to measure that cost).
pub const F_PROC: u32 = 262144;
/// Instance colours (`InstancedMesh.setColorAt`): object entries of 4 vec4s, the base colour times the 4th
/// (`scene::object_stride`).
pub const F_TINT: u32 = 524288;
/// three.js MeshBasicMaterial (`scene::MAT_UNLIT`): seen by camera rays, lit by nothing, lighting nothing.
pub const F_UNLIT: u32 = 1 << 20;
/// 保留旧位号供特性掩码兼容；背景现在由帧参数选择。
pub const F_BACKGROUND: u32 = 1 << 21;
/// three.js `vertexColors` (`scene::tri_colors`): a colour per triangle vertex multiplies the base colour.
pub const F_VCOLOR: u32 = 1 << 22;
/// Density grids (`scene::GridBuild`): the grid atlas (binding 19) and `vgrid` for volume functions. (Bit 24 is
/// F_AERIAL's.)
pub const F_GRID: u32 = 1 << 25;
/// More shadow-casting local lights than the kernel sums exactly at a camera hit (`RIS_EXACT`): they are resampled,
/// guided live by the light tiles (pathtrace.wgsl "Light tiles"; the live view's `light_tiles` pass runs for such a
/// scene).
pub const F_LISTS: u32 = 1 << 27;
/// A material function on an instanced mesh: its inputs outside full shading (pathtrace.wgsl `mat_in_at`) place the
/// triangle by its instance. Compiled out where no scene has one: the kernel's compiler works the placement out for
/// every call otherwise, taken or not (Kabukicho's 64,224 emitters with a function, none on an instance: frame GPU
/// +2.7 %).
pub const F_IFUNC: u32 = 1 << 28;
/// Glass among an instance's other sections: a shadow ray steps through a hit whose row says glass (trace_hw.wgsl;
/// software traversal skips such a triangle of a unit). Compiled out where no instance mixes the two: one that is all
/// glass is out of a shadow ray's way by its mask (`scene::rows_cast`).
pub const F_IGLASS: u32 = 1 << 29;
/// A mesh that deforms among the instances (a posed skinned model's): the first hit's motion takes its previous
/// frame's vertices from where its instance's record says. Compiled out where no mesh deforms: with the read in every
/// kernel a scene without one paid for it (a flight over a city: frame GPU +0.6 %, five pairs of five).
pub const F_DEFORM: u32 = 1 << 30;
pub const F_INTERIOR: u32 = 1 << 31;
/// Whether a scene with more such lights has the light tiles (`F_LISTS`): `THREERT_LIGHT_TILES=1|0`, else everywhere
/// but Android. On Adreno 740 they took OpenStrikeRT's Foundry from 31 to 48 ms a frame (249 x 140, one bounce):
/// there the lights are resampled as in a scene of fewer, unguided (docs/RUNTIME.md "Android").
pub fn light_tiles_on() -> bool {
    light_tiles_of(std::env::var("THREERT_LIGHT_TILES").ok().as_deref(), cfg!(target_os = "android"))
}

fn light_tiles_of(var: Option<&str>, android: bool) -> bool {
    var.map_or(!android, |v| v == "1")
}
/// Local lights the kernel sums exactly (pathtrace.wgsl `RIS_EXACT`; the test below holds the two together).
pub const RIS_EXACT: usize = 8;
/// The features that change the kernel's source (an `@if` flag) rather than switch code in it (`FEAT`).
// 普通场景不向驱动提交嵌套介质循环及其额外的硬件光线查询。
pub const F_SOURCE: u32 = F_UNITS | F_INTERIOR;
/// Software traversal's units (units.rs; shaders/trace_units.wgsl): the walk of a scene's instances, spliced into
/// the software traversal (F_SOURCE). Never with hardware traversal.
pub const F_UNITS: u32 = 1 << 26;
/// The sky's aerial perspective (SkyAtmosphere `aerialPerspective`; pathtrace.wgsl `aerial_tr`) on every path segment
/// that ends on a surface: compiled out where no scene has it.
pub const F_AERIAL: u32 = 1 << 24;
/// Features a scene needs; `THREERT_FEATURES` (bit mask) restricts them for profiling.
pub fn features(scene: &Scene) -> u32 {
    features_of(&scene.materials, scene.environment.features(), !scene.textures.is_empty(), !scene.shaders.is_empty(), instance_features(scene))
}

impl Params {
    /// What the kernel takes from the render preset and the camera's exposure: the bounce limit, the depth Russian
    /// roulette starts at, the firefly clamp on indirect paths (relative to the exposure), energy compensation.
    pub fn set_preset(&mut self, native: &crate::desc::NativePreset, exposure: &crate::desc::Exposure) {
        self.counts[2] = native.max_bounces;
        self.counts[3] = native.russian_roulette_depth;
        self.misc[0] = native.firefly_clamp(exposure);
        self.misc[1] = exposure.start();
        self.misc[2] = native.energy_compensation;
    }
}

/// 背景显隐随帧参数切换，不再为它重编译整套管线。
pub fn environment_features(fog: Option<&crate::desc::Fog>, aerial: [f32; 4]) -> u32 {
    let mut f = if aerial[0] > 0.0 { F_AERIAL } else { 0 };
    if let Some(fog) = fog.filter(|fog| fog.density > 0.0) {
        f |= F_FOG | if fog.volumetric.as_ref().is_some_and(|v| v.scattering > 0.0) { F_VOLUME } else { 0 };
    }
    f
}

/// Kernel features of the scene's structure, which parameter edits do not change: F_INST and F_MASKED for the
/// instanced meshes (cutout triangles among them), F_MEDIA for participating media (F_HMEDIA for homogeneous ones),
/// F_PEMIT for opaque particles, F_PROC for procedural geometry, F_TINT for instance colours, F_IFUNC for a material
/// function on an instanced mesh, F_IGLASS for glass on one, F_DEFORM for a mesh that deforms.
pub fn instance_features(scene: &Scene) -> u32 {
    // (F_GRID also for a volume function that calls `vgrid` on a node without a grid: it reads zeros.)
    let grid = !scene.grids.is_empty() || (!scene.media.is_empty() && scene.volume_fns.iter().any(|(_, code, helpers)| code.contains("vgrid(") || helpers.contains("vgrid(")));
    let media = if scene.media.is_empty() { 0 } else { F_MEDIA } | if scene.media.iter().any(|m| m.a[2] != 0) { F_HMEDIA } else { 0 } | if grid { F_GRID } else { 0 };
    let particles = if scene.particles.iter().any(|p| !p.translucent) || !scene.gpu_particles.is_empty() { F_PEMIT } else { 0 } | if scene.procs.is_empty() { 0 } else { F_PROC } | if scene.tinted { F_TINT } else { 0 } | if scene.gpu_vcolors.is_empty() { 0 } else { F_VCOLOR } | if light_tiles_on() && scene.lights.iter().filter(|l| l.pos[3] != 0.0 && l.ext[3] >= 0.5).count() > RIS_EXACT { F_LISTS } else { 0 };
    if scene.gpu_instances.is_empty() {
        return media | particles;
    }
    // (An instance's rows say its materials and their classes.)
    let function = |mat: u32| scene.materials.get(mat as usize).is_some_and(|m| m.tex1[3] != 0);
    let rows = |i: &crate::scene::Instance| &scene.rows[i.rows as usize..][..scene.meshes[i.mesh as usize].sect_count as usize];
    let any_row = |bit: u32| scene.instances.iter().any(|i| rows(i).iter().any(|r| r[0] & bit != 0));
    let mixed_glass = scene.instances.iter().any(|i| i.bits & crate::scene::INST_GLASS != 0 && i.cast_shadow);
    let ifunc = if scene.rows.iter().any(|r| function(crate::scene::row_material(r))) { F_IFUNC } else { 0 };
    let iglass = if mixed_glass { F_IGLASS } else { 0 };
    let masked = any_row(crate::scene::ROW_CUTOUT);
    let deform = if scene.meshes.iter().any(|m| m.deforms) { F_DEFORM } else { 0 };
    // (Hardware traversal's: the particle passes run with it alone, and software traversal has such a mesh flat.)
    let part = if scene.units.is_none() && !(scene.particles.is_empty() && scene.gpu_particles.is_empty()) { F_PART } else { 0 };
    media | particles | ifunc | iglass | deform | part | F_INST | if masked { F_MASKED } else { 0 } | if scene.units.is_some() { F_UNITS } else { 0 }
}

/// Whether a material's own numbers leave a mirror alone possible (pathtrace.wgsl `mirror_possible`, `mirror_alone`):
/// its roughness under the kernel's `DELTA_ROUGHNESS`, metal whole, no glass. (Its textures can only lower them.)
pub fn mirror_possible(m: &crate::scene::GpuMaterial) -> bool {
    m.params[1] < 0.025 && m.params[0] >= 1.0 && m.layer[0] <= 0.0
}

/// `features` from the parts parameter edits change (the materials; `environment`: `environment_features`), and the
/// scene's structure (`instances`: `instance_features`).
pub fn features_of(ms: &[crate::scene::GpuMaterial], environment: u32, textures: bool, functions: bool, instances: u32) -> u32 {
    let mut f = instances | environment;
    if ms.iter().any(|m| m.tex1[2] & crate::scene::MAT_INTERIOR != 0) { f |= F_INTERIOR; }
    if ms.iter().any(|m| m.uv2[3] < 0.0) { f |= F_COVERAGE; }
    if textures {
        f |= F_TEX;
    }
    if functions {
        f |= F_FUNC;
    }
    if ms.iter().any(|m| m.layer[0] > 0.0) {
        f |= F_GLASS;
    }
    if ms.iter().any(|m| m.layer[2] > 0.0) {
        f |= F_COAT;
    }
    if ms.iter().any(|m| (m.tex1[2] & crate::scene::MAT_UNLIT) != 0) {
        f |= F_UNLIT;
    }
    if ms.iter().any(mirror_possible) {
        f |= F_MIRROR;
    }
    if let Some(mask) = std::env::var("THREERT_FEATURES").ok().and_then(|v| v.parse::<u32>().ok()) {
        f &= mask | F_INST | F_PROC | F_TINT; // not optional: they say what the instances' records / the object table hold
    }
    // Features compiled in although the scene does not use them (the perf smoke's cost of a contract compiled in but off).
    if let Some(on) = std::env::var("THREERT_FEATURES_ON").ok().and_then(|v| v.parse::<u32>().ok()) {
        f |= on;
    }
    f
}

pub struct EnvMap {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<[f32; 4]>,
}

pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub color: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// With `Params::motion.y` (`render --signals`): what the camera saw directly, and the specular share at the camera
    /// hit (the diffuse signal: color less both). Zero otherwise.
    pub emission: Vec<[f32; 3]>,
    pub specular: Vec<[f32; 3]>,
    /// Variance of the per-pixel mean luminance.
    pub variance: Vec<f32>,
    pub samples: u32,
    /// Translucent particles to lay over the (denoised) image: per pixel colour (premultiplied) and transmittance;
    /// empty without them.
    pub overlay: Vec<[f32; 4]>,
}

/// Timestamps around the BLAS build (`run_particles`): a one-thread dispatch that reads the particle pass's output and
/// the TLAS, so Metal orders it after the particle pass and around the build (passes that share no resource overlap).
const STAMP_WGSL: &str = "enable wgpu_ray_query;
@group(0) @binding(0) var<storage, read> v: array<f32>;
@group(0) @binding(1) var acc: acceleration_structure;
@compute @workgroup_size(1, 1, 1)
fn stamp() {
    var rq: ray_query;
    rayQueryInitialize(&rq, acc, RayDesc(0u, 0xffu, 0.0, v[0] * 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0)));
    rayQueryProceed(&rq);
}
";

/// Reopen the selected Vulkan adapter with NGX's instance and device extensions. Keep the original adapter
/// available for fallback, and never replace a non-Vulkan adapter (e.g. when WGPU_BACKEND requests DX12).
#[cfg(dlss)]
async fn open_dlss(
    info: &wgpu::AdapterInfo, desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue, DlssSdk, bool)> {
    const PROJECT: uuid::Uuid = uuid::uuid!("7e2053f1-3c7a-4d3c-9a60-d28593bcfdb7");
    let mut support = dlss_wgpu::FeatureSupport::default();
    let instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    let instance = dlss_wgpu::create_instance(PROJECT, &instance_desc, &mut support)?;
    anyhow::ensure!(support.super_resolution_supported, "missing NGX Vulkan instance extensions");
    let adapter = instance.enumerate_adapters(wgpu::Backends::VULKAN).await.into_iter()
        .find(|adapter| adapter.get_info() == *info)
        .ok_or_else(|| anyhow!("the selected Vulkan adapter is unavailable in the NGX instance"))?;
    let (device, queue) = dlss_wgpu::request_device(PROJECT, &adapter, desc, &mut support, Some(desc.required_limits.clone()))?;
    anyhow::ensure!(support.super_resolution_supported, "missing NGX Vulkan device extensions");
    let sdk = dlss_wgpu::DlssSdk::new(PROJECT, device.clone())?;
    Ok((instance, adapter, device, queue, sdk, support.ray_reconstruction_supported))
}

impl Gpu {
    /// The GPU, waited for (the native shell; a browser has `new_async`: nothing may block there).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Gpu> {
        pollster::block_on(Self::new_async())
    }

    /// `new`, with a host's own options instead of the environment's.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_with(options: GpuOptions) -> Result<Gpu> {
        pollster::block_on(Self::new_async_with(options))
    }

    /// The adapter and the device come from futures: a browser resolves them from its event loop.
    pub async fn new_async() -> Result<Gpu> {
        Self::new_async_with(GpuOptions::from_env()).await
    }

    /// `new_async`, with a host's own options instead of the environment's.
    pub async fn new_async_with(options: GpuOptions) -> Result<Gpu> {
        Self::new_async_with_factory(options, None, |_| {}).await
    }

    /// Notify a native host as soon as the final device is selected, before compiling the tracer.
    /// Cloned handles can already drive a raster preview while this constructor finishes.
    /// The host must still handle later initialization errors separately.
    pub async fn new_async_notifying(
        options: GpuOptions,
        ready: impl FnOnce(&wgpu::Instance, &wgpu::Adapter, &wgpu::Device, &wgpu::Queue, bool),
    ) -> Result<Gpu> {
        Self::new_async_with_factory(options, None, |g| {
            ready(&g.instance, &g.adapter, &g.device, &g.queue, g.hwrt);
        }).await
    }

    /// 允许宿主插件在最终适配器上扩充设备能力。只在设备初始化时调用，
    /// 缓存与设备一起就绪，先通知预览，再按配置准备光追入口。
    pub async fn new_async_with_factory(
        options: GpuOptions,
        factory: Option<DeviceFactory>,
        ready: impl FnOnce(&Gpu),
    ) -> Result<Gpu> {
        let mode = options.pipelines;
        let explicit = wgpu::Backends::from_env();
        let select = async |backends| {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = backends;
            let timing = std::env::var_os("THREERT_GPU_TIMING").map(|_| std::time::Instant::now());
            let instance = wgpu::Instance::new(desc);
            let instance_time = timing.map(|t| t.elapsed());
            let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false, compatible_surface: None, ..Default::default()
            }).await?;
            if let (Some(t), Some(created)) = (timing, instance_time) {
                eprintln!("gpu_timing instance_us={} adapter_us={}", created.as_micros(), (t.elapsed() - created).as_micros());
            }
            Ok::<_, wgpu::RequestAdapterError>((instance, adapter))
        };
        // On Windows avoid initializing both native drivers on the common Vulkan RT path.
        // Respect explicit backend selection, and retain the normal selection for other systems.
        let selected = if cfg!(target_os = "windows") && explicit.is_none() {
            match select(wgpu::Backends::VULKAN).await {
                Ok(pair) if pair.1.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) => Ok(pair),
                _ => select(wgpu::Backends::PRIMARY).await,
            }
        } else {
            select(explicit.unwrap_or(wgpu::Backends::PRIMARY)).await
        };
        let (instance, adapter) = selected.map_err(|e| anyhow!("no GPU adapter: {e}"))?;
        let adapter_info = adapter.get_info();
        let al = adapter.limits();
        // The defaults, lowered where the adapter cannot meet them (the iOS Simulator's GPU allows 15 inter-stage
        // variables, not 16); on desktop GPUs this changes nothing.
        let mut limits = wgpu::Limits::default().or_worse_values_from(&al);
        limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
        limits.max_buffer_size = al.max_buffer_size;
        limits.max_texture_array_layers = al.max_texture_array_layers;
        limits.max_texture_dimension_2d = al.max_texture_dimension_2d;
        // The merged binding layout (merged.rs): a browser's, where a stage has eight storage buffers; natively with
        // THREERT_MERGED=1, on software traversal (what a browser has) and the device held to the same eight (a
        // layout with more does not validate).
        let force_web = options.tier == Some(PipelineTier::WebCompat);
        let merged = cfg!(target_arch = "wasm32") || std::env::var("THREERT_MERGED").is_ok_and(|v| v == "1");
        limits.max_storage_buffers_per_shader_stage = if merged { crate::merged::STORAGE_BUFFERS } else { al.max_storage_buffers_per_shader_stage.min(31) };
        let max_stage_storage_buffers = limits.max_storage_buffers_per_shader_stage;
        // Storage + uniform buffers and acceleration structures together (the translucency pass binds 24 storage
        // buffers, 25 with the loop guard's, 2 uniform ones and 2 structures; Metal allows 29).
        limits.max_buffers_and_acceleration_structures_per_shader_stage = al.max_buffers_and_acceleration_structures_per_shader_stage.min(31);
        limits.max_acceleration_structures_per_shader_stage = al.max_acceleration_structures_per_shader_stage;
        limits.max_blas_geometry_count = al.max_blas_geometry_count;
        limits.max_blas_primitive_count = al.max_blas_primitive_count;
        limits.max_tlas_instance_count = al.max_tlas_instance_count;
        let hwrt = !merged && adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) && std::env::var("THREERT_HWRT").map(|v| v != "0").unwrap_or(true);
        let tier = if !force_web && hwrt && !merged && max_stage_storage_buffers >= 16 {
            PipelineTier::Native
        } else {
            PipelineTier::WebCompat
        };
        let native_tier = tier == PipelineTier::Native;
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let subgroups = !merged
            && !force_web
            && adapter.features().contains(wgpu::Features::SUBGROUP)
            && options.subgroups.unwrap_or(true);
        let mut features = if hwrt { wgpu::Features::EXPERIMENTAL_RAY_QUERY } else { wgpu::Features::empty() };
        if timestamps {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if subgroups {
            features |= wgpu::Features::SUBGROUP;
        }
        if !merged && adapter.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
            features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }
        if !merged && adapter.features().contains(wgpu::Features::FLOAT32_FILTERABLE) {
            features |= wgpu::Features::FLOAT32_FILTERABLE;
        }
        if !merged && adapter.features().contains(wgpu::Features::VULKAN_GOOGLE_DISPLAY_TIMING) {
            features |= wgpu::Features::VULKAN_GOOGLE_DISPLAY_TIMING;
        }
        // Compiled pipelines kept between runs, where a host gave a directory and the backend has a cache.
        let cache_feature = options.pipeline_cache.as_ref().and_then(|_| crate::pipeline_cache::PipelineCache::feature(&adapter, &adapter_info));
        features |= cache_feature.unwrap_or(wgpu::Features::empty());
        let device_desc = wgpu::DeviceDescriptor {
            label: Some("threert"),
            required_features: features,
            required_limits: limits,
            // Ray queries are still flagged experimental in wgpu 30.
            experimental_features: if hwrt { unsafe { wgpu::ExperimentalFeatures::enabled() } } else { wgpu::ExperimentalFeatures::disabled() },
            ..Default::default()
        };
        // 先确定唯一设备的所有者，不能让两个后端各自创建设备再混用句柄。
        let provided = factory.and_then(|open| match open(&adapter, &device_desc) {
            Ok(pair) => Some(pair),
            Err(err) => {
                eprintln!("GPU device provider unavailable: {err:#}");
                None
            }
        });
        #[cfg(dlss)]
        let (instance, adapter, device, queue, dlss_sdk, dlss_rr) = if let Some((device, queue)) = provided {
            (instance, adapter, device, queue, None, false)
        } else {
            let dlss = if adapter_info.backend == wgpu::Backend::Vulkan && adapter_info.vendor == 0x10de
                && std::env::var("THREERT_DLSS").is_ok_and(|v| v == "1")
            {
                match open_dlss(&adapter_info, &device_desc).await {
                    Ok(opened) => Some(opened),
                    Err(err) => {
                        eprintln!("DLSS unavailable: {err:#}");
                        None
                    }
                }
            } else {
                None
            };
            match dlss {
                Some((instance, adapter, device, queue, sdk, rr)) => (instance, adapter, device, queue, Some(sdk), rr),
                None => {
                    let (device, queue) = adapter.request_device(&device_desc).await?;
                    (instance, adapter, device, queue, None, false)
                }
            }
        };
        #[cfg(not(dlss))]
        let (device, queue) = match provided {
            Some(pair) => pair,
            None => adapter.request_device(&device_desc).await?,
        };
        let pipeline_cache = cache_feature.and_then(|_| crate::pipeline_cache::PipelineCache::open(&device, options.pipeline_cache.as_ref()?, &adapter_info)).map(std::sync::Arc::new);
        let whole_tables = !merged && !options.table_views_on(merged, cfg!(target_os = "android"));
        let switches = options.kernel;
        let approx = options.approx.unwrap_or(A_DEFAULT) & A_LIVE;
        let src = kernel_template();
        let base_kernel = std::sync::Arc::new(compiler::BaseKernel::new(KernelVariant {
            native_tier, subgroups, merged, whole_tables, guard: loop_guard_of(false),
            ..KernelVariant::new(hwrt, switches, 0)
        }));
        let [entries, live_entries, tl_entries] = kernel_layout_entries(LayoutShape { hwrt, native_tier, merged, whole_tables, guard: guard_room(hwrt) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let live_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("live"), entries: &live_entries });
        let no_grid_view = grid_texture(&device, "no grid", [1, 1, 1], false).create_view(&Default::default());
        let grid_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grid sim"),
            entries: &[
                layout_entry(0, UNIFORM_BUFFER),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: GRID_FORMAT, view_dimension: wgpu::TextureViewDimension::D3 }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: GRID_FORMAT, view_dimension: wgpu::TextureViewDimension::D3 }, count: None },
                layout_entry(6, storage_buffer(true)),
            ],
        });
        let no_live_bufs = KernelBufs::new(&device, merged, guard_room(hwrt), native_tier, 1, [64; 5]);
        let no_live = live_bind_group(&device, &live_layout, &no_live_bufs, false);
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout), Some(&live_layout)], immediate_size: 0 });
        let (tl_layout, tl_pipeline_layout, tl_live_layout, no_live_tl) = if hwrt {
            let l = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("translucent"), entries: &tl_entries });
            // (What the pass reads of group 1: the radiance cache, the light tiles' lists, the camera hits, the loop guard's count. A stage's buffers are counted against Metal's limit.)
            let tl_vis: Vec<_> = live_entries.iter().filter(|e| merged || [1, 2, 3, crate::merged::LISTS_BINDING, crate::merged::FIRST_BINDING, crate::merged::GUARD_BINDING].contains(&e.binding)).copied().collect();
            let vl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("live, translucent"), entries: &tl_vis });
            let tpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("translucent"), bind_group_layouts: &[Some(&layout), Some(&vl), Some(&l)], immediate_size: 0 });
            let nv = live_bind_group(&device, &vl, &no_live_bufs, true);
            (Some(l), Some(tpl), Some(vl), Some(nv))
        } else {
            (None, None, None, None)
        };
        let mut gpu = Gpu {
            scene_independent: None,
            #[cfg(dlss)]
            dlss_sdk,
            #[cfg(dlss)]
            dlss_rr,
            instance, adapter, timestamps, tier, subgroups, max_stage_storage_buffers, device, queue, adapter_info, whole_tables, switches, approx, approx_default: approx, pipeline_cache, transfer_gate: Default::default(), source: std::sync::Arc::new(src), base_kernel, merged, modules: Default::default(), pipeline_layout: pl, pipelines: Default::default(), warming: Default::default(), layout, live_layout, no_live, no_live_bufs, no_grid_view, grid_layout, fill: Default::default(), weigh: Default::default(), hwrt, pages: Default::default(), streams: Default::default(), tl_layout, tl_pipeline_layout, tl_live_layout, no_live_tl, tl_pipelines: Default::default(), kernel_passes: Default::default(), proc_cache: Default::default(), proc_blases: Default::default(),
        };
        // 缓存初始化只有一处。最外层批次覆盖设备通知和本轮预热，异步宿主可持有嵌套批次。
        let _batch = gpu.pipeline_batch();
        ready(&gpu);
        match mode {
            PipelineMode::SceneSpecialized => { gpu.base_kernel.get(&gpu.device, &gpu.source); }
            PipelineMode::SceneIndependent => gpu.prepare_scene_independent()?,
            PipelineMode::OnDemand => {}
        }
        Ok(gpu)
    }

    /// 同一设备上的独立场景。共享只读布局、管线、编译缓存和队列传输门，
    /// 不复制上一场景的纹理页、动态纹理、程序几何或写入中的计数器。
    /// 调用方仍须为新场景创建自己的 LiveCore 和历史。
    pub fn for_scene(&self) -> Self {
        // 非实时入口也会写循环保护计数。只共享布局，不共享其绑定的缓冲。
        let no_live_bufs = KernelBufs::new(&self.device, self.merged, self.guard_room(), self.is_native_tier(), 1, [64; 5]);
        let no_live = live_bind_group(&self.device, &self.live_layout, &no_live_bufs, false);
        let no_live_tl = self.tl_live_layout.as_ref().map(|layout| live_bind_group(&self.device, layout, &no_live_bufs, true));
        Self {
            scene_independent: self.scene_independent.clone(),
            instance: self.instance.clone(),
            adapter: self.adapter.clone(),
            timestamps: self.timestamps,
            tier: self.tier,
            subgroups: self.subgroups,
            max_stage_storage_buffers: self.max_stage_storage_buffers,
            #[cfg(dlss)]
            dlss_sdk: self.dlss_sdk.clone(),
            #[cfg(dlss)]
            dlss_rr: self.dlss_rr,
            device: self.device.clone(),
            queue: self.queue.clone(),
            adapter_info: self.adapter_info.clone(),
            whole_tables: self.whole_tables,
            switches: self.switches,
            approx: self.approx,
            approx_default: self.approx_default,
            pipeline_cache: self.pipeline_cache.clone(),
            transfer_gate: self.transfer_gate.clone(),
            source: self.source.clone(),
            base_kernel: self.base_kernel.clone(),
            merged: self.merged,
            modules: self.modules.clone(),
            pipeline_layout: self.pipeline_layout.clone(),
            pipelines: self.pipelines.clone(),
            warming: self.warming.clone(),
            layout: self.layout.clone(),
            live_layout: self.live_layout.clone(),
            no_live,
            no_live_bufs,
            no_grid_view: self.no_grid_view.clone(),
            grid_layout: self.grid_layout.clone(),
            fill: self.fill.clone(),
            weigh: self.weigh.clone(),
            hwrt: self.hwrt,
            pages: Default::default(),
            streams: Default::default(),
            tl_layout: self.tl_layout.clone(),
            tl_pipeline_layout: self.tl_pipeline_layout.clone(),
            tl_live_layout: self.tl_live_layout.clone(),
            no_live_tl,
            tl_pipelines: self.tl_pipelines.clone(),
            kernel_passes: self.kernel_passes.clone(),
            proc_cache: Default::default(),
            proc_blases: Default::default(),
        }
    }

    /// Whether this device runs on `PipelineTier::Native` (unconstrained by the browser 8-storage-buffer baseline).
    pub fn is_native_tier(&self) -> bool {
        self.tier == PipelineTier::Native
    }

    /// Whether this device successfully initialized NGX with DLSS Super Resolution support.
    pub fn dlss_supported(&self) -> bool {
        #[cfg(dlss)]
        { self.dlss_sdk.is_some() }
        #[cfg(not(dlss))]
        { false }
    }

    /// Whether this device's kernel buffers have the loop guard's count (`guard_room`; always in the merged layout).
    pub fn guard_room(&self) -> bool {
        guard_room(self.hwrt)
    }

    /// 宿主自建管线与渲染器共用此设备的缓存；不要跨设备使用缓存句柄。
    pub fn pipeline_cache(&self) -> Option<std::sync::Arc<crate::pipeline_cache::PipelineCache>> {
        self.pipeline_cache.clone()
    }

    /// 对一次建场、预热或多管线编译合并持久化，不改变编译和提交顺序。
    pub fn pipeline_batch(&self) -> Option<crate::pipeline_cache::CacheBatch> {
        self.pipeline_cache.as_ref().map(|cache| cache.batch())
    }

    /// 外部视口使用 try_lock，忙时推迟一次重绘，不阻塞窗口消息处理。
    pub fn transfer_gate(&self) -> std::sync::Arc<std::sync::Mutex<()>> {
        self.transfer_gate.clone()
    }

    /// The pipeline cache for the descriptor of a pipeline about to be made (None: nothing is kept between runs).
    pub fn cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref().map(|c| c.for_pipeline())
    }

    /// The pipelines made since the last call, to the cache's file (pipeline_cache.rs: nothing when none was made, or
    /// the cache already had them). The renderer calls it after it compiles a kernel variant, a scene's passes and
    /// the live passes; a host that makes pipelines of its own with `cache` calls it after them.
    pub fn save_pipeline_cache(&self) {
        if let Some(c) = &self.pipeline_cache {
            c.save();
        }
    }

    /// The approximations of the live views made on this device from now on (`A_*`; None: the options').
    pub fn set_approx(&mut self, approx: Option<u32>) {
        self.approx = approx.unwrap_or(self.approx_default) & A_LIVE;
    }

    /// The path-tracing kernel specialised for a scene (feature mask + material functions), compiled on first use.
    pub fn pipeline(&self, k: &Kernel, live: bool) -> wgpu::ComputePipeline {
        let (p, made) = self.maker().pipeline(k, live, self.cache());
        if made {
            self.save_pipeline_cache();
        }
        p
    }

    /// The entries of the live passes made so far (`kernel_pass`), for tests: which were made, and when.
    #[cfg(test)]
    pub fn kernel_passes_made(&self) -> Vec<&'static str> {
        self.kernel_passes.lock().unwrap().keys().map(|k| k.2).collect()
    }

    /// A live pass of a scene's kernel variant beside `main`: `first_hit` (the frame's camera rays, before its paths),
    /// `finish` (the pixels a sample's trace left), `media_train` (the volume voxels) or `media_composite` (camera
    /// rays through media, after the trace).
    pub fn kernel_pass(&self, k: &Kernel, entry: &'static str) -> wgpu::ComputePipeline {
        let (p, made) = self.maker().pass(k, entry, self.cache());
        if made {
            self.save_pipeline_cache();
        }
        p
    }

    /// The translucency pass's pipelines for a scene's kernel variant.
    pub fn translucent_pipelines(&self, k: &Kernel, live: bool) -> TranslucentPipelines {
        let (p, made) = self.maker().translucent(k, live, self.cache());
        if made {
            self.save_pipeline_cache();
        }
        p
    }

    /// What makes this device's kernel modules and pipelines, for whichever thread makes them.
    fn maker(&self) -> KernelMaker {
        KernelMaker {
            device: self.device.clone(),
            source: self.source.clone(),
            base_kernel: self.base_kernel.clone(),
            variant: KernelVariant { native_tier: self.is_native_tier(), subgroups: self.subgroups, merged: self.merged, whole_tables: self.whole_tables, ..KernelVariant::new(self.hwrt, self.switches, 0) },
            layout: self.pipeline_layout.clone(),
            tl_layout: self.tl_pipeline_layout.clone(),
            modules: self.modules.clone(),
            pipelines: self.pipelines.clone(),
            passes: self.kernel_passes.clone(),
            tl: self.tl_pipelines.clone(),
        }
    }

    /// Whether what a live frame asks of kernel `k` is made: its `main`, the passes named, and the translucency
    /// pass's pipelines if `translucent`.
    pub fn kernel_ready(&self, k: &Kernel, passes: &[&'static str], translucent: bool) -> bool {
        self.pipelines.lock().unwrap().get(&(k.features, k.hash, true, k.approx_of(true))).is_some_and(|p| p.get().is_some())
            && passes.iter().all(|e| self.kernel_passes.lock().unwrap().get(&(k.features, k.hash, *e, k.approx)).is_some_and(|p| p.get().is_some()))
            && (!translucent || self.tl_pipelines.lock().unwrap().contains_key(&(k.features, k.hash, true, k.approx_of(true))))
    }

    /// 场景准备完毕后生成一次，预备、上传和绘制共享此描述，不猜测材质特性。
    pub(crate) fn scene_kernel(&self, scene: &Scene) -> Kernel {
        Kernel { approx: self.approx, ..Kernel::new(scene) }
    }

    pub(crate) fn viewport_passes(&self, k: &Kernel, guides: bool, out_guides: bool) -> Vec<&'static str> {
        let mut passes = vec!["first_hit", "direct"];
        if self.is_native_tier() { passes.extend(["direct_temporal", "indirect_temporal", "indirect_spatial"]); }
        if !self.merged { passes.push("finish"); }
        if guides { passes.push("surface_guides"); }
        if out_guides { passes.push("guides"); }
        if k.features & F_MEDIA != 0 { passes.extend(["media_train", "media_composite"]); }
        passes
    }

    /// Makes what `kernel_ready` asks of `k` on another thread, each pipeline on one of its own (a driver compiles a
    /// kernel variant for half a second to tens of seconds): the frame goes on with the kernel it has and takes this
    /// one when it is ready. Nothing if it is ready, or being made.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn warm_kernel(&self, k: &Kernel, passes: &[&'static str], translucent: bool) {
        if self.kernel_ready(k, passes, translucent) || !self.warming.lock().unwrap().insert((k.features, k.hash, k.approx)) {
            return;
        }
        let (maker, k, passes, warming) = (self.maker(), k.clone(), passes.to_vec(), self.warming.clone());
        let cache = self.pipeline_cache.clone();
        let work = move || {
            let _batch = cache.as_ref().map(|c| c.batch());
            let compiled = cache.as_ref().map(|c| c.for_pipeline());
            // (The module first: every pipeline is made of it.)
            let _ = maker.module(&k);
            std::thread::scope(|s| {
                s.spawn(|| maker.pipeline(&k, true, compiled));
                for entry in &passes {
                    s.spawn(|| maker.pass(&k, entry, compiled));
                }
                if translucent {
                    s.spawn(|| maker.translucent(&k, true, compiled));
                }
            });
            warming.lock().unwrap().remove(&(k.features, k.hash, k.approx));
        };
        std::thread::spawn(work);
    }

    /// (A browser has no thread to give, and its device is one thread's: its frame makes its kernel itself,
    /// live/frame.rs `choose_kernel`.)
    #[cfg(target_arch = "wasm32")]
    pub fn warm_kernel(&self, _: &Kernel, _: &[&'static str], _: bool) {}

    /// The translucency pass's bind group (group 2) drawing into `target` (live: the composed image; offline: sums);
    /// `low`: (colour, transmittance) per traced pixel, where a live view draws below full resolution
    /// (`translucent_low`; translucent.wgsl `tlow`).
    pub fn translucent_bind_group(&self, t: &Translucent, target: &wgpu::Buffer, low: &wgpu::Buffer) -> wgpu::BindGroup {
        fn e(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding: b, resource: buf.as_entire_binding() }
        }
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("translucent"),
            layout: self.tl_layout.as_ref().unwrap(),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: t.tlas.as_binding() }, e(1, &t.params), e(2, target), e(3, &t.points), e(4, &t.count), e(5, low)],
        })
    }

    /// A view's buffer of the trace's samples (`Uploaded::accum`): a `Pixel` a pixel, the largest buffer a view holds
    /// (`view_fits`).
    pub fn accum_buffer(&self, w: u32, h: u32) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("accum"), size: w as u64 * h as u64 * SAMPLE_BYTES, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }

    /// Whether this device holds a view of `w` x `h` (its samples in one buffer).
    pub fn view_fits(&self, w: u32, h: u32) -> bool {
        self.buffer_fits(w as u64 * h as u64 * SAMPLE_BYTES)
    }

    /// A view's buffer for translucent particles drawn below full resolution (`translucent_bind_group`'s `low`).
    pub fn translucent_low(&self, w: u32, h: u32) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("translucent low"), size: (w as u64 * h as u64).max(1) * 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false })
    }

    /// Another buffer for the trace's samples (a view of another size): the scene bound again with it.
    pub fn set_accum(&self, up: &mut Uploaded, accum: &wgpu::Buffer) {
        up.accum = accum.clone();
        self.rebind_scene(up);
    }

    /// The radiance cache's per-frame resolve (pathtrace.wgsl `cache_resolve`; kernel bind groups).
    pub fn cache_resolve_pipeline(&self) -> wgpu::ComputePipeline {
        if let Some(set) = &self.scene_independent { return set.passes["cache_resolve"].clone(); }
        let module = self.base_kernel.get(&self.device, &self.source);
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cache resolve"),
            layout: Some(&self.pipeline_layout),
            module,
            entry_point: Some("cache_resolve"),
            compilation_options: Default::default(),
            cache: self.cache(),
        });
        self.save_pipeline_cache();
        p
    }


    /// Uploads a prepared scene (geometry, materials, textures, environment, acceleration structures) and returns the
    /// bind group used by both the offline and the live kernels. `accum` holds one 80-byte Pixel per output pixel.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(&self, scene: &Scene, accum: &wgpu::Buffer, nodes: &[u8], emitters: &[[f32; 4]], emitter_tris: &[crate::GpuEmitterTri], emitter_runs: &crate::EmitterRuns, light_tree: &[[f32; 4]], env: &EnvMap, env_cdf: &[f32], energy: &[[f32; 4]], timings: &mut Vec<(String, f64)>) -> Result<Uploaded> {
        self.upload_kernel(self.scene_kernel(scene), scene, accum, nodes, emitters, emitter_tris, emitter_runs, light_tree, env, env_cdf, energy, timings)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_kernel(&self, kernel: Kernel, scene: &Scene, accum: &wgpu::Buffer, nodes: &[u8], emitters: &[[f32; 4]], emitter_tris: &[crate::GpuEmitterTri], emitter_runs: &crate::EmitterRuns, light_tree: &[[f32; 4]], env: &EnvMap, env_cdf: &[f32], energy: &[[f32; 4]], timings: &mut Vec<(String, f64)>) -> Result<Uploaded> {
        let d = &self.device;
        let t0 = Instant::now();
        // (A buffer is never empty: zeros where the scene has nothing for it.)
        let buf = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            let data: &[u8] = if bytes.is_empty() { &[0u8; 512] } else { bytes };
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage })
        };
        // The same with `extra` zeroed bytes after the data (the edit room; none: as `buf`).
        let buf_room = |label: &str, bytes: &[u8], extra: usize, usage: wgpu::BufferUsages| {
            if extra == 0 {
                return buf(label, bytes, usage);
            }
            let b = d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: ((bytes.len() + extra) as u64).next_multiple_of(4), usage, mapped_at_creation: true });
            if !bytes.is_empty() {
                b.slice(..bytes.len() as u64).get_mapped_range_mut().expect("mapped at creation").copy_from_slice(bytes);
            }
            b.unmap();
            b
        };
        let records: Vec<crate::scene::GpuInstance> = scene.gpu_instances.iter().chain(&scene.proc_records).copied().collect();
        // (Software traversal's units have room as hardware traversal's instances do: `prepare` sized their trees'
        // by the same figures.)
        let room = EditRoom::for_scene(scene, scene.indexed.indices.len(), records.len(), self.hwrt, scene.units.is_some());
        let st = wgpu::BufferUsages::STORAGE;
        // (COPY_SRC: the live view's in-place edits grow these past their room by a copy, live/edits.rs `edit_geometry`.)
        let edit = st | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        // The vertices, with room for three a triangle of the edit room; and those that move, as they are (their
        // previous frame's).
        let ix = &scene.indexed;
        anyhow::ensure!(scene.meshes.iter().all(|m| m.sect_count as usize <= crate::scene::MESH_SECTIONS), "a mesh with more than 65,536 sections");
        let b_vertices = buf_room("vertices", bytemuck::cast_slice(&ix.vertices), room.tris * 3 * crate::indexed::VERTEX_BYTES, edit | if self.hwrt { wgpu::BufferUsages::BLAS_INPUT } else { wgpu::BufferUsages::empty() });
        let b_prev = buf("previous vertices", bytemuck::cast_slice(&ix.vertices[ix.dynamic.0 as usize..(ix.dynamic.0 + ix.dynamic.1) as usize]), edit);
        // (A particle pass's own last positions of the vertices that move: 16 bytes each.)
        let last_bytes = ix.dynamic.1.max(1) as u64 * 16;
        // The vertex colours' bytes on the GPU (the edit room's included).
        timings.push(("vcolor_mb".into(), if scene.gpu_vcolors.is_empty() { 0.0 } else { (scene.gpu_vcolors.len() * 4 + room.tris * 12) as f64 / (1 << 20) as f64 }));
        // (With units, edits write trees into it: units.rs.)
        // (COPY_SRC: read back by the test that holds a refit tree to its triangles.)
        let b_nodes = buf("nodes", nodes, if scene.units.is_some() { st | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC } else { st });
        // (Software traversal: the trees' leaves, with the edit room's.)
        let b_leaves = buf_room("leaves", bytemuck::cast_slice(&ix.leaves), if self.hwrt { 0 } else { room.tris * crate::indexed::LEAF_BYTES }, edit);
        // What the triangles hold on the GPU besides their BLASes: vertices (48 B each), indices (12 B a triangle), the
        // rows of those that have one (16 B), and the software BVH: its nodes and its leaves' triangles (48 B each)
        // (ROADMAP § 6 step 2's table: a meshed representation against voxel data).
        timings.push(("tri_data_mb".into(), (ix.vertices.len() * crate::indexed::VERTEX_BYTES + ix.indices.len() * 12 + ix.leaves.len() * crate::indexed::LEAF_BYTES + nodes.len()) as f64 / (1 << 20) as f64));
        let (words, region_words, proc_room) = self.upload_words(scene, env_cdf, room.proc_words, room.tris, room.records, timings)?;
        let room = EditRoom { proc_words: proc_room, ..room };
        let grids = self.make_grids(&scene.grids, &scene.media, &scene.grid_programs);
        let grid_view = grids.as_ref().map_or_else(|| self.no_grid_view.clone(), |g| g.atlas.create_view(&Default::default()));
        let b_accum = accum.clone();
        let b_params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: std::mem::size_of::<Params>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

        let (tex_view, tex_info) = self.texture_pages(scene, timings);
        // The scene's tables, the sections of one buffer (heap.rs), written as it is made. The objects' and the
        // records' have the edits' room after them (the procedural objects' records follow the model instances').
        let none = [crate::scene::GpuInstance::default()];
        let spheres = crate::light_groups(&scene.lights);
        let light_data=scene.retained.light_data(&scene.lights);
        let parts: [(Table, &[u8], usize); Table::COUNT] = [
            (Table::LightTree, bytemuck::cast_slice(light_tree), 0),
            (Table::Materials, bytemuck::cast_slice(&scene.materials), 0),
            (Table::Lights, bytemuck::cast_slice(&light_data), 0),
            (Table::LightGroups, bytemuck::cast_slice(&spheres), 0),
            (Table::Emitters, bytemuck::cast_slice(emitters), 0),
            (Table::TexInfo, bytemuck::cast_slice(&tex_info[..]), 0),
            (Table::Objects, bytemuck::cast_slice(&scene.objects), room.objects * scene.object_stride() * 16),
            (Table::Instances, bytemuck::cast_slice(if records.is_empty() { &none[..] } else { &records[..] }), room.records * std::mem::size_of::<crate::scene::GpuInstance>()),
            (Table::Media, bytemuck::cast_slice(&scene.media), 0),
            (Table::Energy, bytemuck::cast_slice(energy), 0),
            (Table::GlassEnergy, bytemuck::cast_slice(crate::glass_energy_lut()), 0),
            (Table::EmitterTris, bytemuck::cast_slice(emitter_tris), 0),
        ];
        assert!(parts.iter().enumerate().all(|(k, p)| p.0.index() == k), "the tables in `Table`'s order");
        let heap = Heap::filled(d, &parts.map(|p| (p.1.len() + p.2) as u64), |put| parts.iter().for_each(|p| put(p.0, 0, p.1)));

        let env_tex = self.env_texture(env);
        let env_view = env_tex.create_view(&Default::default());
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        // Hardware acceleration structures: a BLAS a mesh (model space, a geometry a section), a TLAS instance a
        // placement (its custom data its record; shadow casters mask 1, the rest mask 2), then the procedural objects'.
        // Every geometry is flagged opaque, a cutout's too: every query forces opacity (trace_hw.wgsl).
        let mut accel = None;
        if self.hwrt {
            let tb = Instant::now();
            // (The indices' first word in the words' heap.)
            let index_first = (words.at(Stream::Indices) / 4) as u32;
            // (Room for one at least: a scene of the sky alone.)
            let t = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: (scene.instances.len() + scene.procs.len() + room.records).max(1) as u32, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build });
            // Per mesh: its geometries, one a section (`InstMesh::parts`): first triangle, count.
            let mesh_parts: Vec<Vec<(u32, u32)>> = scene.meshes.iter().map(|m| m.parts(&scene.sections).into_iter().map(|(at, count)| (m.first + at, count)).collect()).collect();
            // (A translucent particle system's is not flagged opaque: the translucency pass asks for every hit.)
            let layered: std::collections::HashSet<usize> = scene.particles.iter().filter(|p| p.translucent).map(|p| p.mesh as usize).collect();
            // Nor is a section that an instance draws as a cutout with maps (cutout.rs): a ray that goes by the maps
            // is given its triangles one by one to ask the map of (trace_hw.wgsl); every other ray forces opacity.
            let mapped: std::collections::HashSet<(usize, usize)> = scene
                .instances
                .iter()
                .flat_map(|i| (0..scene.meshes[i.mesh as usize].sect_count as usize).filter(|&s| scene.rows.get(i.rows as usize + s).is_some_and(|r| crate::cutout::row_run(r).is_some())).map(|s| (i.mesh as usize, s)))
                .collect();
            let mesh_sizes: Vec<Vec<wgpu::BlasTriangleGeometrySizeDescriptor>> = mesh_parts
                .iter()
                .zip(&ix.meshes)
                .enumerate()
                .map(|(mesh, (parts, &(_, vertices)))| {
                    parts
                        .iter()
                        .enumerate()
                        .map(|(section, &(_, count))| wgpu::BlasTriangleGeometrySizeDescriptor {
                            vertex_format: wgpu::VertexFormat::Float32x3,
                            vertex_count: vertices.max(1),
                            index_format: Some(wgpu::IndexFormat::Uint32),
                            index_count: Some(count * 3),
                            flags: if layered.contains(&mesh) || mapped.contains(&(mesh, section)) { wgpu::AccelerationStructureGeometryFlags::empty() } else { wgpu::AccelerationStructureGeometryFlags::OPAQUE },
                        })
                        .collect()
                })
                .collect();
            // A mesh that does not deform is built once, traced fast, and compacted when it is built (below): a build
            // allocates a structure's worst case. Deforming meshes (posed skinned models', particle systems') are
            // rebuilt every new pose: built fast rather than traced fast, and left as built.
            let compacting = std::env::var("THREERT_BLAS_COMPACT").map(|v| v != "0").unwrap_or(true);
            let still = |k: usize| compacting && !scene.meshes[k].deforms && scene.meshes[k].count > 0;
            let meshes: Vec<wgpu::Blas> = mesh_sizes
                .iter()
                .enumerate()
                .map(|(k, s)| {
                    let flags = if scene.meshes[k].deforms { wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD } else { wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE };
                    let flags = if still(k) { flags | wgpu::AccelerationStructureFlags::ALLOW_COMPACTION } else { flags };
                    d.create_blas(&wgpu::CreateBlasDescriptor { label: None, flags, update_mode: wgpu::AccelerationStructureUpdateMode::Build }, wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: s.clone() })
                })
                .collect();
            // What the triangle BLASes' builds allocate (Metal's own sizes; each instanced mesh once): what a deforming
            // mesh's and an edit's hold. A compacted one keeps a part of it, which wgpu does not tell: half in a city
            // and a street, four fifths in one mesh of six million triangles (docs/RUNTIME.md "The scene's triangles").
            // A geometry: its first vertex and how many, its first triangle and how many.
            let mut blas_per_tri = 0.0;
            let parts: Vec<Vec<(u32, u32, u32, u32)>> = mesh_parts.iter().zip(&ix.meshes).map(|(ps, &(vfirst, vcount))| ps.iter().map(|&(first, count)| (vfirst, vcount.max(1), first, count)).collect()).collect();
            if let Some(bytes) = parts.iter().map(|ps| self.tri_blas_bytes(&b_vertices, &words.buffer, index_first, ps)).sum::<Option<u64>>() {
                timings.push(("tri_blas_mb".into(), bytes as f64 / (1 << 20) as f64));
                let tris: u64 = parts.iter().flatten().map(|p| p.3 as u64).sum();
                blas_per_tri = bytes as f64 / tris.max(1) as f64;
            }
            anyhow::ensure!(scene.instances.len() + scene.procs.len() <= 1 << 24, "too many instances for 24-bit custom data");
            // Procedural geometry: one AABB BLAS per distinct geometry (object space; kept across uploads by the
            // geometry's hash, so a rebuild builds only new ones), and per mesh a TLAS instance of it after the model
            // instances, whose custom data is the mesh's record; its hits are told apart by their kind.
            let proc_base = scene.instances.len();
            let mut built = self.proc_blases.lock().unwrap();
            let mut kept: std::collections::HashMap<[u8; 32], (wgpu::Blas, u64)> = Default::default();
            let mut proc_new: Vec<(usize, wgpu::Buffer, wgpu::BlasAABBGeometrySizeDescriptor)> = vec![];
            let geo_blas: Vec<wgpu::Blas> = scene.proc_layout.as_ref().map_or(vec![], |l| {
                l.blobs
                    .iter()
                    .enumerate()
                    .map(|(k, (b, _))| {
                        let (blas, bytes) = built.get(&b.hash).cloned().unwrap_or_else(|| {
                            let size = wgpu::BlasAABBGeometrySizeDescriptor { primitive_count: (b.boxes.len() / 6) as u32, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE };
                            let blas = d.create_blas(&wgpu::CreateBlasDescriptor { label: Some("proc"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build }, wgpu::BlasGeometrySizeDescriptors::AABBs { descriptors: vec![size.clone()] });
                            let boxes = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("proc boxes"), contents: bytemuck::cast_slice(&b.boxes), usage: wgpu::BufferUsages::BLAS_INPUT });
                            let bytes = self.aabb_blas_bytes(&boxes, size.primitive_count).unwrap_or(0);
                            proc_new.push((k, boxes, size));
                            (blas, bytes)
                        });
                        kept.insert(b.hash, (blas.clone(), bytes));
                        blas
                    })
                    .collect()
            });
            // What the procedural BLASes hold on the GPU (each distinct geometry once; ROADMAP § 6 step 2's table).
            timings.push(("proc_blas_mb".into(), kept.values().map(|(_, b)| *b).sum::<u64>() as f64 / (1 << 20) as f64));
            *built = kept;
            drop(built);
            let mesh_geo: Vec<(Vec<(u32, u32)>, Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)> = mesh_parts.into_iter().zip(mesh_sizes).collect();
            let mut a = Accel { tlas: t, vertices: b_vertices.clone(), indices: words.buffer.clone(), index_first, mesh_verts: ix.meshes.clone(), packed: vec![false; meshes.len()], meshes, mesh_geo, blas_per_tri };
            // The BLASes' builds (the meshes', then the new procedural ones'), in batches of at most BLAS_BATCH_TRIS
            // triangles (a BLAS larger alone), each submitted and waited for: wgpu-core gives one build a single scratch
            // buffer for all its BLASes, the sum of theirs, and on a GPU of 8 GB a city's (a few thousand meshes) did not
            // fit beside the scene. A batch's still meshes are compacted before the next is built (each a copy into a
            // structure of the size its build reported; the one it was built in is freed), so what is held at once is
            // the compacted ones and one batch as built.
            let tris: Vec<u64> = a.mesh_geo.iter().map(|(parts, _)| parts.iter().map(|p| p.1 as u64).sum()).chain(proc_new.iter().map(|p| p.2.primitive_count as u64)).collect();
            let n = a.meshes.len();
            let mut start = 0;
            while start < tris.len() {
                let (mut end, mut sum) = (start + 1, tris[start]);
                while end < tris.len() && sum + tris[end] <= BLAS_BATCH_TRIS {
                    sum += tris[end];
                    end += 1;
                }
                let batch: Vec<u32> = (start..end.min(n)).map(|k| k as u32).collect();
                let mut entries = mesh_entries(&a, &batch);
                entries.extend(proc_new[start.max(n) - n..end.max(n) - n].iter().map(|(k, boxes, size)| wgpu::BlasBuildEntry {
                    blas: &geo_blas[*k],
                    geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry { size, stride: 24, aabb_buffer: boxes, primitive_offset: 0 }]),
                }));
                let mut enc = d.create_command_encoder(&Default::default());
                enc.build_acceleration_structures(entries.iter(), std::iter::empty::<&wgpu::Tlas>());
                let _guard = self.transfer_gate.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.submit([enc.finish()]);
                drop(entries);
                // (The size a structure compacts to is read back when its build is done: the wait hands it over.)
                let packed: Vec<usize> = batch.iter().map(|&k| k as usize).filter(|&k| still(k)).collect();
                for &k in &packed {
                    a.meshes[k].prepare_compaction_async(|_| {});
                }
                self.device.poll(wgpu::PollType::wait_indefinitely())?;
                for k in packed {
                    if a.meshes[k].ready_for_compaction() {
                        a.meshes[k] = self.queue.compact_blas(&a.meshes[k]);
                        a.packed[k] = true;
                    }
                }
                start = end;
            }
            // The last compacted copies are done before the TLAS is built over them: they are the queue's own writes,
            // which go with whatever is submitted next, and on Metal a TLAS built in another submit than a BLAS it
            // references, before that one is done, can see it unbuilt (`build_top`).
            let _guard = self.transfer_gate.lock().unwrap_or_else(|e| e.into_inner());
            if a.packed.contains(&true) {
                self.queue.submit([]);
                self.device.poll(wgpu::PollType::wait_indefinitely())?;
            }
            // The instances, of the BLASes as they are now, and the TLAS over them.
            for (k, inst) in scene.instances.iter().enumerate() {
                let w = inst.world;
                let row = |r: usize| [w.x_axis[r], w.y_axis[r], w.z_axis[r], w.w_axis[r]];
                let [r0, r1, r2] = [row(0), row(1), row(2)];
                let xf = [r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3], r2[0], r2[1], r2[2], r2[3]];
                a.tlas[k] = Some(wgpu::TlasInstance::new(&a.meshes[inst.mesh as usize], xf, k as u32, mesh_mask(inst.bits, inst.cast_shadow, inst.hidden)));
            }
            for (j, p) in scene.procs.iter().enumerate() {
                let record = (scene.gpu_instances.len() + j) as u32;
                let k = scene.proc_layout.as_ref().map_or(j, |l| l.blob_of[j]);
                a.tlas[proc_base + j] = Some(wgpu::TlasInstance::new(&geo_blas[k], tlas_rows(p.world), record, instance_mask(p.cast_shadow, p.hidden)));
            }
            let mut enc = d.create_command_encoder(&Default::default());
            enc.build_acceleration_structures(std::iter::empty::<&wgpu::BlasBuildEntry>(), [&a.tlas]);
            self.queue.submit([enc.finish()]);
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
            accel = Some(a);
            timings.push(("accel_build_ms".into(), tb.elapsed().as_secs_f64() * 1000.0));
        }
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let bg_parts = BindParts { nodes: b_nodes, leaves: b_leaves, tex_view, env_view, sampler, grid_view };
        let bg = self.scene_bind_group(&SceneBuffers { params: &b_params, vertices: &b_vertices, heap: &heap, words: &words, prev_vertices: &b_prev, accum: &b_accum, parts: &bg_parts, accel: accel.as_ref() });
        // Translucent particles (hardware RT): the translucency pass's own TLAS, built again after the particle pass:
        // an instance of it a system's mesh, the instance's record in its custom data as in the scene's TLAS.
        let layered: Vec<(u32, u32)> = scene.particles.iter().filter(|p| p.translucent).filter_map(|p| scene.instances.iter().position(|i| i.mesh == p.mesh).map(|r| (p.mesh, r as u32))).collect();
        let translucent = match &accel {
            Some(a) if !layered.is_empty() => {
                let mut tlas = d.create_tlas(&wgpu::CreateTlasDescriptor { label: Some("translucent"), max_instances: layered.len() as u32, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build });
                for (k, &(mesh, record)) in layered.iter().enumerate() {
                    tlas[k] = Some(wgpu::TlasInstance::new(&a.meshes[mesh as usize], [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], record, 0xff));
                }
                let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("translucent params"), size: 48, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let points = d.create_buffer(&wgpu::BufferDescriptor { label: Some("volume points"), size: VOLUME_TRAIN_CAP as u64 * 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
                let count = d.create_buffer(&wgpu::BufferDescriptor { label: Some("volume point count"), size: 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let t = Translucent { tlas, meshes: layered.iter().map(|l| l.0).collect(), params, points, count };
                // Built once now (collapsed quads): bind groups may use the TLAS before the first particle pass. (The
                // systems' meshes with their TLAS, in one build.)
                let mut enc = d.create_command_encoder(&Default::default());
                enc.build_acceleration_structures(mesh_entries(a, &t.meshes).iter(), [&t.tlas]);
                self.queue.submit([enc.finish()]);
                Some(t)
            }
            _ => None,
        };
        // (The particle passes' pipeline constant: vec4s an object entry, 4 with instance colours.)
        let object_stride = [("OBJECT_STRIDE", scene.object_stride() as f64)];
        // Particle systems (hardware RT: the pass writes their BLASes' input).
        let particles = match &accel {
            Some(a) if !scene.particles.is_empty() => {
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("particles"), source: wgpu::ShaderSource::Wgsl(particle_source(scene).into()) });
                let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("particles"), layout: None, module: &module, entry_point: Some("particles"), compilation_options: wgpu::PipelineCompilationOptions { constants: &object_stride, ..Default::default() }, cache: self.cache() });
                let sm = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("stamp"), source: wgpu::ShaderSource::Wgsl(STAMP_WGSL.into()) });
                let sp = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("stamp"), layout: None, module: &sm, entry_point: Some("stamp"), compilation_options: Default::default(), cache: self.cache() });
                // The stamps depend on what is rebuilt last: the translucent TLAS when there is one.
                let stl = translucent.as_ref().map_or(&a.tlas, |t| &t.tlas);
                let sbg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("stamp"), layout: &sp.get_bind_group_layout(0), entries: &[e(0, &b_vertices), wgpu::BindGroupEntry { binding: 1, resource: stl.as_binding() }] });
                let stamp = (sp, sbg);
                let systems: Vec<ParticleSystemGpu> = scene
                    .particles
                    .iter()
                    .map(|ps| {
                        let o = &scene.objects[ps.object as usize * scene.object_stride()];
                        let mut p = [0.0f32; 32];
                        p.copy_from_slice(&ps.params);
                        // (A system hidden at build runs nothing: its quads stay collapsed at the node.)
                        // (Its mesh's first vertex: four a particle.)
                        ParticleSystemGpu { a: [ix.meshes[ps.mesh as usize].0, if ps.hidden { 0 } else { ps.count }, ps.object, ps.func], b: [ps.seed, ix.meshes[ps.mesh as usize].0 - ix.dynamic.0, 0, 0], c: [o[0], o[1], o[2], 0.0], p, d: ps.custom }
                    })
                    .collect();
                // COPY_DST: pivot updates (`set_particle_pivot`).
                let b_sys = buf("particle systems", bytemuck::cast_slice(&systems), edit);
                let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("particle params"), size: 48, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let last = d.create_buffer(&wgpu::BufferDescriptor { label: Some("particles last"), size: last_bytes, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
                let written = ParticleTargets { vertices: &b_vertices, prev_vertices: &b_prev, heap: &heap };
                let pbg = particle_bind_group(d, &pipeline, "particles", &[(0, &params), (1, &b_sys), (7, &last)], &written);
                let nodes = scene.particles.iter().map(|p| p.seed).collect();
                let meshes = scene.particles.iter().map(|p| p.mesh).collect();
                let counts = scene.particles.iter().map(|p| p.count).collect();
                let translucent_sys = scene.particles.iter().map(|p| p.translucent).collect();
                let hidden = std::cell::RefCell::new(scene.particles.iter().map(|p| if p.hidden { Hidden::Idle } else { Hidden::Shown }).collect());
                let spark_window = scene
                    .particles
                    .iter()
                    .map(|p| {
                        let win = scene.particle_fns.get(p.func as usize).and_then(|(name, ..)| {
                            (name == "spark_burst").then_some((*p.params.get(4).unwrap_or(&1.2), *p.params.get(7).unwrap_or(&0.0)))
                        });
                        (p.emitter_area > 0.0 && !p.translucent, p.object, win)
                    })
                    .collect();
                let customs = std::cell::RefCell::new(scene.particles.iter().map(|p| p.custom).collect());
                Some(ParticleGpu { pipeline, stamp, bg: pbg, params, table: b_sys, last, nodes, systems: systems.len() as u32, max_count: scene.particles.iter().map(|p| p.count).max().unwrap_or(0), fresh: std::cell::Cell::new(true), meshes, counts, translucent: translucent_sys, hidden, spark_window, customs })
            }
            _ => None,
        };
        // Stateful GPU particles (hardware RT, as `Particles`): their states (zero: none alive), the game's spawns, the
        // voxel occupancy grid they collide with (a word without one).
        let gpu_particles = match &accel {
            Some(a) if !scene.gpu_particles.is_empty() => {
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu particles"), source: wgpu::ShaderSource::Wgsl(gpu_particle_source(scene).into()) });
                let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("gpu particles"), layout: None, module: &module, entry_point: Some("gpu_particles"), compilation_options: wgpu::PipelineCompilationOptions { constants: &object_stride, ..Default::default() }, cache: self.cache() });
                let systems: Vec<GpuParticleSystemGpu> = scene
                    .gpu_particles
                    .iter()
                    .map(|ps| {
                        let c = &ps.collide;
                        let flags = u32::from(c.plane.is_some()) | if c.voxels { 2 } else { 0 };
                        GpuParticleSystemGpu { a: [ix.meshes[ps.mesh as usize].0, ps.capacity, ps.object, ps.program], b: [ps.seed, ix.meshes[ps.mesh as usize].0 - ix.dynamic.0, 0, 0], c: [ps.pivot[0], ps.pivot[1], ps.pivot[2], flags as f32], d: [c.plane.unwrap_or(0.0), c.restitution, c.friction, 0.0], e: [0; 4], p: ps.params }
                    })
                    .collect();
                let table = buf("gpu particle systems", bytemuck::cast_slice(&systems), edit);
                let states = scene.gpu_particles.iter().map(|ps| (ps.object + ps.capacity) as u64).max().unwrap_or(1) * 64;
                let state = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gpu particle states"), size: states, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
                let spawns = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gpu particle spawns"), size: (MAX_SPAWNS * 32) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gpu particle params"), size: 80, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let last = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gpu particles last"), size: last_bytes, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
                let occ = scene.voxel_occupancy.as_ref().filter(|_| scene.gpu_particles.iter().any(|p| p.collide.voxels)).map(|o| o.read().unwrap().clone());
                let (grid, grid_o, grid_n) = match &occ {
                    Some(o) => (buf("voxel occupancy", bytemuck::cast_slice(&o.words), edit), [o.origin[0], o.origin[1], o.origin[2], o.cell], [o.dims[0], o.dims[1], o.dims[2], o.row_words() as u32]),
                    None => (buf("voxel occupancy", &[0u8; 16], edit), [0.0; 4], [0; 4]),
                };
                if let Some(o) = &scene.voxel_occupancy {
                    o.write().unwrap().dirty.clear();
                }
                let written = ParticleTargets { vertices: &b_vertices, prev_vertices: &b_prev, heap: &heap };
                let bg = particle_bind_group(d, &pipeline, "gpu particles", &[(0, &params), (1, &table), (7, &last), (8, &state), (9, &spawns), (10, &grid)], &written);
                let host = scene.gpu_particles.iter().map(|ps| (0u32, 0.0f32, ps.rate)).collect();
                let sm = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("stamp"), source: wgpu::ShaderSource::Wgsl(STAMP_WGSL.into()) });
                let sp = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("stamp"), layout: None, module: &sm, entry_point: Some("stamp"), compilation_options: Default::default(), cache: self.cache() });
                let sbg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("stamp"), layout: &sp.get_bind_group_layout(0), entries: &[e(0, &b_vertices), wgpu::BindGroupEntry { binding: 1, resource: a.tlas.as_binding() }] });
                let light_sampled = scene.gpu_particles.iter().map(|p| (p.emitter_area > 0.0, p.object)).collect();
                Some(GpuParticlesGpu { pipeline, stamp: (sp, sbg), bg, params, table, last, state, spawns, grid, systems: std::cell::RefCell::new(systems), host: std::cell::RefCell::new(host), nodes: scene.gpu_particles.iter().map(|p| p.node).collect(), max_cap: scene.gpu_particles.iter().map(|p| p.capacity).max().unwrap_or(0), frame: std::cell::Cell::new(0), fresh: std::cell::Cell::new(true), grid_o, grid_n, meshes: scene.gpu_particles.iter().map(|p| p.mesh).collect(), light_sampled })
            }
            _ => None,
        };
        // The skinning pass, a job each mesh that deforms: under hardware traversal (it writes the BLASes' input too),
        // and under software traversal where such a mesh is a unit.
        let skin = (!scene.retained.skinned.is_empty() && (accel.is_some() || scene.units.is_some())).then(|| self.skin_pass(scene, &b_vertices, scene.units.is_some().then_some((&words.buffer, &bg_parts.leaves))));
        {
            let _guard = self.transfer_gate.lock().unwrap_or_else(|e| e.into_inner());
            self.queue.submit([]);
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        timings.push(("upload_ms".into(), t0.elapsed().as_secs_f64() * 1000.0));
        // (The scene's own pipelines, made above: particles, grid programs.)
        self.save_pipeline_cache();
        // (What moves emitters after the load needs hardware ray tracing: triangles reposed in place, the particle passes.)
        let fills = match &accel {
            Some(_) => EmitterFills { particles: self.emitter_fill(&emitter_runs.particles, &b_vertices, &heap, &words) },
            None => EmitterFills::default(),
        };
        Ok(Uploaded { bg, bg_parts, heap, accum: b_accum, params: b_params, kernel, vertices: b_vertices, prev_vertices: b_prev, accel, units: scene.units.clone(), particles, gpu_particles, skin, fills, grids, translucent, vcolors: !scene.gpu_vcolors.is_empty(), media_nodes: scene.media_nodes.clone(), media_hidden: std::cell::RefCell::new(scene.media.iter().map(|m| m.a[1] == crate::scene::MEDIUM_HIDDEN).collect()), room, words, cdf_words: env_cdf.len(), region_words, env_tex })
    }

    /// Bytes Metal allocates for an AABB BLAS over `count` boxes in `boxes` (its own size query through wgpu-hal; None
    /// on other backends).

    fn upload_words(&self, scene: &Scene, env_cdf: &[f32], room_words: usize, room_tris: usize, room_rows: usize, timings: &mut Vec<(String, f64)>) -> Result<(Heap<Stream>, usize, usize)> {
        let t = Instant::now();
        let l = scene.proc_layout.as_ref();
        let (head, blob_words) = l.map_or((0, 0), |l| (l.head.len(), l.blob_words));
        let colors: &[u8] = bytemuck::cast_slice(&scene.gpu_vcolors);
        let color_bytes = if colors.is_empty() { 0 } else { colors.len() + room_tris * 12 };
        let rows: &[u8] = bytemuck::cast_slice(&scene.rows);
        let row_bytes = if rows.is_empty() && room_rows == 0 { 0 } else { rows.len() + room_rows * 16 };
        // The triangles' indices.
        let ix = &scene.indexed;
        let index_bytes = (ix.indices.len() + room_tris) * 12;
        // The cutouts' maps: as they are (an edit's cutout has none: cutout.rs).
        let maps: &[u8] = bytemuck::cast_slice(&scene.cutout_maps);
        let sizes = |room: usize| [(env_cdf.len() * 4) as u64, ((head + blob_words + room) * 4) as u64, color_bytes as u64, row_bytes as u64, index_bytes as u64, maps.len() as u64, 0];
        let (used, limit) = (Heap::<Stream>::size_for(&sizes(0)), self.device.limits().max_storage_buffer_binding_size as u64);
        if used > limit {
            return Err(anyhow!("procedural geometry: {} MB of data, more than this device binds in one buffer ({} MB)", used >> 20, limit >> 20));
        }
        // (A section's size is rounded up to where the next may start.)
        let room = room_words.min(((limit - used) / 4).saturating_sub(crate::heap::ALIGN / 4) as usize);
        let sizes = sizes(room);
        let blob_at = (head * 4) as u64;
        let blob_bytes = (blob_words * 4) as u64;
        let key = l.map(|l| l.key());
        // (The BLASes are built from the indices' section.)
        let usage = crate::heap::USAGE | if self.hwrt { wgpu::BufferUsages::BLAS_INPUT } else { wgpu::BufferUsages::empty() };
        let mut cache = self.proc_cache.lock().unwrap();
        let reuse = cache.as_ref().filter(|c| blob_bytes > 0 && Some(&c.key) == key.as_ref() && c.bytes == blob_bytes);
        // Reused blobs: the small parts written through the queue, the blobs copied on the GPU (a mapped buffer of the
        // whole size would be zero-filled on the CPU first: 17 ms for 256 MB). New ones: written into the mapping.
        let heap = match (reuse, l) {
            (Some(c), Some(l)) => {
                let heap = Heap::new_with(&self.device, &sizes, usage);
                heap.write(&self.queue, Stream::EnvCdf, 0, bytemuck::cast_slice(env_cdf));
                heap.write(&self.queue, Stream::Procs, 0, bytemuck::cast_slice(&l.head));
                heap.write(&self.queue, Stream::VertexColors, 0, colors);
                heap.write(&self.queue, Stream::Rows, 0, rows);
                heap.write(&self.queue, Stream::Indices, 0, bytemuck::cast_slice(&ix.indices));
                heap.write(&self.queue, Stream::Cutouts, 0, maps);
                let mut e = self.device.create_command_encoder(&Default::default());
                e.copy_buffer_to_buffer(&c.buf, c.offset, &heap.buffer, heap.at(Stream::Procs) + blob_at, c.bytes);
                self.queue.submit([e.finish()]);
                heap
            }
            _ => Heap::filled_with(&self.device, &sizes, usage, |put| {
                put(Stream::EnvCdf, 0, bytemuck::cast_slice(env_cdf));
                put(Stream::VertexColors, 0, colors);
                put(Stream::Rows, 0, rows);
                put(Stream::Indices, 0, bytemuck::cast_slice(&ix.indices));
                put(Stream::Cutouts, 0, maps);
                let Some(l) = l else { return };
                put(Stream::Procs, 0, bytemuck::cast_slice(&l.head));
                for (blob, off) in &l.blobs {
                    let mut at = blob_at + (off * 4) as u64;
                    let mut parts: Vec<&[u8]> = vec![bytemuck::cast_slice(&blob.boxes), bytemuck::cast_slice(&blob.data)];
                    if l.sw {
                        let (nodes, order) = blob.sw_bvh();
                        parts.extend([bytemuck::cast_slice::<_, u8>(nodes), bytemuck::cast_slice(order)]);
                    }
                    for part in parts {
                        put(Stream::Procs, at, part);
                        at += part.len() as u64;
                    }
                }
            }),
        };
        if let Some(key) = key {
            timings.push((if reuse.is_some() { "proc_copy_ms" } else { "proc_upload_ms" }.into(), t.elapsed().as_secs_f64() * 1000.0));
            // The procedural region's GPU bytes (headers, materials, blobs: boxes and data, once per distinct geometry).
            timings.push(("proc_data_mb".into(), ((head + blob_words) * 4) as f64 / (1 << 20) as f64));
            *cache = Some(ProcCache { key, buf: heap.buffer.clone(), offset: heap.at(Stream::Procs) + blob_at, bytes: blob_bytes });
        }
        Ok((heap, head + blob_words, room))
    }


    fn scene_bind_group(&self, b: &SceneBuffers) -> wgpu::BindGroup {
        let view = |binding: u32, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
        let p = b.parts;
        let mut entries = vec![
            buffer_entry(0, b.params),
            buffer_entry(1, b.vertices),
            buffer_entry(4, &b.heap.buffer),
            buffer_entry(5, &b.words.buffer),
            buffer_entry(6, b.prev_vertices),
            view(7, &p.tex_view),
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&p.sampler) },
            view(9, &p.env_view),
            view(10, &p.grid_view),
            buffer_entry(11, b.accum),
        ];
        if !self.hwrt {
            entries.push(buffer_entry(2, &p.leaves));
            entries.push(buffer_entry(3, &p.nodes));
        }
        if !self.merged && !self.whole_tables {
            for &(table, binding) in &crate::merged::TABLE_VIEWS {
                entries.push(wgpu::BindGroupEntry { binding, resource: b.heap.binding(table) });
            }
        }
        if let Some(a) = b.accel {
            entries.push(wgpu::BindGroupEntry { binding: ACC_BINDING, resource: a.tlas.as_binding() });
        }
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.layout, entries: &entries })
    }

    /// The bind groups that hold the scene's buffers again, from `up`'s as they are now (one that grew: the tables,
    /// live/edits.rs): the kernel's, the light list's fills', the skinning pass's and the particle passes'.
    pub fn rebind_scene(&self, up: &mut Uploaded) {
        if let Some(f) = &mut up.fills.particles {
            f.bg = self.emitter_fill_bind_group(&f.runs, &up.vertices, &up.heap, &up.words);
        }
        if let Some(k) = &mut up.skin {
            k.bg = skin_bind_group(&self.device, &k.pipeline, [&k.params, &k.blocks, &k.table, &k.corners, &k.palette], &up.vertices);
            if let Some(l) = &mut k.leaves {
                l.bg = Some(leaf_gather_bind_group(&self.device, l, &up.vertices, &up.words.buffer, &up.bg_parts.leaves));
            }
        }
        if let Some(a) = &mut up.accel {
            (a.vertices, a.indices, a.index_first) = (up.vertices.clone(), up.words.buffer.clone(), (up.words.at(Stream::Indices) / 4) as u32);
        }
        up.bg = self.scene_bind_group(&SceneBuffers { params: &up.params, vertices: &up.vertices, heap: &up.heap, words: &up.words, prev_vertices: &up.prev_vertices, accum: &up.accum, parts: &up.bg_parts, accel: up.accel.as_ref() });
        if up.accel.is_none() {
            return;
        }
        let written = ParticleTargets { vertices: &up.vertices, prev_vertices: &up.prev_vertices, heap: &up.heap };
        if let Some(p) = &mut up.particles {
            p.bg = particle_bind_group(&self.device, &p.pipeline, "particles", &[(0, &p.params), (1, &p.table), (7, &p.last)], &written);
        }
        if let Some(p) = &mut up.gpu_particles {
            p.bg = particle_bind_group(&self.device, &p.pipeline, "gpu particles", &[(0, &p.params), (1, &p.table), (7, &p.last), (8, &p.state), (9, &p.spawns), (10, &p.grid)], &written);
        }
    }


    #[cfg(not(target_arch = "wasm32"))]
    /// Offline translucency: the pass (translucent.wgsl) `spp` times at random points in each pixel, each with a fresh
    /// lighting estimate per hit; the mean (colour, transmittance) per pixel. Empty without translucent particles.
    fn render_translucent(&self, up: &Uploaded, base: Params, spp: u32, (w, h): (u32, u32)) -> Result<Vec<[f32; 4]>> {
        let Some(t) = &up.translucent else { return Ok(vec![]) };
        let d = &self.device;
        let pipeline = self.translucent_pipelines(&up.kernel, false).draw;
        let size = w as u64 * h as u64 * 16;
        let sums = d.create_buffer(&wgpu::BufferDescriptor { label: Some("translucent sums"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        // (Drawn at full resolution: the reduced image's buffer is bound and not read.)
        let tbg = self.translucent_bind_group(t, &sums, &self.translucent_low(1, 1));
        let tp = TranslucentParams { size: [w, h, 0, 0], view: [w, h, 0, 0], misc: [0.0; 4] };
        self.queue.write_buffer(&t.params, 0, bytemuck::bytes_of(&tp));
        let n = spp.max(1);
        for s in 0..n {
            let mut p = base;
            p.size[2] = s;
            up.place(&mut p);
            self.no_live_bufs.place(&mut p);
            self.queue.write_buffer(&up.params, 0, bytemuck::bytes_of(&p));
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("translucent"), timestamp_writes: None });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &up.bg, &[]);
                pass.set_bind_group(1, self.no_live_tl.as_ref().unwrap(), &[]);
                pass.set_bind_group(2, &tbg, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            self.queue.submit([enc.finish()]);
            if s % 4 == 3 {
                self.device.poll(wgpu::PollType::wait_indefinitely())?;
            }
        }
        let readback = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&sums, 0, &readback, 0, size);
        self.queue.submit([enc.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let data = readback.slice(..).get_mapped_range()?;
        let k = 1.0 / n as f32;
        let out = bytemuck::cast_slice::<u8, [f32; 4]>(&data).iter().map(|v| v.map(|x| if x.is_finite() { x * k } else { 0.0 })).collect();
        drop(data);
        readback.unmap();
        Ok(out)
    }

    #[cfg(not(target_arch = "wasm32"))]
    /// Render `spp` samples. `base` holds everything except the per-dispatch sample index.
    #[allow(clippy::too_many_arguments)]
    pub fn render(&self, scene: &Scene, nodes: &[u8], emitters: &[[f32; 4]], emitter_tris: &[crate::GpuEmitterTri], emitter_runs: &crate::EmitterRuns, light_tree: &[[f32; 4]], env: &EnvMap, env_cdf: &[f32], energy: &[[f32; 4]], base: Params, spp: u32, timings: &mut Vec<(String, f64)>) -> Result<Frame> {
        let d = &self.device;
        let (w, h) = (scene.width, scene.height);
        let up = self.upload(scene, &self.accum_buffer(w, h), nodes, emitters, emitter_tris, emitter_runs, light_tree, env, env_cdf, energy, timings)?;
        let pipeline = self.pipeline(&up.kernel, false);
        // Particles: placed once, at the scene time and camera.
        if up.particles.is_some() {
            let mut e = d.create_command_encoder(&Default::default());
            let (c, f) = (base.cam_pos, base.cam_fwd);
            self.run_particles(&up, [c[0], c[1], c[2]], [f[0], f[1], f[2]], base.time[0], 1.0 / 60.0, base.time[2], base.time[1], &mut e, None, None);
            self.queue.submit([e.finish()]);
        }
        // Stateful particles: simulated from the scene's start to its time at 60 steps a second (the spawns of the game's
        // setup at the first), then rendered.
        if up.gpu_particles.is_some() {
            let steps = ((base.time[0].max(0.0) * 60.0).round() as u32).min(MAX_OFFLINE_STEPS);
            let (c, f) = (base.cam_pos, base.cam_fwd);
            let none = std::collections::BTreeMap::new();
            for k in 0..steps.max(1) {
                let mut e = d.create_command_encoder(&Default::default());
                self.run_gpu_particles(&up, [c[0], c[1], c[2]], [f[0], f[1], f[2]], k as f32 / 60.0, 1.0 / 60.0, if k == 0 { &scene.particle_spawns } else { &none }, k + 1 == steps.max(1) && up.particles.is_none(), &mut e, None, None);
                self.queue.submit([e.finish()]);
            }
            if up.particles.is_some() {
                let mut e = d.create_command_encoder(&Default::default());
                // (What the stateful systems placed: the stateless pass above built before they ran.)
                if let Some(a) = &up.accel {
                    self.build_particles(&up, a, false, &mut e);
                }
                self.queue.submit([e.finish()]);
            }
        }
        // The particles' emitters, where the passes above placed them.
        if let Some(f) = &up.fills.particles {
            let mut e = d.create_command_encoder(&Default::default());
            self.fill_emitters(f, &mut e);
            self.queue.submit([e.finish()]);
        }
        // Grid programs: run from the scene's start to its time at 60 frames a second (the sources of the game's setup at
        // the first), then rendered.
        if Self::has_grid_sim(&up) {
            let steps = ((base.time[0].max(0.0) * 60.0).round() as u32).min(MAX_OFFLINE_STEPS);
            let none = std::collections::BTreeMap::new();
            for k in 0..steps {
                let mut e = d.create_command_encoder(&Default::default());
                self.run_grids(&up, k as f32 / 60.0, 1.0 / 60.0, if k == 0 { &scene.grid_sources } else { &none }, &mut e, None);
                self.queue.submit([e.finish()]);
            }
        }
        let (b_accum, b_params, bg) = (&up.accum, &up.params, &up.bg);
        let accum_size = b_accum.size();
        let stopped_before = self.guard_trips(&self.no_live_bufs, &up.kernel)?;


        let t1 = Instant::now();
        let mut enc = d.create_command_encoder(&Default::default());
        enc.clear_buffer(b_accum, 0, None);
        self.queue.submit([enc.finish()]);
        // One dispatch per sample; params are rewritten between submissions. Batch a few per submit.
        let batch = 4u32;
        let mut s = 0u32;
        while s < spp {
            for k in 0..batch.min(spp - s) {
                let mut p = base;
                p.size[2] = s + k;
                up.place(&mut p);
                self.no_live_bufs.place(&mut p);
                self.queue.write_buffer(b_params, 0, bytemuck::bytes_of(&p));
                let mut enc = d.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, bg, &[]);
                    pass.set_bind_group(1, &self.no_live, &[]);
                    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }
                self.queue.submit([enc.finish()]);
            }
            s += batch.min(spp - s);
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
        }
        timings.push(("trace_ms".into(), t1.elapsed().as_secs_f64() * 1000.0));
        // The loop guard, if the kernel has it: a render in which it stopped a loop has wrong pixels, and is an error.
        if let (Some(before), Some(now)) = (stopped_before, self.guard_trips(&self.no_live_bufs, &up.kernel)?) {
            if now != before {
                return Err(anyhow!("the loop guard stopped {} of the kernel's invocations at {} iterations (THREERT_LOOP_GUARD): a traversal that does not end on this scene's data, or a limit too low for it", now.wrapping_sub(before), loop_guard_of(up.kernel.features & F_UNITS != 0).unwrap_or(0)));
            }
        }
        let t_tl = Instant::now();
        let overlay = self.render_translucent(&up, base, spp, (w, h))?;
        if up.translucent.is_some() {
            timings.push(("translucent_ms".into(), t_tl.elapsed().as_secs_f64() * 1000.0));
        }

        let t2 = Instant::now();
        let readback = d.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: accum_size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b_accum, 0, &readback, 0, accum_size);
        self.queue.submit([enc.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let data = readback.slice(..).get_mapped_range()?;
        let px: &[[f32; 20]] = bytemuck::cast_slice(&data); // color, albedo, normal, live-only emission + specular
        let n = (w * h) as usize;
        let mut frame = Frame { width: w, height: h, color: Vec::with_capacity(n), albedo: Vec::with_capacity(n), normal: Vec::with_capacity(n), emission: Vec::with_capacity(n), specular: Vec::with_capacity(n), variance: Vec::with_capacity(n), samples: spp, overlay };
        for p in px {
            let c = p[3].max(1.0);
            let p: [f32; 20] = p.map(|v| if v.is_finite() { v } else { 0.0 });
            frame.color.push([p[0] / c, p[1] / c, p[2] / c]);
            frame.albedo.push([p[4] / c, p[5] / c, p[6] / c]);
            frame.normal.push([p[8] / c, p[9] / c, p[10] / c]);
            frame.emission.push([p[12] / c, p[13] / c, p[14] / c]);
            frame.specular.push([p[16] / c, p[17] / c, p[18] / c]);
            let mean = p[7] / c;
            frame.variance.push(((p[11] / c - mean * mean).max(0.0)) / c);
        }
        drop(data);
        readback.unmap();
        timings.push(("readback_ms".into(), t2.elapsed().as_secs_f64() * 1000.0));
        Ok(frame)
    }
}
