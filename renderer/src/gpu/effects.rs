//! Dynamic GPU simulation passes: particle systems, emitter fills/weights, 3D density grids, media, and mesh skinning.

use super::*;

/// translucent.wgsl's entry points: the pass, volume training (live).
#[derive(Clone)]
pub struct TranslucentPipelines {
    pub draw: wgpu::ComputePipeline,
    pub train: wgpu::ComputePipeline,
    /// Live below full resolution: the traced-resolution particles laid over the output image.
    pub up: wgpu::ComputePipeline,
}

/// translucent.wgsl `TP`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TranslucentParams {
    pub size: [u32; 4],
    pub view: [u32; 4],
    pub misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ParticleSystemGpu {
    pub(super) a: [u32; 4],
    pub(super) b: [u32; 4],
    pub(super) c: [f32; 4],
    pub(super) p: [f32; 32],
    pub(super) d: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GpuParticleSystemGpu {
    pub(super) a: [u32; 4],
    pub(super) b: [u32; 4],
    pub(super) c: [f32; 4],
    pub(super) d: [f32; 4],
    pub(super) e: [u32; 4],
    pub(super) p: [f32; 32],
}

/// Frames an offline render simulates at most before it renders (stateful particles, grid programs): 10 minutes at 60
/// a second, whatever the scene's time.
pub const MAX_OFFLINE_STEPS: u32 = 36_000;

/// The density grids' texel: four half floats (filterable, and a storage texture's format in WebGPU's core).
pub const GRID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(super) fn grid_texture(d: &wgpu::Device, label: &str, dims: [u32; 3], written: bool) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: GRID_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC | if written { wgpu::TextureUsages::STORAGE_BINDING } else { wgpu::TextureUsages::empty() },
        view_formats: &[],
    })
}

/// grid_sim.wgsl `SP`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GridStepGpu {
    pub(super) l2w: [[f32; 4]; 3],
    pub(super) w2l: [[f32; 4]; 3],
    pub(super) dims: [u32; 4],
    pub(super) at: [u32; 4],
    pub(super) t: [f32; 4],
    pub(super) cell: [f32; 4],
    pub(super) custom: [f32; 4],
    pub(super) p: [f32; 32],
}

/// A density grid on the GPU: where it lies in the atlas; with a program, its two half steps (A, B -> A', B' -> A, B:
/// their uniforms and bind groups), its sources, and the owning volume's placement and customData as they are now.
pub(super) struct GridGpu {
    pub(super) id: u32,
    pub(super) node: u32,
    pub(super) dims: [u32; 3],
    pub(super) z0: u32,
    /// `world::DensityGrid::made`: the grid it was built from.
    pub(super) made: u32,
    pub(super) sim: Option<GridSim>,
}

pub(super) struct GridSim {
    /// Field B, the program's own (its state with field A in the atlas; A' and B' are each frame's scratch).
    pub(super) b: wgpu::Texture,
    pub(super) program: u32,
    pub(super) params: [f32; 32],
    pub(super) steps: [(wgpu::Buffer, wgpu::BindGroup); 2],
    pub(super) sources: wgpu::Buffer,
    pub(super) placed: std::cell::Cell<([[f32; 4]; 3], [f32; 4])>,
}

/// Density grids (ROADMAP § 6 step 5b): field A of every grid in one 3D texture, stacked along z (the kernel's binding
/// 19, `vgrid`); the grid programs' pass (grid_sim.wgsl), when a grid has one.
pub struct GridsGpu {
    pub(super) atlas: wgpu::Texture,
    pub(super) pipeline: Option<wgpu::ComputePipeline>,
    /// The grid programs the pipeline was made from (none without one).
    pub(super) programs: Vec<(String, String, String)>,
    pub(super) grids: Vec<GridGpu>,
    pub(super) step: std::cell::Cell<u32>,
}

/// grid_sim.wgsl with the scene's grid programs (`fn gp_<name>`) and their dispatch.
pub(super) fn grid_sim_source(programs: &[(String, String, String)]) -> String {
    let base = include_str!("../../shaders/grid_sim.wgsl");
    let mut f = String::new();
    let mut seen = std::collections::HashSet::new();
    for (_, _, helpers) in programs {
        if !helpers.is_empty() && seen.insert(helpers.clone()) {
            f.push_str(helpers);
            f.push('\n');
        }
    }
    for (_, code, _) in programs {
        f.push_str(code);
        f.push('\n');
    }
    f.push_str("fn grid_program(f: u32, s: Cell, i: CIn, p: array<vec4<f32>, 8>) -> Cell {\n    switch f {\n");
    for (k, (id, _, _)) in programs.iter().enumerate() {
        f.push_str(&format!("        case {k}u {{ return gp_{id}(s, i, p); }}\n"));
    }
    f.push_str("        default { return s; }\n    }\n}\n");
    let (head, rest) = base.split_once("// @grid-programs-begin").unwrap();
    let (_, tail) = rest.split_once("// @grid-programs-end").unwrap();
    format!("{head}{f}{tail}")
}

/// A grid's data (four f32 a cell) as the atlas's half floats.
pub(super) fn grid_halves(data: &[f32]) -> Vec<half::f16> {
    data.iter().map(|&v| half::f16::from_f32(v.clamp(-65504.0, 65504.0))).collect()
}

/// Spawns one frame takes at most (gpu_particles.wgsl `spawns`: two vec4 each).
pub const MAX_SPAWNS: usize = 1 << 16;

/// Triangles a workgroup of the skinning pass, and workgroups a row of its dispatch (skin.wgsl).
pub(super) const SKIN_BLOCK: u32 = 64;
pub(super) const SKIN_ROW: u32 = 32768;

/// skin.wgsl `Job`: a mesh that deforms: its first triangle in the scene's and how many, its first triangle among the
/// corners, its palette's first matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SkinJob {
    pub(super) first: u32,
    pub(super) count: u32,
    pub(super) source: u32,
    pub(super) palette: u32,
}

/// leaf_gather.wgsl `Job`: a mesh: its first triangle in the scene's and how many, its first vertex.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct LeafJob {
    pub(super) first: u32,
    pub(super) count: u32,
    pub(super) vertex: u32,
    pub(super) spare: u32,
}

/// The leaf-gather pass (shaders/leaf_gather.wgsl; software traversal): after the skinning pass has written a
/// mesh's vertices, its tree's leaves take their triangles again from them. A job each skinned model, the skinning
/// pass's order.
pub(super) struct LeafGather {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bg: Option<wgpu::BindGroup>,
    pub(super) params: wgpu::Buffer,
    /// A frame's work: (job, its first triangle of the block), `SKIN_BLOCK` triangles each.
    pub(super) blocks: wgpu::Buffer,
    pub(super) table: wgpu::Buffer,
    pub(super) jobs: Vec<LeafJob>,
}

pub(super) fn leaf_gather_bind_group(d: &wgpu::Device, l: &LeafGather, vertices: &wgpu::Buffer, words: &wgpu::Buffer, leaves: &wgpu::Buffer) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = [&l.params, &l.blocks, &l.table, vertices, words, leaves].iter().enumerate().map(|(k, b)| buffer_entry(k as u32, b)).collect();
    d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("leaf gather"), layout: &l.pipeline.get_bind_group_layout(0), entries: &entries })
}

/// The skinning pass of a scene (shaders/skin.wgsl): the meshes that deform (a job each, `scene::Skinned`'s index)
/// are skinned from their models' corners and their poses' palettes into the scene's triangles, attributes and BLAS
/// input. Hardware RT.
pub struct SkinGpu {
    pub(super) pipeline: wgpu::ComputePipeline,
    pub(super) bg: wgpu::BindGroup,
    pub(super) params: wgpu::Buffer,
    /// A frame's work: (job, its first triangle of the block), `SKIN_BLOCK` triangles each.
    pub(super) blocks: wgpu::Buffer,
    pub(super) table: wgpu::Buffer,
    pub(super) corners: wgpu::Buffer,
    /// Every job's palette, three rows a matrix (`skin::PaletteRows`).
    pub(super) palette: wgpu::Buffer,
    /// Per job, and how many matrices its palette is.
    pub(super) jobs: Vec<(SkinJob, u32)>,
    /// Each source's first triangle among the corners (`Scene::skin_sources`), and the palette's matrices in use.
    pub(super) source_first: Vec<u32>,
    pub(super) palette_end: u32,
    /// Software traversal: the pass that takes the trees' leaves again from the vertices this one wrote.
    pub(super) leaves: Option<LeafGather>,
}

impl SkinGpu {
    /// (Tests: the bytes of the jobs' table, the palettes' and the blocks' buffers.)
    #[cfg(test)]
    pub fn rooms(&self) -> [u64; 3] {
        [self.table.size(), self.palette.size(), self.blocks.size()]
    }

    /// The job of a mesh an edit placed, at `slot` (a new one, or one whose mesh is gone): its triangles from `first`
    /// in the scene's, skinned from `source`'s corners by a palette of `palette_len` matrices. The pass's buffers
    /// grow with it (the table written again whole; the palette's and the blocks' contents are a dispatch's, and
    /// need no copy). True where one was made again: the pass's bind group is then to be (`Gpu::rebind_scene`).
    pub fn set_job(&mut self, d: &wgpu::Device, q: &wgpu::Queue, slot: usize, first: u32, count: u32, source: u32, palette_len: u32) -> bool {
        let room = |label: &str, size: u64| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut grew = false;
        // Its palette: the slot's own where that is as long, else new room at the end.
        let palette = match self.jobs.get(slot) {
            Some((j, len)) if *len == palette_len => j.palette,
            _ => {
                self.palette_end += palette_len;
                self.palette_end - palette_len
            }
        };
        let job = SkinJob { first, count, source: self.source_first[source as usize], palette };
        if slot < self.jobs.len() {
            self.jobs[slot] = (job, palette_len);
        } else {
            self.jobs.push((job, palette_len));
        }
        if self.jobs.len() as u64 * 16 > self.table.size() {
            self.table = room("skin jobs", self.jobs.len() as u64 * 32);
            let table: Vec<SkinJob> = self.jobs.iter().map(|j| j.0).collect();
            q.write_buffer(&self.table, 0, bytemuck::cast_slice(&table));
            grew = true;
        } else {
            q.write_buffer(&self.table, slot as u64 * 16, bytemuck::bytes_of(&job));
        }
        if self.palette_end as u64 * 48 > self.palette.size() {
            self.palette = room("skin palette", self.palette_end as u64 * 96);
            grew = true;
        }
        let blocks: u64 = self.jobs.iter().map(|j| j.0.count.div_ceil(SKIN_BLOCK) as u64).sum();
        if blocks * 8 > self.blocks.size() {
            self.blocks = room("skin blocks", blocks * 16);
            grew = true;
        }
        grew
    }
}

pub(super) fn skin_bind_group(d: &wgpu::Device, pipeline: &wgpu::ComputePipeline, own: [&wgpu::Buffer; 5], vertices: &wgpu::Buffer) -> wgpu::BindGroup {
    let mut entries: Vec<wgpu::BindGroupEntry> = own.iter().enumerate().map(|(k, b)| buffer_entry(k as u32, b)).collect();
    entries.push(buffer_entry(5, vertices));
    d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("skin"), layout: &pipeline.get_bind_group_layout(0), entries: &entries })
}

/// Stateful GPU particles (gpu_particles.wgsl; ROADMAP § 6 step 5a): the pass, its tables and buffers, and per system
/// what the CPU keeps between frames: where the next emission starts in its ring of slots, the rate's fraction carried.
pub struct GpuParticlesGpu {
    pub(super) pipeline: wgpu::ComputePipeline,
    /// Timestamps around the systems' BLAS rebuild (`STAMP_WGSL`, as `ParticleGpu`'s).
    pub(super) stamp: (wgpu::ComputePipeline, wgpu::BindGroup),
    pub(super) bg: wgpu::BindGroup,
    pub(super) params: wgpu::Buffer,
    pub(super) table: wgpu::Buffer,
    pub(super) last: wgpu::Buffer,
    pub(super) state: wgpu::Buffer,
    pub(super) spawns: wgpu::Buffer,
    pub grid: wgpu::Buffer,
    pub(super) systems: std::cell::RefCell<Vec<GpuParticleSystemGpu>>,
    pub(super) host: std::cell::RefCell<Vec<(u32, f32, f32)>>,
    pub(super) nodes: Vec<u32>,
    pub(super) max_cap: u32,
    pub(super) frame: std::cell::Cell<u32>,
    pub(super) fresh: std::cell::Cell<bool>,
    pub(super) grid_o: [f32; 4],
    pub(super) grid_n: [u32; 4],
    /// The systems' own meshes (as `ParticleGpu`'s).
    pub(super) meshes: Vec<u32>,
    pub(super) light_sampled: Vec<(bool, u32)>,
}

/// gpu_particles.wgsl with the scene's particle programs (`fn pe_` / `pu_<name>`) and their dispatch.
pub(super) fn gpu_particle_source(scene: &Scene) -> String {
    let base = include_str!("../../shaders/gpu_particles.wgsl");
    let mut f = String::new();
    let mut seen = std::collections::HashSet::new();
    for (_, _, _, helpers) in &scene.particle_programs {
        if !helpers.is_empty() && seen.insert(helpers.clone()) {
            f.push_str(helpers);
            f.push('\n');
        }
    }
    for (_, emit, update, _) in &scene.particle_programs {
        f.push_str(emit);
        f.push('\n');
        f.push_str(update);
        f.push('\n');
    }
    f.push_str("fn particle_emit(f: u32, i: EIn, p: array<vec4<f32>, 8>) -> PState {\n    switch f {\n");
    for (k, (id, ..)) in scene.particle_programs.iter().enumerate() {
        f.push_str(&format!("        case {k}u {{ return pe_{id}(i, p); }}\n"));
    }
    f.push_str("        default { var s: PState; s.pos = i.at; s.life = 0.0; return s; }\n    }\n}\n");
    f.push_str("fn particle_update(f: u32, s: PState, i: UIn, p: array<vec4<f32>, 8>) -> PState {\n    switch f {\n");
    for (k, (id, ..)) in scene.particle_programs.iter().enumerate() {
        f.push_str(&format!("        case {k}u {{ return pu_{id}(s, i, p); }}\n"));
    }
    f.push_str("        default { return s; }\n    }\n}\n");
    let (head, rest) = base.split_once("// @particle-programs-begin").unwrap();
    let (_, tail) = rest.split_once("// @particle-programs-end").unwrap();
    format!("{RECORDS}{head}{f}{tail}")
}

/// particles.wgsl with the scene's particle functions (`fn pf_<name>`) and their dispatch.
pub(super) fn particle_source(scene: &Scene) -> String {
    let base = include_str!("../../shaders/particles.wgsl");
    let mut functions = String::new();
    let mut seen = std::collections::HashSet::new();
    for (_, _, helpers) in &scene.particle_fns {
        if !helpers.is_empty() && seen.insert(helpers.clone()) {
            functions.push_str(helpers);
            functions.push('\n');
        }
    }
    for (_, code, _) in &scene.particle_fns {
        functions.push_str(code);
        functions.push('\n');
    }
    functions.push_str("fn particle_function(f: u32, i: PIn, p: array<vec4<f32>, 8>) -> POut {\n    switch f {\n");
    for (k, (id, _, _)) in scene.particle_fns.iter().enumerate() {
        functions.push_str(&format!("        case {k}u {{ return pf_{id}(i, p); }}\n"));
    }
    functions.push_str("        default { return POut(i.pivot, vec3<f32>(0.0), vec3<f32>(0.0), false, vec4<f32>(0.0)); }\n    }\n}\n");
    let (head, rest) = base.split_once("// @particle-functions-begin").unwrap();
    let (_, tail) = rest.split_once("// @particle-functions-end").unwrap();
    format!("{RECORDS}{head}{functions}{tail}")
}


impl Gpu {
    /// The particle pass (scene time, camera, frame time, rain, wetness), then the systems' BLASes and the TLAS rebuilt.
    /// `pass_ts`: timestamps (q, q + 1) around the particle pass; `blas_ts`: (q, q + 1) around the BLAS build (the end of
    /// an empty pass before it, the beginning of one after it).
    #[allow(clippy::too_many_arguments)]
    pub fn run_particles(&self, up: &Uploaded, cam: [f32; 3], fwd: [f32; 3], time: f32, dt: f32, rain: f32, wetness: f32, e: &mut wgpu::CommandEncoder, pass_ts: Option<(&wgpu::QuerySet, u32)>, blas_ts: Option<(&wgpu::QuerySet, u32)>) {
        let (Some(p), Some(accel)) = (&up.particles, &up.accel) else { return };
        // Systems hidden in place: collapsed by last frame's pass, now idle (count 0); every system idle: no pass, no
        // BLAS builds (their quads stay collapsed).
        {
            let mut hidden = p.hidden.borrow_mut();
            for (k, h) in hidden.iter_mut().enumerate() {
                match *h {
                    Hidden::Collapse => *h = Hidden::Collapsed,
                    Hidden::Collapsed => {
                        self.write_particle_count(p, k, 0, 0.0);
                        *h = Hidden::Idle;
                    }
                    Hidden::Showing => *h = Hidden::ShowRan,
                    Hidden::ShowRan => {
                        self.write_particle_count(p, k, p.counts[k], 0.0);
                        *h = Hidden::Shown;
                    }
                    _ => {}
                }
            }
            if hidden.iter().all(|h| *h == Hidden::Idle) {
                // (The stateful GPU particles leave what they placed to this pass when there are stateless ones.)
                if up.gpu_particles.is_some() {
                    self.build_particles(up, accel, false, e);
                }
                return;
            }
        }
        let first = if p.fresh.replace(false) { 1.0 } else { 0.0 };
        let v = [cam[0], cam[1], cam[2], time, fwd[0], fwd[1], fwd[2], dt, rain, wetness, first, 0.0];
        self.queue.write_buffer(&p.params, 0, bytemuck::cast_slice(&v));
        {
            let tw = pass_ts.map(|(q, i)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) });
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("particles"), timestamp_writes: tw });
            pass.set_pipeline(&p.pipeline);
            pass.set_bind_group(0, &p.bg, &[]);
            pass.dispatch_workgroups(p.max_count.div_ceil(64), p.systems, 1);
        }
        let stamp = |e: &mut wgpu::CommandEncoder, tw: wgpu::ComputePassTimestampWrites| {
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("stamp"), timestamp_writes: Some(tw) });
            pass.set_pipeline(&p.stamp.0);
            pass.set_bind_group(0, &p.stamp.1, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        };
        if let Some((q, i)) = blas_ts {
            stamp(e, wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(i) });
        }
        // (The stateful particles leave what they placed to this pass.)
        self.build_particles(up, accel, true, e);
        if let Some((q, i)) = blas_ts {
            stamp(e, wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i + 1), end_of_pass_write_index: None });
        }
    }

    pub(super) fn emitter_fill_bind_group(&self, runs: &wgpu::Buffer, vertices: &wgpu::Buffer, heap: &Heap<Table>, words: &Heap<Stream>) -> wgpu::BindGroup {
        let entries = [buffer_entry(0, runs), buffer_entry(1, vertices), wgpu::BindGroupEntry { binding: 2, resource: heap.binding(Table::EmitterTris) }, wgpu::BindGroupEntry { binding: 3, resource: heap.binding(Table::Instances) }, wgpu::BindGroupEntry { binding: 4, resource: words.binding(Stream::Indices) }];
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("emitter fill"), layout: &self.emitter_fill_pipeline().get_bind_group_layout(0), entries: &entries })
    }

    pub(super) fn emitter_fill_pipeline(&self) -> &wgpu::ComputePipeline {
        self.fill.get_or_init(|| {
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("emitter fill"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/emitter_fill.wgsl").into()) });
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("emitter fill"), layout: None, module: &module, entry_point: Some("fill"), compilation_options: Default::default(), cache: self.cache() })
        })
    }

    /// The fill of `runs` of the light list (none: no fill).
    pub(super) fn emitter_fill(&self, runs: &[[u32; 2]], vertices: &wgpu::Buffer, heap: &Heap<Table>, words: &Heap<Stream>) -> Option<EmitterFill> {
        let longest = runs.iter().map(|r| r[1]).max()?;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("emitter runs"), size: (runs.len() * 8) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(runs));
        Some(EmitterFill { bg: self.emitter_fill_bind_group(&buffer, vertices, heap, words), runs: buffer, count: runs.len() as u32, longest })
    }

    /// `runs` of the light list taken again now (the instances an edit just moved: their records are queued).
    pub fn fill_emitter_runs(&self, up: &Uploaded, runs: &[[u32; 2]]) {
        let Some(f) = self.emitter_fill(runs, &up.vertices, &up.heap, &up.words) else { return };
        let mut e = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("emitter fill") });
        self.fill_emitters(&f, &mut e);
        self.queue.submit([e.finish()]);
    }

    /// The runs of `f` taken again from their triangles as the encoder's earlier commands, and the writes queued
    /// before it is submitted, leave them.
    pub fn fill_emitters(&self, f: &EmitterFill, e: &mut wgpu::CommandEncoder) {
        let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("emitter fill"), timestamp_writes: None });
        pass.set_pipeline(self.emitter_fill_pipeline());
        pass.set_bind_group(0, &f.bg, &[]);
        pass.dispatch_workgroups(f.longest.div_ceil(64), f.count, 1);
    }

    pub(super) fn weigh_pipelines(&self) -> &(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 8]) {
        self.weigh.get_or_init(|| {
            let d = &self.device;
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("emitter weights"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/emitter_weights.wgsl").into()) });
            let buffer = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
            let entries: Vec<_> = (0..5).map(|b| buffer(b, match b { 0 => wgpu::BufferBindingType::Uniform, 2 => wgpu::BufferBindingType::Storage { read_only: true }, _ => wgpu::BufferBindingType::Storage { read_only: false } })).collect();
            let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("emitter weights"), entries: &entries });
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("emitter weights"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
            let pipes = ["weigh", "scan_a", "scan_b", "scan_c", "guide", "tree", "next", "finish"].map(|name| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: &module, entry_point: Some(name), compilation_options: Default::default(), cache: self.cache() }));
            (layout, pipes)
        })
    }

    /// The emitters' weights again (emitter_weights.wgsl): each entry's weight from its record, material and object as
    /// the encoder's earlier commands and the writes queued before its submission leave them, the cumulative table,
    /// its guide, the tree's powers and the table's header. `n` emitters; `lod`, `cull`: the light LOD (`lod[3]` 0:
    /// none); `ts`: where the pass writes its two timestamps.
    #[allow(clippy::too_many_arguments)]
    pub fn weigh_emitters(&self, up: &Uploaded, st: &mut Option<EmitterWeights>, n: u32, tree: Option<&crate::ltree::LightTree>, stride: u32, lod: [f32; 4], cull: crate::EmitterCull, e: &mut wgpu::CommandEncoder, ts: Option<(&wgpu::QuerySet, u32)>) {
        if n == 0 {
            return;
        }
        let (d, q) = (&self.device, &self.queue);
        let nodes = tree.map_or(0, |t| t.nodes.len());
        let (levels_bytes, blocks_bytes) = ((2 + 64 + nodes.max(1)) as u64 * 4, (n.div_ceil(256) as u64 + 1) * 16);
        if st.as_ref().is_none_or(|s| s.levels.size() < levels_bytes || s.blocks.size() < blocks_bytes) {
            let make = |label, size: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
            *st = Some(EmitterWeights {
                params: make("emitter weights", 96, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
                levels: make("emitter weights: levels", (levels_bytes + levels_bytes / 2).next_multiple_of(16), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
                blocks: make("emitter weights: blocks", (blocks_bytes + blocks_bytes / 2).next_multiple_of(16), wgpu::BufferUsages::STORAGE),
                counts: vec![],
                tree: (usize::MAX, 0),
            });
        }
        let s = st.as_mut().unwrap();
        // The tree's levels, when it is another tree; the level at work back to the first.
        let key = (nodes, tree.map_or(0, |t| t.structure));
        if s.tree != key {
            let (list, counts) = tree.map_or((vec![], vec![]), |t| t.levels());
            let mut words = vec![0u32; 2 + 64];
            words[1] = counts.len() as u32;
            let mut at = 0;
            for (l, &c) in counts.iter().enumerate() {
                (words[2 + 2 * l], words[3 + 2 * l]) = (at, c);
                at += c;
            }
            words.extend(&list);
            q.write_buffer(&s.levels, 0, bytemuck::cast_slice(&words));
            (s.tree, s.counts) = (key, counts);
        } else {
            q.write_buffer(&s.levels, 0, bytemuck::bytes_of(&0u32));
        }
        let f = |v: f32| v.to_bits();
        let (heap, words) = (&up.heap, &up.words);
        let at = |t: Table| (heap.at(t) / 16) as u32;
        let params: [u32; 24] = [
            n, nodes as u32, stride, (lod[3] > 0.0) as u32,
            at(Table::EmitterTris), at(Table::Emitters), at(Table::LightTree), at(Table::Instances),
            at(Table::Materials), at(Table::Objects), (words.at(Stream::Rows) / 4) as u32, 0,
            f(lod[0]), f(lod[1]), f(lod[2]), f(lod[3]),
            f(cull.radius), f(cull.far), f(cull.cos), 0,
            f(cull.dir[0]), f(cull.dir[1]), f(cull.dir[2]), 0,
        ];
        q.write_buffer(&s.params, 0, bytemuck::cast_slice(&params));
        let (layout, pipes) = self.weigh_pipelines();
        let entries = [buffer_entry(0, &s.params), buffer_entry(1, &heap.buffer), buffer_entry(2, &words.buffer), buffer_entry(3, &s.levels), buffer_entry(4, &s.blocks)];
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("emitter weights"), layout, entries: &entries });
        let tw = ts.map(|(q, i)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) });
        let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("emitter weights"), timestamp_writes: tw });
        pass.set_bind_group(0, &bg, &[]);
        let [weigh, scan_a, scan_b, scan_c, guide, tree_pass, next, finish] = pipes;
        for (pipe, groups) in [(weigh, n.div_ceil(64)), (scan_a, n.div_ceil(256).div_ceil(64)), (scan_b, 1), (scan_c, n.div_ceil(64)), (guide, (crate::EMITTER_GUIDE as u32 / 4 + 1).div_ceil(64))] {
            pass.set_pipeline(pipe);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        for &count in &s.counts {
            pass.set_pipeline(tree_pass);
            pass.dispatch_workgroups(count.div_ceil(64).max(1), 1, 1);
            pass.set_pipeline(next);
            pass.dispatch_workgroups(1, 1, 1);
        }
        pass.set_pipeline(finish);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// One frame of the stateful GPU particles (gpu_particles.wgsl): each system's emissions (its rate over `dt`, and the
    /// game's spawns, `spawns` per node, 8 floats each), the update, collision and retirement of the rest, their quads;
    /// with `rebuild`, the systems' BLASes after (else the stateless pass that follows rebuilds them).
    #[allow(clippy::too_many_arguments)]
    pub fn run_gpu_particles(&self, up: &Uploaded, cam: [f32; 3], fwd: [f32; 3], time: f32, dt: f32, spawns: &std::collections::BTreeMap<u32, Vec<f32>>, rebuild: bool, e: &mut wgpu::CommandEncoder, ts: Option<(&wgpu::QuerySet, u32)>, blas_ts: Option<(&wgpu::QuerySet, u32)>) {
        let (Some(p), Some(accel)) = (&up.gpu_particles, &up.accel) else { return };
        let first = if p.fresh.replace(false) { 1.0 } else { 0.0 };
        let frame = p.frame.get().wrapping_add(1);
        p.frame.set(frame);
        let mut pp = [0u32; 20];
        let f = |v: f32| v.to_bits();
        pp[..12].copy_from_slice(&[f(cam[0]), f(cam[1]), f(cam[2]), f(time), f(fwd[0]), f(fwd[1]), f(fwd[2]), f(dt), f(first), 0, 0, 0]);
        pp[12..16].copy_from_slice(&p.grid_o.map(f));
        pp[16..20].copy_from_slice(&p.grid_n);
        self.queue.write_buffer(&p.params, 0, bytemuck::cast_slice(&pp));
        let mut systems = p.systems.borrow_mut();
        let mut host = p.host.borrow_mut();
        let mut data: Vec<f32> = vec![];
        for (k, s) in systems.iter_mut().enumerate() {
            let cap = s.a[1];
            let (cursor, carry, rate) = &mut host[k];
            let want = *carry + *rate * dt.max(0.0);
            let from_rate = want.floor();
            *carry = want - from_rate;
            let room = MAX_SPAWNS - data.len() / 8;
            let given = spawns.get(&p.nodes[k]).map_or(&[][..], |v| v.as_slice());
            let spawned = (given.len() / 8).min(room).min(cap as usize);
            let first_spawn = (data.len() / 8) as u32;
            data.extend_from_slice(&given[..spawned * 8]);
            let emitted = (spawned as u32 + from_rate as u32).min(cap);
            s.b[2] = *cursor;
            s.b[3] = emitted;
            s.e = [first_spawn, spawned as u32, frame, 0];
            *cursor = (*cursor + emitted) % cap.max(1);
        }
        if !data.is_empty() {
            self.queue.write_buffer(&p.spawns, 0, bytemuck::cast_slice(&data));
        }
        self.queue.write_buffer(&p.table, 0, bytemuck::cast_slice(&systems));
        {
            let tw = ts.map(|(q, i)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) });
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gpu particles"), timestamp_writes: tw });
            pass.set_pipeline(&p.pipeline);
            pass.set_bind_group(0, &p.bg, &[]);
            pass.dispatch_workgroups(p.max_cap.div_ceil(64), systems.len() as u32, 1);
        }
        if rebuild {
            let stamp = |e: &mut wgpu::CommandEncoder, tw: wgpu::ComputePassTimestampWrites| {
                let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("stamp"), timestamp_writes: Some(tw) });
                pass.set_pipeline(&p.stamp.0);
                pass.set_bind_group(0, &p.stamp.1, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            };
            if let Some((q, i)) = blas_ts {
                stamp(e, wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(i) });
            }
            self.build_particles(up, accel, false, e);
            if let Some((q, i)) = blas_ts {
                stamp(e, wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i + 1), end_of_pass_write_index: None });
            }
        }
    }

    /// What the particle passes placed, above the triangles, in a frame's encoder: the BLASes of the systems' meshes
    /// and the TLAS (the translucency pass's too). `stateless`: the stateless systems' too (not when every one of
    /// them is idle).
    pub(super) fn build_particles(&self, up: &Uploaded, accel: &Accel, stateless: bool, e: &mut wgpu::CommandEncoder) {
        let own = up.particles.as_ref().filter(|_| stateless);
        let meshes: Vec<u32> = own.iter().flat_map(|p| &p.meshes).chain(up.gpu_particles.iter().flat_map(|p| &p.meshes)).copied().collect();
        // (The translucent systems' meshes are among the stateless ones': their own TLAS with the scene's.)
        let layered = up.translucent.as_ref().filter(|_| stateless).map(|t| &t.tlas);
        if !meshes.is_empty() {
            e.build_acceleration_structures(mesh_entries(accel, &meshes).iter(), std::iter::once(&accel.tlas).chain(layered));
        }
    }

    /// A grid's data (four f32 a cell) into the atlas, from layer `z0`.
    pub(super) fn write_grid(&self, atlas: &wgpu::Texture, z0: u32, dims: [u32; 3], data: &[f32]) {
        let halves = grid_halves(data);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: atlas, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: z0 }, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&halves),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(dims[0] * 8), rows_per_image: Some(dims[1]) },
            wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
        );
    }

    /// What the grid programs have simulated, from the scene before a rebuild into the one after: for each grid with a
    /// program that is the same grid still (`world::DensityGrid::made`, its size), its field A (the atlas's layers)
    /// and field B copied on the GPU, and the programs' step count. Without it a rebuild started every simulated grid
    /// again from its data: any structural change in a game (an object hidden, a texture) wiped its smoke.
    pub fn carry_grids(&self, old: &Uploaded, new: &Uploaded) {
        let (Some(from), Some(to)) = (&old.grids, &new.grids) else { return };
        self.carry(from, to);
    }

    /// `carry_grids`, of the grids themselves.
    pub(super) fn carry(&self, from: &GridsGpu, to: &GridsGpu) {
        let mut e = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("carry grids") });
        let mut any = false;
        for g in &to.grids {
            let Some(sim) = &g.sim else { continue };
            let Some((o, osim)) = from.grids.iter().find(|o| o.id == g.id && o.made == g.made && o.dims == g.dims).and_then(|o| o.sim.as_ref().map(|s| (o, s))) else { continue };
            let size = wgpu::Extent3d { width: g.dims[0], height: g.dims[1], depth_or_array_layers: g.dims[2] };
            let at = |texture, z| wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: wgpu::TextureAspect::All };
            e.copy_texture_to_texture(at(&from.atlas, o.z0), at(&to.atlas, g.z0), size);
            e.copy_texture_to_texture(at(&osim.b, 0), at(&sim.b, 0), size);
            any = true;
        }
        if any {
            to.step.set(from.step.get());
            self.queue.submit([e.finish()]);
        }
    }

    /// A density grid's new data (the game's: `World::set_grid`), uploaded in place.
    pub fn upload_grid(&self, up: &Uploaded, id: u32, data: &[f32]) {
        let Some(gs) = &up.grids else { return };
        for g in gs.grids.iter().filter(|g| g.id == id && data.len() == (g.dims[0] * g.dims[1] * g.dims[2] * 4) as usize) {
            self.write_grid(&gs.atlas, g.z0, g.dims, data);
        }
    }

    /// One frame of the grid programs (grid_sim.wgsl): for each grid with one, two half steps of `dt` / 2, the first
    /// from the atlas (field A) and its B into A' and B', the second back; `sources` per volume node (12 floats each)
    /// for the first. `ts`: four timestamps from that query on, each pass's beginning and end (Metal writes a pass's in pairs).
    pub fn run_grids(&self, up: &Uploaded, time: f32, dt: f32, sources: &std::collections::BTreeMap<u32, Vec<f32>>, e: &mut wgpu::CommandEncoder, ts: Option<(&wgpu::QuerySet, u32)>) {
        let Some(gs) = &up.grids else { return };
        let Some(pipeline) = &gs.pipeline else { return };
        let n = gs.step.get();
        gs.step.set(n.wrapping_add(2));
        for g in &gs.grids {
            let Some(sim) = &g.sim else { continue };
            let given = sources.get(&g.node).map_or(&[][..], |v| v.as_slice());
            let count = (given.len() / 12).min(crate::world::GRID_MAX_SOURCES);
            if count > 0 {
                self.queue.write_buffer(&sim.sources, 0, bytemuck::cast_slice(&given[..count * 12]));
            }
            let (w2l, custom) = sim.placed.get();
            let world = glam::Mat4::from_cols_array_2d(&[w2l[0], w2l[1], w2l[2], [0.0, 0.0, 0.0, 1.0]]).transpose().inverse();
            let l2w = [world.row(0).to_array(), world.row(1).to_array(), world.row(2).to_array()];
            let cell = [world.x_axis.truncate().length() / g.dims[0] as f32, world.y_axis.truncate().length() / g.dims[1] as f32, world.z_axis.truncate().length() / g.dims[2] as f32, 0.0];
            for (k, (u, _)) in sim.steps.iter().enumerate() {
                let half = dt.max(0.0) * 0.5;
                let (src, dst) = if k == 0 { (g.z0, 0) } else { (0, g.z0) };
                // (The sources go to the first half step alone: a program that adds what a source gives adds it once.)
                let step = GridStepGpu { l2w, w2l, dims: [g.dims[0], g.dims[1], g.dims[2], if k == 0 { count as u32 } else { 0 }], at: [src, dst, sim.program, n.wrapping_add(k as u32)], t: [time + half * k as f32, half, 0.0, 0.0], cell, custom, p: sim.params };
                self.queue.write_buffer(u, 0, bytemuck::bytes_of(&step));
            }
        }
        for k in 0..2 {
            let tw = ts.map(|(q, i)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i + 2 * k as u32), end_of_pass_write_index: Some(i + 2 * k as u32 + 1) });
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grid sim"), timestamp_writes: tw });
            pass.set_pipeline(pipeline);
            for g in &gs.grids {
                let Some(sim) = &g.sim else { continue };
                pass.set_bind_group(0, &sim.steps[k].1, &[]);
                pass.dispatch_workgroups(g.dims[0].div_ceil(4), g.dims[1].div_ceil(4), g.dims[2].div_ceil(4));
            }
        }
    }

    /// Whether the scene has a grid program to run every frame.
    pub fn has_grid_sim(up: &Uploaded) -> bool {
        up.grids.as_ref().is_some_and(|g| g.pipeline.is_some())
    }

    /// The voxel occupancy grid's changed words (`Occupancy::dirty`), uploaded.
    pub fn upload_occupancy(&self, up: &Uploaded, occ: &mut crate::world::Occupancy) {
        let Some(p) = &up.gpu_particles else { return };
        if p.grid_n[0] == 0 {
            occ.dirty.clear();
            return;
        }
        for (a, b) in std::mem::take(&mut occ.dirty) {
            let b = b.min(occ.words.len());
            if a < b {
                self.queue.write_buffer(&p.grid, (a * 4) as u64, bytemuck::cast_slice(&occ.words[a..b]));
            }
        }
    }

    /// A stateful particle node moved: its pivot (`i.pivot`; where its rate's particles are born), from the next pass.
    pub fn set_gpu_particle_pivot(&self, up: &Uploaded, node: u32, pivot: [f32; 3]) {
        let Some(p) = &up.gpu_particles else { return };
        let mut systems = p.systems.borrow_mut();
        for (k, _) in p.nodes.iter().enumerate().filter(|(_, n)| **n == node) {
            let w = systems[k].c[3];
            systems[k].c = [pivot[0], pivot[1], pivot[2], w];
        }
    }

    /// A particle node moved: its systems' pivot (`i.pivot`; c.w, the collapse flag, kept).
    pub fn set_particle_pivot(&self, up: &Uploaded, node: u32, pivot: [f32; 3]) {
        let Some(p) = &up.particles else { return };
        for (k, _) in p.nodes.iter().enumerate().filter(|(_, n)| **n == node) {
            let at = (k * std::mem::size_of::<ParticleSystemGpu>() + 32) as u64;
            self.queue.write_buffer(&p.table, at, bytemuck::cast_slice(&pivot));
        }
    }

    /// System `k`'s particle count and flag in the table (a.y; c.w: 1 collapse, 2 first run, particles.wgsl).
    pub(super) fn write_particle_count(&self, p: &ParticleGpu, k: usize, count: u32, flag: f32) {
        let at = (k * std::mem::size_of::<ParticleSystemGpu>()) as u64;
        self.queue.write_buffer(&p.table, at + 4, bytemuck::bytes_of(&count));
        self.queue.write_buffer(&p.table, at + 44, bytemuck::bytes_of(&flag));
    }

    /// A particle node shown or hidden by its own `visible`, in place: hidden, its systems' next pass collapses their
    /// quads and then they run nothing (`run_particles`); shown, they run again. False when no system of the build is
    /// that node's (the build left it out: a rebuild).
    pub fn set_particles_hidden(&self, up: &Uploaded, node: u32, hide: bool) -> bool {
        let Some(p) = &up.particles else { return false };
        let mut hidden = p.hidden.borrow_mut();
        let mut found = false;
        for (k, _) in p.nodes.iter().enumerate().filter(|(_, n)| **n == node) {
            found = true;
            let shown = matches!(hidden[k], Hidden::Shown | Hidden::Showing | Hidden::ShowRan);
            if hide && shown {
                self.write_particle_count(p, k, p.counts[k], 1.0);
                hidden[k] = Hidden::Collapse;
            } else if !hide && !shown {
                // (Its first run since: no last frame for its motion vectors.)
                self.write_particle_count(p, k, p.counts[k], 2.0);
                hidden[k] = Hidden::Showing;
            }
        }
        found
    }

    /// Whether a particle system's mesh is among the instances (they move every frame: motion vectors).
    pub fn particle_meshes(up: &Uploaded) -> bool {
        up.particles.is_some() || up.gpu_particles.is_some()
    }

    /// Whether the translucency pass has anything to draw: a translucent system shown (or collapsing).
    pub fn translucent_particles_live(&self, up: &Uploaded) -> bool {
        up.particles.as_ref().is_none_or(|p| p.translucent.iter().zip(p.hidden.borrow().iter()).any(|(t, h)| *t && *h != Hidden::Idle))
    }

    /// Whether any light-sampled particle system is currently active (shown, powered, and within its emission window).
    pub fn spark_lights_live(&self, up: &Uploaded, objects: &[[f32; 4]], stride: usize, time: f32) -> bool {
        let powered = |obj: u32| objects.get(obj as usize * stride).map_or(true, |o| o[3] > 0.0);
        if let Some(gp) = &up.gpu_particles {
            if gp.light_sampled.iter().any(|&(lit, obj)| lit && powered(obj)) {
                return true;
            }
        }
        let Some(p) = &up.particles else { return false };
        let hidden = p.hidden.borrow();
        let customs = p.customs.borrow();
        p.spark_window.iter().enumerate().any(|(k, &(lit, obj, win))| {
            if !lit || hidden[k] == Hidden::Idle || !powered(obj) {
                return false;
            }
            match win {
                Some((life, period)) => {
                    let mut age = time - customs[k][0];
                    if period > 0.0 && age >= 0.0 {
                        age -= (age / period).floor() * period;
                    }
                    age >= 0.0 && age <= life + 0.75
                }
                None => true,
            }
        })
    }

    /// A particle node's customData changed: its systems' `i.custom`.
    pub fn set_particle_custom(&self, up: &Uploaded, node: u32, custom: [f32; 4]) {
        let Some(p) = &up.particles else { return };
        let mut customs = p.customs.borrow_mut();
        for (k, _) in p.nodes.iter().enumerate().filter(|(_, n)| **n == node) {
            customs[k] = custom;
            let at = (k * std::mem::size_of::<ParticleSystemGpu>() + std::mem::offset_of!(ParticleSystemGpu, d)) as u64;
            self.queue.write_buffer(&p.table, at, bytemuck::cast_slice(&custom));
        }
    }

    /// An environment map's texture, with its texels.
    pub(super) fn env_texture(&self, env: &EnvMap) -> wgpu::Texture {
        let t = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env"),
            size: wgpu::Extent3d { width: env.width, height: env.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.write_env_texels(&t, env);
        t
    }

    pub(super) fn write_env_texels(&self, t: &wgpu::Texture, env: &EnvMap) {
        let half: Vec<u16> = env.texels.iter().flat_map(|t| t.iter().map(|v| half::f16::from_f32(v.min(65000.0)).to_bits())).collect();
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&half),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(env.width * 8), rows_per_image: Some(env.height) },
            wgpu::Extent3d { width: env.width, height: env.height, depth_or_array_layers: 1 },
        );
    }

    /// Whether a buffer of `bytes` can be made and bound (the device's buffer and storage binding limits).
    pub fn buffer_fits(&self, bytes: u64) -> bool {
        let l = self.device.limits();
        bytes <= (l.max_storage_buffer_binding_size as u64).min(l.max_buffer_size)
    }

    /// A sky's environment map and its sampling CDF (a dynamic sky's new bake, another sky): written in place where
    /// they are as large as the ones they replace, else a new texture, the CDF's section grown where it has to, and
    /// the scene bound again. False, with nothing changed, when the grown buffer would pass the device's limits (a
    /// build lays the scene's words out again, with less room for edits: the caller rebuilds).
    pub fn put_env(&self, up: &mut Uploaded, env: &EnvMap, cdf: &[f32]) -> bool {
        let size = up.env_tex.size();
        if (env.width, env.height) == (size.width, size.height) && cdf.len() == up.cdf_words {
            self.write_env_texels(&up.env_tex, env);
            up.words.write(&self.queue, Stream::EnvCdf, 0, bytemuck::cast_slice(cdf));
            return true;
        }
        let bytes = cdf.len() as u64 * 4;
        if bytes > up.words.cap(Stream::EnvCdf) {
            if !self.buffer_fits(up.words.size_with(Stream::EnvCdf, bytes)) {
                return false;
            }
            up.words.grow(&self.device, &self.queue, Stream::EnvCdf, bytes);
        }
        up.env_tex = self.env_texture(env);
        up.bg_parts.env_view = up.env_tex.create_view(&Default::default());
        up.words.write(&self.queue, Stream::EnvCdf, 0, bytemuck::cast_slice(cdf));
        up.cdf_words = cdf.len();
        self.rebind_scene(up);
        true
    }

    /// A volume node shown or hidden by its own `visible`, in place: its media keep their place in the table with
    /// their shape (`shape`: the node's) or none (pathtrace.wgsl `medium_span`: no ray crosses it). False when no
    /// medium of the build is that node's (the build left it out: a rebuild).
    pub fn set_medium_hidden(&self, up: &Uploaded, node: u32, shape: u32, hide: bool) -> bool {
        let size = std::mem::size_of::<crate::scene::MediumGpu>();
        let mut hidden = up.media_hidden.borrow_mut();
        let mut found = false;
        for (k, _) in up.media_nodes.iter().enumerate().filter(|(_, n)| **n == node) {
            found = true;
            hidden[k] = hide;
            let at = k * size + std::mem::offset_of!(crate::scene::MediumGpu, a) + 4;
            up.heap.write(&self.queue, Table::Media, at as u64, bytemuck::bytes_of(&if hide { crate::scene::MEDIUM_HIDDEN } else { shape }));
        }
        found
    }

    /// The scene's density grids on the GPU: field A of each in the atlas (stacked along z), their data; for a grid
    /// with a program, its other textures (A', B, B'), its two half steps and its sources; the programs' pipeline.
    /// `media`: the media table (a grid's program runs in its volume's box); `programs`: every grid program, in the
    /// order of their numbers. None: no grid.
    pub(super) fn make_grids(&self, grids: &[crate::scene::GridBuild], media: &[crate::scene::MediumGpu], programs: &[(String, String, String)]) -> Option<GridsGpu> {
        if grids.is_empty() {
            return None;
        }
        let d = &self.device;
        let dims = [grids.iter().map(|g| g.dims[0]).max().unwrap(), grids.iter().map(|g| g.dims[1]).max().unwrap(), grids.iter().map(|g| g.dims[2]).sum()];
        let atlas = grid_texture(d, "grid atlas", dims, true);
        let atlas_view = atlas.create_view(&Default::default());
        let smp = d.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let made = grids
            .iter()
            .map(|g| {
                if let Some(data) = &g.data {
                    self.write_grid(&atlas, g.z0, g.dims, data);
                }
                let sim = g.program.map(|program| {
                    let tex = |label: &str| grid_texture(d, label, g.dims, true).create_view(&Default::default());
                    let field_b = grid_texture(d, "grid B", g.dims, true);
                    let (a2, b, b2) = (tex("grid A'"), field_b.create_view(&Default::default()), tex("grid B'"));
                    let sources = d.create_buffer(&wgpu::BufferDescriptor { label: Some("grid sources"), size: (crate::world::GRID_MAX_SOURCES * 48) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                    let step = |src_a: &wgpu::TextureView, src_b: &wgpu::TextureView, dst_a: &wgpu::TextureView, dst_b: &wgpu::TextureView| {
                        let u = d.create_buffer(&wgpu::BufferDescriptor { label: Some("grid step"), size: std::mem::size_of::<GridStepGpu>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                        fn tv(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
                            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
                        }
                        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("grid step"),
                            layout: &self.grid_layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                                tv(1, src_a),
                                tv(2, src_b),
                                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&smp) },
                                tv(4, dst_a),
                                tv(5, dst_b),
                                wgpu::BindGroupEntry { binding: 6, resource: sources.as_entire_binding() },
                            ],
                        });
                        (u, bg)
                    };
                    let steps = [step(&atlas_view, &b, &a2, &b2), step(&a2, &b2, &atlas_view, &b)];
                    let m = &media[g.medium as usize];
                    GridSim { b: field_b, program, params: g.params, steps, sources, placed: std::cell::Cell::new((m.w, m.c)) }
                });
                GridGpu { id: g.id, node: g.node, dims: g.dims, z0: g.z0, made: g.made, sim }
            })
            .collect::<Vec<_>>();
        let pipeline = made.iter().any(|g| g.sim.is_some()).then(|| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("grid sim"), source: wgpu::ShaderSource::Wgsl(grid_sim_source(programs).into()) });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("grid sim"), bind_group_layouts: &[Some(&self.grid_layout)], immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("grid sim"), layout: Some(&layout), module: &module, entry_point: Some("grid_sim"), compilation_options: Default::default(), cache: self.cache() })
        });
        let programs = if pipeline.is_some() { programs.to_vec() } else { vec![] };
        Some(GridsGpu { atlas, pipeline, programs, grids: made, step: std::cell::Cell::new(0) })
    }

    /// The uploaded scene's density grids as `grids`, in place: a volume with a grid came or went, a grid has other
    /// cells or another program, a program's code changed. Grids that are the same still take their parameters,
    /// their volumes and the volumes' placement; else all are made again, and what the programs had simulated goes with the grids that are the same (`carry`).
    /// Whether they were made again (the atlas is another texture: the bind groups hold the old one).
    pub fn put_grids(&self, up: &mut Uploaded, grids: &[crate::scene::GridBuild], media: &[crate::scene::MediumGpu], programs: &[(String, String, String)]) -> bool {
        let same = match &mut up.grids {
            None => grids.is_empty(),
            Some(have) => {
                // (The same grids in the same order lie at the same places.)
                let same = have.grids.len() == grids.len()
                    && have.grids.iter().zip(grids).all(|(h, g)| (h.id, h.dims, h.made) == (g.id, g.dims, g.made) && h.sim.as_ref().map(|s| s.program) == g.program)
                    && (have.pipeline.is_none() || have.programs == programs);
                if same {
                    // (And its volume, with the volume's box and customData as the table has them now: its program
                    // runs there.)
                    for (h, g) in have.grids.iter_mut().zip(grids) {
                        h.node = g.node;
                        if let Some(sim) = &mut h.sim {
                            let m = &media[g.medium as usize];
                            (sim.params, sim.placed) = (g.params, std::cell::Cell::new((m.w, m.c)));
                        }
                    }
                }
                same
            }
        };
        if same {
            return false;
        }
        let made = self.make_grids(grids, media, programs);
        if let (Some(from), Some(to)) = (&up.grids, &made) {
            self.carry(from, to);
        }
        up.bg_parts.grid_view = made.as_ref().map_or_else(|| self.no_grid_view.clone(), |g| g.atlas.create_view(&Default::default()));
        up.grids = made;
        true
    }

    /// The scene's density grids as they are now: each one's id, volume node, cells, first layer in the atlas and
    /// program; the atlas's size.
    #[cfg(test)]
    pub fn grids_state(&self, up: &Uploaded) -> (Vec<(u32, u32, [u32; 3], u32, Option<u32>)>, [u32; 3]) {
        let Some(gs) = &up.grids else { return (vec![], [0; 3]) };
        let size = gs.atlas.size();
        (gs.grids.iter().map(|g| (g.id, g.node, g.dims, g.z0, g.sim.as_ref().map(|s| s.program))).collect(), [size.width, size.height, size.depth_or_array_layers])
    }

    /// Field A of one cell of density grid `id`, read back.
    #[cfg(test)]
    pub fn grid_cell(&self, up: &Uploaded, id: u32, cell: [u32; 3]) -> [f32; 4] {
        let gs = up.grids.as_ref().expect("grids");
        let g = gs.grids.iter().find(|g| g.id == id).expect("the grid");
        let to = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.device.create_command_encoder(&Default::default());
        e.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &gs.atlas, mip_level: 0, origin: wgpu::Origin3d { x: cell[0], y: cell[1], z: g.z0 + cell[2] }, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &to, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: None, rows_per_image: None } },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        self.queue.submit([e.finish()]);
        to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let halves: [half::f16; 4] = bytemuck::pod_read_unaligned(&to.slice(..).get_mapped_range().unwrap());
        halves.map(|h| h.to_f32())
    }

    /// The media table as `media` (each one's node in `nodes`), in place: volumes that came, went or were set again
    /// while the scene runs. Whether the table is another buffer now (it grew: the bind groups hold the old one).
    pub fn put_media(&self, up: &mut Uploaded, media: &[crate::scene::MediumGpu], nodes: Vec<u32>) -> bool {
        let bytes: &[u8] = bytemuck::cast_slice(media);
        let grew = bytes.len() as u64 > up.heap.cap(Table::Media);
        if grew {
            up.heap.grow(&self.device, &self.queue, Table::Media, bytes.len() as u64);
        }
        if !bytes.is_empty() {
            up.heap.write(&self.queue, Table::Media, 0, bytes);
        }
        up.media_hidden = std::cell::RefCell::new(media.iter().map(|m| m.a[1] == crate::scene::MEDIUM_HIDDEN).collect());
        up.media_nodes = nodes;
        grew
    }

    pub fn set_medium(&self, up: &Uploaded, node: u32, rows: Option<[[f32; 4]; 3]>, custom: Option<[f32; 4]>) {
        // (Its grid program runs in the node's box as it is now.)
        for sim in up.grids.iter().flat_map(|g| g.grids.iter()).filter(|g| g.node == node).filter_map(|g| g.sim.as_ref()) {
            let (r, c) = sim.placed.get();
            sim.placed.set((rows.unwrap_or(r), custom.unwrap_or(c)));
        }
        let size = std::mem::size_of::<crate::scene::MediumGpu>();
        for (k, _) in up.media_nodes.iter().enumerate().filter(|(_, n)| **n == node) {
            if let Some(r) = rows {
                up.heap.write(&self.queue, Table::Media, (k * size) as u64, bytemuck::cast_slice(&r));
            }
            if let Some(c) = custom {
                up.heap.write(&self.queue, Table::Media, (k * size + std::mem::offset_of!(crate::scene::MediumGpu, c)) as u64, bytemuck::cast_slice(&c));
            }
        }
    }


    pub(super) fn create_skin_pipeline(&self) -> wgpu::ComputePipeline {
        let d = &self.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("skin"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/skin.wgsl").into()) });
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("skin"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: self.cache() })
    }

    /// The skinning pass of `scene`: its pipeline, the models' corners, a job each skinned model, and room for a frame's
    /// work and every job's palette. `tree`: software traversal's words' heap and leaves, for the pass that takes the
    /// leaves again.
    pub(super) fn skin_pass(&self, scene: &Scene, vertices: &wgpu::Buffer, tree: Option<(&wgpu::Buffer, &wgpu::Buffer)>) -> SkinGpu {
        let d = &self.device;
        let pipeline = match self.scene_independent() {
            Some(view) => view.skin.clone(),
            None => self.create_skin_pipeline(),
        };
        // The models' vertices one model after another (`indexed::Indexed::skins`).
        let ix = &scene.indexed;
        let mut source_first = vec![];
        let mut at = 0u32;
        for (vertices, _) in &ix.skins {
            source_first.push(at);
            at += vertices.len() as u32;
        }
        let corners: Vec<crate::skin::SkinCorner> = ix.skins.iter().flat_map(|s| s.0.iter().copied()).collect();
        let (mut jobs, mut matrices, mut blocks) = (vec![], 0u32, 0u32);
        for g in &scene.retained.skinned {
            let (first, count) = ix.meshes[g.mesh as usize];
            jobs.push((SkinJob { first, count, source: source_first[g.source as usize], palette: matrices }, g.palette_len));
            matrices += g.palette_len;
            blocks += count.div_ceil(SKIN_BLOCK);
        }
        let table: Vec<SkinJob> = jobs.iter().map(|j| j.0).collect();
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let init = |label: &str, bytes: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage: storage });
        let room = |label: &str, size: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false });
        let (b_corners, b_table) = (init("skin corners", bytemuck::cast_slice(&corners)), init("skin jobs", bytemuck::cast_slice(&table)));
        let params = room("skin params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let (b_blocks, palette) = (room("skin blocks", blocks as u64 * 8, storage), room("skin palette", matrices as u64 * 48, storage));
        let bg = skin_bind_group(d, &pipeline, [&params, &b_blocks, &b_table, &b_corners, &palette], vertices);
        let leaves = tree.map(|(words, leaves)| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("leaf gather"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/leaf_gather.wgsl").into()) });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("leaf gather"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: self.cache() });
            let jobs: Vec<LeafJob> = scene.retained.skinned.iter().map(|g| { let m = &scene.meshes[g.mesh as usize]; LeafJob { first: m.first, count: m.count, vertex: ix.meshes[g.mesh as usize].0, spare: 0 } }).collect();
            let blocks: u64 = jobs.iter().map(|j| j.count.div_ceil(SKIN_BLOCK) as u64).sum();
            let (params, b_blocks, b_jobs) = (room("leaf gather params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST), room("leaf gather blocks", blocks * 8, storage), init("leaf gather jobs", bytemuck::cast_slice(&jobs)));
            let mut l = LeafGather { pipeline, bg: None, params, blocks: b_blocks, table: b_jobs, jobs };
            l.bg = Some(leaf_gather_bind_group(d, &l, vertices, words, leaves));
            l
        });
        SkinGpu { pipeline, bg, params, blocks: b_blocks, table: b_table, corners: b_corners, palette, jobs, source_first, palette_end: matrices, leaves }
    }

    /// Skins the meshes of `work` (a job and its pose's palette each) on the GPU: their triangles, shading attributes
    /// and BLAS input, in a submit of its own (before the commit builds their BLASes). False: the scene has no such
    /// pass, or a palette is not the job's size (nothing was written).
    pub fn skin(&self, up: &Uploaded, work: &[(u32, Vec<crate::skin::PaletteRows>)]) -> bool {
        let Some(s) = &up.skin else { return false };
        if work.iter().any(|(job, rows)| s.jobs.get(*job as usize).is_none_or(|j| j.1 as usize != rows.len())) {
            return false;
        }
        let mut blocks: Vec<[u32; 2]> = vec![];
        for (job, rows) in work {
            let j = s.jobs[*job as usize].0;
            self.queue.write_buffer(&s.palette, j.palette as u64 * 48, bytemuck::cast_slice(rows));
            blocks.extend((0..j.count.div_ceil(SKIN_BLOCK)).map(|b| [*job, b * SKIN_BLOCK]));
        }
        if blocks.is_empty() {
            return true;
        }
        let n = blocks.len() as u32;
        self.queue.write_buffer(&s.blocks, 0, bytemuck::cast_slice(&blocks));
        self.queue.write_buffer(&s.params, 0, bytemuck::cast_slice(&[n, 0, 0, 0]));
        let mut e = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("skin"), timestamp_writes: None });
            pass.set_pipeline(&s.pipeline);
            pass.set_bind_group(0, &s.bg, &[]);
            pass.dispatch_workgroups(n.min(SKIN_ROW), n.div_ceil(SKIN_ROW), 1);
        }
        // Software traversal: the same meshes' leaves, from the vertices just written.
        if let Some(l) = &s.leaves {
            let blocks: Vec<[u32; 2]> = work.iter().flat_map(|(job, _)| (0..l.jobs[*job as usize].count.div_ceil(SKIN_BLOCK)).map(|b| [*job, b * SKIN_BLOCK])).collect();
            if !blocks.is_empty() {
                let n = blocks.len() as u32;
                self.queue.write_buffer(&l.blocks, 0, bytemuck::cast_slice(&blocks));
                self.queue.write_buffer(&l.params, 0, bytemuck::cast_slice(&[n, (up.words.at(Stream::Indices) / 4) as u32, 0, 0]));
                let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("leaf gather"), timestamp_writes: None });
                pass.set_pipeline(&l.pipeline);
                pass.set_bind_group(0, l.bg.as_ref().expect("made with the pass"), &[]);
                pass.dispatch_workgroups(n.min(SKIN_ROW), n.div_ceil(SKIN_ROW), 1);
            }
        }
        self.queue.submit([e.finish()]);
        true
    }
}
