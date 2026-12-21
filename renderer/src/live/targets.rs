//! The live passes' GPU side: the shader module and its pipelines (`Passes`), the screen-size buffers and the bind
//! groups (`Targets`), from the layout live.wgsl declares and `layout`'s table; and the colour table of the final pass.

use super::*;

/// The colour table the final pass samples (`lut`): colour grading and the tone curve of a preset (`post::Tonemapper`)
/// for exposed linear sRGB on a log2 axis (`post::lut_coord`, the same in live.wgsl `post`), as sRGB-encoded display
/// values (the pass has no encoding left to do; half floats hold them to 1 / 2048). LUT texels a side.
pub(super) const LUT: u32 = post::LUT_SIZE;

pub(super) fn tonemap_lut(p: &crate::desc::PostPreset) -> Vec<u16> {
    let tm = post::Tonemapper::new(p);
    let mut out = Vec::with_capacity((LUT * LUT * LUT * 4) as usize);
    for b in 0..LUT {
        for g in 0..LUT {
            for r in 0..LUT {
                let at = |k: u32| post::lut_value(k as f32 / (LUT - 1) as f32);
                let d = tm.apply(Vec3::new(at(r), at(g), at(b)));
                for c in [d.x, d.y, d.z, 1.0] {
                    out.push(half::f16::from_f32(post::linear_to_srgb(c.clamp(0.0, 1.0))).to_bits());
                }
            }
        }
    }
    out
}

/// The live passes' source: records.wgsl (what they share with the kernel) and `shaders/live/*.wgsl`, natively and in
/// a browser alike (each pass binds at most a browser's storage buffers: `layout`), then the fused passes' entry points
/// build.rs writes from them (`layout::FUSED`: pipelines made on the native tier only). build.rs reads the same files.
pub(crate) fn live_source() -> &'static str {
    concat!(
        include_str!("../../shaders/records.wgsl"),
        include_str!("../../shaders/live/common_refl.wgsl"),
        include_str!("../../shaders/live/denoise.wgsl"),
        include_str!("../../shaders/live/compose_upscale.wgsl"),
        include_str!("../../shaders/live/post_optics.wgsl"),
        include_str!(concat!(env!("OUT_DIR"), "/live_fused.wgsl")),
    )
}

/// `live_source` specialized for devices with `wgpu::Features::SUBGROUP` (`/* @sg-begin .. @sg-end */` blocks enabled
/// in place of `// @nosg-begin .. // @nosg-end`). On devices without subgroups (including WebGPU browsers), returns
/// `live_source()` unchanged with zero allocation.
pub(crate) fn live_source_for(subgroups: bool) -> std::borrow::Cow<'static, str> {
    let base = live_source();
    if !subgroups {
        return std::borrow::Cow::Borrowed(base);
    }
    let mut out = String::with_capacity(base.len());
    let mut rest = base;
    while let Some((head, after_begin)) = rest.split_once("// @nosg-begin") {
        out.push_str(head);
        let (_, after_end) = after_begin.split_once("// @nosg-end").expect("unclosed @nosg-begin in live.wgsl");
        rest = after_end;
    }
    out.push_str(rest);
    let out = out.replace("/* @sg-begin", "").replace("@sg-end */", "");
    std::borrow::Cow::Owned(out)
}

pub(crate) struct Passes {
    /// Each pass's bind group layout: the bindings it uses.
    pub(super) layouts: Vec<wgpu::BindGroupLayout>,
    /// The passes in `layout::PASSES`' order, with the grid each runs over.
    pub(super) pipes: Vec<(&'static str, layout::Grid, wgpu::ComputePipeline)>,
}

/// A binding's layout entry (live.wgsl's kind of it).
fn layout_entry(b: &layout::Binding) -> wgpu::BindGroupLayoutEntry {
    let ty = match b.kind {
        layout::Kind::Uniform => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        layout::Kind::Storage { read_only, .. } => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        layout::Kind::Texture(view_dimension) => wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false },
        layout::Kind::Sampler => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
    };
    wgpu::BindGroupLayoutEntry { binding: b.binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
}

impl Passes {
    pub(crate) fn new(g: &gpu::Gpu) -> Passes {
        layout::check();
        let native_tier = g.is_native_tier();
        let limit = g.max_stage_storage_buffers;
        let over: Vec<String> = layout::PASSES
            .iter()
            .filter(|p| native_tier || !layout::is_native_pass(p.0))
            .map(|p| (p.0, layout::storage_count(p.0), layout::pass_storage_limit(layout::is_native_pass(p.0)).min(limit)))
            .filter(|p| p.1 as u32 > p.2)
            .map(|p| format!("{} binds {} > {}", p.0, p.1, p.2))
            .collect();
        assert!(over.is_empty(), "live passes over this device's stage storage-buffer limit: {}", over.join(", "));
        let d = &g.device;
        #[cfg(target_os = "windows")]
        let timer = std::env::var_os("THREERT_GPU_TIMING").map(|_| std::time::Instant::now());
        let src = live_source_for(g.subgroups);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("live"), source: wgpu::ShaderSource::Wgsl(src) });
        let pipe = |name: &str, layout: &wgpu::BindGroupLayout| {
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(layout)], immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: &module, entry_point: Some(name), compilation_options: Default::default(), cache: g.cache() })
        };
        // 先按执行顺序确定布局，再按连续区间构建。仅创建阶段可并行，不能改变绑定或执行索引。
        let mut layouts = vec![];
        let mut descriptors = vec![];
        for &(name, grid) in layout::PASSES {
            if !native_tier && layout::is_native_pass(name) {
                continue;
            }
            let entries: Vec<wgpu::BindGroupLayoutEntry> = layout::uses(name).iter().map(|&b| layout_entry(layout::BINDINGS.iter().find(|x| x.binding == b).expect("a binding of live.wgsl"))).collect();
            let l = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(name), entries: &entries });
            descriptors.push((name, grid));
            layouts.push(l);
        }
        let build = |(i, &(name, grid)): (usize, &(&'static str, layout::Grid))| (name, grid, pipe(name, &layouts[i]));
        #[cfg(target_os = "windows")]
        let pipes = {
            use rayon::prelude::*;
            let start = timer.map(|_| std::time::Instant::now());
            let serial = std::env::var_os("THREERT_SERIAL_PASSES").is_some();
            let pipes: Vec<_> = if serial {
                descriptors.iter().enumerate().map(build).collect()
            } else {
                // 限制并发拆分，避免挤占贴图解码池；IndexedParallelIterator 按输入顺序收集。
                descriptors.par_iter().enumerate().with_min_len(descriptors.len().div_ceil(4).max(1)).map(build).collect()
            };
            if let (Some(t), Some(p)) = (timer, start) {
                eprintln!("gpu_timing live_layout_us={} live_pipelines_us={}", (p - t).as_micros(), p.elapsed().as_micros());
            }
            pipes
        };
        #[cfg(not(target_os = "windows"))]
        let pipes = descriptors.iter().enumerate().map(build).collect();
        g.save_pipeline_cache();
        Passes { layouts, pipes }
    }

    /// The layout pass `k` binds.
    pub(super) fn layout(&self, k: usize) -> &wgpu::BindGroupLayout {
        &self.layouts[k]
    }
}

/// 视口和冻结线性成片使用相同的 LUT、遮罩和采样器。
pub(super) struct Optics {
    pub(super) lut_tex: wgpu::Texture,
    pub(super) lut_view: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
    pub(super) _dirt_tex: wgpu::Texture,
    pub(super) dirt_view: wgpu::TextureView,
    pub(super) dirt_sampler: wgpu::Sampler,
}

impl Optics {
    pub(super) fn new(g: &gpu::Gpu, lut: &[u16]) -> Self {
        let d = &g.device;
        let lut_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("tonemap lut"),
            size: wgpu::Extent3d { width: LUT, height: LUT, depth_or_array_layers: LUT },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        g.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &lut_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(lut),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(LUT * 8), rows_per_image: Some(LUT) },
            wgpu::Extent3d { width: LUT, height: LUT, depth_or_array_layers: LUT },
        );
        let ds = post::LENS_DIRT_SIZE;
        let dirt_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("lens dirt mask"),
            size: wgpu::Extent3d { width: ds, height: ds, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        g.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &dirt_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            post::lens_dirt_mask(),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ds * 4), rows_per_image: Some(ds) },
            wgpu::Extent3d { width: ds, height: ds, depth_or_array_layers: 1 },
        );
        Self {
            lut_view: lut_tex.create_view(&Default::default()),
            lut_tex,
            sampler: d.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() }),
            dirt_view: dirt_tex.create_view(&Default::default()),
            _dirt_tex: dirt_tex,
            dirt_sampler: d.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        }
    }

    pub(super) fn bind(&self, resource: layout::Res) -> wgpu::BindingResource<'_> {
        match resource {
            layout::Res::Lut => wgpu::BindingResource::TextureView(&self.lut_view),
            layout::Res::LutSampler => wgpu::BindingResource::Sampler(&self.sampler),
            layout::Res::DirtTex => wgpu::BindingResource::TextureView(&self.dirt_view),
            layout::Res::DirtSampler => wgpu::BindingResource::Sampler(&self.dirt_sampler),
            _ => unreachable!("not a display texture"),
        }
    }
}

/// 屏幕缓冲可按条带分配；四分之一亮度网格和辉光金字塔始终按全图分配。
pub(super) fn own_bytes(b: &layout::Binding, pixels: u64, w: u32, h: u32) -> Option<u64> {
    let layout::Res::Own(count) = layout::resource(b) else { return None };
    let layout::Kind::Storage { stride, len, .. } = b.kind else { unreachable!("layout::check") };
    Some(stride * match count {
        layout::Count::Pixels(k) => k * pixels,
        layout::Count::Quarter => u64::from(w.div_ceil(4)) * u64::from(h.div_ceil(4)),
        layout::Count::Bloom => post::bloom_texels(w, h),
        layout::Count::Declared => len,
    })
}

/// The view's targets: every buffer that follows its size (the trace's samples, what the kernel leaves the passes,
/// the passes' own, the output), the radiance cache, the passes' parameters and tone-map table, and the bind groups
/// over them. A scene reload leaves them; another size makes the ones that follow it again (`resize`).
pub struct Targets {
    /// 储备池记录的是当时抖动射线上的距离，反投影时必须配对同一采样点。
    pub(super) reservoir_jitter: [f32; 2],
    pub(super) params: wgpu::Buffer,
    /// The trace's samples, a `Pixel` a pixel (`gpu::Uploaded::accum` is a handle of it, for the scene's bind group).
    pub(super) accum: wgpu::Buffer,
    /// The passes' own buffers (`layout::RESOURCES`' `Own`), by binding: what each holds and when is live.wgsl's
    /// table ("The live passes' buffers").
    pub(super) bufs: Vec<(u32, Buf)>,
    /// The output (`out_px`: sRGB BGRA8 a pixel), what the hosts draw.
    pub out: wgpu::Buffer,
    /// The kernel's group 1 (`gpu::KernelBufs`): the radiance cache, and what the passes here read of
    /// a trace: the specular-lobe rays (`refl`), motion vectors per traced pixel (pathtrace.wgsl `motion_out`) and the
    /// deterministic direct light per traced pixel (`direct_out`).
    pub kernel: gpu::KernelBufs,
    /// Translucent particles per traced pixel (`gpu::Gpu::translucent_low`): made for the first scene that draws them.
    pub(super) translucent_low: Option<wgpu::Buffer>,
    pub(super) optics: Optics,
    /// The bind group of each pass, in `Passes::pipes`' order.
    pub(super) bgs: Vec<wgpu::BindGroup>,
    size: (u32, u32),
    /// The direct light's buffer, in outputs of vec4s (`kernel_bytes`).
    pub(super) direct: u64,
}

/// What a view of `w` x `h` holds of each of the kernel's buffers that follow its size, bytes (`gpu::VIEW_BUFFERS`).
/// `direct`: the direct light's buffer in outputs of vec4s: 1, the traced pixels' direct light alone; 3 with the
/// output grid's guides after it (two vec4s an output pixel: pathtrace.wgsl `guide_at`), 4 with a medium's record a
/// traced pixel after those (`seen_medium_at`).
pub(super) fn kernel_bytes(w: u32, h: u32, direct: u64) -> [u64; 5] {
    let n = (w * h) as u64;
    [n * 32, n * 16, n * 16 * direct, layout::light_lists(w, h) as u64 * 16, n * 32]
}

impl Targets {
    /// For a view of `w` x `h` and a radiance cache of `cache` entries.
    pub(super) fn new(g: &gpu::Gpu, passes: &Passes, w: u32, h: u32, lut: &[u16], cache: u64) -> Targets {
        let d = &g.device;
        let (bufs, out) = Self::own(d, w, h);
        let mut t = Targets {
            reservoir_jitter: [0.5; 2],
            params: d.create_buffer(&wgpu::BufferDescriptor { label: Some("live params"), size: std::mem::size_of::<LiveParams>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            accum: g.accum_buffer(w, h),
            bufs,
            out,
            kernel: gpu::KernelBufs::new(d, g.merged, g.guard_room(), g.is_native_tier(), cache, kernel_bytes(w, h, 1)),
            direct: 1,
            translucent_low: None,
            optics: Optics::new(g, lut),
            bgs: vec![],
            size: (w, h),
        };
        t.bgs = t.bind_groups(d, passes);
        t
    }

    /// The kernel's buffers with the camera hits' of `bytes` (`gpu::KernelBufs::with_first`), and the passes' bind
    /// groups over them (the merged layout's sections are all in another buffer then).
    pub(super) fn grow_first(&mut self, g: &gpu::Gpu, passes: &Passes, bytes: u64) {
        self.kernel = self.kernel.with_first(&g.device, bytes);
        self.bgs = self.bind_groups(&g.device, passes);
    }

    /// The kernel's buffers with the direct light's of `direct` outputs of vec4s (`kernel_bytes`: room for the output
    /// grid's guides, and a medium's records), and the passes' bind groups over them. As `grow_first`.
    pub(super) fn grow_direct(&mut self, g: &gpu::Gpu, passes: &Passes, direct: u64) {
        self.direct = direct;
        self.kernel = self.kernel.with_direct(&g.device, kernel_bytes(self.size.0, self.size.1, direct)[2]);
        self.bgs = self.bind_groups(&g.device, passes);
    }

    /// The kernel's buffers with the native tier's reservoir buffer of `vecs` vec4s (`gpu::KernelBufs::with_reservoirs`).
    pub(super) fn grow_reservoirs(&mut self, g: &gpu::Gpu, vecs: u64) {
        if !g.is_native_tier() {
            return;
        }
        self.kernel = self.kernel.with_reservoirs(&g.device, vecs);
    }

    /// For another size: what follows it is made again (the samples, the passes' own buffers and the output, the
    /// kernel's four, the translucent particles'), with the bind groups over them. The radiance cache, which is the
    /// world's, the passes' parameters and the tone-map table stay. (The merged layout keeps the cache in one buffer
    /// with the rest: it starts empty.)
    pub(super) fn resize(&mut self, g: &gpu::Gpu, passes: &Passes, w: u32, h: u32) {
        let d = &g.device;
        (self.bufs, self.out) = Self::own(d, w, h);
        self.accum = g.accum_buffer(w, h);
        self.kernel = self.kernel.resized(d, kernel_bytes(w, h, self.direct));
        self.translucent_low = None;
        self.size = (w, h);
        self.bgs = self.bind_groups(d, passes);
    }

    /// The passes' own buffers for a view of `w` x `h`, in binding order, and the output among them.
    fn own(d: &wgpu::Device, w: u32, h: u32) -> (Vec<(u32, Buf)>, wgpu::Buffer) {
        let n = (w * h) as u64;
        let sb = |label: &str, bytes: u64| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bufs: Vec<(u32, Buf)> = layout::BINDINGS
            .iter()
            .filter_map(|b| {
                let bytes = own_bytes(b, n, w, h)?;
                Some((b.binding, Buf::whole(sb(b.name, bytes))))
            })
            .collect();
        let out = bufs.iter().find(|b| b.0 == layout::binding("out_px").binding).expect("out_px").1.buffer.clone();
        (bufs, out)
    }

    /// The buffer translucent particles are drawn into below full resolution, made on first use.
    pub(super) fn translucent_low(&mut self, g: &gpu::Gpu) -> &wgpu::Buffer {
        let (w, h) = self.size;
        self.translucent_low.get_or_insert_with(|| g.translucent_low(w, h))
    }

    /// The buffer live.wgsl binds as `name` (the passes' own, or the kernel's).
    pub(super) fn buf(&self, name: &str) -> &Buf {
        self.buf_at(layout::binding(name))
    }

    fn buf_at(&self, b: &layout::Binding) -> &Buf {
        match layout::resource(b) {
            layout::Res::KernelRefl => &self.kernel.refl,
            layout::Res::KernelMotion => &self.kernel.motion,
            layout::Res::KernelDirect | layout::Res::KernelReports => &self.kernel.direct,
            layout::Res::KernelLists => &self.kernel.lists,
            layout::Res::Own(_) => &self.bufs.iter().find(|x| x.0 == b.binding).expect("an own buffer").1,
            r => panic!("`{}` is bound to {r:?}, not a buffer of the passes'", b.name),
        }
    }

    /// The bind group of each pass, in `Passes::pipes`' order.
    fn bind_groups(&self, d: &wgpu::Device, passes: &Passes) -> Vec<wgpu::BindGroup> {
        let entry = |b: &'_ layout::Binding| -> wgpu::BindGroupEntry<'_> {
            let resource = match layout::resource(b) {
                layout::Res::Params => self.params.as_entire_binding(),
                layout::Res::Samples => self.accum.as_entire_binding(),
                r @ (layout::Res::Lut | layout::Res::LutSampler | layout::Res::DirtTex | layout::Res::DirtSampler) => self.optics.bind(r),
                _ => self.buf_at(b).binding(),
            };
            wgpu::BindGroupEntry { binding: b.binding, resource }
        };
        passes
            .pipes
            .iter()
            .enumerate()
            .map(|(k, (name, ..))| {
                let entries: Vec<wgpu::BindGroupEntry> = layout::uses(name).iter().map(|&b| entry(layout::BINDINGS.iter().find(|x| x.binding == b).expect("a binding of live.wgsl"))).collect();
                d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(name), layout: passes.layout(k), entries: &entries })
            })
            .collect()
    }
}
