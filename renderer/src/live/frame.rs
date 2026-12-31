//! One frame of the live view (`LiveCore::render`): the trace, the live passes, the radiance cache's and the media's
//! training, and the GPU timing and profile.

use super::*;

/// GPU time per frame from timestamp queries (start of the first trace pass .. end of the post pass), read back a few
/// frames later without waiting, so measuring never drains the pipeline.
pub(super) struct FrameTimer {
    pub(super) queries: wgpu::QuerySet,
    pub(super) resolve: wgpu::Buffer,
    /// Per slot: readback buffer and its state (0 free, 1 mapping, 2 mapped, 3 its frame's stamps written and not
    /// yet resolved).
    pub(super) reads: Vec<(wgpu::Buffer, Arc<AtomicU32>)>,
    /// Per slot: the frame it timed, and that frame's samples per pixel (its traces; only the first is timestamped).
    pub(super) frames: [u32; TIMER_SLOTS],
    pub(super) spps: [u32; TIMER_SLOTS],
    /// Per slot: the pairs its frame wrote (bit a pair).
    pub(super) ran: [u8; TIMER_SLOTS],
    pub(super) slot: usize,
    /// 最近一个已回收帧的重建与后处理 pass，不含主射线。
    pub(super) post_ms: f32,
}

/// (A frame holds its slot for about three frames: written, resolved in the next one, read after that.)
pub(super) const TIMER_SLOTS: usize = 6;
/// Stamps a slot, a pair a pass: the trace, the post pass, the emitter weights', the particles', the post pass
/// after a reconstruction provider, and the frame-generation unpack after a frame interpolator.
pub(super) const TIMER_QUERIES: u32 = 12;

/// Gap (ms) between a frame's trace and its post pass past which the wait is not counted (`frame_gpu_ms`).
pub(super) const TIMER_GAP_MS: f32 = 2.0;

pub(super) fn fg_gpu_ms(t: &[u64; 12], period_ns: f32) -> f32 {
    let post_end = t[3].max(t[9]);
    if post_end > 0 && t[11] > post_end {
        (t[11] - post_end) as f32 * period_ns * 1e-6
    } else {
        0.0
    }
}

/// A frame's GPU time (ms) from its slot's timestamps (a pair a pass: trace, post, the emitter weights', the
/// particles', the post pass after a reconstruction provider, and frame generation; zero: not run): from its first pass
/// (particles, the emitters' weights or trace) to the end of its last. With a provider the post pass is two, the passes
/// before it and those after it, the provider's work between them; with frame generation, its pack + interpolator +
/// unpack follow `post`. The post pass follows the trace's command buffer within
/// ~0.2 ms, after the frame's further samples (`spp` - 1 more traces, untimed, each about as long as the first). A
/// post pass that begins more than TIMER_GAP_MS past where those traces would end (twice their length) did not
/// follow them: the frame is counted as its passes, the further traces at the first one's length.
///
/// The stamps are resolved a frame after their passes (`FrameTimer::resolve_written`). Resolved in the command
/// buffer that wrote them, Metal returned the slot's previous use, four frames old, and now and then a mix of the two
/// uses: 2–3 % of the crowd scene's frames read 70–80 ms. A pass that writes one stamp of a pair is not timed at all
/// (its begin alone read 10 ms late).
pub(super) fn frame_gpu_ms(t: &[u64; 12], spp: u32, period_ns: f32) -> Option<f32> {
    let start = [t[6], t[4], t[0]].into_iter().filter(|&v| v > 0).min()?;
    let end = t[3].max(t[9]).max(t[11]);
    if end <= start {
        return None;
    }
    let ms = |ticks: u64| ticks as f32 * period_ns * 1e-6;
    let (trace, more) = (ms(t[1].saturating_sub(t[0])), spp.max(1) - 1);
    if t[2] >= t[1] && ms(t[2] - t[1]) > TIMER_GAP_MS + 2.0 * more as f32 * trace {
        return Some(ms(t[1] - start) + more as f32 * trace + ms(end.saturating_sub(t[2])));
    }
    Some(ms(end - start))
}

impl FrameTimer {
    pub(super) fn new(d: &wgpu::Device) -> FrameTimer {
        let n = TIMER_SLOTS as u64;
        FrameTimer {
            // Per slot, begin / end: the trace, the post pass, the emitter weights', the particles', the post pass after
            // a provider (Metal writes a pass's timestamps in pairs).
            queries: d.create_query_set(&wgpu::QuerySetDescriptor { label: Some("frame timer"), ty: wgpu::QueryType::Timestamp, count: n as u32 * TIMER_QUERIES }),
            resolve: d.create_buffer(&wgpu::BufferDescriptor { label: None, size: n * (TIMER_QUERIES as u64 / 2) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            reads: (0..n).map(|_| (d.create_buffer(&wgpu::BufferDescriptor { label: None, size: TIMER_QUERIES as u64 * 8 + 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), Arc::default())).collect(),
            frames: [0; TIMER_SLOTS],
            spps: [1; TIMER_SLOTS],
            ran: [0; TIMER_SLOTS],
            slot: 0,
            post_ms: 0.0,
        }
    }

    /// Latest finished measurement (frame ms, the frame it timed, its trace pass ms, its frame-generation ms), the
    /// latest adapted auto-exposure scale (`ae_state[0].x`), and a free slot for this frame (None: all readbacks still
    /// pending, skip).
    pub(super) fn harvest(&mut self, period_ns: f32) -> (Option<(f32, u32, f32, f32)>, Option<f32>, Option<usize>) {
        let mut latest: Option<(f32, u32, f32, f32)> = None;
        let mut latest_ae: Option<(u32, f32)> = None;
        for (k, (buf, state)) in self.reads.iter().enumerate() {
            if state.load(Ordering::Acquire) == 2 {
                let mapped = buf.slice(..).get_mapped_range().unwrap();
                let t: [u64; 12] = bytemuck::pod_read_unaligned(&mapped[..96]);
                let ae: [f32; 4] = bytemuck::pod_read_unaligned(&mapped[96..112]);
                drop(mapped);
                buf.unmap();
                state.store(0, Ordering::Release);
                let frame = self.frames[k];
                if ae[3] > 0.5 && ae[0].is_finite() && ae[0] > 0.0 && latest_ae.is_none_or(|(f, _)| frame.wrapping_sub(f) as i32 > 0) {
                    latest_ae = Some((frame, ae[0]));
                }
                if let Some(ms) = frame_gpu_ms(&t, self.spps[k], period_ns).filter(|_| latest.is_none_or(|(_, f, ..)| frame.wrapping_sub(f) as i32 > 0)) {
                    self.post_ms = t[3].saturating_sub(t[2]) as f32 * period_ns * 1e-6;
                    latest = Some((ms, frame, t[1].saturating_sub(t[0]) as f32 * period_ns * 1e-6, fg_gpu_ms(&t, period_ns)));
                }
            }
        }
        let slot = (0..TIMER_SLOTS).map(|k| (self.slot + k) % TIMER_SLOTS).find(|&k| self.reads[k].1.load(Ordering::Acquire) == 0);
        if let Some(k) = slot {
            self.slot = (k + 1) % TIMER_SLOTS;
        }
        (latest, latest_ae.map(|(_, e)| e), slot)
    }

    /// The slots whose frames are over (state 3) resolved into their readbacks, a frame after their passes: the
    /// slots to map once this encoder is submitted.
    pub(super) fn resolve_written(&self, e: &mut wgpu::CommandEncoder, ae_state: &gpu::Buf) -> Vec<usize> {
        let mut out = vec![];
        for k in 0..TIMER_SLOTS {
            if self.reads[k].1.load(Ordering::Acquire) == 3 {
                for pair in 0..TIMER_QUERIES / 2 {
                    self.resolve_pair(e, k, pair, self.ran[k] >> pair & 1 != 0);
                }
                e.copy_buffer_to_buffer(&ae_state.buffer, ae_state.offset, &self.reads[k].0, TIMER_QUERIES as u64 * 8, 16);
                out.push(k);
            }
        }
        out
    }

    /// Pair `pair` of `slot` into the slot's readback; `ran` false: zeros.
    fn resolve_pair(&self, e: &mut wgpu::CommandEncoder, slot: usize, pair: u32, ran: bool) {
        let at = (slot as u64 * (TIMER_QUERIES as u64 / 2) + pair as u64) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
        if ran {
            let q = slot as u32 * TIMER_QUERIES + pair * 2;
            e.resolve_query_set(&self.queries, q..q + 2, &self.resolve, at);
        } else {
            e.clear_buffer(&self.resolve, at, Some(16));
        }
        e.copy_buffer_to_buffer(&self.resolve, at, &self.reads[slot].0, pair as u64 * 16, 16);
    }
}

/// The live kernel's world-space radiance cache (docs/ROADMAP.md § 1, step 1): its buffers and per-frame resolve.
pub(super) struct RadianceCache {
    pub(super) bufs: gpu::CacheBuffers,
    pub(super) resolve: wgpu::ComputePipeline,
}

/// Share of the pixels showing translucent particles whose nearest hit trains the volume voxels (up to
/// gpu::VOLUME_TRAIN_CAP points per frame).
pub(super) const VOLUME_TRAIN_SHARE: f32 = 1.0 / 8.0;
/// Media voxel training points per frame (pathtrace.wgsl MEDIA_TRAIN_POINTS).
pub(super) const MEDIA_TRAIN_POINTS: u32 = 4096;
pub(super) struct Profile {
    pub(super) queries: wgpu::QuerySet,
    pub(super) resolve: wgpu::Buffer,
    pub(super) read: wgpu::Buffer,
    pub(super) sums: Vec<f64>,
    pub(super) frames: u32,
    /// Timed apart from the slots above: the grid programs' two passes (`gridsim`, queries 0..4) and the media passes
    /// (`media`, queries 4..6: the camera rays' march and, at one sample a frame, the volume voxels' training, which
    /// are otherwise in the trace's pass). Their queries, the resolve and read buffers, the sums.
    pub(super) grid: (wgpu::QuerySet, wgpu::Buffer, wgpu::Buffer),
    pub(super) grid_sum: f64,
    pub(super) media_sum: f64,
    /// The trace's parts (`KERNEL_STAGES`): while profiling, each of the kernel's dispatches of a frame's first sample
    /// is a pass of its own with a pair of stamps, and the trace's time is from the first one's begin to the last
    /// one's end. Their queries, the resolve and read buffers, the sums.
    pub(super) kernel: (wgpu::QuerySet, wgpu::Buffer, wgpu::Buffer),
    pub(super) kernel_sums: [f64; KERNEL_STAGES.len()],
}

/// The kernel's dispatches a profile times apart, in the order a frame runs them: the output's guides, the camera
/// hits, the paths, the radiance cache's ends (`finish`), the lights a camera hit resamples, and what else the
/// trace's pass holds (the surface guides of a reconstruction that asks for them, the media's training).
pub(super) const KERNEL_STAGES: [&str; 9] = [
    "guides",
    "first_hit",
    "paths",
    "finish",
    "direct_t",
    "direct",
    "indirect_t",
    "indirect_s",
    "rest",
];

/// A compute pass of the kernel's: its two bind groups set.
fn kernel_compute_pass<'e>(e: &'e mut wgpu::CommandEncoder, label: &str, tw: Option<wgpu::ComputePassTimestampWrites>, scene: &wgpu::BindGroup, targets: &wgpu::BindGroup) -> wgpu::ComputePass<'e> {
    let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: tw });
    pass.set_bind_group(0, scene, &[]);
    pass.set_bind_group(1, targets, &[]);
    pass
}

/// Whether pass `name` runs: the passes that compose the output from its own guides only where it is (`decoupled`), and
/// there not the ones they stand in for.
fn decoupled_runs(decoupled: bool, name: &str) -> bool {
    if decoupled { !layout::DECOUPLED_SKIPS.contains(&name) } else { !layout::DECOUPLED_PASSES.contains(&name) }
}

pub(super) fn light_tile_offset(sample_frame: u32) -> (u32, u32) {
    let at = |base| ((halton(sample_frame % 64 + 1, base) * 8.0) as u32).min(7);
    (at(2), at(3))
}

impl LiveCore {
    pub(super) fn has_resampled_lights(&self) -> bool {
        let b = &self.sc.base;
        let (local, casting) = (b.counts[0] - b.counts2[0], b.counts[0] - b.counts2[3]);
        self.direct_pass && (b.counts[1] > 0 || local.min(casting) as usize > gpu::RIS_EXACT)
    }
}


impl LiveCore {
    /// 仅限通用宿主。光纬的视口和所有摄影任务都不能走此路径。
    /// The kernel this frame runs. The scene's (`up.kernel`: an edit that brings a feature or a function changes it)
    /// where what a frame asks of it is made; else the one the view has, while the scene's is made on another thread
    /// (`Gpu::warm_kernel`): the frame does not wait for a compile, and what the new kernel draws (fog, a clear
    /// coat, a function) comes when it is ready. A view's first kernel is its load's. In lockstep a frame is its
    /// world's alone, and a browser has no other thread: there the frame makes its kernel itself.
    fn choose_kernel(&mut self, guides: bool, out_guides: bool) {
        let wanted = &self.sc.up.kernel;
        let key = |k: &gpu::Kernel| (k.features, k.hash, k.approx);
        if self.kernel.as_ref().is_some_and(|k| key(k) == key(wanted)) {
            return;
        }
        let passes = self.g.viewport_passes(wanted, guides, out_guides);
        let translucent = self.sc.up.translucent.is_some();
        if self.kernel.is_none() || self.fixed_dt.is_some() || cfg!(target_arch = "wasm32") || self.g.kernel_ready(wanted, &passes, translucent) {
            self.kernel = Some(wanted.clone());
        } else {
            self.g.warm_kernel(wanted, &passes, translucent);
        }
    }
    /// Profile slots after the cache resolve that this scene writes: particle pass + BLAS rebuild (2; stateless or GPU
    /// particles), translucency + volume training (2 more).
    pub(super) fn profile_extra(&self) -> u32 {
        if self.sc.up.translucent.is_some() {
            4
        } else if self.sc.up.particles.is_some() || self.sc.up.gpu_particles.is_some() {
            2
        } else {
            0
        }
    }

    /// Light LOD: the emitter CDF weighted by distance to the camera (`emitter_lod`) and the emitter cull with its view
    /// cone (`EmitterCull`), rebuilt when the camera is 15 m from where it was last built, has turned LIGHT_LOD_TURN
    /// from that direction, or sees another cone (its lens, the view's shape): the kernel's emitter pdfs read the same
    /// reference from the parameters.
    pub(super) fn update_light_lod(&mut self) {
        let d0 = LIGHT_LOD_D0;
        let b = &mut self.sc.base;
        // The light tree weighs emitters by their distance to each shading point itself: no light LOD, no cull.
        if d0 <= 0.0 || self.sc.tables.emitter_tris.is_empty() || b.ltree[3] > 0.5 {
            return;
        }
        let r = glam::Vec3::new(b.light_lod[0], b.light_lod[1], b.light_lod[2]);
        let dir = glam::Vec3::new(b.lod_view[0], b.lod_view[1], b.lod_view[2]);
        let turned = b.emit_power[2] > 0.0 && dir.dot(self.cam.fwd) < LIGHT_LOD_TURN.to_radians().cos();
        // The frustum's half-diagonal: tan = tan(fov / 2) x sqrt(1 + aspect^2).
        let half = (self.cam.tan_half_fov * (1.0 + self.aspect.powi(2)).sqrt()).atan() + EMITTER_CULL_MARGIN.to_radians();
        let cone = half.min(std::f32::consts::PI).cos();
        if b.light_lod[3] > 0.0 && r.distance(self.cam.pos) < 15.0 && !turned && b.lod_view[3] == cone {
            return;
        }
        b.light_lod = [self.cam.pos.x, self.cam.pos.y, self.cam.pos.z, d0];
        // (A_FAR_EMITTERS: the cull is the scenes' without a light tree; without it every emitter is proposed.)
        let cull = if self.sc.up.kernel.approx & gpu::A_FAR_EMITTERS != 0 { EMITTER_CULL } else { 0.0 };
        b.emit_power[1] = cull;
        b.emit_power[2] = cull * EMITTER_CULL_VIEW;
        b.lod_view = [self.cam.fwd.x, self.cam.fwd.y, self.cam.fwd.z, cone];
        // The weights carry the factor: made again from the new reference.
        self.weights_dirty = true;
    }

    /// Waits until an in-flight GPU frame slot is free, applying any pending rendering-control request first so
    /// `frames_in_flight()` reflects the active frame-generation and latency configuration. Interactive hosts call
    /// this before polling input and advancing simulation `dt`, preventing GPU fence stalls from adding a frame of
    /// input lag or polluting simulation time steps.
    pub fn wait_for_frame_slot(&mut self) {
        if let Some(r) = self.rendering_control.as_ref().and_then(|c| c.take()) {
            self.set_rendering(r);
        }
        let limit = self.frames_in_flight();
        if self.inflight.len() < limit {
            return;
        }
        let t_wait = Instant::now();
        while self.inflight.len() >= limit {
            let oldest = self.inflight.pop_front().unwrap();
            let _ = self.g.device.poll(wgpu::PollType::Wait { submission_index: Some(oldest), timeout: None });
        }
        self.pending_wait_ms += t_wait.elapsed().as_secs_f32() * 1000.0;
    }

    pub fn render(&mut self, spp: u32, extra: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer)) {
        self.render_present(spp, |e, out, _| extra(e, out));
    }

    pub fn render_present(&mut self, spp: u32, extra: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer, Option<&wgpu::Buffer>)) {
        self.render_present_paced(spp, None, extra);
    }

    pub fn render_present_paced(
        &mut self,
        spp: u32,
        mut mid_present: Option<&mut dyn FnMut(&gpu::Gpu)>,
        extra: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer, Option<&wgpu::Buffer>),
    ) {
        self.render_with_inputs(spp, mid_present.take(), |encoder, frame| extra(encoder, frame.display, frame.interpolated));
    }

    /// 在同一次提交内借用场景缓冲；没有消费者时不复制、也不创建附加纹理。
    pub fn render_with_inputs(
        &mut self,
        spp: u32,
        mid_present: Option<&mut dyn FnMut(&gpu::Gpu)>,
        extra: impl FnOnce(&mut wgpu::CommandEncoder, SceneFrame<'_>),
    ) {
        self.render_frame(spp, mid_present, SensorHistory::Responsive, extra);
    }

    /// 在同一条帧管线上推进一帧，包含交互、整幅和分页传感器。
    pub fn render_sensor(
        &mut self,
        history: SensorHistory,
        extra: impl FnOnce(&mut wgpu::CommandEncoder, SceneFrame<'_>),
    ) {
        self.render_frame(1, None, history, extra);
    }

    fn render_frame(
        &mut self,
        spp: u32,
        mut mid_present: Option<&mut dyn FnMut(&gpu::Gpu)>,
        history: SensorHistory,
        extra: impl FnOnce(&mut wgpu::CommandEncoder, SceneFrame<'_>),
    ) {
        // A dynamic sky's bake that finished since the last frame (time of day).
        self.take_sky();
        // Runs of the light list retired since the last frame: their records say so, and the weights follow.
        self.weights_dirty |= self.flush_retired();
        // Settings a game or page requested since the last frame.
        if let Some(r) = self.rendering_control.as_ref().and_then(|c| c.take()) { self.set_rendering(r); }
        let (w, h) = (self.w, self.h);
        let (iw, ih) = self.internal_size();
        let size = ReconstructionSize { input: [iw, ih], output: [w, h], dynamic: self.dynamic_res };
        self.reset |= self.reconstructor.prepare(&self.g, &self.targets, size, self.view_mode != 0);
        self.frame_gen.prepare(
            &self.g,
            &self.targets,
            size,
            self.view_mode != 0,
            #[cfg(metalfx)]
            self.reconstructor.metalfx_scaler(),
        );
        let reconstruction = self.reconstructor.active;
        // The output composed from guides of its own (`builtin` where the traced grid is coarser than the output; not
        // in a view mode, which shows the traced grid's buffers): the camera's rays for every OUTPUT pixel each frame,
        // jittered (pathtrace.wgsl `guides`), the lighting on the traced grid at fixed places, and the output
        // composed from both and kept in a history of its own (live.wgsl `gcompose`, `gupscale`).
        let decoupled = reconstruction.composes_output() && (iw, ih) != (w, h) && self.view_mode == 0;
        if decoupled {
            self.ensure_guides(self.sc.up.kernel.features & gpu::F_MEDIA != 0);
        }
        self.ensure_first(iw as u64 * ih as u64);
        self.ensure_deferred(iw as u64 * ih as u64);
        let has_resampled = self.has_resampled_lights();
        self.ensure_light_reservoirs(iw as u64 * ih as u64, self.light_reuse && has_resampled, self.indirect_reuse && self.cache.is_some(), reconstruction.guides());
        if self.sc.up.translucent.is_some() {
            self.targets.translucent_low(&self.g);
        }
        let now = Instant::now();
        // Lockstep (benchmarks) renders at a fixed frame time, whatever the wall clock says.
        self.frame_dt = self.fixed_dt.unwrap_or_else(|| now.duration_since(self.last_frame).as_secs_f32());
        self.last_frame = now;
        let moved = self.cam != self.prev_cam;
        self.update_light_lod();
        // Scale-free, Galilean-invariant camera-cut detection: distinguish discontinuous camera edits / teleports /
        // lens switches from continuous high-speed translation, rotation, or smooth focal-length zoom across macro,
        // room, vehicle, and planetary scene scales. Use the simulation clock step (`self.time - self.prev_cam_time`)
        // when advancing so CPU/readback stalls never desynchronize predicted camera motion from game integration.
        let sim_dt = self.time - self.prev_cam_time;
        let dt_cam = if sim_dt > 1e-5 && sim_dt <= 0.25 { sim_dt } else { self.frame_dt }.clamp(1.0 / 240.0, 0.25);
        let dt_pred = if self.reset || self.prev_cam_dt <= 0.0 {
            0.0
        } else {
            dt_cam.clamp(0.25 * self.prev_cam_dt, 2.5 * self.prev_cam_dt)
        };
        let cut_dist = if self.sc.extent > 0.0 { 2.0_f32.min((0.5 * self.sc.extent).max(1e-3)) } else { 2.0 };
        let cam_delta = self.cam.pos - self.prev_cam.pos;
        let expected_delta = self.prev_cam_vel * dt_pred;
        let residual_limit = cut_dist.max(0.45 * expected_delta.length());
        let pos_cut = cam_delta.length() > cut_dist && (cam_delta - expected_delta).length() > residual_limit;
        let expected_fwd = (self.prev_cam.fwd + self.prev_cam_ang_vel * dt_pred)
            .try_normalize()
            .unwrap_or(self.prev_cam.fwd);
        let rot_cut = self.cam.fwd.dot(self.prev_cam.fwd) < 0.866 && self.cam.fwd.dot(expected_fwd) < 0.866;
        let log_zoom = (self.cam.tan_half_fov.max(1e-4) / self.prev_cam.tan_half_fov.max(1e-4)).ln();
        let expected_zoom = self.prev_cam_zoom_vel * dt_pred;
        let zoom_cut = log_zoom.abs() > 0.35 && (log_zoom - expected_zoom).abs() > 0.35;
        let cut = pos_cut || rot_cut || zoom_cut;
        // (Objects moved this frame: re-posed triangles or moved instances, e.g. a crowd's walkers.)
        let blur = self.blur.0 > 0.0 && (moved || self.pose_reposed || self.inst_moved) && !cut;
        // 必须在本帧提交实例、清除形变标记之前判定。灯光和逐像素响应遮罩还要在着色器中检查。
        let fixed_sensor = history == SensorHistory::Progressive
            && reconstruction.composes_output() && self.view_mode == 0 && !self.path_film
            && !self.dynamic_res && (iw, ih) == (w, h) && (self.reset || self.prev_isz == (iw, ih))
            && (self.reset || !moved) && sim_dt == 0.0 && !self.pose_reposed && !self.inst_moved
            && !self.sc.moving_instances && !gpu::Gpu::has_grid_sim(&self.sc.up)
            && self.sc.up.particles.is_none() && self.sc.up.gpu_particles.is_none()
            && self.sc.up.translucent.is_none() && !self.live_lighting() && !self.emitter_motion;
        // Camera motion is reprojected exactly (disocclusions are rejected per pixel), so history survives motion;
        // the cap only bounds smearing of view-dependent shading (glossy reflections).
        // Diffuse lighting reprojects exactly with the camera; view-dependent specular is handled per pixel (temporal pass).
        // The most frames a pixel's history holds: HISTORY_LIVE while the scene's lighting changes, HISTORY_FRAMES once
        // it has settled. Within it the length is each pixel's own (live.wgsl "The response of the histories": less
        // where it moves, cut by its change chart where its lighting changes, restarted where its surface is new). No edit cuts it: until 2026-11-12 a
        // lighting edit left every pixel 16 frames and a geometry edit 4, the whole frame for a change in one corner.
        let cap = if self.reset || cut { 1.0 } else if self.live_lighting() { HISTORY_LIVE } else { HISTORY_FRAMES };
        self.history_len = if self.reset || cut { 1.0 } else { (self.history_len + 1.0).min(cap) };
        let cam = self.cam;
        // At most two frames in flight: beyond that the CPU waits, so latency stays bounded when GPU-bound.
        // Wait for the oldest frame only (waiting for all work would leave the GPU idle while this frame records).
        self.wait_for_frame_slot();
        let waited = std::mem::take(&mut self.pending_wait_ms);
        let g = &self.g;
        // The loop guard's count, read back since an earlier frame.
        let mut guard_free = false;
        if let Some((read, state)) = &self.guard_read {
            if state.load(Ordering::Acquire) == 2 {
                let n = u32::from_le_bytes(read.slice(..).get_mapped_range().unwrap()[..4].try_into().expect("four bytes"));
                read.unmap();
                state.store(0, Ordering::Release);
                if self.guard_trips != Some(n) {
                    eprintln!("live: the loop guard has stopped {n} of the kernel's invocations: frames with wrong pixels (a traversal that does not end on this scene's data)");
                }
                self.guard_trips = Some(n);
            }
            guard_free = state.load(Ordering::Acquire) == 0;
        }
        // GPU time drives adaptive resolution / samples per frame: timestamps when available (no stall), else twice a
        // second a frame timed in isolation (idle GPU -> submit -> wait).
        if self.reset || self.view.exposure_settings.ae2[3] <= 0.5 {
            self.adapted_exposure = self.view.exposure;
        }
        let period = g.queue.get_timestamp_period();
        let timed = match &mut self.timer {
            Some(t) => {
                let (latest, latest_ae, slot) = t.harvest(period);
                if let Some((ms, frame, trace, fg)) = latest {
                    (self.gpu_ms, self.gpu_frame, self.gpu_trace_ms, self.gpu_fg_ms) = (ms, frame, trace, fg);
                }
                if let Some(ae) = latest_ae.filter(|_| !self.reset && self.view.exposure_settings.ae2[3] > 0.5) {
                    self.adapted_exposure = ae;
                }
                if !self.frame_gen.is_active() {
                    self.gpu_fg_ms = 0.0;
                }
                if let Some(k) = slot {
                    t.frames[k] = self.frame;
                    t.spps[k] = spp.max(1);
                }
                slot
            }
            None => None,
        };
        let measure = self.timer.is_none() && self.frame % 30 == 0;
        if measure {
            let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
        }
        if !self.pose_reposed && !self.pose_spans.is_empty() {
            let spans = std::mem::take(&mut self.pose_spans);
            self.keep_prev_spans(&spans);
        }
        self.pose_reposed = false;
        // Likewise the instances the last update moved: their previous-frame rows become the current ones.
        if !self.inst_moved && !self.inst_moving.is_empty() {
            let size = std::mem::size_of::<scene::GpuInstance>() as u64;
            for i in std::mem::take(&mut self.inst_moving) {
                let r = &mut self.sc.gpu_instances[i as usize];
                r.p = r.m;
                self.sc.up.heap.write(&self.g.queue, Table::Instances, i as u64 * size, bytemuck::bytes_of(r));
            }
        }
        self.inst_moved = false;
        // 光纬的视口和出图始终读取当前帧数据，不缓存旧场景内核，也不按特性选择管线。
        // 只有使用场景自定义着色器的其他 ThreeRT 宿主才走按需编译。
        if self.g.scene_independent().is_none() { self.choose_kernel(reconstruction.guides(), decoupled); }
        let g = &self.g;
        let kernel = match g.scene_independent() {
            Some(_) => &self.sc.up.kernel,
            None => self.kernel.as_ref().unwrap_or(&self.sc.up.kernel),
        };
        let t_submit = Instant::now();
        let pipeline = g.pipeline(kernel, true);
        let pass = |name: &'static str| g.kernel_pass(kernel, name);
        let guides = reconstruction.guides().then(|| pass("surface_guides"));
        // (No media pass while every medium is hidden: a pool of idle fireballs costs the frame nothing.)
        let media = kernel.features & gpu::F_MEDIA != 0 && self.sc.up.media_hidden.borrow().iter().any(|h| !h);
        let media_train = (media && self.cache.is_some()).then(|| pass("media_train"));
        let media_composite = media.then(|| pass("media_composite"));
        // The pixels a sample's trace leaves at the radiance cache (pathtrace.wgsl `finish`).
        let finish = self.targets.kernel.deferred.as_ref().filter(|_| self.cache.is_some()).map(|d| (pass("finish"), d));
        // The frame's camera rays, before its paths (pathtrace.wgsl `first_hit`).
        let first = pass("first_hit");
        // The output grid's guides (pathtrace.wgsl `guides`), where the output is composed from them.
        let out_guides = pass(if decoupled { "guides" } else { "first_hit" });
        // The lights and first-bounce diffuse indirect samples a camera hit resamples (`direct_temporal` -> `direct`,
        // `indirect_temporal` -> `indirect_spatial` on Native).
        let direct_temporal = g.is_native_tier().then(|| pass("direct_temporal"));
        let indirect_passes = g.is_native_tier().then(|| (pass("indirect_temporal"), pass("indirect_spatial")));
        let direct = pass("direct");
        // This frame's sub-pixel jitter (Halton 2, 3), every camera ray's: 8 phases at
        // full resolution, as many more as an output pixel has fewer traced ones (8 / scale^2: the upscaler needs each
        // output pixel visited), in the 12 bits a side the samples carry it in.
        let sample_frame=self.frame.wrapping_sub(self.film_epoch);
        let guide_jitter = {
            let quant = |v: f32| (v * 4095.0).round() / 4095.0;
            (quant(halton(sample_frame % 8 + 1, 2)), quant(halton(sample_frame % 8 + 1, 3)))
        };
        // (The traced samples stay at their pixels' centres where the output has guides of its own: a sample that
        // moves over its pixel changes surface at an edge and texel under a normal map, and its history starts
        // again each time. Measured 2026-12-04: with the frame's jitter kept, the output's composition gains the
        // same detail in motion and none of the steadiness at rest.)
        let jitter = if reconstruction.unjittered() || decoupled {
            (0.5, 0.5)
        } else {
            let phases = ((8.0 * (w as f32 / iw as f32) * (h as f32 / ih as f32)).round() as u32).clamp(8, 512);
            let quant = |v: f32| (v * 4095.0).round() / 4095.0;
            (quant(halton(sample_frame % phases + 1, 2)), quant(halton(sample_frame % phases + 1, 3)))
        };
        // The light tiles (pathtrace.wgsl "Light tiles"), in a scene whose local lights are resampled (gpu::F_LISTS):
        // the lists the last frame built, for this frame's paths (none after a reset: its reports were another
        // view's), and this frame's grid offset, a pixel of 8 x 8.
        let tiles_on = kernel.features & gpu::F_LISTS != 0;
        if self.reset || !tiles_on {
            self.light_tiles = None;
        }
        let tile_at = light_tile_offset(sample_frame);
        // Something moves (triangles re-transformed, instances' transforms): the kernel writes motion vectors.
        let moving = self.sc.moving_instances || gpu::Gpu::particle_meshes(&self.sc.up);
        // (Whether this frame's first sample ran the emitter weight passes with their timestamps.)
        let mut weighed = false;
        // (The trace's parts a profile timed this frame: a bit a stage of KERNEL_STAGES.)
        let mut staged = 0u32;
        let mut ran_lreuse = false;
        let mut ran_emitter_guide = false;
        let mut ran_ireuse = false;
        let prev_cu = self.prev_cam.uniform(self.aspect);
        for k in 0..spp.max(1) {
            let mut p = self.sc.base;
            // 取景和保存都从同一帧状态决定重建。不要挪用 motion.y：它会切换原始信号。
            p.execution = [kernel.features, kernel.approx, fixed_sensor as u32, 0];
            // A negative w carries camera-only gain. Zero and one retain the original ABI.
            if p.background[3] == 0.0 && self.background_ev != 0.0 {
                p.background[3] = -self.background_ev.exp2();
            }
            p.motion[1] = (self.path_film || reconstruction.raw_signal()) as u32 as f32;
            if let Some((row, at, size, cam)) = self.light_tiles {
                (p.ltile[0], p.ltile[1], p.ltile[2]) = (1, row, at);
                p.ltile2 = [size.0, size.1, 0, 0];
                p.lt_cam = cam;
            } else if !self.reset && self.prev_isz.0 > 0 {
                p.ltile2 = [self.prev_isz.0, self.prev_isz.1, 0, 0];
                p.lt_cam = [prev_cu.pos, prev_cu.fwd, prev_cu.right, prev_cu.up];
            }
            // lt_cam 的 right/up.w 不参与基向量运算，随上一帧相机携带实际像素内位置。
            p.lt_cam[2][3] = self.targets.reservoir_jitter[0];
            p.lt_cam[3][3] = self.targets.reservoir_jitter[1];
            // Software traversal's units as edits left them: the top tree's root and how many it holds (trace_units.wgsl).
            // (The output's pixels: where its guides start in the direct light's buffer, pathtrace.wgsl `guide_at`.)
            p.ltile2[2] = w * h;
            if let Some(u) = &self.sc.up.units {
                (p.motion[2], p.motion[3]) = (f32::from_bits(u.layout.top_first), f32::from_bits(u.count));
            }
            // The lights a camera hit resamples, in a pass of their own after the paths: where the scene has such
            // lights (emitters; more shadow-casting local lights than a camera hit sums exactly: pathtrace.wgsl
            // `local_lights`). The kernel's paths leave their surfaces for it when told so.
            let (local, casting) = (p.counts[0] - p.counts2[0], p.counts[0] - p.counts2[3]);
            let apart = self.direct_pass && (p.counts[1] > 0 || local.min(casting) as usize > gpu::RIS_EXACT);
            let resample_direct = g.is_native_tier()
                && apart
                && self.rays
                && k == 0
                && self.light_reuse
                && (kernel.approx & gpu::A_PATH_REG != 0);
            // 固定视角只复用本像素各概率层的可见性统计，不复用上次选中的灯面点。
            // 没有历史槽时仍可分层。直接光复用与可见性引导互斥，复用同一段显存。
            let fixed_emitters = fixed_sensor && p.counts[1] > 0;
            let multi_lreuse = resample_direct && !fixed_emitters && self.lreuse_cap >= iw * ih;
            let stratify = resample_direct && fixed_emitters && self.adaptive_direct && !self.sc.fixed_emitter_budget;
            let guide = stratify && self.lreuse_cap >= iw * ih;
            let previous_guide = guide && self.emitter_guide_ready && !self.reset && !cut;
            p.execution[3] = stratify as u32 | ((guide as u32) << 1) | ((previous_guide as u32) << 2);
            let multi_ireuse = g.is_native_tier()
                && self.rays
                && self.cache.is_some()
                && k == 0
                && self.indirect_reuse
                && p.counts[2].min(self.bounces) >= 2
                && (kernel.approx & gpu::A_PATH_REG != 0)
                && self.lreuse_cap >= iw * ih
                && self.targets.kernel.reservoirs.as_ref().is_some_and(|r| {
                    r.size >= (21 * self.lreuse_cap as u64) * 16
                });
            let jspec_active = !self.path_film && g.is_native_tier()
                && reconstruction.guides()
                && self.rays
                && k == 0
                && spp.max(1) == 1
                && (kernel.approx & gpu::A_PATH_REG != 0)
                && self.targets.kernel.reservoirs.as_ref().is_some_and(|r| {
                    r.size >= (9 * self.lreuse_cap as u64 + 2 * (iw as u64 * ih as u64)) * 16
                });
            let prev_valid = multi_lreuse
                && !self.reset
                && !cut
                && !self.lreuse_fresh
                && self.prev_isz.0 > 0
                && self.lreuse_cap >= self.prev_isz.0 * self.prev_isz.1;
            let just_lit_edited = !self.native_window_active() && self.lit_changed > 0 && self.lit_changed == self.frame.max(1);
            let ireuse_prev_valid = multi_ireuse
                && !self.reset
                && !cut
                && !just_lit_edited
                && !self.ireuse_fresh
                && self.prev_isz.0 > 0
                && self.lreuse_cap >= self.prev_isz.0 * self.prev_isz.1;
            p.ltile2[3] = if multi_lreuse || multi_ireuse || jspec_active {
                (self.lreuse_cap << 7)
                    | (multi_lreuse as u32)
                    | ((sample_frame & 1) << 1)
                    | ((prev_valid as u32) << 2)
                    | ((self.live_lighting() as u32) << 3)
                    | ((jspec_active as u32) << 4)
                    | ((multi_ireuse as u32) << 5)
                    | ((ireuse_prev_valid as u32) << 6)
            } else {
                0
            };
            p.jitter = [jitter.0, jitter.1, if self.rays { 0.0 } else { 1.0 }, apart as u32 as f32];
            if moving {
                p.motion[0] = 1.0;
            }
            if self.cache.is_some() {
                // Light-sampled particles (sparks: Particles emitterArea) move their light every frame: the cache and
                // the temporal pass keep the short history of a lighting edit while the scene has them.
                let lit = self.live_lighting();
                let (mode, samples, frames) = if self.adaptive_cache {
                    let settled = if self.lit_changed > 0 {
                        self.frame.wrapping_sub(self.lit_changed)
                    } else {
                        self.frame.wrapping_sub(self.cache_born)
                    };
                    let calm = ((settled.saturating_sub(20)) as f32 / 60.0).clamp(0.0, 1.0);
                    let lit_cap = if self.lit_changed > 0 && settled < 8 { 2.0 } else { CACHE_FRAMES_LIT };
                    let f_cap = if lit { lit_cap } else { 28.0 + calm * 44.0 };
                    (2.0, CACHE_SAMPLES_ADAPTIVE, f_cap)
                } else {
                    (1.0, CACHE_SAMPLES, if lit { CACHE_FRAMES_LIT } else { CACHE_FRAMES })
                };
                // 负历史上限表示只读快照；仍保留自适应查询及间接光复用。
                p.cache = [mode, samples, if self.film_cache_read_only { -frames } else { frames }, 0.0];
            }
            p.cache[3] = decoupled as u32 as f32;
            p.time[0] = shader_time(self.time);
            p.cam_pos = [cam.pos.x, cam.pos.y, cam.pos.z, cam.tan_half_fov];
            p.cam_fwd = [cam.fwd.x, cam.fwd.y, cam.fwd.z, self.aspect];
            p.cam_right = [cam.right.x, cam.right.y, cam.right.z, 0.0];
            p.cam_up = [cam.up.x, cam.up.y, cam.up.z, 1.0];
            if p.film_window[3] > 0 {
                p.cam_fwd[3] = p.film_window[2] as f32 / p.film_window[3] as f32;
                p.lt_cam[1][3] = p.cam_fwd[3];
            }
            p.size = [iw, ih, sample_frame.wrapping_mul(16).wrapping_add(k), crate::rng_seed() ^ if self.film_pilot { 0x9e3779b9 } else { 0 }];
            p.counts2[2] = if ih < h { h } else { 0 };
            p.misc[1] = if self.view.exposure_settings.ae2[3] > 0.5 { self.adapted_exposure } else { self.view.exposure };
            p.misc[3] = k as f32;
            p.counts[2] = p.counts[2].min(self.bounces);
            p.counts[3] = p.counts[3].min(2);
            p.procs[0] = ((multi_lreuse && self.adaptive_direct) as u32)
                | (((self.cache.is_some() && self.adaptive_finish) as u32) << 1)
                | (((self.rays && self.fast_bounce) as u32) << 2)
                | (((multi_ireuse && self.adaptive_indirect) as u32) << 3)
                | ((self.sample_interfaces as u32) << 4)
                | (u32::from(self.transmission_budget) << 8);
            let use_adaptive_guides = decoupled && k == 0 && self.adaptive_guides && self.rays && ih < h;
            if use_adaptive_guides {
                let gjx = ((guide_jitter.0.clamp(0.0, 1.0) * 4095.0).round() as u32) & 0xfff;
                let gjy = ((guide_jitter.1.clamp(0.0, 1.0) * 4095.0).round() as u32) & 0xfff;
                p.procs[3] = 1u32 | (gjx << 8) | (gjy << 20);
            } else {
                p.procs[3] = 0;
            }
            self.sc.up.place(&mut p);
            self.targets.kernel.place(&mut p);
            // (The guides' pass has the parameters first when un-adapted; when adaptive, it runs inside `live trace`
            // right after `paths` so it reuses `first_hits` and `direct_out` coherency without splitting submission.)
            let gp = (decoupled && k == 0 && !use_adaptive_guides).then(|| {
                let mut gp = p;
                gp.jitter = [guide_jitter.0, guide_jitter.1, p.jitter[2], 0.0];
                gp.size = [w, h, p.size[2], p.size[3]];
                gp.counts2[2] = 0;
                gp.ltile[0] = 0;
                gp.ltile2[3] = 0;
                gp.procs[0] &= 1 << 4; // 引导与积分使用相同的首段界面策略。
                gp.procs[3] = 0;
                self.sc.up.place(&mut gp);
                self.targets.kernel.place(&mut gp);
                gp
            });
            g.queue.write_buffer(&self.sc.up.params, 0, bytemuck::bytes_of(gp.as_ref().unwrap_or(&p)));
            let mut e = g.device.create_command_encoder(&Default::default());
            // Particles: placed for this frame's time and camera, then their BLASes built again (before the trace).
            // The grid programs (density grids changed on the GPU), before anything reads the grids.
            if k == 0 && gpu::Gpu::has_grid_sim(&self.sc.up) {
                let sources = std::mem::take(&mut self.grid_sources);
                g.run_grids(&self.sc.up, shader_time(self.time), self.frame_dt, &sources, &mut e, self.profile.as_ref().map(|p| (&p.grid.0, 0)));
                if let Some(p) = &self.profile {
                    e.resolve_query_set(&p.grid.0, 0..4, &p.grid.1, 0);
                    e.copy_buffer_to_buffer(&p.grid.1, 0, &p.grid.2, 0, 32);
                }
            }
            // Stateful GPU particles first (their emissions, the game's spawns): with stateless ones the pass below
            // rebuilds the systems' BLASes for both, else this one does.
            if let (Some(_), 0) = (&self.sc.up.gpu_particles, k) {
                let n = self.passes.pipes.len() as u32 + 2;
                let stateless = self.sc.up.particles.is_some();
                let (pass_ts, blas_ts) = match (&self.profile, &self.timer, timed, stateless) {
                    (Some(p), _, _, false) => (Some((&p.queries, n * 2)), Some((&p.queries, n * 2 + 2))),
                    (None, Some(t), Some(slot), false) => (Some((&t.queries, slot as u32 * TIMER_QUERIES + 6)), None),
                    _ => (None, None),
                };
                let spawns = std::mem::take(&mut self.particle_spawns);
                g.run_gpu_particles(&self.sc.up, cam.pos.to_array(), cam.fwd.to_array(), shader_time(self.time), self.frame_dt, &spawns, !stateless, &mut e, pass_ts, blas_ts);
            }
            if let (Some(_), 0) = (&self.sc.up.particles, k) {
                let b = &self.sc.base;
                let n = self.passes.pipes.len() as u32 + 2;
                let pass_ts = match (&self.profile, &self.timer, timed) {
                    (Some(p), _, _) => Some((&p.queries, n * 2)),
                    (None, Some(t), Some(slot)) => Some((&t.queries, slot as u32 * TIMER_QUERIES + 6)),
                    _ => None,
                };
                let blas_ts = self.profile.as_ref().map(|p| (&p.queries, n * 2 + 2));
                g.run_particles(&self.sc.up, cam.pos.to_array(), cam.fwd.to_array(), shader_time(self.time), self.frame_dt, b.time[2], b.time[1], &mut e, pass_ts, blas_ts);
            }
            // The particles' emitters in the light list, where the passes above placed them.
            if let (Some(f), 0) = (&self.sc.up.fills.particles, k) {
                g.fill_emitters(f, &mut e);
            }
            // The emitters' weights again, when something they are made of changed.
            if k == 0 && std::mem::take(&mut self.weights_dirty) && !self.sc.tables.emitter_tris.is_empty() {
                let (t, b) = (&self.sc.tables, &self.sc.base);
                let ts = match (&self.profile, &self.timer, timed) {
                    (None, Some(t), Some(slot)) => Some((&t.queries, slot as u32 * TIMER_QUERIES + 4)),
                    _ => None,
                };
                weighed = ts.is_some();
                g.weigh_emitters(&self.sc.up, &mut self.weights, t.emitter_tris.len() as u32, t.light_tree.as_ref(), t.stride as u32, b.light_lod, crate::EmitterCull::of(b), &mut e, ts);
            }
            // Profiled, the first sample's dispatches are a pass each, with a pair of stamps (KERNEL_STAGES).
            let stage = |i: usize| self.profile.as_ref().filter(|_| k == 0).map(|p| wgpu::ComputePassTimestampWrites { query_set: &p.kernel.0, beginning_of_pass_write_index: Some(i as u32 * 2), end_of_pass_write_index: Some(i as u32 * 2 + 1) });
            let split = self.profile.is_some() && k == 0;
            if gp.is_some() {
                {
                    // (The trace's time begins here: its stamps' first, the paths' pass below writing the second.)
                    let tw = match (&self.profile, &self.timer, timed) {
                        (Some(_), _, _) => stage(0),
                        (None, Some(t), Some(slot)) => Some(wgpu::ComputePassTimestampWrites { query_set: &t.queries, beginning_of_pass_write_index: Some(slot as u32 * TIMER_QUERIES), end_of_pass_write_index: None }),
                        _ => None,
                    };
                    staged |= split as u32;
                    let mut pass = kernel_compute_pass(&mut e, "live guides", tw, &self.sc.up.bg, &self.kernel_bg);
                    pass.set_pipeline(&out_guides);
                    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }
                g.queue.submit([e.finish()]);
                g.queue.write_buffer(&self.sc.up.params, 0, bytemuck::bytes_of(&p));
                e = g.device.create_command_encoder(&Default::default());
            }
            {
                let pace_split = !split && k == 0 && mid_present.is_some();
                let begin = |i: u32| gp.is_none().then_some(i);
                let tw = match (&self.profile, &self.timer, timed) {
                    (Some(_), _, _) => stage(1),
                    (None, Some(t), Some(slot)) if k == 0 => Some(wgpu::ComputePassTimestampWrites {
                        query_set: &t.queries,
                        beginning_of_pass_write_index: begin(slot as u32 * TIMER_QUERIES),
                        end_of_pass_write_index: (!pace_split).then_some(slot as u32 * TIMER_QUERIES + 1),
                    }),
                    _ => None,
                };
                if let Some((_, d)) = &finish {
                    e.clear_buffer(&d.buffer, d.offset, Some(4));
                }
                let (scene, targets) = (&self.sc.up.bg, &self.kernel_bg);
                let mut pass = kernel_compute_pass(&mut e, "live trace", tw, scene, targets);
                // (The frame's samples share its camera hits.)
                if k == 0 {
                    staged |= (split as u32) << 1;
                    pass.set_pipeline(&first);
                    pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                }
                if split {
                    drop(pass);
                    staged |= 1 << 2;
                    pass = kernel_compute_pass(&mut e, "paths", stage(2), scene, targets);
                }
                pass.set_pipeline(&pipeline);
                pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                if pace_split {
                    drop(pass);
                    g.queue.submit([e.finish()]);
                    if let Some(cb) = mid_present.take() {
                        cb(g);
                    }
                    e = g.device.create_command_encoder(&Default::default());
                    let tw_rest = match (&self.profile, &self.timer, timed) {
                        (None, Some(t), Some(slot)) => Some(wgpu::ComputePassTimestampWrites {
                            query_set: &t.queries,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(slot as u32 * TIMER_QUERIES + 1),
                        }),
                        _ => None,
                    };
                    pass = kernel_compute_pass(&mut e, "live trace rest", tw_rest, scene, targets);
                }
                if use_adaptive_guides {
                    if split {
                        drop(pass);
                        staged |= 1;
                        pass = kernel_compute_pass(&mut e, "live guides", stage(0), scene, targets);
                    }
                    pass.set_pipeline(&out_guides);
                    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }
                // (Rows over every traced pixel: the invocations past the records' count leave at once.)
                if let Some((f, _)) = &finish {
                    if split {
                        drop(pass);
                        staged |= 1 << 3;
                        pass = kernel_compute_pass(&mut e, "finish", stage(3), scene, targets);
                    }
                    pass.set_pipeline(f);
                    pass.dispatch_workgroups(gpu::DEFERRED_ROW / 64, (iw * ih).div_ceil(gpu::DEFERRED_ROW), 1);
                }
                if apart || multi_ireuse {
                    if apart {
                        if let (Some(dt), true) = (&direct_temporal, multi_lreuse) {
                            if split {
                                drop(pass);
                                staged |= 1 << 4;
                                pass = kernel_compute_pass(&mut e, "direct_t", stage(4), scene, targets);
                            }
                            pass.set_pipeline(dt);
                            pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                            ran_lreuse = true;
                        }
                        if split {
                            drop(pass);
                            staged |= 1 << 5;
                            pass = kernel_compute_pass(&mut e, "direct", stage(5), scene, targets);
                        }
                        pass.set_pipeline(&direct);
                        pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                        ran_emitter_guide |= guide;
                    }
                    if let (Some((it, isp)), true) = (&indirect_passes, multi_ireuse) {
                        if split {
                            drop(pass);
                            staged |= 1 << 6;
                            pass = kernel_compute_pass(&mut e, "indirect_t", stage(6), scene, targets);
                        }
                        pass.set_pipeline(it);
                        pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                        if split {
                            drop(pass);
                            staged |= 1 << 7;
                            pass = kernel_compute_pass(&mut e, "indirect_s", stage(7), scene, targets);
                        }
                        pass.set_pipeline(isp);
                        pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                        ran_ireuse = true;
                    }
                }
                // Participating media: their volume voxels trained after the trace (pathtrace.wgsl media_train), and
                // camera rays through media once the frame's samples are traced (media_composite). In the trace's pass
                // and timing; profiled, the frame's last sample's media passes are a pass of their own (`media`).
                let last = k + 1 == spp.max(1);
                if let (Some(p), true, true) = (&self.profile, last, media_composite.is_some()) {
                    drop(pass);
                    pass = kernel_compute_pass(&mut e, "media", Some(wgpu::ComputePassTimestampWrites { query_set: &p.grid.0, beginning_of_pass_write_index: Some(4), end_of_pass_write_index: Some(5) }), scene, targets);
                } else if split && ((guides.is_some() && last) || media_train.is_some()) {
                    drop(pass);
                    staged |= 1 << 8;
                    pass = kernel_compute_pass(&mut e, "trace rest", stage(8), scene, targets);
                }
                if let (Some(guides), true) = (&guides, last) {
                    pass.set_pipeline(guides);
                    pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                }
                if let (Some(mt), 0) = (&media_train, k) {
                    pass.set_pipeline(mt);
                    pass.dispatch_workgroups(MEDIA_TRAIN_POINTS.div_ceil(64), 1, 1);
                }
                if let (Some(mc), true) = (&media_composite, last) {
                    pass.set_pipeline(mc);
                    pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                }
            }
            if let (Some(p), true, true) = (&self.profile, k + 1 == spp.max(1), media_composite.is_some()) {
                e.resolve_query_set(&p.grid.0, 4..6, &p.grid.1, wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
                e.copy_buffer_to_buffer(&p.grid.1, wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT, &p.grid.2, 32, 16);
            }
            g.queue.submit([e.finish()]);
        }
        if let Some(cb) = mid_present.take() {
            cb(g);
        }
        let b = &self.bloom;
        // Motion blur's length over this frame's motion: the shutter is open `amount` of a frame; with a target
        // frame rate, of a frame at that rate (the blur is as long at any real rate: a frame twice as short moves
        // half as far and is blurred twice its motion). 0 while nothing moves (the pass then costs nothing).
        let dt = self.frame_dt.clamp(1.0 / 240.0, 0.25);
        // When 2x frame generation doubles the displayed cadence, halve the shutter integration interval so physical
        // shutter angle matches the displayed frame rate and the frame interpolator receives crisp edges.
        let fg_shutter_scale = if self.frame_gen.is_active() { 0.5 } else { 1.0 };
        let shutter = if !blur {
            0.0
        } else if self.blur.1 > 0.0 {
            (self.blur.0 / (self.blur.1 * dt)) * fg_shutter_scale
        } else {
            self.blur.0 * fg_shutter_scale
        };
        let mut film = self.sc.base.film_window;
        let aspect = if film[3] == 0 {
            film = [0, 0, w, h];
            self.aspect
        } else {
            film[2] as f32 / film[3] as f32
        };
        let lp = LiveParams {
            film,
            cur: cam.uniform(aspect),
            prev: self.prev_cam.uniform(aspect),
            size: [w, h, sample_frame, (self.reset || cut || reconstruction.history_free()) as u32],
            misc2: [1.0, SAMPLE_CEILING, shutter, spp.max(1) as f32],
            mode: [
                self.view_mode, self.reconstructor.white_units() as u32,
                self.live_lighting() as u32 | ((self.emitter_motion as u32) << 1),
                (self.path_film || reconstruction.raw_signal()) as u32,
            ],
            post: self.post,
            ae3: [self.view.exposure_settings.speed[0], self.view.exposure_settings.speed[1], self.frame_dt.clamp(1.0 / 240.0, 0.25), (self.reset || self.frame == 0 || exposure_snap()) as u32 as f32],
            isz: [iw, ih, self.prev_isz.0, self.prev_isz.1],
            dof: dof_params(self.view.dof.as_ref(), cam.tan_half_fov, w, h),
            jit: [jitter.0, jitter.1, guide_jitter.0, guide_jitter.1],
            state: [1 - sample_frame % 2, decoupled as u32, media as u32, (decoupled && self.prev_decoupled) as u32],
            lt: [tile_at.0, tile_at.1, fixed_sensor as u32, layout::light_tiles(iw)],
            lens: self.lens,
            lens2: self.lens2,
            lens3: self.lens3,
            strip: [0, 0, h, 0],
            ..LiveParams::optics(b, self.view.exposure, self.view.exposure_settings, cap, self.vignette)
        };
        g.queue.write_buffer(&self.targets.params, 0, bytemuck::bytes_of(&lp));
        // Custom WGSL post passes (`PostFunction`): prepared only when the scene binds active shaders in lit view.
        let post_fx_count = if self.view_mode == 0 && !self.post_shaders.is_empty() {
            if let Some(fx) = &mut self.post_fx {
                fx.ensure_targets(&g.device, &self.targets, (w, h));
                let auto_exp = self.view.exposure_settings.ae2[3] > 0.5;
                let base_time = shader_time(self.time);
                let rain = self.sc.base.time[1];
                let wetness = self.sc.base.time[2];
                fx.prepare(&g.queue, &self.post_shaders, (w, h), (iw, ih), sample_frame, auto_exp, b.on, base_time, dt, rain, wetness, self.view.exposure)
            } else {
                0
            }
        } else {
            0
        };
        // Translucent particles: drawn over the upscaled image right after `upscale` (in sb when depth of field / motion
        // blur follow, else fa: they have no motion vectors, so they are no part of the colour history; UE draws its
        // translucency after the upscaler the same way), then their volume voxels trained.
        // (Nothing to draw while every translucent particle system is hidden in place.)
        let tl = self.sc.up.translucent.as_ref().filter(|_| g.translucent_particles_live(&self.sc.up)).map(|t| {
            let pipes = g.translucent_pipelines(kernel, true);
            let target = if lp.misc2[2] > 0.0 || lp.dof[0] > 0.0 { &self.targets.buf("sb").buffer } else { &self.targets.buf("fa").buffer };
            // Below full resolution the particles are drawn per traced pixel, then laid over the output (`translucent_up`).
            let low = (iw, ih) != (w, h);
            let tp = gpu::TranslucentParams { size: [w, h, 0, 1], view: [iw, ih, gpu::VOLUME_TRAIN_CAP, low as u32], misc: [VOLUME_TRAIN_SHARE, 0.0, 0.0, 0.0] };
            g.queue.write_buffer(&t.params, 0, bytemuck::bytes_of(&tp));
            (pipes, g.translucent_bind_group(t, target, self.targets.translucent_low.as_ref().expect("made at the frame's start")), &t.count)
        });
        // The pass (train = false) or the volume training (train = true).
        let tl_dispatch = |pass: &mut wgpu::ComputePass, train: bool| {
            if let Some((pipes, tbg, _)) = &tl {
                pass.set_bind_group(0, &self.sc.up.bg, &[]);
                pass.set_bind_group(1, self.tl_kernel_bg.as_ref().unwrap(), &[]);
                pass.set_bind_group(2, tbg, &[]);
                if train {
                    pass.set_pipeline(&pipes.train);
                    pass.dispatch_workgroups(gpu::VOLUME_TRAIN_CAP / 64, 1, 1);
                } else if (iw, ih) != (w, h) {
                    pass.set_pipeline(&pipes.draw);
                    pass.dispatch_workgroups(iw.div_ceil(8), ih.div_ceil(8), 1);
                    pass.set_pipeline(&pipes.up);
                    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                } else {
                    pass.set_pipeline(&pipes.draw);
                    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                }
            }
        };
        let mut e = g.device.create_command_encoder(&Default::default());
        if let Some((_, _, count)) = &tl {
            e.clear_buffer(count, 0, None);
        }
        if let Some(c) = self.cache.as_ref().filter(|_| !self.film_cache_read_only) {
            let n = self.passes.pipes.len() as u32 + 1;
            let tw = self.profile.as_ref().map(|p| wgpu::ComputePassTimestampWrites { query_set: &p.queries, beginning_of_pass_write_index: Some(n * 2), end_of_pass_write_index: Some(n * 2 + 1) });
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cache resolve"), timestamp_writes: tw });
            pass.set_pipeline(&c.resolve);
            pass.set_bind_group(0, &self.sc.up.bg, &[]);
            pass.set_bind_group(1, &self.kernel_bg, &[]);
            pass.dispatch_workgroups((gpu::CACHE_SIZE / 256) as u32, 1, 1);
        }
        let mut before_post: Option<[wgpu::CommandBuffer; 2]> = None;
        let mut mapping: Vec<usize> = vec![];
        let use_provider = reconstruction.external();
        let window = self.native_window_active();
        let mut provider_failed = false;
        let mut reconstruct = |e: &mut wgpu::CommandEncoder| {
            match self.reconstructor.encode(g, e, size, cam, self.aspect, jitter, self.view.exposure, self.reset || cut) {
                Ok(buffers) => buffers,
                Err(_) => {
                    provider_failed = true;
                    // Start fresh rather than read a built-in history from before the switch. With reset, lock_carry
                    // does no work. (A joint denoiser's frame has no denoising: this one frame shows its raw signal.)
                    let at = (std::mem::offset_of!(LiveParams, size) + 3 * std::mem::size_of::<u32>()) as u64;
                    g.queue.write_buffer(&self.targets.params, at, bytemuck::bytes_of(&1u32));
                    let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("builtin reconstruction fallback"), ..Default::default() });
                    for (k, (name, grid, pipe)) in self.passes.pipes.iter().enumerate() {
                        if !matches!(*name, "track" | "judge" | "reject" | "upscale") { continue; }
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &self.targets.bgs[k], &[]);
                        let (gw, gh) = grid.size((w, h), (iw, ih), self.prev_isz);
                        pass.dispatch_workgroups(gw.div_ceil(8), gh.div_ceil(8), 1);
                    }
                    None
                }
            }
        };
        // Which passes this frame dispatches: each as it would run alone, then the native tier's fused passes in place of
        // their parts (layout::FUSED).
        // Never run metering, bloom or optics on a crop. Develop the assembled linear
        // version with DisplayProfile, using the same passes and global reduction grid.
        let base = |name: &str| !(window && layout::display_pass(name))
            && !reconstruction.skips(name) && (self.view_mode != 0 || !layout::VIEW_MODE_PASSES.contains(&name))
            && (tiles_on || name != layout::LIGHT_TILES_PASS) && decoupled_runs(decoupled, name);
        let fuse = self.fuse_passes && self.g.is_native_tier();
        let runs = |name: &str| layout::runs_fused(name, fuse, base);
        if let Some(p) = &self.profile {
            // One compute pass per stage, each timed.
            for (k, (name, grid, pipe)) in self.passes.pipes.iter().enumerate() {
                if *name == "post" && post_fx_count > 0 {
                    if let Some(fx) = &self.post_fx {
                        let mut fx_pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("post_fx"), timestamp_writes: None });
                        let odd = fx.dispatch(&mut fx_pass, post_fx_count, (w, h));
                        drop(fx_pass);
                        if odd {
                            let (fa, fb) = (self.targets.buf("fa"), self.targets.buf("fb"));
                            e.copy_buffer_to_buffer(&fb.buffer, fb.offset, &fa.buffer, fa.offset, (w * h) as u64 * 16);
                        }
                    }
                }
                let q = (k as u32 + 1) * 2;
                let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(name), timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: &p.queries, beginning_of_pass_write_index: Some(q), end_of_pass_write_index: (!(use_provider && *name == "upscale")).then_some(q + 1) }) });
                if runs(name) {
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &self.targets.bgs[k], &[]);
                    let (gw, gh) = grid.size((w, h), (iw, ih), self.prev_isz);
                    pass.dispatch_workgroups(gw.div_ceil(8), gh.div_ceil(8), 1);
                }
                drop(pass);
                if use_provider && *name == "upscale" {
                    before_post = reconstruct(&mut e);
                    drop(e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("reconstruction end"), timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: &p.queries, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(q + 1) }) }));
                }
                if *name == "upscale" && tl.is_some() {
                    for (j, train) in [(0u32, false), (1, true)] {
                        let q = (self.passes.pipes.len() as u32 + 4 + j) * 2;
                        let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(if train { "vtrain" } else { "translucent" }), timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: &p.queries, beginning_of_pass_write_index: Some(q), end_of_pass_write_index: Some(q + 1) }) });
                        tl_dispatch(&mut pass, train);
                    }
                }
            }
            let n = self.passes.pipes.len() as u32 + 2 + self.profile_extra();
            e.resolve_query_set(&p.queries, 0..n * 2, &p.resolve, 0);
            e.copy_buffer_to_buffer(&p.resolve, 0, &p.read, 0, p.read.size());
            e.resolve_query_set(&p.kernel.0, 0..KERNEL_STAGES.len() as u32 * 2, &p.kernel.1, 0);
            e.copy_buffer_to_buffer(&p.kernel.1, 0, &p.kernel.2, 0, p.kernel.2.size());
        } else {
            // A pass is timed by a pair of stamps of its own: with a provider, the passes before it (the second pair)
            // and those after it (the fifth).
            let pair = |k: u32| self.timer.as_ref().zip(timed).map(|(t, slot)| wgpu::ComputePassTimestampWrites { query_set: &t.queries, beginning_of_pass_write_index: Some(slot as u32 * TIMER_QUERIES + k), end_of_pass_write_index: Some(slot as u32 * TIMER_QUERIES + k + 1) });
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("live post"), timestamp_writes: pair(2) });
            for (k, (name, grid, pipe)) in self.passes.pipes.iter().enumerate() {
                if use_provider && *name == "upscale" {
                    drop(pass);
                    before_post = reconstruct(&mut e);
                    pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("post after reconstruction"), timestamp_writes: pair(8) });
                    tl_dispatch(&mut pass, false);
                    tl_dispatch(&mut pass, true);
                    continue;
                }
                if reconstruction.skips(name) || (self.view_mode == 0 && layout::VIEW_MODE_PASSES.contains(name)) || (!tiles_on && *name == layout::LIGHT_TILES_PASS) || (!decoupled && layout::DECOUPLED_PASSES.contains(name)) {
                    continue;
                }
                if *name == "post" && post_fx_count > 0 {
                    if let Some(fx) = &self.post_fx {
                        let odd = fx.dispatch(&mut pass, post_fx_count, (w, h));
                        if odd {
                            drop(pass);
                            let (fa, fb) = (self.targets.buf("fa"), self.targets.buf("fb"));
                            e.copy_buffer_to_buffer(&fb.buffer, fb.offset, &fa.buffer, fa.offset, (w * h) as u64 * 16);
                            pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("live post final"), timestamp_writes: None });
                        }
                    }
                }
                // (The decoupled picture's own stage has run by `upscale`'s turn: what follows the upscaler follows it.)
                if runs(name) {
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &self.targets.bgs[k], &[]);
                    let (gw, gh) = grid.size((w, h), (iw, ih), self.prev_isz);
                    pass.dispatch_workgroups(gw.div_ceil(8), gh.div_ceil(8), 1);
                }
                if *name == "upscale" {
                    tl_dispatch(&mut pass, false);
                    tl_dispatch(&mut pass, true);
                }
            }
            drop(pass);
            if let Some(t) = &self.timer {
                let ae_buf = self.targets.buf("ae_state");
                mapping = t.resolve_written(&mut e, &ae_buf);
            }
        }
        #[cfg(metalfx)]
        let mut used_fg = false;
        #[cfg(not(metalfx))]
        let used_fg = false;
        #[cfg(metalfx)]
        let before_present = if self.frame_gen.is_active() {
            let fg_ts = if self.profile.is_none() {
                self.timer.as_ref().zip(timed).map(|(t, slot)| wgpu::ComputePassTimestampWrites {
                    query_set: &t.queries,
                    beginning_of_pass_write_index: Some(slot as u32 * TIMER_QUERIES + 10),
                    end_of_pass_write_index: Some(slot as u32 * TIMER_QUERIES + 11),
                })
            } else {
                None
            };
            let out = self.frame_gen.encode(g, &mut e, size, cam, self.aspect, jitter, dt, self.reset || cut, fg_ts).ok().flatten();
            used_fg = out.is_some();
            out
        } else {
            None
        };
        #[cfg(not(metalfx))]
        let before_present: Option<[wgpu::CommandBuffer; 2]> = None;
        if let (Some((read, _)), Some(count), true) = (&self.guard_read, &self.targets.kernel.guard, guard_free) {
            e.copy_buffer_to_buffer(&count.buffer, count.offset, read, 0, 4);
        }
        let interp_buf = self.frame_gen.has_generated_frame().then(|| self.frame_gen.output_buffer()).flatten();
        extra(&mut e, SceneFrame {
            display: &self.targets.out, interpolated: interp_buf,
            film: (self.path_film && spp == 1 && (iw, ih) == (w, h)).then(|| (
                self.targets.accum.as_entire_binding(), self.targets.kernel.direct.binding(),
            )),
            radiance: self.targets.buf("fa").binding(), motion: self.targets.buf("sample_vel").binding(),
            auto_exposure: self.targets.buf("ae_state").binding(),
            exposure: self.view.exposure, automatic: self.view.exposure_settings.ae2[3] > 0.5,
            reconstruction_failed: provider_failed,
            size: [w,h], trace_size: [iw,ih], reset: self.reset || cut || provider_failed || self.frame == 0,
        });
        let done = g.queue.submit(before_post.into_iter().flatten().chain(before_present.into_iter().flatten()).chain([e.finish()]));
        if provider_failed { self.history_len = 1.0; }
        if let Some(c) = &self.rendering_control { c.publish(self.rendering_status()); }
        self.inflight.push_back(done);
        self.cpu_wait_ms = waited;
        if let (Some((read, state)), true) = (&self.guard_read, guard_free) {
            let state = state.clone();
            state.store(1, Ordering::Release);
            read.slice(..).map_async(wgpu::MapMode::Read, move |r| state.store(if r.is_ok() { 2 } else { 0 }, Ordering::Release));
        }
        let particles = self.sc.up.particles.is_some() || self.sc.up.gpu_particles.is_some();
        if let Some(t) = &mut self.timer {
            for k in mapping {
                let state = t.reads[k].1.clone();
                state.store(1, Ordering::Release);
                t.reads[k].0.slice(..).map_async(wgpu::MapMode::Read, move |r| state.store(if r.is_ok() { 2 } else { 0 }, Ordering::Release));
            }
            // This frame's stamps are written: resolved in the next frame (bits: the pairs that ran).
            if let Some(slot) = timed {
                t.ran[slot] = 0b11 | (weighed as u8) << 2 | (particles as u8) << 3 | (use_provider as u8) << 4 | (used_fg as u8) << 5;
                t.reads[slot].1.store(3, Ordering::Release);
            }
        }
        // Without timestamps: GPU time ~ submit -> completion (the queue is idle at submit when the frame fits the budget).
        if measure {
            let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
            (self.gpu_ms, self.gpu_frame) = (t_submit.elapsed().as_secs_f32() * 1000.0, self.frame);
        }
        let extra = self.profile_extra() as usize;
        if let Some(p) = &mut self.profile {
            let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
            p.read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
            let t: Vec<u64> = bytemuck::cast_slice::<u8, u64>(&p.read.slice(..).get_mapped_range().unwrap()).to_vec();
            p.read.unmap();
            let period = g.queue.get_timestamp_period() as f64 * 1e-6;
            // The particle, BLAS, translucency and volume training slots (the last four) are written only when the scene
            // has particles / translucent ones.
            let n = self.passes.pipes.len() + 2 + extra;
            for (k, s) in p.sums.iter_mut().enumerate().take(n).skip(1) {
                *s += t[k * 2 + 1].saturating_sub(t[k * 2]) as f64 * period;
            }
            // The trace: its stages' own times, and from the first one's begin to the last one's end.
            p.kernel.2.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
            let t: Vec<u64> = bytemuck::cast_slice::<u8, u64>(&p.kernel.2.slice(..).get_mapped_range().unwrap()).to_vec();
            p.kernel.2.unmap();
            let ran = (0..KERNEL_STAGES.len()).filter(|k| staged >> k & 1 != 0);
            for k in ran.clone() {
                p.kernel_sums[k] += t[k * 2 + 1].saturating_sub(t[k * 2]) as f64 * period;
            }
            if let (Some(begin), Some(end)) = (ran.clone().map(|k| t[k * 2]).min(), ran.map(|k| t[k * 2 + 1]).max()) {
                p.sums[0] += end.saturating_sub(begin) as f64 * period;
            }
            let (sim, media) = (gpu::Gpu::has_grid_sim(&self.sc.up), media_composite.is_some());
            if sim || media {
                p.grid.2.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
                let t: Vec<u64> = bytemuck::cast_slice::<u8, u64>(&p.grid.2.slice(..).get_mapped_range().unwrap()).to_vec();
                p.grid.2.unmap();
                if sim {
                    p.grid_sum += (t[1].saturating_sub(t[0]) + t[3].saturating_sub(t[2])) as f64 * period;
                }
                if media {
                    p.media_sum += t[5].saturating_sub(t[4]) as f64 * period;
                }
            }
            p.frames += 1;
            if p.frames == 120 {
                let names: Vec<&str> = std::iter::once("trace").chain(self.passes.pipes.iter().map(|(n, ..)| *n)).chain(["cache", "particles", "blas", "translucent", "vtrain"]).collect();
                let mut rows: Vec<String> = names.iter().zip(&p.sums).map(|(n, s)| format!("{n} {:.2}", s / p.frames as f64)).collect();
                // (The trace's parts after it; they are within its time, not beside it.)
                rows.splice(1..1, KERNEL_STAGES.iter().zip(&p.kernel_sums).map(|(n, s)| format!("trace.{n} {:.2}", s / p.frames as f64)));
                p.kernel_sums = [0.0; KERNEL_STAGES.len()];
                rows.push(format!("gridsim {:.2}", p.grid_sum / p.frames as f64));
                rows.push(format!("media {:.2}", p.media_sum / p.frames as f64));
                rows.retain(|r| !r.ends_with(" 0.00"));
                eprintln!("profile ms/frame: total {:.2} | {}", (p.sums.iter().sum::<f64>() + p.grid_sum + p.media_sum) / p.frames as f64, rows.join(", "));
                (p.grid_sum, p.media_sum) = (0.0, 0.0);
                p.sums.iter_mut().for_each(|s| *s = 0.0);
                p.frames = 0;
            }
        }
        self.prev_cam_vel = if self.reset { glam::Vec3::ZERO } else { (cam.pos - self.prev_cam.pos) / dt_cam };
        self.prev_cam_ang_vel = if self.reset { glam::Vec3::ZERO } else { (cam.fwd - self.prev_cam.fwd) / dt_cam };
        self.prev_cam_zoom_vel = if self.reset {
            0.0
        } else {
            (cam.tan_half_fov.max(1e-4) / self.prev_cam.tan_half_fov.max(1e-4)).ln() / dt_cam
        };
        self.prev_cam_dt = dt_cam;
        self.prev_cam_time = self.time;
        self.prev_cam = cam;
        self.shown_spp = spp.max(1);
        self.prev_isz = (iw, ih);
        self.targets.reservoir_jitter = [jitter.0, jitter.1];
        self.prev_decoupled = decoupled;
        self.lreuse_fresh = !ran_lreuse;
        self.emitter_guide_ready = ran_emitter_guide;
        self.emitter_motion = false;
        self.ireuse_fresh = !ran_ireuse;
        let cu = cam.uniform(self.aspect);
        self.light_tiles = tiles_on.then_some((layout::light_tiles(iw), tile_at.0 | tile_at.1 << 16, (iw, ih), [cu.pos, cu.fwd, cu.right, cu.up]));
        self.reset = false;
        self.frame = self.frame.wrapping_add(1);
    }

}
