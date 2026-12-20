//! Paging is a schedule for the native graph, not a separate integrator. A page
//! reads ONLY the previous complete epoch. Every history value and linear pixel
//! has exactly one writer; a later page cannot consume the partially written epoch.
use super::*;
use anyhow::{ensure, Context};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;

mod stats;
use stats::{ms, Stats};

/// Bound temporal influence by exchanging actual history, not by resetting every N frames.
/// A-trous: 2*(1+2+4+8+16) = 62; the final judge/rejection/bilinear and
/// spatial reservoirs fit in the remaining 18 pixels. Per earlier frame allow
/// an offset 8x8 light list, spatial reuse (5), and reprojection taps. These
/// bounds require static projection, native 1:1 reconstruction and no DOF.
pub const NATIVE_EPOCH_FRAMES: u32 = 16;
const SPATIAL: u32 = 80;
const TEMPORAL: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    at: [u32; 2],
    size: [u32; 2],
}

#[derive(Clone, Copy, Debug)]
struct NativeWindow {
    full: [u32; 2],
    center: Rect,
    work: Rect,
}

impl NativeWindow {
    fn new(full: [u32; 2], edge: u32, index: u32, frames: u32) -> Self {
        let cols = full[0].div_ceil(edge);
        let at = [index % cols * edge, index / cols * edge];
        let size = std::array::from_fn(|i| edge.min(full[i] - at[i]));
        let halo = SPATIAL + TEMPORAL * frames;
        // Keep the same working allocation for odd edges and short final pages.
        // Both the furthest valid origin and every other origin must preserve
        // the 8x8 lattice. Never extend beyond the physical sensor.
        let work_size = full.map(|n| {
            let slack = n.saturating_sub(edge.saturating_add(halo * 2 + 7));
            n - (slack & !7)
        });
        let origin =
            std::array::from_fn(|i| (at[i].saturating_sub(halo) & !7).min(full[i] - work_size[i]));
        Self {
            full,
            center: Rect { at, size },
            work: Rect {
                at: origin,
                size: work_size,
            },
        }
    }

    // An offset grid cell is owned by the center containing its first physical
    // pixel. At a read boundary include even a partial cell on either side.
    fn region(&self, lists: bool, done: u32, save: bool) -> Region {
        let roi = if save { self.center } else { self.work };
        if !lists {
            return Region {
                rect: roi,
                local: self.work.at,
                pitch: self.work.size[0],
                stride: self.full[0],
            };
        }
        let (dx, dy) = frame::light_tile_offset(done - 1);
        let shift = [dx, dy];
        let local = self.work.at.map(|v| v / 8);
        let at = std::array::from_fn(|i| {
            if !save {
                local[i]
            } else if roi.at[i] == 0 {
                0
            } else {
                (roi.at[i] + shift[i]).div_ceil(8)
            }
        });
        let size =
            std::array::from_fn(|i| (roi.at[i] + roi.size[i] + shift[i]).div_ceil(8) - at[i]);
        Region {
            rect: Rect { at, size },
            local,
            pitch: layout::light_tiles(self.work.size[0]),
            stride: layout::light_tiles(self.full[0]),
        }
    }
}

struct Region {
    rect: Rect,
    local: [u32; 2],
    pitch: u32,
    stride: u32,
}

/// Only history *inputs* to the next logical frame. No scratch, dead ping-pong
/// bank, displaced proposal or intermediate filtered image is persisted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reuse {
    direct: bool,
    indirect: bool,
    lists: bool,
}

#[derive(Clone, Copy)]
enum Layer {
    Screen(&'static str, u64),
    Reservoir(u64),
    Lists,
    Linear,
}

impl Layer {
    fn bytes(self) -> u64 {
        match self {
            Self::Screen(_, b) => b,
            Self::Reservoir(_) => 48,
            Self::Lists => 64 * 16,
            Self::Linear => 16,
        }
    }

    fn source(self, c: &LiveCore, done: u32) -> Result<(&gpu::Buf, u64)> {
        let n = u64::from(c.w) * u64::from(c.h);
        let (buf, base) = match self {
            Self::Screen(name, bytes) => (c.targets.buf(name), u64::from(done & 1) * n * bytes),
            Self::Reservoir(first) => {
                let pool = c
                    .targets
                    .kernel
                    .reservoirs
                    .as_ref()
                    .context("native reservoirs unavailable")?;
                ensure!(
                    u64::from(c.lreuse_cap) >= n,
                    "insufficient native reservoir capacity"
                );
                (
                    pool,
                    (first + u64::from((done - 1) & 1) * 3) * u64::from(c.lreuse_cap) * 16,
                )
            }
            Self::Lists => (&c.targets.kernel.lists, 0),
            Self::Linear => (c.targets.buf("fa"), 0),
        };
        Ok((buf, base))
    }
}

impl Reuse {
    fn layers(self) -> impl Iterator<Item = Layer> {
        use Layer::*;
        [
            Screen("diffuse_hist", 16),
            Screen("color_hist", 16),
            Screen("gbuffer", 8),
            Screen("spec_hist", 16),
            Screen("diffuse_mom", 16),
            Screen("diffuse_fast", 8),
            Screen("up_state", 16),
        ]
        .into_iter()
        .chain(self.direct.then_some(Reservoir(0)))
        .chain(self.indirect.then_some(Reservoir(11)))
        .chain(self.lists.then_some(Lists))
    }
}

struct Transfer<'a> {
    core: &'a LiveCore,
    window: NativeWindow,
    done: u32,
    stats: &'a mut Stats,
}

impl Transfer<'_> {
    // One packed file plane at a time. Address in u64 even for 32-bit shader
    // indices: the 20K history is larger than 4 GiB even without reservoirs.
    fn copy(
        &mut self,
        file: &mut File,
        layers: impl Iterator<Item = Layer>,
        save: bool,
    ) -> Result<()> {
        let g = &self.core.g;
        let mut plane = 0u64;
        let mut staging: Option<wgpu::Buffer> = None;
        let mut upload = Vec::new();
        for layer in layers {
            let bpp = layer.bytes();
            let lists = matches!(layer, Layer::Lists);
            let r = self.window.region(lists, self.done, save);
            let [x, y] = r.rect.at;
            let [w, h] = r.rect.size;
            let (src, bank) = layer.source(self.core, self.done)?;
            let pitch = u64::from(r.pitch) * bpp;
            let row = u64::from(w) * bpp;
            let start = bank + u64::from(y - r.local[1]) * pitch + u64::from(x - r.local[0]) * bpp;
            let end = start + u64::from(h.saturating_sub(1)) * pitch + row;
            let disk =
                |i: u32| plane + (u64::from(y + i) * u64::from(r.stride) + u64::from(x)) * bpp;
            if w != 0 && h != 0 {
                ensure!(
                    end <= src.size,
                    "native history layer exceeds GPU buffer ({end} > {})",
                    src.size
                );
                let offset = src.offset + start;
                if save {
                    // Copy complete working rows in one command and crop while mapped.
                    // This avoids a command per scanline on both graphics backends.
                    let len = end - start;
                    if staging.as_ref().is_none_or(|b| b.size() < len) {
                        staging = Some(g.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("native history readback"),
                            size: len,
                            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                            mapped_at_creation: false,
                        }));
                    }
                    let read = staging.as_ref().unwrap();
                    let mut e = g.device.create_command_encoder(&Default::default());
                    e.copy_buffer_to_buffer(&src.buffer, offset, read, 0, len);
                    g.queue.submit([e.finish()]);
                    self.stats.map_count += 1;
                    self.stats.copy_bytes += len;
                    let wait = Instant::now();
                    display::read_mapped(&g.device, read, len, |bytes| {
                        self.stats.map_wait_ms += ms(wait);
                        let io = Instant::now();
                        for i in 0..h {
                            let pos = (u64::from(i) * pitch) as usize;
                            file.seek(SeekFrom::Start(disk(i)))?;
                            file.write_all(&bytes[pos..pos + row as usize])?;
                        }
                        self.stats.write_ms += ms(io);
                        self.stats.writes += u64::from(h);
                        if matches!(layer, Layer::Linear) {
                            self.stats.linear_bytes += row * u64::from(h);
                        } else {
                            self.stats.history_bytes += row * u64::from(h);
                        }
                        Ok(())
                    })?;
                } else {
                    // A read covers the complete working area, including the halo.
                    // The only padding is an unused last light-list column.
                    upload.resize((end - start) as usize, 0);
                    let io = Instant::now();
                    for i in 0..h {
                        let pos = (u64::from(i) * pitch) as usize;
                        file.seek(SeekFrom::Start(disk(i)))?;
                        file.read_exact(&mut upload[pos..pos + row as usize])?;
                    }
                    self.stats.read_ms += ms(io);
                    self.stats.reads += u64::from(h);
                    self.stats.read_bytes += row * u64::from(h);
                    self.stats.upload_bytes += end - start;
                    g.queue.write_buffer(&src.buffer, offset, &upload);
                }
            }
            let rows = if lists {
                layout::light_tiles(self.window.full[1])
            } else {
                self.window.full[1]
            };
            plane += u64::from(rows) * u64::from(r.stride) * bpp;
        }
        Ok(())
    }
}

/// A sealed epoch may be used as input, but never as its own output.
pub struct NativeHistory {
    file: File,
    full: [u32; 2],
    frames: u32,
    reuse: Reuse,
    jitter: [f32; 2],
    camera: Camera,
    time: f32,
}

/// Work on a static camera. `linear` and `swap` must be distinct, empty, seekable
/// files owned by the caller. Omit `swap` only when there will be no next epoch.
/// For cancellation or failure discard this object and call `end_film_window`.
pub struct NativeEpoch {
    full: [u32; 2],
    edge: u32,
    reverse: bool,
    pages: u32,
    completed: u32,
    samples: u32,
    cursor: u32,
    start: u32,
    previous: Option<NativeHistory>,
    swap: Option<File>,
    linear: File,
    reuse: Option<Reuse>,
    jitter: Option<[f32; 2]>,
    camera: Camera,
    time: f32,
    stats: Stats,
}

impl LiveCore {
    /// Reject unsupported dependencies up front; never switch denoiser, exposure
    /// mode or transport to fit into a smaller work allocation.
    pub fn validate_native_film(&self) -> Result<()> {
        ensure!(
            !self.g.merged && self.g.is_native_tier(),
            "分页需要原生独立缓冲区及可保留的世界缓存"
        );
        ensure!(
            !self.dynamic_res && self.render_scale == 1.0,
            "分页需要固定原生 1:1 分辨率"
        );
        ensure!(
            !self.path_film && self.view_mode == 0 && self.rays,
            "诊断模式不提供原生分页成片"
        );
        ensure!(
            matches!(
                self.reconstruction(),
                Method::Builtin | Method::BuiltinUpscaler
            ) && self.reconstruction_status().fallback.is_none(),
            "当前重建插件没有可交换的分页历史"
        );
        ensure!(
            self.display_profile().supports_replay() && self.post_shaders.is_empty(),
            "当前后期没有全幅显影实现"
        );
        ensure!(
            self.display_profile().fixed_exposure().is_some(),
            "分页尚不支持自动测光历史"
        );
        ensure!(
            dof_params(
                self.view.dof.as_ref(),
                self.cam.tan_half_fov,
                self.w,
                self.h
            )[0] == 0.0,
            "分页尚不支持景深卷积"
        );
        let up = &self.sc.up;
        ensure!(
            !gpu::Gpu::has_grid_sim(up)
                && up.translucent.is_none()
                && up.particles.is_none()
                && up.gpu_particles.is_none(),
            "分页不能冻结当前粒子或网格模拟"
        );
        ensure!(
            !self.pose_reposed
                && !self.inst_moved
                && !self.emitter_motion
                && !self.sc.moving_instances,
            "分页需要静止场景"
        );
        Ok(())
    }

    fn load_native_page(
        &mut self,
        window: NativeWindow,
        previous: Option<&mut NativeHistory>,
        stats: &mut Stats,
    ) -> Result<()> {
        let [w, h] = window.work.size;
        let [x, y] = window.work.at;
        let [fw, fh] = window.full;
        let n = u64::from(w) * u64::from(h);
        self.resize(w, h)?;
        self.aspect = fw as f32 / fh as f32;
        self.sc.base.film_window = [x, y, fw, fh];
        self.film_epoch = self
            .frame
            .wrapping_sub(previous.as_ref().map_or(0, |p| p.frames));
        self.reset_history();
        self.prev_cam = self.cam;
        self.prev_decoupled = false;
        self.prev_isz = (0, 0);
        self.light_tiles = None;
        // Rebinding and preparing must precede restoring the histories: either
        // may invalidate a previous resolution or replace a buffer.
        let size = ReconstructionSize {
            input: [w, h],
            output: [w, h],
            dynamic: false,
        };
        self.reconstructor
            .prepare(&self.g, &self.targets, size, false);
        self.validate_native_film()?;
        self.ensure_first(n);
        self.ensure_deferred(n);
        let direct = self.light_reuse && self.has_resampled_lights();
        let indirect = self.indirect_reuse && self.cache.is_some();
        self.ensure_light_reservoirs(n, direct, indirect, self.reconstructor.active.guides());
        ensure!(
            !(direct || indirect) || u64::from(self.lreuse_cap) >= n,
            "工作窗超过储备池容量，不能静默禁用复用"
        );
        if let Some(p) = previous {
            Transfer {
                core: self,
                window,
                done: p.frames,
                stats,
            }
            .copy(&mut p.file, p.reuse.layers(), false)?;
            self.lreuse_fresh = !p.reuse.direct;
            self.ireuse_fresh = !p.reuse.indirect;
            if p.reuse.lists {
                let (dx, dy) = frame::light_tile_offset(p.frames - 1);
                let cu = self.cam.uniform(self.aspect);
                self.light_tiles = Some((
                    layout::light_tiles(w),
                    dx | dy << 16,
                    (w, h),
                    [cu.pos, cu.fwd, cu.right, cu.up],
                ));
            }
            self.reset = false;
            self.prev_isz = (w, h);
            self.targets.reservoir_jitter = p.jitter;
            self.history_len = (p.frames as f32).min(HISTORY_FRAMES);
        }
        Ok(())
    }
}

impl NativeEpoch {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        core: &LiveCore,
        full: [u32; 2],
        edge: u32,
        samples: u32,
        reverse: bool,
        previous: Option<NativeHistory>,
        linear: File,
        swap: Option<File>,
    ) -> Result<Self> {
        core.validate_native_film()?;
        ensure!(
            full.into_iter().all(|s| s > 0 && s <= (1 << 24))
                && full[0].checked_mul(full[1]).is_some(),
            "invalid full film size"
        );
        ensure!(
            edge > 0 && (1..=NATIVE_EPOCH_FRAMES).contains(&samples),
            "invalid native epoch size"
        );
        ensure!(
            !core.film_pilot && (!core.has_film_cache() || core.film_cache_read_only),
            "先导阶段尚未完成，不能分块修改同一世界缓存"
        );
        if let Some(p) = &previous {
            ensure!(
                full == p.full && core.cam == p.camera && core.time == p.time,
                "上一段历史的机位、时间或画幅不兼容"
            );
        }
        let start = previous.as_ref().map_or(0, |p| p.frames);
        ensure!(
            start.checked_add(samples).is_some(),
            "native sample sequence overflow"
        );
        let pages = full[0].div_ceil(edge) * full[1].div_ceil(edge);
        Ok(Self {
            full,
            edge,
            reverse,
            pages,
            completed: 0,
            samples,
            cursor: 0,
            start,
            previous,
            swap,
            linear,
            reuse: None,
            jitter: None,
            camera: core.cam,
            time: core.time,
            stats: Stats::new(pages, core.frame),
        })
    }

    pub fn progress(&self) -> (u64, u64) {
        (
            u64::from(self.completed) * u64::from(self.samples) + u64::from(self.cursor),
            u64::from(self.pages) * u64::from(self.samples),
        )
    }

    /// One native submission, so the host can service cancellation between frames.
    /// `true` means every center is committed, not just the currently visible page.
    pub fn step(&mut self, core: &mut LiveCore) -> Result<bool> {
        ensure!(
            self.completed < self.pages && self.cursor < self.samples,
            "native epoch already sealed or interrupted"
        );
        ensure!(
            self.camera == core.cam && self.time == core.time,
            "分页期间机位或场景时间发生变化"
        );
        let page = if self.reverse {
            self.pages - 1 - self.completed
        } else {
            self.completed
        };
        let window = NativeWindow::new(self.full, self.edge, page, self.samples);
        if self.cursor == 0 {
            self.stats.window(window, self.samples);
            let load = Instant::now();
            core.load_native_page(window, self.previous.as_mut(), &mut self.stats)?;
            self.stats.load_ms += ms(load);
        }
        let logical = self.start + self.cursor;
        ensure!(
            core.frame.wrapping_sub(core.film_epoch) == logical,
            "native submission interleaved with another frame"
        );
        let submit = Instant::now();
        let mut valid = false;
        core.render_sensor(SensorHistory::Progressive, |_, frame| {
            valid = !frame.reconstruction_failed
                && frame.size == window.work.size
                && frame.trace_size == frame.size
                && frame.reset == (logical == 0);
        });
        self.stats.submit_ms += ms(submit);
        self.stats.sample(core);
        ensure!(valid, "原生成片重建失败、历史中断或分辨率改变");
        self.cursor += 1;
        if self.cursor < self.samples {
            return Ok(false);
        }
        // 所有工作窗的末帧必须使用同一全幅抖动，不能从提交次数猜上一帧相位。
        let jitter = core.targets.reservoir_jitter;
        ensure!(
            *self.jitter.get_or_insert(jitter) == jitter,
            "工作窗采样相位不一致"
        );
        let reuse = Reuse {
            direct: !core.lreuse_fresh,
            indirect: !core.ireuse_fresh,
            lists: core.light_tiles.is_some(),
        };
        ensure!(
            *self.reuse.get_or_insert(reuse) == reuse
                && self.previous.as_ref().is_none_or(|p| p.reuse == reuse),
            "分页期间光照复用能力发生变化"
        );
        let save = Instant::now();
        let mut t = Transfer {
            stats: &mut self.stats,
            core,
            window,
            done: self.start + self.samples,
        };
        t.copy(&mut self.linear, std::iter::once(Layer::Linear), true)?;
        if let Some(f) = &mut self.swap {
            t.copy(f, reuse.layers(), true)?;
        }
        self.stats.save_ms += ms(save);
        self.completed += 1;
        self.cursor = 0;
        Ok(self.completed == self.pages)
    }

    /// Consume the builder. Only an entirely rendered epoch can become a version.
    pub fn seal(self) -> Result<(File, Option<NativeHistory>)> {
        ensure!(self.completed == self.pages, "不能发布未完成的全幅");
        let reuse = self.reuse.context("empty native epoch")?;
        let jitter = self.jitter.context("missing native sample position")?;
        if self.stats.enabled {
            eprintln!(
                "native_epoch start={} frames={} {}",
                self.start,
                self.samples,
                serde_json::to_string(&self.stats)?
            );
        }
        let history = self.swap.map(|file| NativeHistory {
            file,
            full: self.full,
            frames: self.start + self.samples,
            reuse,
            jitter,
            camera: self.camera,
            time: self.time,
        });
        Ok((self.linear, history))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centers_and_shifted_lists_have_one_owner() {
        for (full, edge) in [
            ([1u32, 1u32], 5),
            ([513, 319], 123),
            ([1702, 785], 701),
            ([20480, 11520], 1023),
        ] {
            let pages = full[0].div_ceil(edge) * full[1].div_ceil(edge);
            for done in 1..=64 {
                let (dx, dy) = frame::light_tile_offset(done - 1);
                let mut rows = [0, 0];
                for index in 0..pages {
                    let win = NativeWindow::new(full, edge, index, 3);
                    let r = win.region(true, done, true);
                    let read = win.region(true, done, false);
                    for i in 0..2 {
                        assert_eq!(win.work.at[i] % 8, 0);
                        assert!(win.work.at[i] <= win.center.at[i].saturating_sub(128));
                        let end = win.work.at[i] + win.work.size[i];
                        let target = win.center.at[i] + win.center.size[i];
                        assert!(end >= full[i].min(target + 128) && end <= full[i]);
                        assert!(r.rect.at[i] >= read.rect.at[i]);
                        assert!(
                            r.rect.at[i] + r.rect.size[i] <= read.rect.at[i] + read.rect.size[i]
                        );
                        if win.center.at[1 - i] == 0 {
                            assert_eq!(r.rect.at[i], rows[i]);
                            rows[i] += r.rect.size[i];
                        }
                    }
                }
                assert_eq!(
                    rows,
                    [(full[0] + dx).div_ceil(8), (full[1] + dy).div_ceil(8)]
                );
            }
        }
    }

    // Temporary anonymous storage, no fixture data or Cargo feature required.
    fn scratch() -> Result<File> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let path = std::env::temp_dir().join(format!(
            "threert-epoch-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut options = File::options();
        options.create_new(true).read(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.custom_flags(0x0400_0000); // FILE_FLAG_DELETE_ON_CLOSE
        }
        let f = options
            .open(&path)
            .with_context(|| format!("history scratch {}", path.display()))?;
        #[cfg(not(windows))]
        std::fs::remove_file(path)?;
        Ok(f)
    }

    #[test]
    #[ignore = "requires a native GPU and storage for real temporal histories"]
    fn native_epoch_matches_locked_full_frame() -> Result<()> {
        compare_locked([851, 509], 0, [255, 247, 261], [3, 2])
    }

    #[test]
    #[ignore = "requires a native GPU and storage for real temporal histories"]
    fn native_epoch_matches_2k_with_shifted_light_lists() -> Result<()> {
        compare_locked([2048, 1152], 14, [704, 679, 731], [3, 2])
    }

    #[test]
    #[ignore = "requires a native GPU and storage for real temporal histories"]
    fn native_epoch_retains_more_than_sixteen_frames() -> Result<()> {
        compare_locked([849, 413], 14, [317, 289, 271], [16, 5])
    }

    fn compare_locked(full: [u32; 2], lights: u32, edges: [u32; 3], split: [u32; 2]) -> Result<()> {
        let total = split[0] + split[1];
        let mut core = super::super::display::tests::fixture_lit(
            397,
            237,
            serde_json::json!({"mode":"manual", "ev100":0}),
            lights,
        )
        .context("create native fixture")?;
        core.set_scale(1.0);
        if core.has_film_cache() {
            core.begin_film_pilot(full)?;
            for _ in 0..8 {
                core.render(1, |_, _| {});
            }
            core.freeze_film_cache()?;
        }
        // 真正的整窗路径：不设置工作窗，不调用分块调度器，也不跳过后期。
        // 唯一固定的是训练好的世界缓存与起始采样相位。
        core.resize(full[0], full[1])?;
        core.film_epoch = core.frame;
        core.reset_history();
        assert!(!core.native_window_active());
        for _ in 0..total {
            core.render_sensor(SensorHistory::Progressive, |_, _| {});
        }
        let reference = core.read_hdr()?;
        ensure!(reference.iter().any(|&v| v > 1.0), "empty or clipped HDR");
        let display = core.read_bgra()?;
        let exposure = core.display_exposure()?;
        let profile = core.display_profile().clone();
        eprintln!("sensor={full:?} lights={lights} exposure={exposure:?}");
        let mut run = |edge, frames, reverse, prev, keep: bool| -> Result<_> {
            let mut epoch = NativeEpoch::new(
                &core,
                full,
                edge,
                frames,
                reverse,
                prev,
                scratch()?,
                keep.then(scratch).transpose()?,
            )?;
            while !epoch.step(&mut core).context("render native page")? {}
            let (mut f, history) = epoch.seal()?;
            f.rewind().context("rewind native result")?;
            let mut rgba = vec![[0f32; 4]; (full[0] * full[1]) as usize];
            f.read_exact(bytemuck::cast_slice_mut(&mut rgba))
                .context("read native result")?;
            if let Some(h) = &history {
                eprintln!("reuse={:?}, frame={}", h.reuse, h.frames);
                assert_eq!(h.reuse.lists, lights > 0);
            }
            Ok((rgba, history))
        };
        let ordinary = if total <= NATIVE_EPOCH_FRAMES {
            run(edges[0], total, false, None, false)?.0
        } else {
            // 同一全幅走另一种分段相位和方向，避免只在某一个交换边界验收。
            let (_, p) = run(edges[0], total / 2, false, None, true)?;
            run(edges[1], total - total / 2, true, p, false)?.0
        };
        let (_, p) = run(edges[1], split[0], true, None, true)?;
        let (continued, _) = run(edges[2], split[1], false, p, false)?;
        let mut failed = 0;
        for (name, got) in [("ordinary", ordinary), ("continued", continued)] {
            let mut count = 0;
            let mut max = 0f32;
            for (i, (a, b)) in reference.chunks_exact(3).zip(&got).enumerate() {
                if *a == b[..3] {
                    continue;
                }
                if count < 2 {
                    eprintln!(
                        "{name} at ({},{}): {a:?} vs {b:?}",
                        i % full[0] as usize,
                        i / full[0] as usize
                    );
                }
                count += 1;
                for j in 0..3 {
                    max = max.max((a[j] - b[j]).abs());
                }
            }
            let mut bytes = Vec::with_capacity(display.len());
            profile.develop(
                &core.g,
                full,
                total - 1,
                exposure,
                |y, rows| {
                    let at = (y * full[0]) as usize;
                    rows.copy_from_slice(&got[at..at + rows.len()]);
                    Ok(())
                },
                |_, stripe| {
                    bytes.extend_from_slice(stripe);
                    Ok(())
                },
            )?;
            assert_eq!(display.len(), bytes.len());
            let delta = display.iter().zip(bytes).filter(|(a, b)| **a != *b).count();
            eprintln!(
                "{name}: {count}/{} HDR pixels, max {max}, BGRA bytes {delta}",
                got.len()
            );
            failed += count + delta;
        }
        core.end_film_window();
        assert!(core.reset && !core.native_window_active() && !core.film_cache_read_only);
        assert_eq!(failed, 0);
        Ok(())
    }
}
