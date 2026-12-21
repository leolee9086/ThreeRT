//! Paging is a schedule for the native graph, not a separate integrator. A page
//! reads ONLY the previous complete epoch. Every history value and linear pixel
//! has exactly one writer; a later page cannot consume the partially written epoch.
use super::*;
use anyhow::{ensure, Context};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;

mod budget;
pub use budget::NativeLayout;
mod history;
use history::Store;
mod plan;
use plan::Plan;
mod stats;
use stats::{ms, Stats};
mod transfer;
use transfer::{Bank, Transfer};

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

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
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

// 同一工作窗就地续算。每个 Targets 独有的参数缓冲在首次扩容时也保持身份；
// 重置或更换尺寸由 reset 标记，额外提交由物理帧号识别。
enum HistoryData {
    Local { target: wgpu::Buffer, frame: u32 },
    Paged(Box<(Store, Bank)>),
}

impl HistoryData {
    fn pages(&mut self) -> Option<&mut (Store, Bank)> {
        match self {
            Self::Local { .. } => None,
            Self::Paged(pages) => Some(pages),
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            Self::Local { .. } => 0,
            Self::Paged(pages) => pages.1.bytes(),
        }
    }
}

/// 只可消费上一轮完整覆盖的历史。原位历史要求继续使用同一原生全幅视图。
pub struct NativeHistory {
    data: HistoryData,
    spare: Option<Bank>,
    device: wgpu::Device,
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
    plan: Plan,
    reverse: bool,
    completed: u32,
    samples: u32,
    cursor: u32,
    start: u32,
    previous: Option<NativeHistory>,
    swap: Option<HistoryData>,
    device: wgpu::Device,
    linear: Option<File>,
    staging: Option<wgpu::Buffer>,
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
        // 在真正消费时验证，覆盖创建下一段后、首次提交前插入交互帧的情况。
        let pages = match previous {
            Some(p) => match &mut p.data {
                HistoryData::Local { target, frame } => {
                    ensure!(
                        *target == self.targets.params
                            && *frame == self.frame
                            && !self.reset
                            && self.sc.base.film_window == [0, 0, fw, fh],
                        "原位时域历史已被重置或覆盖"
                    );
                    return Ok(());
                }
                HistoryData::Paged(data) => Some((p.frames, p.reuse, p.jitter, data)),
            },
            None => None,
        };
        let n = u64::from(w) * u64::from(h);
        self.resize(w, h)?;
        self.aspect = fw as f32 / fh as f32;
        self.sc.base.film_window = [x, y, fw, fh];
        self.film_epoch = self.frame.wrapping_sub(pages.as_ref().map_or(0, |p| p.0));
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
        if let Some((done, reuse, jitter, data)) = pages {
            Transfer {
                core: self,
                window,
                done,
                stats,
            }
            .restore(reuse, data)?;
            self.lreuse_fresh = !reuse.direct;
            self.ireuse_fresh = !reuse.indirect;
            if reuse.lists {
                let (dx, dy) = frame::light_tile_offset(done - 1);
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
            self.targets.reservoir_jitter = jitter;
            self.history_len = (done as f32).min(HISTORY_FRAMES);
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
        Self::begin(
            core,
            NativeLayout::fixed(full, edge),
            samples,
            reverse,
            previous,
            Some(linear),
            swap.map(|file| || Ok(file)),
        )
    }

    /// 没有成片消费者时只产生下一段需要的历史，不创建或回读中间底片。
    pub fn history_only(
        core: &LiveCore,
        full: [u32; 2],
        edge: u32,
        samples: u32,
        reverse: bool,
        previous: Option<NativeHistory>,
        swap: File,
    ) -> Result<Self> {
        Self::begin(
            core,
            NativeLayout::fixed(full, edge),
            samples,
            reverse,
            previous,
            None,
            Some(|| Ok(swap)),
        )
    }

    fn begin(
        core: &LiveCore,
        layout: NativeLayout,
        samples: u32,
        reverse: bool,
        mut previous: Option<NativeHistory>,
        linear: Option<File>,
        swap: Option<impl FnOnce() -> Result<File>>,
    ) -> Result<Self> {
        let full = layout.full;
        ensure!(linear.is_some() || swap.is_some(), "分段必须产出底片或历史");
        core.validate_native_film()?;
        ensure!(
            full.into_iter().all(|s| s > 0 && s <= (1 << 24))
                && full[0].checked_mul(full[1]).is_some(),
            "invalid full film size"
        );
        ensure!(
            samples > 0 && samples <= layout.frame_limit(),
            "invalid native epoch size"
        );
        ensure!(
            !core.film_pilot && (!core.has_film_cache() || core.film_cache_read_only),
            "先导阶段尚未完成，不能分块修改同一世界缓存"
        );
        if let Some(p) = &previous {
            ensure!(p.device == core.g.device, "不能跨设备恢复原生成片历史");
            ensure!(
                layout.in_place() || matches!(p.data, HistoryData::Paged(_)),
                "原位历史要求继续使用自动全幅视图"
            );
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
        let (plan, cores) = layout.plan(samples)?;
        // 仅从两段前已经用完的读代取回写缓冲。GPU 仍可能在执行上次读取，
        // 复用同一队列保证先读后写；不等待 fence，也不申请第三代。
        // 终段只读上一代，直接释放空闲的写代。
        let spare = previous.as_mut().and_then(|p| p.spare.take());
        let swap = match swap {
            None => None,
            Some(_) if layout.in_place() => Some(HistoryData::Local {
                target: core.targets.params.clone(),
                frame: core.frame.wrapping_add(samples),
            }),
            Some(open) => {
                let bank = spare
                    .filter(|bank| bank.bytes() <= layout.history_budget)
                    .unwrap_or_else(|| Bank::new(layout.history_budget));
                Some(HistoryData::Paged(Box::new((Store::new(open()?), bank))))
            }
        };
        Ok(Self {
            full,
            plan,
            reverse,
            completed: 0,
            samples,
            cursor: 0,
            start,
            previous,
            swap,
            device: core.g.device.clone(),
            linear,
            reuse: None,
            jitter: None,
            camera: core.cam,
            time: core.time,
            staging: None,
            stats: Stats::new(cores, core.frame),
        })
    }

    /// 真实工作窗尺寸与两轴窗数。可据此复核接缝，不以名义核心边长代替。
    pub fn geometry(&self) -> ([u32; 2], [u32; 2]) {
        self.plan.geometry()
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    pub fn progress(&self) -> (u64, u64) {
        (
            u64::from(self.completed) * u64::from(self.samples) + u64::from(self.cursor),
            u64::from(self.plan.len()) * u64::from(self.samples),
        )
    }

    /// One native submission, so the host can service cancellation between frames.
    /// `true` means every center is committed, not just the currently visible page.
    pub fn step(&mut self, core: &mut LiveCore) -> Result<bool> {
        ensure!(
            self.completed < self.plan.len() && self.cursor < self.samples,
            "native epoch already sealed or interrupted"
        );
        ensure!(
            self.camera == core.cam && self.time == core.time && self.device == core.g.device,
            "分页期间机位或场景时间发生变化"
        );
        let window = self.plan.window(self.completed, self.reverse);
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
        t.save(
            reuse,
            self.linear.as_mut(),
            self.swap.as_mut().and_then(HistoryData::pages),
            &mut self.staging,
        )?;
        self.stats.device_peak = self.swap.as_ref().map_or(0, HistoryData::bytes)
            + self.previous.as_ref().map_or(0, |p| p.data.bytes());
        self.stats.save_ms += ms(save);
        self.completed += 1;
        self.cursor = 0;
        Ok(self.completed == self.plan.len())
    }

    /// Consume the builder. Only an entirely rendered epoch can become a version.
    pub fn seal(self) -> Result<(File, Option<NativeHistory>)> {
        let (linear, history) = self.finish()?;
        Ok((linear.context("纯历史段不能发布成片")?, history))
    }

    /// 与完整发布共用封存条件。不能把半段的写入当作可读历史。
    pub fn seal_history(self) -> Result<NativeHistory> {
        ensure!(self.linear.is_none(), "成片段需要封存底片");
        self.finish()?.1.context("缺少下一段的时域历史")
    }

    fn finish(self) -> Result<(Option<File>, Option<NativeHistory>)> {
        ensure!(self.completed == self.plan.len(), "不能发布未完成的全幅");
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
        let history = self.swap.map(|data| NativeHistory {
            spare: match (self.previous.map(|p| p.data), &data) {
                (Some(HistoryData::Paged(pages)), HistoryData::Paged(_)) => Some(pages.1),
                _ => None,
            },
            data,
            device: self.device,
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
            ([3840, 2160], 960),
            ([2049, 2048], 960),
            ([523, 455], 7),
            ([20480, 11520], 1023),
        ] {
            let plan = Plan::new(full, edge, 3);
            for done in 1..=64 {
                let (dx, dy) = frame::light_tile_offset(done - 1);
                let mut rows = [0, 0];
                for index in 0..plan.len() {
                    let win = plan.window(index, false);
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
    pub(super) fn scratch() -> Result<File> {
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
    #[ignore = "需要原生 GPU 与时域历史空间"]
    fn native_centres_do_not_depend_on_window_stride() -> Result<()> {
        // 原生中心回归：5 帧时保护带 160，奇数边长 985 产生 1312 宽的工作窗。
        // 同宽浮点缩放在该宽度会落到半整数的另一侧，必须对照真正的整帧。
        let full = [2048, 1456];
        let edges = [985, 1049, 1081];
        assert_eq!(Plan::new(full, edges[0], 5).geometry().0, [1312; 2]);
        compare_locked(full, 14, edges, [3, 2])
    }

    #[test]
    #[ignore = "requires a native GPU and storage for real temporal histories"]
    fn native_epoch_retains_more_than_sixteen_frames() -> Result<()> {
        compare_locked([849, 413], 14, [317, 289, 271], [16, 5])
    }

    #[test]
    #[ignore = "需要原生 GPU 与偏移灯表"]
    fn automatic_full_view_continues_across_publications() -> Result<()> {
        let full = [457, 283];
        let (mut core, reference) = locked_frame(full, 14, 17)?;
        let layout = NativeLayout::select(&core, full, None, 17)?;
        assert!(layout.in_place());
        let never = || -> Result<File> { panic!("原位续算不需要历史文件") };
        // 第一帧可预览，第二段只推进时域，第三段发布 17 帧成片。
        let mut history = None;
        for (frames, publish, done) in [(1, true, 1), (15, false, 16), (1, true, 17)] {
            let mut epoch = layout.begin(
                &core,
                frames,
                false,
                history.take(),
                publish.then(scratch).transpose()?,
                Some(&never),
            )?;
            while !epoch.step(&mut core)? {}
            let s = &epoch.stats;
            assert_eq!(s.read_bytes + s.history_bytes + s.upload_bytes, 0);
            assert_eq!(s.map_count, u64::from(publish));
            if publish {
                let (mut linear, next) = epoch.seal()?;
                assert_eq!(next.as_ref().unwrap().frames, done);
                if done == 17 {
                    check_linear(&mut linear, &reference)?;
                }
                history = next;
            } else {
                history = Some(epoch.seal_history()?);
            }
        }
        // 插帧和显式重置各自都会使原位历史失效，即便机位、时间、画幅没变。
        let mut interrupted = layout.begin(&core, 1, false, history, Some(scratch()?), None)?;
        core.render_sensor(SensorHistory::Progressive, |_, _| {});
        assert!(interrupted.step(&mut core).is_err());
        let mut fresh = layout.begin(&core, 1, false, None, None, Some(&never))?;
        assert!(fresh.step(&mut core)?);
        let prev = Some(fresh.seal_history()?);
        let mut reset = layout.begin(&core, 1, false, prev, Some(scratch()?), None)?;
        core.reset_history();
        assert!(reset.step(&mut core).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "需要原生 GPU 与偏移灯表"]
    fn device_banks_recycle_shifted_light_lists() -> Result<()> {
        let full = [693, 431];
        let runs = [(213, 1), (185, 3), (239, 2), (221, 1)];
        let (mut core, reference) = locked_frame(full, 14, runs.iter().map(|r| r.1).sum())?;
        let mut previous = None;
        let mut result = scratch()?;
        for (i, (edge, frames)) in runs.into_iter().enumerate() {
            // 第三段复用第一段的写页；每段换切口，不能借上一窗残留补齐偏移灯表。
            let last = i + 1 == runs.len();
            let mut layout = NativeLayout::fixed(full, edge);
            layout.history_budget = 128 << 20;
            let mut epoch = layout.begin(
                &core,
                frames,
                i % 2 == 1,
                previous.take(),
                last.then(|| result.try_clone()).transpose()?,
                (!last).then_some(&scratch as &dyn Fn() -> Result<File>),
            )?;
            while !epoch.step(&mut core)? {}
            let s = &epoch.stats;
            assert_eq!(s.device_read_bytes > 0, i > 0);
            assert_eq!(s.device_write_bytes > 0, !last);
            assert_eq!(s.read_bytes, s.device_read_bytes);
            assert_eq!(s.history_bytes, s.device_write_bytes);
            assert_eq!(
                s.cache_bytes + s.cold_reads + s.cold_writes + s.upload_bytes,
                0
            );
            if last {
                assert!(epoch.seal()?.1.is_none());
            } else {
                assert_eq!(s.map_count, 0);
                let h = epoch.seal_history()?;
                assert!(h.reuse.lists);
                previous = Some(h);
            }
        }
        check_linear(&mut result, &reference)
    }

    fn check_linear(file: &mut File, reference: &[f32]) -> Result<()> {
        file.rewind()?;
        let mut rgba = vec![[0u32; 4]; reference.len() / 3];
        file.read_exact(bytemuck::cast_slice_mut(&mut rgba))?;
        for (i, (pixel, rgb)) in rgba.iter().zip(reference.chunks_exact(3)).enumerate() {
            assert_eq!(
                &pixel[..3],
                bytemuck::cast_slice::<f32, u32>(rgb),
                "像素 {i}"
            );
        }
        Ok(())
    }

    fn locked_frame(full: [u32; 2], lights: u32, total: u32) -> Result<(LiveCore, Vec<f32>)> {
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
        Ok((core, reference))
    }

    fn compare_locked(full: [u32; 2], lights: u32, edges: [u32; 3], split: [u32; 2]) -> Result<()> {
        let total = split[0] + split[1];
        let (mut core, reference) = locked_frame(full, lights, total)?;
        let display = core.read_bgra()?;
        let exposure = core.display_exposure()?;
        let profile = core.display_profile().clone();
        eprintln!("sensor={full:?} lights={lights} exposure={exposure:?}");
        // 交换前取消，不得封存一个零覆盖的历史代。
        let empty = NativeEpoch::history_only(&core, full, edges[0], 1, false, None, scratch()?)?;
        assert!(empty.seal_history().is_err());
        let mut run = |edge, frames, reverse, prev, keep: bool| -> Result<_> {
            if keep && reverse {
                let mut epoch = NativeEpoch::history_only(
                    &core,
                    full,
                    edge,
                    frames,
                    reverse,
                    prev,
                    scratch()?,
                )?;
                while !epoch.step(&mut core)? {}
                assert_eq!(epoch.stats.linear_bytes, 0);
                let history = epoch.seal_history()?;
                assert_eq!(history.reuse.lists, lights > 0);
                return Ok((Vec::new(), Some(history)));
            }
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
