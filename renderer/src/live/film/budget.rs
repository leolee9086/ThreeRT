//! 一次冻结只做一次容量决策。积分、重建、历史、曝光都沿用 NativeEpoch。
use super::*;

const MIB: u64 = 1 << 20;

// 不求和多个物理堆；未知预算不是无限显存。限制值只能压低，不能抬高驱动余量。
fn local_free(device: &wgpu::Device) -> Option<u64> {
    #[cfg(any(target_os = "windows", target_os = "linux", target_os = "android"))]
    {
        // SAFETY: 在设备守卫存活期间只查询预算，不转移或销毁任何原生资源。
        let vk = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }?;
        vk.local_memory_headroom()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    {
        let _ = device;
        None
    }
}

#[derive(Clone, Copy)]
struct Footprint {
    direct: u64,
    first: u64,
    deferred: bool,
    reservoir: u64,
    translucent: bool,
}

impl Footprint {
    fn capture(core: &LiveCore) -> Self {
        let indirect = core.indirect_reuse && core.cache.is_some();
        let direct = core.light_reuse && core.has_resampled_lights();
        let banks = if direct || indirect {
            LiveCore::reuse_vectors(indirect)
        } else {
            0
        };
        let guides = if !indirect && core.reconstructor.active.guides() {
            2
        } else {
            0
        };
        Self {
            direct: core.targets.direct,
            first: core.first_bytes(),
            deferred: core.cache.is_some(),
            reservoir: (banks + guides) * 16,
            translucent: core.sc.up.translucent.is_some(),
        }
    }

    // 只计本次将要分配的视图。场景、世界缓存、上一画幅等已在驱动报告的使用量中。
    // 内核首击扩容时旧首击还活着，因此保留原始首击和增量的新分配。
    fn measure(self, [w, h]: [u32; 2]) -> (u64, u64) {
        let n = u64::from(w) * u64::from(h);
        let kernel = targets::kernel_bytes(w, h, self.direct);
        let extra = [
            gpu::SAMPLE_BYTES * n,
            if self.first > 32 { self.first * n } else { 0 },
            16 + gpu::DEFERRED_BYTES * if self.deferred { n } else { 1 },
            (self.reservoir * n).max(256),
            if self.translucent { n * 16 } else { 0 },
        ];
        layout::BINDINGS
            .iter()
            .filter_map(|b| targets::own_bytes(b, n, w, h))
            .chain(kernel)
            .chain(extra)
            .fold((0, 0), |(sum, largest), v| (sum + v, largest.max(v)))
    }
}

#[derive(Clone, Copy, Debug)]
struct Grid {
    work: [u32; 2],
    count: [u32; 2],
}

fn widths(length: u32, halo: u32) -> Vec<(u32, u32)> {
    // length = 2*halo + 8*units + r。起点必须对齐，公共工作宽度的尾数也必须是 r。
    // k 窗的最小公共步长是 ceil(units/k)；跳过宽度不变而仅增加提交数的 k。
    let units = length.saturating_sub(2 * halo) / 8;
    let mut out = vec![(1, length)];
    let mut k = 2;
    while k <= units {
        let span = units.div_ceil(k);
        out.push((k, length - (units - span) * 8));
        if span == 1 {
            break;
        }
        k = (units - 1) / (span - 1) + 1;
    }
    out
}

impl Grid {
    fn choose(
        full: [u32; 2],
        frames: u32,
        footprint: Footprint,
        limit: u64,
        available: u64,
    ) -> Option<Self> {
        let halo = SPATIAL + TEMPORAL * frames;
        let [xs, ys] = full.map(|len| widths(len, halo));
        // 只跳过工作尺寸相同且提交数更多的候选。对齐偶尔会多浪费几行，
        // 因此不在同工作量但更多窗的方案上做先验假设，直接用总工作像素排序。
        let mut best = None;
        for &(nx, w) in &xs {
            for &(ny, h) in &ys {
                let windows = u64::from(nx) * u64::from(ny);
                let score = (windows * u64::from(w) * u64::from(h), windows, nx);
                if best.is_some_and(|(s, _)| s <= score) {
                    continue;
                }
                let (bytes, max) = footprint.measure([w, h]);
                if bytes > available || max > limit {
                    continue;
                }
                let grid = Self {
                    work: [w, h],
                    count: [nx, ny],
                };
                if windows == 1 {
                    return Some(grid);
                }
                best = Some((score, grid));
            }
        }
        best.map(|(_, g)| g)
    }
}

/// 可重复用于同一冻结任务的紧凑计划。不保存像素、历史或可变的全局设备状态。
#[derive(Clone, Copy, Debug)]
pub struct NativeLayout {
    pub(super) full: [u32; 2],
    fixed_edge: Option<u32>,
    grid: Option<Grid>,
    maximum: u32,
    // 工作窗已经占用后，允许历史驻留的总余量。默认按两代分配；
    // 调度器确认任务最多只会有一代同时存活时，可以显式提升这一代的预算。
    history_capacity: u64,
    history_limit: u64,
    pub(super) history_budget: u64,
}

impl NativeLayout {
    pub(super) fn fixed(full: [u32; 2], edge: u32) -> Self {
        Self {
            full,
            fixed_edge: Some(edge),
            grid: None,
            maximum: NATIVE_EPOCH_FRAMES,
            history_capacity: 0,
            history_limit: 0,
            history_budget: 0,
        }
    }

    /// 固定边长是显式可重现实验。自动模式对同一任务固定工作尺寸，避免换段时
    /// 前一窗的整套 GPU 缓冲还未释放就再次申请同等资源。
    pub fn select(core: &LiveCore, full: [u32; 2], edge: Option<u32>, frames: u32) -> Result<Self> {
        ensure!(
            frames > 0 && full.into_iter().all(|n| (1..=32768).contains(&n)),
            "无效的成片画幅或分段帧数"
        );
        if let Some(edge) = edge {
            ensure!(edge > 0, "无效的核心边长");
            return Ok(Self::fixed(full, edge));
        }
        core.validate_native_film()?;
        let footprint = Footprint::capture(core);
        let limits = core.g.device.limits();
        let limit = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let free = local_free(&core.g.device);
        // 预算不是预留。给分配器粒度、瞬时传输和最终条带显影留出空间。
        // 没有可验证余量时不以物理总量代替，仅使用原工作窗量级的资源。
        let mut maximum = frames.min(NATIVE_EPOCH_FRAMES);
        let conservative = 960 + 2 * (SPATIAL + TEMPORAL * maximum) + 14;
        let mut available = free.map_or_else(
            || footprint.measure([conservative; 2]).0,
            |b| b.saturating_sub((b / 8).max(384 * MIB)),
        );
        if let Ok(s) = std::env::var("THREERT_FILM_WORK_MIB") {
            let cap = s.parse::<u64>().context("无效的 THREERT_FILM_WORK_MIB")?;
            available = available.min(cap.saturating_mul(MIB));
        }
        let grid = loop {
            if let Some(grid) = Grid::choose(full, maximum, footprint, limit, available) {
                break grid;
            }
            ensure!(
                maximum > 1,
                "当前可用工作集或单缓冲上限不能容纳最小原生工作窗"
            );
            maximum -= 1;
        };
        // 全幅没有空间边界，历史直接留在原生缓冲区中，不再人为设置十六帧交换点。
        if grid.count == [1, 1] {
            maximum = frames;
        }
        let (bytes, largest) = footprint.measure(grid.work);
        // 工作视图始终驻留。默认按封存时前后两代可能并存来均分余量；没有真实
        // 预算时仍走有界主存和冷页。已知任务最多只需一代时，由调用方显式降代。
        let history_capacity = if free.is_some() && grid.count != [1, 1] {
            available.saturating_sub(bytes)
        } else {
            0
        };
        let history_limit = match std::env::var("THREERT_FILM_DEVICE_MIB") {
            Ok(s) => s
                .parse::<u64>()
                .context("无效的 THREERT_FILM_DEVICE_MIB")?
                .saturating_mul(MIB),
            Err(_) => u64::MAX,
        };
        let history_budget = (history_capacity / 2).min(history_limit);
        if std::env::var("THREERT_FILM_STATS").as_deref() == Ok("1") {
            eprintln!(
                "native_plan free={free:?} available={available} limit={limit} bytes={bytes} largest={largest} grid={:?} work={:?} frames={maximum} history_budget={history_budget}",
                grid.count, grid.work
            );
        }
        Ok(Self {
            full,
            fixed_edge: None,
            grid: Some(grid),
            maximum,
            history_capacity,
            history_limit,
            history_budget,
        })
    }

    pub fn frame_limit(self) -> u32 {
        self.maximum
    }

    /// 设置任务期间同时驻留的历史代数。
    ///
    /// 原生分页最多需要两代：当前工作窗读取上一代，同时写入下一代。
    /// 只有调用方已经根据完整排程确认不会出现这种重叠时，才能使用一代预算。
    pub fn with_history_banks(mut self, banks: u32) -> Result<Self> {
        ensure!((1..=2).contains(&banks), "原生历史代数必须在 1 到 2 之间");
        self.history_budget = (self.history_capacity / u64::from(banks)).min(self.history_limit);
        Ok(self)
    }

    // 只有自动计划在整个任务中承诺复用全幅工作窗。显式边长下一段仍可改变。
    pub(super) fn in_place(self) -> bool {
        self.grid.is_some_and(|grid| grid.count == [1, 1])
    }

    pub(super) fn plan(&self, samples: u32) -> Result<(Plan, u32)> {
        if let Some(grid) = self.grid {
            let plan = Plan::tiled(self.full, grid.work, grid.count);
            let count = plan.len();
            return Ok((plan, count));
        }
        let edge = self.fixed_edge.context("缺少固定边长")?;
        ensure!(edge > 0, "invalid native core edge");
        let count = self.full[0].div_ceil(edge) * self.full[1].div_ceil(edge);
        Ok((Plan::new(self.full, edge, samples), count))
    }

    /// linear 为空时只封存历史，swap 为空时结束。按需调用文件工厂，
    /// 自动全幅续算直接持有原生历史，直至终段或调用方结束成片模式。
    pub fn begin(
        self,
        core: &LiveCore,
        samples: u32,
        reverse: bool,
        previous: Option<NativeHistory>,
        linear: Option<File>,
        swap: Option<&dyn Fn() -> Result<File>>,
    ) -> Result<NativeEpoch> {
        NativeEpoch::begin(core, self, samples, reverse, previous, linear, swap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 镜面链、首击表面和两种时域复用同时存在，最大绑定应为储备池，而非采样缓冲。
    const HEAVY: Footprint = Footprint {
        direct: 1,
        first: 192,
        deferred: true,
        reservoir: 336,
        translucent: false,
    };

    #[test]
    fn storage_limit_and_aggregate_budget_are_independent() {
        let full = [3840, 2160];
        let (total, one) = HEAVY.measure(full);
        assert_eq!(one, 3840 * 2160 * 336u64);
        assert!(total > one);
        assert_eq!(
            Grid::choose(full, 16, HEAVY, one, total).unwrap().count,
            [1, 1]
        );
        for (binding, available) in [(one - 1, total), (one, total - 1)] {
            let g = Grid::choose(full, 16, HEAVY, binding, available).unwrap();
            assert_eq!((g.work, g.count), ([2256, 2160], [2, 1]));
            let (bytes, largest) = HEAVY.measure(g.work);
            assert!(bytes <= available && largest <= binding);
        }
        assert!(Grid::choose(full, 16, HEAVY, one, 0).is_none());
    }

    #[test]
    fn history_budget_uses_only_the_generations_the_schedule_can_overlap() {
        let layout = NativeLayout {
            full: [3840, 2160],
            fixed_edge: None,
            grid: Some(Grid {
                work: [2256, 2160],
                count: [2, 1],
            }),
            maximum: 16,
            history_capacity: 1_951_478_400,
            history_limit: u64::MAX,
            history_budget: 975_739_200,
        };
        assert_eq!(
            layout.with_history_banks(1).unwrap().history_budget,
            1_951_478_400
        );
        assert_eq!(
            layout.with_history_banks(2).unwrap().history_budget,
            975_739_200
        );
        let capped = NativeLayout {
            history_limit: 800 * MIB,
            ..layout
        };
        assert_eq!(
            capped.with_history_banks(1).unwrap().history_budget,
            800 * MIB
        );
        assert_eq!(
            capped.with_history_banks(2).unwrap().history_budget,
            800 * MIB
        );
        assert!(layout.with_history_banks(0).is_err());
        assert!(layout.with_history_banks(3).is_err());
    }

    #[test]
    fn aligned_widths_are_minimal_and_have_no_duplicate_allocations() {
        for length in [1, 199, 201, 701, 1357, 2049, 4096, 11520, 20480, 32768] {
            for halo in [96, 144, 336] {
                let candidates = widths(length, halo);
                let mut expected = vec![(1, length)];
                for k in 2..=length.saturating_sub(2 * halo) / 8 {
                    // 独立下界：每移动一窗至多增加 floor((work-2h)/8)*8 个像素。
                    let work = length - ((length - 2 * halo) / 8 / k * (k - 1)) * 8;
                    let mut best = work;
                    while best >= 2 * halo + 8
                        && best - 8 + (k - 1) * ((best - 8 - 2 * halo) / 8) * 8 >= length
                    {
                        best -= 8;
                    }
                    if best != expected.last().unwrap().1 {
                        expected.push((k, best));
                    }
                }
                assert_eq!(candidates, expected);
            }
        }
    }

    #[test]
    fn tiled_center_and_shifted_light_lists_cover_once() {
        for full in [
            [1u32, 1],
            [397, 891],
            [2049, 2048],
            [3840, 2160],
            [2160, 3840],
            [7680, 4320],
            [20480, 11520],
            [11521, 20479],
        ] {
            for f in [1, 4, 8, 16] {
                let halo = SPATIAL + TEMPORAL * f;
                let g = Grid::choose(full, f, HEAVY, 1 << 30, 2200 * MIB).unwrap();
                let plan = Plan::tiled(full, g.work, g.count);
                assert_eq!(plan.geometry(), (g.work, g.count));
                let [cols, rows] = g.count;
                let mut area = 0u64;
                for i in 0..plan.len() {
                    let a = plan.window(i, false);
                    let b = plan.window(plan.len() - i - 1, true);
                    assert_eq!((a.work, a.center), (b.work, b.center));
                    area += u64::from(a.center.size[0]) * u64::from(a.center.size[1]);
                    for (axis, (slot, count, step)) in [(i % cols, cols, 1), (i / cols, rows, cols)]
                        .into_iter()
                        .enumerate()
                    {
                        let at = a.work.at[axis];
                        let end = at + a.work.size[axis];
                        let first = a.center.at[axis];
                        let last = first + a.center.size[axis];
                        assert_eq!(at % 8, 0);
                        assert!(first < last && end <= full[axis]);
                        if slot == 0 {
                            assert_eq!((first, at), (0, 0));
                        } else {
                            assert!(first >= at + halo);
                            let prev = plan.window(i - step, false);
                            assert_eq!(prev.center.at[axis] + prev.center.size[axis], first);
                            for frame in 1..=64 {
                                let p = prev.region(true, frame, true).rect;
                                let q = a.region(true, frame, true).rect;
                                assert_eq!(p.at[axis] + p.size[axis], q.at[axis]);
                            }
                        }
                        if slot + 1 == count {
                            assert_eq!((last, end), (full[axis], full[axis]));
                        } else {
                            assert!(last + halo <= end);
                        }
                    }
                }
                assert_eq!(area, u64::from(full[0]) * u64::from(full[1]));
            }
        }
    }
}
