//! 两轴独立规整，不枚举或缓存整幅二维核心表。计划只在一个 NativeEpoch 内复用。
use super::{NativeWindow, Rect, SPATIAL, TEMPORAL};

#[derive(Clone, Copy)]
struct Span {
    start: u32,
    end: u32,
    origin: u32,
}

struct Axis {
    work: u32,
    spans: Vec<Span>,
}

impl Axis {
    // 若有 k 个不同工作窗，每次移动都是 8 的倍数，最大步长不超过
    // work - 2*halo。把可移动区按 8 像素量化后均分，求最小公共工作宽度。
    fn tiled(length: u32, work: u32, parts: u32) -> Self {
        if parts == 1 {
            return Self {
                work: length,
                spans: vec![Span {
                    start: 0,
                    end: length,
                    origin: 0,
                }],
            };
        }
        let units = (length - work) / 8;
        let origin = |i: u32| (u64::from(i) * u64::from(units) / u64::from(parts - 1)) as u32 * 8;
        let mut spans = Vec::with_capacity(parts as usize);
        let mut start = 0;
        for i in 0..parts {
            let at = origin(i);
            // 切在相邻窗的重叠区中点，两侧都有完整保护带。
            let end = if i + 1 == parts {
                length
            } else {
                (at + work + origin(i + 1)) / 2
            };
            spans.push(Span {
                start,
                end,
                origin: at,
            });
            start = end;
        }
        Self { work, spans }
    }

    fn new(length: u32, edge: u32, halo: u32) -> Self {
        // 所有工作窗复用同一分配，首尾均严守 8 像素全幅相位。
        let limit = length.saturating_sub(edge.saturating_add(2 * halo + 7)) & !7;
        let mut spans: Vec<Span> = Vec::new();
        for start in (0..length).step_by(edge as usize) {
            let origin = (start.saturating_sub(halo) & !7).min(limit);
            let end = start.saturating_add(edge).min(length);
            // 原点单调，同值段连续。只扩展写回归属，不改变任何工作像素。
            if let Some(last) = spans.last_mut() {
                if last.origin == origin {
                    last.end = end;
                    continue;
                }
            }
            spans.push(Span { start, end, origin });
        }
        Self {
            work: length - limit,
            spans,
        }
    }
}

pub(super) struct Plan {
    full: [u32; 2],
    axes: [Axis; 2],
}

impl Plan {
    pub(super) fn tiled(full: [u32; 2], work: [u32; 2], grid: [u32; 2]) -> Self {
        Self {
            full,
            axes: std::array::from_fn(|i| Axis::tiled(full[i], work[i], grid[i])),
        }
    }

    pub(super) fn geometry(&self) -> ([u32; 2], [u32; 2]) {
        (
            self.axes.each_ref().map(|a| a.work),
            self.axes.each_ref().map(|a| a.spans.len() as u32),
        )
    }

    pub(super) fn new(full: [u32; 2], edge: u32, frames: u32) -> Self {
        let halo = SPATIAL + TEMPORAL * frames;
        Self {
            full,
            axes: full.map(|n| Axis::new(n, edge, halo)),
        }
    }

    pub(super) fn len(&self) -> u32 {
        // 调用端已证明全幅像素数能用 u32 表示，分段数不会更多。
        self.axes[0].spans.len() as u32 * self.axes[1].spans.len() as u32
    }

    pub(super) fn window(&self, index: u32, reverse: bool) -> NativeWindow {
        let i = if reverse {
            self.len() - 1 - index
        } else {
            index
        } as usize;
        let [x, y] = &self.axes;
        let spans = [x.spans[i % x.spans.len()], y.spans[i / x.spans.len()]];
        // 等原点的核心在两轴上的笛卡尔积恰好是一个矩形，偏移灯表仍按首物理像素裁剪。
        NativeWindow {
            full: self.full,
            center: Rect {
                at: spans.map(|s| s.start),
                size: spans.map(|s| s.end - s.start),
            },
            work: Rect {
                at: spans.map(|s| s.origin),
                size: [x.work, y.work],
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn repeated_origins_are_one_submission_with_all_owners() {
        for (full, expected) in [([3840, 2160], 8), ([2048, 2048], 4), ([2049, 2048], 4)] {
            let plan = Plan::new(full, 960, 16);
            assert_eq!(plan.len(), expected);
            if full[0] == 3840 {
                let bottom = plan.window(4, false);
                assert_eq!(
                    bottom.work,
                    Rect {
                        at: [0, 520],
                        size: [1640, 1640]
                    }
                );
                assert_eq!(
                    bottom.center,
                    Rect {
                        at: [0, 960],
                        size: [960, 1200]
                    }
                );
            }
        }
    }

    #[test]
    fn union_matches_each_original_core_in_both_orders() {
        for (full, edge) in [
            ([1u32, 1u32], u32::MAX),
            ([387, 399], 7),
            ([713, 503], 83),
            ([3840, 2160], 960),
            ([2160, 3840], 960),
            ([2049, 2048], 960),
            ([7680, 4320], 959),
            ([20480, 11520], 1023),
        ] {
            for frames in [1, 4, 8, 16] {
                let plan = Plan::new(full, edge, frames);
                let mut original = BTreeMap::new();
                let halo = SPATIAL + TEMPORAL * frames;
                let size =
                    full.map(|n| n - (n.saturating_sub(edge.saturating_add(2 * halo + 7)) & !7));
                for y in (0..full[1]).step_by(edge as usize) {
                    for x in (0..full[0]).step_by(edge as usize) {
                        let at = [x, y];
                        let key: [u32; 2] = std::array::from_fn(|i| {
                            (at[i].saturating_sub(halo) & !7).min(full[i] - size[i])
                        });
                        let (first, pixels) = original.entry(key).or_insert((at, 0u64));
                        *pixels +=
                            u64::from(edge.min(full[0] - x)) * u64::from(edge.min(full[1] - y));
                        assert!(first[0] <= x && first[1] <= y);
                    }
                }
                assert_eq!(plan.len() as usize, original.len());
                let mut area = 0;
                for i in 0..plan.len() {
                    let win = plan.window(i, false);
                    let reverse = plan.window(plan.len() - 1 - i, true);
                    assert_eq!((win.work, win.center), (reverse.work, reverse.center));
                    let (first, pixels) = original.remove(&win.work.at).unwrap();
                    assert_eq!(win.work.size, size);
                    assert_eq!(win.center.at, first);
                    assert_eq!(
                        win.center.size.map(u64::from).into_iter().product::<u64>(),
                        pixels
                    );
                    area += pixels;
                }
                assert_eq!(area, u64::from(full[0]) * u64::from(full[1]));
            }
        }
    }
}
