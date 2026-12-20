//! 只读旧代和独立写入的新代都按物理矩形寻址，页不能跨代覆盖。
//! 每层按全幅绝对行带索引；边长、方向和灯表偏移可在交换点改变。
use super::*;
use std::collections::BTreeMap;

const MIB: u64 = 1 << 20;
const MAX_RESIDENT: u64 = 2 * 1024 * MIB;
const PAGE_BYTES: u64 = 4 * MIB;

// 同时在用的两代各至多占可用物理内存的 1/8，限制大图压缩文件缓存和其他任务。
// 容量未知的设备仍能逐页读写。在压力测试中可显式压低到零。
fn budget() -> u64 {
    let cap = std::env::var("THREERT_FILM_HISTORY_MIB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map_or(MAX_RESIDENT, |n| n.saturating_mul(MIB).min(MAX_RESIDENT));
    let free = available().unwrap_or(512 * MIB);
    (free / 8).min(cap)
}

#[cfg(windows)]
fn available() -> Option<u64> {
    // MEMORYSTATUSEX（两个 DWORD 和七个 DWORDLONG），只读取 ullAvailPhys。
    #[repr(C)]
    struct Status {
        len: u32,
        load: u32,
        total: u64,
        free: u64,
        other: [u64; 5],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut s = Status {
        len: std::mem::size_of::<Status>() as u32,
        load: 0,
        total: 0,
        free: 0,
        other: [0; 5],
    };
    // SAFETY: 缓冲为完整、可写的本机布局；调用同步返回，不持有指针。
    (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s.free)
}

#[cfg(target_os = "linux")]
fn available() -> Option<u64> {
    let data = std::fs::read_to_string("/proc/meminfo").ok()?;
    data.lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn available() -> Option<u64> {
    None
}

enum Backing {
    Ram(Vec<u8>),
    File(u64),
}

struct Page {
    rect: Rect,
    data: Backing,
}

// 旧代封存后页表不变。只有冷页读游标和单页临时缓冲允许变动。
pub(super) struct Store {
    file: File,
    written: u64,
    remaining: u64,
    pages: BTreeMap<(Layer, u32), Vec<Page>>,
    scratch: Vec<u8>,
}

fn band(layer: Layer) -> u32 {
    if matches!(layer, Layer::Lists) {
        16
    } else {
        128
    }
}

impl Store {
    pub(super) fn new(file: File) -> Self {
        Self {
            file,
            written: 0,
            remaining: budget(),
            pages: BTreeMap::new(),
            scratch: Vec::new(),
        }
    }

    // 任意一批映射都只追加完整行；单页既不越行带，也不跨层。若行比上限还宽，沿 x 再分。
    pub(super) fn push(
        &mut self,
        layer: Layer,
        rect: Rect,
        pitch: u64,
        bytes: &[u8],
        stats: &mut Stats,
    ) -> Result<()> {
        let unit = layer.bytes();
        let [x, y] = rect.at;
        let [width, height] = rect.size;
        let step = band(layer);
        let mut dy = 0;
        while dy < height {
            let top = y + dy;
            let rows = (height - dy).min(step - top % step);
            let columns = (PAGE_BYTES / (u64::from(rows) * unit)) as u32;
            for dx in (0..width).step_by(columns as usize) {
                let left = x + dx;
                let cols = columns.min(width - dx);
                let row = u64::from(cols) * unit;
                let size = row * u64::from(rows);
                let first = u64::from(dy) * pitch + u64::from(dx) * unit;
                let mut storage = Vec::new();
                let resident =
                    size <= self.remaining && storage.try_reserve_exact(size as usize).is_ok();
                let page = if resident {
                    &mut storage
                } else {
                    &mut self.scratch
                };
                page.clear();
                for i in 0..u64::from(rows) {
                    let at = first + i * pitch;
                    page.extend_from_slice(&bytes[at as usize..(at + row) as usize]);
                }
                let data = if resident {
                    self.remaining -= size;
                    stats.cache_bytes += size;
                    Backing::Ram(storage)
                } else {
                    // 写入阶段文件只顺序追加，封存前任何 I/O 错误都会使整段失效。
                    self.file.write_all(&self.scratch)?;
                    let offset = self.written;
                    self.written += size;
                    stats.writes += 1;
                    stats.cold_writes += size;
                    Backing::File(offset)
                };
                self.pages
                    .entry((layer, top / step))
                    .or_default()
                    .push(Page {
                        rect: Rect {
                            at: [left, top],
                            size: [cols, rows],
                        },
                        data,
                    });
            }
            dy += rows;
        }
        Ok(())
    }

    // 将每个相交行段直接写进队列上传视图，复用老页，不拼整窗 CPU 副本。
    pub(super) fn gather(
        &mut self,
        layer: Layer,
        rect: Rect,
        pitch: u64,
        stats: &mut Stats,
        mut write: impl FnMut(usize, &[u8]),
    ) -> Result<()> {
        let [x, y] = rect.at;
        let [width, height] = rect.size;
        let unit = layer.bytes();
        let step = band(layer);
        let mut covered = 0;
        for (_, pages) in self
            .pages
            .range((layer, y / step)..=(layer, (y + height - 1) / step))
        {
            for page in pages {
                let [px, py] = page.rect.at;
                let [pw, ph] = page.rect.size;
                let (left, top) = (px.max(x), py.max(y));
                let (right, bottom) = ((px + pw).min(x + width), (py + ph).min(y + height));
                if left >= right || top >= bottom {
                    continue;
                }
                let row = u64::from(right - left) * unit;
                let stride = u64::from(pw) * unit;
                let src = u64::from(top - py) * stride + u64::from(left - px) * unit;
                let dst = u64::from(top - y) * pitch + u64::from(left - x) * unit;
                let rows = u64::from(bottom - top);
                let bytes = match &page.data {
                    Backing::Ram(data) => &data[src as usize..],
                    Backing::File(offset) => {
                        let n = (rows - 1) * stride + row;
                        self.scratch.resize(n as usize, 0);
                        self.file.seek(SeekFrom::Start(*offset + src))?;
                        self.file.read_exact(&mut self.scratch)?;
                        stats.reads += 1;
                        stats.cold_reads += n;
                        &self.scratch[..]
                    }
                };
                for i in 0..rows {
                    let start = i * stride;
                    write(
                        (dst + i * pitch) as usize,
                        &bytes[start as usize..(start + row) as usize],
                    );
                }
                covered += rows * row;
            }
        }
        ensure!(
            covered == u64::from(width) * u64::from(height) * unit,
            "历史页未完整覆盖工作窗"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_from_mixed_pages_across_odd_bands_and_pitch() -> Result<()> {
        let mut stats = Stats::default();
        let layer = Layer::Screen("test", 8);
        let stride = 99 * 8usize;
        let data: Vec<u8> = (0..stride * 275)
            .map(|k| (k * 5 + k / stride) as u8)
            .collect();
        for budget in [0, 48000, 2 * MIB] {
            let mut store = Store::new(super::super::tests::scratch()?);
            store.remaining = budget;
            for (x, w) in [(39, 54), (0, 39)] {
                for (y, h) in [(0, 127), (127, 5), (132, 143)] {
                    store.push(
                        layer,
                        Rect {
                            at: [x, y],
                            size: [w, h],
                        },
                        stride as u64,
                        &data[y as usize * stride + x as usize * 8..],
                        &mut stats,
                    )?;
                }
            }
            let mut got = vec![0xa5; stride * 173];
            store.gather(
                layer,
                Rect {
                    at: [7, 98],
                    size: [81, 173],
                },
                stride as u64,
                &mut stats,
                |at, src| got[at..at + src.len()].copy_from_slice(src),
            )?;
            for (i, row) in got.chunks_exact(stride).enumerate() {
                let pos = (i + 98) * stride + 7 * 8;
                assert_eq!(&row[..81 * 8], &data[pos..pos + 81 * 8]);
                assert!(row[81 * 8..].iter().all(|&b| b == 0xa5));
            }
            assert_eq!(store.written + budget - store.remaining, 93 * 275 * 8);
            assert!(store
                .gather(
                    layer,
                    Rect {
                        at: [90, 50],
                        size: [9, 1]
                    },
                    72,
                    &mut stats,
                    |_, _| {}
                )
                .is_err());
        }
        assert!(stats.cache_bytes > 0 && stats.cold_reads > 0 && stats.cold_writes > 0);
        Ok(())
    }

    #[test]
    fn reject_truncated_history_and_never_read_other_layers() -> Result<()> {
        let mut store = Store::new(super::super::tests::scratch()?);
        store.remaining = 0;
        let mut stats = Stats::default();
        let rect = Rect {
            at: [0, 0],
            size: [3, 2],
        };
        store.push(Layer::Lists, rect, 3072, &vec![0; 6144], &mut stats)?;
        assert!(store
            .gather(Layer::Reservoir(0), rect, 144, &mut stats, |_, _| {})
            .is_err());
        store.file.set_len(1024)?;
        assert!(store
            .gather(Layer::Lists, rect, 3072, &mut stats, |_, _| {})
            .is_err());
        Ok(())
    }
}
