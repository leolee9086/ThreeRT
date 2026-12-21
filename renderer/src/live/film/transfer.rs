//! 历史恢复和保存共用同一份布局。保存用单槽、有界的批次，绝不为扫描线提交 GPU 命令。
use super::*;
mod resident;
pub(super) use resident::Bank;

// 限制可映射内存，不跟全幅或历史层数增长。极宽窗口按行分段。
const READBACK_CAP: u64 = 128 << 20;

struct Plane<'a> {
    layer: Layer,
    buffer: &'a wgpu::Buffer,
    offset: u64,
    pitch: u64,
    row: u64,
    rows: u64,
    rect: Rect,
    stride: u64,
}

impl Plane<'_> {
    fn span(&self, count: u64) -> u64 {
        (count - 1) * self.pitch + self.row
    }

    fn bytes(&self) -> u64 {
        self.rows * self.row
    }
}

pub(super) struct Transfer<'a> {
    pub(super) core: &'a LiveCore,
    pub(super) window: NativeWindow,
    pub(super) done: u32,
    pub(super) stats: &'a mut Stats,
}

impl<'a> Transfer<'a> {
    fn planes(&self, layers: impl Iterator<Item = Layer>, save: bool) -> Result<Vec<Plane<'a>>> {
        let mut planes = Vec::with_capacity(layers.size_hint().0);
        for layer in layers {
            let bpp = layer.bytes();
            let lists = matches!(layer, Layer::Lists);
            let r = self.window.region(lists, self.done, save);
            let [x, y] = r.rect.at;
            let [w, h] = r.rect.size;
            let stride = u64::from(r.stride) * bpp;
            if w == 0 || h == 0 {
                continue;
            }
            let (src, bank) = layer.source(self.core, self.done)?;
            let pitch = u64::from(r.pitch) * bpp;
            let start = bank + u64::from(y - r.local[1]) * pitch + u64::from(x - r.local[0]) * bpp;
            let p = Plane {
                layer,
                buffer: &src.buffer,
                offset: src.offset + start,
                pitch,
                row: u64::from(w) * bpp,
                rows: u64::from(h),
                rect: r.rect,
                stride,
            };
            ensure!(
                start + p.span(p.rows) <= src.size,
                "native history layer exceeds GPU buffer"
            );
            planes.push(p);
        }
        Ok(planes)
    }

    pub(super) fn restore(&mut self, history: &mut NativeHistory) -> Result<()> {
        let mut planes = self.planes(history.reuse.layers(), false)?;
        history
            .bank
            .exchange(&self.core.g, &mut planes, false, self.stats)?;
        for p in planes {
            let len = p.span(p.rows);
            let mut view = self
                .core
                .g
                .queue
                .write_buffer_with(
                    p.buffer,
                    p.offset,
                    wgpu::BufferSize::new(len).context("empty history upload")?,
                )
                .context("无法分配历史上传页")?;
            let io = Instant::now();
            history
                .store
                .gather(p.layer, p.rect, p.pitch, self.stats, |start, src| {
                    view.slice(start..start + src.len()).copy_from_slice(src);
                })?;
            self.stats.read_ms += ms(io);
            self.stats.read_bytes += p.bytes();
            self.stats.upload_bytes += len;
        }
        Ok(())
    }

    pub(super) fn save(
        &mut self,
        reuse: Reuse,
        mut linear: Option<&mut File>,
        swap: Option<&mut (Store, Bank)>,
        staging: &mut Option<wgpu::Buffer>,
    ) -> Result<()> {
        let layers = linear.is_some().then_some(Layer::Linear).into_iter().chain(
            swap.is_some()
                .then_some(reuse)
                .into_iter()
                .flat_map(Reuse::layers),
        );
        let mut planes = self.planes(layers, true)?;
        let g = &self.core.g;
        let mut history = if let Some((store, bank)) = swap {
            bank.prepare(g, self.window.full, reuse);
            bank.exchange(g, &mut planes, true, self.stats)?;
            Some(store)
        } else {
            None
        };
        if planes.is_empty() {
            return Ok(());
        }
        // 一次映射的容量与最高一行同阶或受常量约束，且不超过设备单缓冲上限。
        let largest_row = planes.iter().map(|p| p.row).max().unwrap_or(0);
        let cap = READBACK_CAP
            .max(largest_row)
            .min(g.device.limits().max_buffer_size)
            & !7;
        let size = planes.iter().map(|p| p.span(p.rows)).sum::<u64>().min(cap);
        if staging.as_ref().is_none_or(|b| b.size() < size) {
            *staging = Some(g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("native film batch"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        let read = staging.as_ref().unwrap();
        self.stats.staging_peak = self.stats.staging_peak.max(read.size());
        let mut chunks = Vec::with_capacity(planes.len());
        let (mut index, mut row) = (0, 0u64);
        while index < planes.len() {
            let mut e = g.device.create_command_encoder(&Default::default());
            let mut used = 0u64;
            chunks.clear();
            while let Some(p) = planes.get(index) {
                let Some(space) = (size - used).checked_sub(p.row) else {
                    break;
                };
                let rows = (p.rows - row).min(1 + space / p.pitch);
                let len = p.span(rows);
                e.copy_buffer_to_buffer(p.buffer, p.offset + row * p.pitch, read, used, len);
                chunks.push((p, row, rows, used));
                used += len;
                row += rows;
                if row == p.rows {
                    row = 0;
                    index += 1;
                }
            }
            ensure!(used != 0, "工作窗单行超出暂存限制");
            g.queue.submit([e.finish()]);
            self.stats.map_count += 1;
            self.stats.copy_bytes += used;
            let wait = Instant::now();
            display::read_mapped(&g.device, read, used, |bytes| {
                self.stats.map_wait_ms += ms(wait);
                let io = Instant::now();
                for &(p, first, count, start) in &chunks {
                    if matches!(p.layer, Layer::Linear) {
                        let linear = linear.as_deref_mut().context("missing linear writer")?;
                        let [x, y] = p.rect.at;
                        let disk =
                            (u64::from(y) + first) * p.stride + u64::from(x) * p.layer.bytes();
                        // 全幅或横向条带：显存和文件都连续，本批只需一次定位和写入。
                        if p.row == p.pitch && p.row == p.stride {
                            linear.seek(SeekFrom::Start(disk))?;
                            linear.write_all(
                                &bytes[start as usize..(start + count * p.row) as usize],
                            )?;
                            self.stats.writes += 1;
                        } else {
                            for i in 0..count {
                                let pos = (start + i * p.pitch) as usize;
                                linear.seek(SeekFrom::Start(disk + i * p.stride))?;
                                linear.write_all(&bytes[pos..pos + p.row as usize])?;
                            }
                            self.stats.writes += count;
                        }
                        self.stats.linear_bytes += count * p.row;
                    } else {
                        let mut rect = p.rect;
                        rect.at[1] += first as u32;
                        rect.size[1] = count as u32;
                        history
                            .as_deref_mut()
                            .context("missing history writer")?
                            .push(p.layer, rect, p.pitch, &bytes[start as usize..], self.stats)?;
                        self.stats.history_bytes += count * p.row;
                    }
                }
                self.stats.write_ms += ms(io);
                Ok(())
            })?;
        }
        Ok(())
    }
}
