//! 全幅紧凑设备页。每代每层一个独立缓冲，只在确实要保存时分配。
//! 读代和写代由所有权隔开；上一段的读代在封存后才能成为随后一段的写代。
use super::*;
use std::collections::BTreeMap;

struct Slot {
    data: wgpu::Buffer,
    region: wgpu::Buffer,
}

// 光照表相位每帧会变，按可达的最大偏移预留；实际读写仍按原始 Region 裁剪。
fn allocation(layer: Layer, full: [u32; 2]) -> u64 {
    let [w, h] = if layer == Layer::Lists {
        full.map(layout::light_tiles)
    } else {
        full
    };
    u64::from(w) * u64::from(h) * layer.bytes()
}

fn pipeline(g: &gpu::Gpu) -> wgpu::ComputePipeline {
    let label = Some("native film history exchange");
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../../../../shaders/live/film_exchange.wgsl").into(),
        ),
    });
    g.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: Some("exchange"),
            compilation_options: Default::default(),
            cache: g.cache(),
        })
}

pub(in super::super) struct Bank {
    slots: BTreeMap<Layer, Slot>,
    pipeline: Option<wgpu::ComputePipeline>,
    bytes: u64,
    available: u64,
}

impl Bank {
    pub(in super::super) fn new(available: u64) -> Self {
        Self {
            slots: BTreeMap::new(),
            pipeline: None,
            bytes: 0,
            available,
        }
    }

    pub(in super::super) fn bytes(&self) -> u64 {
        self.bytes
    }

    // 用首窗已验证的实际历史输入决定驻留层。预算和单绑定上限是两个独立条件。
    // 预算只是驱动快照，分配时仍可能被抢占。失败层留给原有主存/冷页，不能丢历史。
    pub(super) fn prepare(&mut self, g: &gpu::Gpu, full: [u32; 2], reuse: Reuse) {
        let mut left = std::mem::take(&mut self.available);
        if left == 0 {
            return;
        }
        for layer in reuse.layers() {
            let size = allocation(layer, full);
            if size + 32 > left || !g.buffer_fits(size) {
                continue;
            }
            let scope = g.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let make = |label, size, usage| {
                g.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let data = make("native film history", size, wgpu::BufferUsages::STORAGE);
            let region = make(
                "native film rectangle",
                32,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            if pollster::block_on(scope.pop()).is_some() {
                break;
            }
            self.slots.insert(layer, Slot { data, region });
            self.bytes += size + 32;
            left -= size + 32;
        }
        if !self.slots.is_empty() {
            self.pipeline = Some(pipeline(g));
        }
    }

    // 队列先后顺序保证参数只在本次提交中生效。每层独立参数，不在同次提交前
    // 对同一个 uniform 连写。无论行数多少，每个窗口、每个方向最多一次提交。
    pub(super) fn exchange(
        &self,
        g: &gpu::Gpu,
        planes: &mut Vec<Plane<'_>>,
        save: bool,
        stats: &mut Stats,
    ) -> Result<()> {
        let Some(pipe) = &self.pipeline else {
            return Ok(());
        };
        let layout = pipe.get_bind_group_layout(0);
        let mut encoder = g.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            for p in planes.iter() {
                let Some(slot) = self.slots.get(&p.layer) else {
                    continue;
                };
                let [x, y] = p.rect.at;
                let base = u64::from(y) * p.stride + u64::from(x) * p.layer.bytes();
                ensure!(
                    base + (p.rows - 1) * p.stride + p.row <= slot.data.size(),
                    "历史矩形超出设备页"
                );
                // 仅独立缓冲进入原生分页。整缓冲绑定无需把裁剪坐标对齐到动态绑定边界。
                let local = (p.buffer, p.offset, p.pitch);
                let full = (&slot.data, base, p.stride);
                let (src, dst) = if save { (local, full) } else { (full, local) };
                let region = [
                    (src.1 / 8) as u32,
                    (src.2 / 8) as u32,
                    (dst.1 / 8) as u32,
                    (dst.2 / 8) as u32,
                    (p.row / 8) as u32,
                    p.rows as u32,
                ];
                g.queue
                    .write_buffer(&slot.region, 0, bytemuck::cast_slice(&region));
                let group = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("native film rectangle"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: slot.region.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src.0.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dst.0.as_entire_binding(),
                        },
                    ],
                });
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(region[4].div_ceil(64), region[5].div_ceil(2), 1);
                if save {
                    stats.history_bytes += p.bytes();
                    stats.device_write_bytes += p.bytes();
                } else {
                    stats.read_bytes += p.bytes();
                    stats.device_read_bytes += p.bytes();
                }
            }
        }
        g.queue.submit([encoder.finish()]);
        planes.retain(|p| !self.slots.contains_key(&p.layer));
        Ok(())
    }
}
