//! 冻结成片的显影契约。不要用 CPU 近似曲线，也不要把测光时的阈值与显示曝光混为一谈。
//! 全图和条带均绑定视口的着色器、系数、纹理和同一张全局亮度/辉光网格。
use super::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisplayProfile {
    version: u32,
    pub(super) post: crate::desc::PostPreset,
    settings: state::ExposureSettings,
    exposure: f32,
    dof: Option<crate::desc::Dof>,
}

/// 当自动曝光正在适应时，辉光与局部明暗用帧前曝光，合成使用帧后曝光。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisplayExposure {
    pub metering: f32,
    pub display: f32,
}

pub(super) struct OpticalUniforms {
    pub(super) post: [f32; 4],
    pub(super) lens: [f32; 4],
    pub(super) lens2: [f32; 4],
    pub(super) lens3: [f32; 4],
}

impl LiveParams {
    pub(super) fn optics(
        b: &post::BloomPlan,
        exposure: f32,
        settings: state::ExposureSettings,
        cap: f32,
        vignette: f32,
    ) -> Self {
        Self {
            misc: [exposure, cap, vignette, b.on as u32 as f32],
            ae: settings.ae,
            ae2: settings.ae2,
            lx: settings.lx,
            bl: [b.level[0], b.level[1], b.level[2], b.level[3]],
            bl2: [
                b.level[4],
                b.level[5],
                if b.has_wide() { b.radius as f32 } else { 0.0 },
                b.fine,
            ],
            bw: [
                [b.wide[0][0], b.wide[0][1], b.wide[1][0], b.wide[1][1]],
                [b.wide[2][0], b.wide[2][1], b.wide[3][0], b.wide[3][1]],
                [b.wide[4][0], b.wide[4][1], b.wide[5][0], b.wide[5][1]],
            ],
            lb: [
                b.base_level[0],
                b.base_level[1],
                b.base_level[2],
                b.base_level[3],
            ],
            lb2: [
                b.base_level[4],
                b.base_level[5],
                b.base_wide[0],
                b.base_wide[1],
            ],
            ..Default::default()
        }
    }
}

impl DisplayProfile {
    pub(super) fn from_view(view: &state::ViewState) -> Self {
        let mut post = view.preset.post.clone();
        let pp = &post;
        // THREERT_NO_GRAIN=1: no film grain (a fresh random pattern every frame; comparisons between frames see it as error).
        let grain = if std::env::var("THREERT_NO_GRAIN").is_ok_and(|v| v == "1") {
            0.0
        } else {
            pp.film_grain
        };
        // THREERT_MOTION_BLUR=1: the default motion blur (`desc::MotionBlur`) whatever the preset says; =amount,max,targetFps: those.
        let mb = match std::env::var("THREERT_MOTION_BLUR").ok().as_deref() {
            Some("1") => crate::desc::MotionBlur::default(),
            Some(v) => match v
                .split(',')
                .map(|x| x.trim().parse::<f32>())
                .collect::<Result<Vec<_>, _>>()
                .as_deref()
            {
                Ok([amount, max, target_fps]) => crate::desc::MotionBlur {
                    amount: *amount,
                    max: *max,
                    target_fps: *target_fps,
                },
                _ => pp.motion_blur.clone(),
            },
            None => pp.motion_blur.clone(),
        };
        post.film_grain = grain;
        post.motion_blur = mb;
        Self {
            version: 1,
            post,
            settings: view.exposure_settings,
            exposure: view.exposure,
            dof: view.dof.clone(),
        }
    }

    pub fn supports_replay(&self) -> bool {
        // 自定义后期可能在辉光提取之后改写 fa，单独一份 EXR 不足以回放。
        self.version == 1 && self.post.shaders.is_empty()
    }

    pub fn fixed_exposure(&self) -> Option<DisplayExposure> {
        (self.settings.ae2[3] <= 0.5).then_some(DisplayExposure {
            metering: self.exposure,
            display: self.exposure,
        })
    }

    pub(super) fn optical_uniforms(&self, width: u32) -> OpticalUniforms {
        let pp = &self.post;
        let lf = &pp.lens_flare;
        let ld = &pp.lens_dirt;
        OpticalUniforms {
            post: [
                pp.chromatic_aberration,
                pp.film_grain,
                pp.bloom.threshold,
                pp.motion_blur.max / 100.0 * width as f32,
            ],
            lens: [
                lf.intensity.max(0.0),
                lf.threshold.max(0.0),
                lf.ghost_dispersal.max(0.0),
                lf.halo_radius.max(0.0),
            ],
            lens2: [
                lf.chroma_shift.max(0.0),
                ld.intensity.max(0.0),
                ld.scale.max(0.05),
                0.0,
            ],
            lens3: [
                ld.tint.0[0].max(0.0),
                ld.tint.0[1].max(0.0),
                ld.tint.0[2].max(0.0),
                0.0,
            ],
        }
    }
}

impl LiveCore {
    pub fn display_profile(&self) -> &DisplayProfile {
        &self.display_profile
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn display_exposure(&self) -> Result<DisplayExposure> {
        if let Some(fixed) = self.display_profile.fixed_exposure() {
            return Ok(fixed);
        }
        let d = &self.g.device;
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ae read"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut e = d.create_command_encoder(&Default::default());
        let ae = self.targets.buf("ae_state");
        e.copy_buffer_to_buffer(&ae.buffer, ae.offset, &read, 0, 32);
        self.g.queue.submit([e.finish()]);
        read_mapped(d, &read, 32, |bytes| {
            let state: &[f32] = bytemuck::cast_slice(bytes);
            anyhow::ensure!(state[3] > 0.5 && state[7] > 0.5, "missing exposure history");
            Ok(DisplayExposure {
                metering: state[4],
                display: state[0],
            })
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn read_mapped<T>(
    device: &wgpu::Device,
    read: &wgpu::Buffer,
    size: u64,
    consume: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    let slice = read.slice(..size);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let answer = consume(&slice.get_mapped_range()?);
    read.unmap();
    answer
}

#[cfg(not(target_arch = "wasm32"))]
impl DisplayProfile {
    /// 用提供给视口的原始 pipeline 重放线性成片（无场景、无相机、无可变积分器）。
    /// 两遍读取同一份不可变 RGBA32F：先在完整四分之一网格建立全局依赖，再按带写出 BGRA。
    /// 行读取方必须按首行定位，不能假定前一带的终点就是下一带起点。回调的错误中止整帧。
    pub fn develop(
        &self,
        g: &gpu::Gpu,
        [w, h]: [u32; 2],
        frame: u32,
        exposure: DisplayExposure,
        mut read: impl FnMut(u32, &mut [[f32; 4]]) -> Result<()>,
        mut write: impl FnMut(u32, &[u8]) -> Result<()>,
    ) -> Result<()> {
        use anyhow::ensure;
        use wgpu::BufferUsages as U;
        ensure!(
            self.supports_replay(),
            "这份线性成片缺少所需的自定义后期或版本不兼容"
        );
        ensure!(
            (1..=32768).contains(&w) && (1..=32768).contains(&h),
            "invalid display extent"
        );
        ensure!(
            [exposure.display, exposure.metering]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0),
            "invalid exposure"
        );
        ensure!(
            self.fixed_exposure()
                .map_or(true, |fixed| fixed == exposure),
            "manual exposure changed"
        );
        let device = &g.device;
        let limits = device.limits();
        let max_bytes = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        // 暗角与鬼影使用全局金字塔；原图纵向外读只有色差的双线性和五点辉光。
        let optics = self.optical_uniforms(w);
        let fringe = optics.post[0].max(0.0) * 0.002;
        ensure!(fringe.is_finite(), "invalid lens fringe");
        let halo = ((h as f32 * 0.5 * fringe).ceil().min(h as f32) as u32 + 2).min(h);
        // 每次最多上传约 64 MiB（另加光学边），32 行对齐也使测光组不跨带。
        let rows = ((4_194_304 / w).min(256) / 32 * 32).min(h);
        let capacity = (rows + halo * 2).min(h);
        let params_for = LiveParams::optics(
            &post::BloomPlan::new(&self.post, w, h),
            self.exposure,
            self.settings,
            1.0,
            self.post.vignette,
        );
        let mut lp = LiveParams {
            size: [w, h, frame, 0],
            post: optics.post,
            lens: optics.lens,
            lens2: optics.lens2,
            lens3: optics.lens3,
            ..params_for
        };
        let pipelines = match g.scene_independent() {
            Some(set) => Arc::clone(&set.post),
            None => Arc::new(Passes::new(g)),
        };
        // 沿用 layout 中的执行序与反射出的资源表，决不能维护一份平行的后期节点清单。
        let start = pipelines
            .pipes
            .iter()
            .position(|p| p.0 == "lum_down")
            .expect("live photometry");
        let stages: Vec<_> = pipelines
            .pipes
            .iter()
            .enumerate()
            .skip(start)
            .filter(|(_, (name, ..))| {
                *name != "exposure" && !layout::VIEW_MODE_PASSES.contains(name)
            })
            .collect();
        let alloc = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = alloc(
            "display params",
            std::mem::size_of::<LiveParams>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let textures = targets::Optics::new(g, &targets::tonemap_lut(&self.post));
        let mut buffers = std::collections::HashMap::new();
        for (_, (name, ..)) in &stages {
            for id in layout::uses(name) {
                let binding = layout::BINDINGS
                    .iter()
                    .find(|b| b.binding == *id)
                    .expect("live binding");
                let n = if binding.name == "out_px" {
                    rows
                } else {
                    capacity
                };
                if let Some(size) = targets::own_bytes(binding, u64::from(w) * u64::from(n), w, h) {
                    ensure!(
                        size <= max_bytes,
                        "全图显影缓冲 {} 需要 {} 字节，设备上限 {}",
                        binding.name,
                        size,
                        max_bytes
                    );
                    buffers.entry(binding.name).or_insert_with(|| {
                        alloc(binding.name, size, U::STORAGE | U::COPY_SRC | U::COPY_DST)
                    });
                }
            }
        }
        let groups: Vec<_> = stages
            .iter()
            .map(|(k, (name, ..))| {
                let entries: Vec<_> = layout::uses(name)
                    .iter()
                    .map(|&id| {
                        let b = layout::BINDINGS
                            .iter()
                            .find(|b| b.binding == id)
                            .expect("live binding");
                        let resource = match layout::resource(b) {
                            layout::Res::Params => params.as_entire_binding(),
                            layout::Res::Own(_) => buffers[b.name].as_entire_binding(),
                            r => textures.bind(r),
                        };
                        wgpu::BindGroupEntry {
                            binding: id,
                            resource,
                        }
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(name),
                    layout: pipelines.layout(*k),
                    entries: &entries,
                })
            })
            .collect();
        let staging = alloc(
            "display read",
            buffers["out_px"].size(),
            U::MAP_READ | U::COPY_DST,
        );
        let mut pixels = vec![[0.0f32; 4]; (capacity * w) as usize];
        let set_exposure = |x: f32| {
            // 已经有当帧前后两个精确浮点曝光，不从 EXR 再测光、不重复推进适应时间。
            if self.settings.ae2[3] > 0.5 {
                g.queue.write_buffer(
                    &buffers["ae_state"],
                    0,
                    bytemuck::bytes_of(&[x, 0.0, 0.0, 1.0]),
                );
            }
        };
        let run = |encoder: &mut wgpu::CommandEncoder, range: std::ops::Range<usize>, height| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("frozen film optics"),
                ..Default::default()
            });
            for i in range {
                let (_, (_, grid, pipe)) = stages[i];
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &groups[i], &[]);
                let (x, y) = grid.size((w, height), (w, h), (w, h));
                pass.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), 1);
            }
        };
        let last = stages.len() - 1;
        assert_eq!(stages[last].1 .0, "post");
        for output in [false, true] {
            set_exposure(if output {
                exposure.display
            } else {
                exposure.metering
            });
            let margin = if output { halo } else { 0 };
            for y in (0..h).step_by(rows as usize) {
                let end = h.min(y + rows);
                let first = y.saturating_sub(margin);
                let needed = (end + margin).min(h) - first;
                let stripe = &mut pixels[..(needed * w) as usize];
                read(first, stripe)?;
                lp.strip = [first, y, end, 0];
                g.queue.write_buffer(&params, 0, bytemuck::bytes_of(&lp));
                g.queue
                    .write_buffer(&buffers["fa"], 0, bytemuck::cast_slice(stripe));
                let mut e = device.create_command_encoder(&Default::default());
                if output {
                    let size = u64::from(w) * u64::from(end - y) * 4;
                    run(&mut e, last..last + 1, end - y);
                    e.copy_buffer_to_buffer(&buffers["out_px"], 0, &staging, 0, size);
                    g.queue.submit([e.finish()]);
                    read_mapped(device, &staging, size, |bytes| write(y, bytes))?;
                } else {
                    run(&mut e, 0..1, end - y);
                    // 直到所有分带都已填充，才允许读取相邻亮度或更粗层级。
                    if end == h {
                        run(&mut e, 1..last, h);
                    }
                    let submitted = g.queue.submit([e.finish()]);
                    // 限制队列暂存分配，不让整个 20K 的上传同时驻留。
                    device.poll(wgpu::PollType::Wait {
                        submission_index: Some(submitted),
                        timeout: None,
                    })?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) mod tests {
    use super::*;
    use crate::world::{Geometry, Kind};
    use serde_json::json;

    pub(in crate::live) fn fixture_core(width:u32, height:u32, exposure: serde_json::Value) -> Result<LiveCore> {
        fixture_lit(width, height, exposure, 0)
    }

    pub(in crate::live) fn fixture_lit(width:u32, height:u32, exposure:serde_json::Value, lights:u32) -> Result<LiveCore> {
        let g = gpu::Gpu::new()?;
        let mut w = World::default();
        w.set_material(1, serde_json::from_value(serde_json::json!({ "name": "m", "color": [0.5, 0.5, 0.5], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 0.5, 0.1], "emissiveIntensity": 6, "doubleSided": true })).unwrap());
        let quad = |s: f32| Geometry {
            positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0],
            normals: vec![0.0, 0.0, 1.0].repeat(4),
            uvs: vec![0.0; 8],
            indices: vec![0, 1, 2, 0, 2, 3],
            groups: vec![],
            colors: vec![],
        };
        w.set_geometry(2, quad(1.0)).unwrap();
        let mesh = |geometry| Kind::Mesh {
            geometry,
            material: 1,
            own_blas: true,
            materials: vec![],
        };
        w.set_object(10, "a".into(), None, mesh(2), true, false)
            .unwrap();
        if lights > 0 {
            // 漫反射背景和前景自发光板都跨越块界，点光源超过精确求和阈值。
            w.set_material(3, serde_json::from_value(json!({
                "name":"wall", "color":[0.54,0.61,0.8], "opacity":1,
                "emissive":[0,0,0], "emissiveIntensity":0,
                "metalness":0.18, "roughness":0.38, "doubleSided":true
            }))?);
            w.set_geometry(5, quad(6.0))?;
            w.set_object(11, "wall".into(), None, Kind::Mesh {
                geometry:5, material:3, own_blas:true, materials:vec![],
            }, true, false)?;
            w.set_transform(11, Vec3::new(0.0,0.0,-1.0), glam::Quat::IDENTITY, Vec3::ONE)?;
            for k in 0..lights {
                let pt = serde_json::from_value(json!({
                    "type":"point", "color":[0.95,0.85,1.0], "intensity":3.2,
                    "range":8.5, "radius":0.05, "castShadow":true
                }))?;
                w.set_object(20+k, format!("lamp{k}"), None, Kind::Light(pt), true, false)?;
                let p = Vec3::new(-3.0+(k%7) as f32, -1.35+2.7*(k/7) as f32, 1.55);
                w.set_transform(20+k, p, glam::Quat::IDENTITY, Vec3::ONE)?;
            }
        }
        let cam = serde_json::from_value(json!({"fov":50, "near":0.1, "far":100,
            "exposure":exposure}))?;
        w.set_object(4, "camera".into(), None, Kind::Camera(cam), true, false)
            .unwrap();
        w.set_transform(4, Vec3::new(0.0, 0.0, 5.0), glam::Quat::IDENTITY, Vec3::ONE)
            .unwrap();
        w.set_settings(crate::world::Settings {
            camera: Some(4),
            preset: "cinematic".into(),
            overrides: Some(json!({"post":{
                "filmGrain":0.65,"chromaticAberration":4.8,"vignette":0.45,
                "lensFlare":0.8,"lensDirt":{"intensity":1.5,"tint":[1.0,0.3,0.8]},
                "bloom":{"intensity":0.9,"threshold":0.15},
                "localExposure":{"shadowContrast":0.75,"highlightContrast":0.85},
                "colorGrading":{"whiteTemp":5200,"contrast":[1.2,1.0,1.1]}
            }})),
            ..Default::default()
        });
        LiveCore::new(
            g,
            &w,
            Path::new("."),
            &crate::default_presets_dir(),
            width,
            height,
        )
    }

    #[test]
    #[ignore = "需要真实 GPU 以逐字节核对视口与独立显影"]
    fn display_replay_uses_full_sensor_and_previous_metering() -> Result<()> {
        let (width, height) = (527u32, 519u32);
        let mut core = fixture_core(width,height,json!({"mode":"auto","compensation":0.35,"minEv100":-7,"maxEv100":15}))?;
        for _ in 0..2 {
            let frame = core.frame;
            core.render(1, |_, _| {});
            let rgb = core.read_hdr()?;
            let expected = core.read_bgra()?;
            let exposure = core.display_exposure()?;
            let profile: DisplayProfile =
                serde_json::from_str(&serde_json::to_string(core.display_profile())?)?;
            assert_eq!(&profile, core.display_profile());
            assert!(profile.fixed_exposure().is_none());
            assert!(rgb.iter().any(|&v| v > 1.0));
            if frame == 0 {
                assert_ne!(exposure.metering, exposure.display);
            }
            let mut replay = Vec::new();
            profile.develop(
                &core.g,
                [width, height],
                frame,
                exposure,
                |row, stripe| {
                    let src = &rgb[(row * width * 3) as usize..];
                    for (dst, src) in stripe.iter_mut().zip(src.chunks_exact(3)) {
                        dst[..3].copy_from_slice(src);
                    }
                    Ok(())
                },
                |row, stripe| {
                    assert_eq!(replay.len(), (row * width * 4) as usize);
                    replay.extend_from_slice(stripe);
                    Ok(())
                },
            )?;
            assert_eq!(expected.len(), replay.len());
            let changed = expected.iter().zip(&replay).filter(|(a, b)| a != b).count();
            eprintln!("frame={frame} {exposure:?} differing_bytes={changed}");
            assert_eq!(changed, 0);
        }
        Ok(())
    }
}
