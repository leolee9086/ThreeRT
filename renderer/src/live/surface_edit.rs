//! Non-structural surface edits. Addresses are source IDs, never persistent GPU slots.
use super::{LiveCore, Table};
use anyhow::{Context, Result, ensure};

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SurfaceId {
    World(u32),
    Model(String, usize),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceFactors {
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}
use super::{World, gpu, scene};
use std::sync::Arc;
/// Albedo, normal, roughness(G), metallic(B), emission, AO(R), transmission(R), specular(R).
#[derive(Clone, Debug)]
pub struct Coating {
    pub params: [f32; 4],
    pub base: [f32; 4],
    pub emissive: [f32; 3],
    pub layer: [f32; 4],
    pub uv: [f32; 4],
    pub rotation: f32,
    pub cutoff: f32,
    pub thin: bool,
    pub double: bool,
    pub ao: f32,
    pub planar: bool,
    pub maps: [Option<Arc<image::RgbaImage>>; 8],
}
/// Original slots are borrowed. Only slots allocated by this state are retired.
pub struct SurfaceState {
    id: SurfaceId,
    original: scene::GpuMaterial,
    slots: [i32; 8],
    pub source: Coating,
    active: Coating,
    owned: [i32; 8],
}
impl LiveCore {
    pub fn surface_state(&self, id: &SurfaceId) -> Result<SurfaceState> {
        let i = self.surface_index(id).context("missing material")?;
        let m = self.sc.tables.materials[i];
        ensure!(m.tex1[3] == 0, "custom shader material");
        let slots = [
            m.tex0[0],
            m.tex0[1],
            m.tex0[2],
            m.tex0[3],
            m.tex1[0],
            m.tex1[1],
            m.uv[2] as i32 - 1,
            -1,
        ];
        let source = Coating {
            params: m.params,
            base: m.base_color,
            emissive: [m.emissive[0], m.emissive[1], m.emissive[2]],
            layer: m.layer,
            uv: [m.uv[0], m.uv[1], m.uv2[0], m.uv2[1]],
            rotation: 0.,
            cutoff: m.uv2[3],
            thin: m.tex1[2] & scene::MAT_THIN_WALLED != 0,
            double: m.tex1[2] & scene::MAT_DOUBLE_SIDED != 0,
            ao: 1.,
            planar: false,
            maps: slots.map(|s| self.sc.source_images.get(s as usize).cloned()),
        };
        Ok(SurfaceState {
            id: id.clone(),
            original: m,
            slots,
            active: source.clone(),
            source,
            owned: [-1; 8],
        })
    }
    fn release_coating(&mut self, slots: &[i32]) {
        if !slots.is_empty() {
            if let Some(info) = self.g.free_textures(slots) {
                self.apply_pages(Some(info), None);
            }
        }
    }
    pub fn set_coating(
        &mut self,
        world: &World,
        state: &mut SurfaceState,
        next: &Coating,
    ) -> Result<()> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let i = self.surface_index(&state.id).context("missing material")?;
        let mut slots = [-1; 8];
        let mut owned = [-1; 8];
        let mut allocated = Vec::new();
        for (k, map) in next.maps.iter().enumerate() {
            let Some(img) = map else { continue };
            if state.source.maps[k]
                .as_ref()
                .is_some_and(|s| Arc::ptr_eq(s, img))
            {
                slots[k] = state.slots[k];
                continue;
            }
            if state.owned[k] >= 0
                && state.active.maps[k]
                    .as_ref()
                    .is_some_and(|s| Arc::ptr_eq(s, img))
            {
                slots[k] = state.owned[k];
                owned[k] = slots[k];
                continue;
            }
            let key = format!("live-map:{}", NEXT.fetch_add(1, Ordering::Relaxed));
            let entry = match self.g.place_texture(&scene::Texture::of(
                &key,
                matches!(k, 0 | 4),
                true,
                img.clone(),
            )) {
                Ok(e) => e,
                Err(e) => {
                    self.release_coating(&allocated);
                    return Err(e.into());
                }
            };
            self.apply_pages(entry.info, entry.view);
            slots[k] = entry.slot;
            owned[k] = entry.slot;
            allocated.push(entry.slot);
        }
        let mut m = state.original;
        let old = self.sc.tables.materials[i];
        m.tex0.copy_from_slice(&slots[..4]);
        m.tex1[..2].copy_from_slice(&slots[4..6]);
        m.uv[2] = (slots[6] + 1) as f32;
        m.mt[7] = slots[7];
        m.base_color = next.base;
        m.params = next.params;
        m.layer = next.layer;
        m.emissive[..3].copy_from_slice(&next.emissive);
        m.uv[..2].copy_from_slice(&next.uv[..2]);
        m.uv2 = [next.uv[2], next.uv[3], next.rotation, next.cutoff];
        m.mp[7] = [next.ao, if next.planar { 1. } else { 0. }, 0., 1.];
        for (bit, on) in [
            (scene::MAT_THIN_WALLED, next.thin),
            (scene::MAT_DOUBLE_SIDED, next.double),
        ] {
            if on {
                m.tex1[2] |= bit
            } else {
                m.tex1[2] &= !bit
            }
        }
        // 与建场共用同一分类，包括负阈值表示的连续覆盖率。
        let reclass = scene::mesh_class(&old) != scene::mesh_class(&m)
            || scene::material_empty(&old) != scene::material_empty(&m);
        if !self.sc.tables.can_emit(i as u32, &m) {
            self.release_coating(&allocated);
            anyhow::bail!("surface cannot emit in place");
        }
        self.sc.tables.materials[i] = m;
        if reclass {
            self.sc.tables.reclassed.push(i as u32);
            let mut top = gpu::TopBuild::default();
            let result = self.remake_classes(world, &mut top);
            self.sc.tables.reclassed.clear();
            // 直接编辑不经过 commit 的收尾。分类请求属于本次构建，失败也不能
            // 泄漏给下次提交；成功后在下方重算内核时即可启用首个遮罩或混合玻璃。
            let required = self.more_features.take();
            if result.is_err() || !self.build_top(top) {
                self.sc.tables.materials[i] = old;
                self.release_coating(&allocated);
                anyhow::bail!("material instance reclassification failed");
            }
            self.sc.instance_features |= required;
        }
        if old.uv2 != m.uv2
            || old.uv != m.uv
            || old.tex0[0] != m.tex0[0]
            || m.base_color[3] != old.base_color[3]
        {
            self.upload_materials();
        } else {
            let bytes = bytemuck::bytes_of(&m);
            self.sc.up.heap.write(
                &self.g.queue,
                Table::Materials,
                (i * bytes.len()) as u64,
                bytes,
            );
        }
        if old.emissive != m.emissive || old.tex1[0] != m.tex1[0] {
            let new = self.add_material_emitters();
            self.slot_used |= !new.is_empty();
            if self.slot_used {
                self.write_emitters(&new);
            }
            self.weights_dirty = true;
        }
        // 金属度、粗糙度跨过镜面阈值也会改变首击缓冲布局。只刷新数据，不更换管线。
        if reclass || gpu::material_features(&old) != gpu::material_features(&m) {
            self.sc.up.kernel.features = self.kernel_features();
        }
        let gone: Vec<_> = state
            .owned
            .iter()
            .copied()
            .filter(|&v| v >= 0 && !owned.contains(&v))
            .collect();
        self.release_coating(&gone);
        state.active = next.clone();
        state.owned = owned;
        self.reset_history();
        Ok(())
    }
    fn surface_index(&self, id: &SurfaceId) -> Option<usize> {
        let retained = &self.sc.tables.retained;
        match id {
            SurfaceId::World(id) => retained.materials.get(id),
            SurfaceId::Model(key, id) => retained.asset_materials.get(&(key.clone(), *id)),
        }
        .map(|&i| i as usize)
    }
    /// Snapshot of active source materials. Refresh on open or structural rebuild.
    pub fn surface_factors(&self) -> Vec<(SurfaceId, SurfaceFactors)> {
        let t = &self.sc.tables;
        let r = &t.retained;
        let native = r
            .materials
            .iter()
            .map(|(&id, &i)| (SurfaceId::World(id), i));
        let models = r
            .asset_materials
            .iter()
            .map(|((key, id), &i)| (SurfaceId::Model(key.clone(), *id), i));
        native
            .chain(models)
            .map(|(id, i)| {
                let m = &t.materials[i as usize];
                let [r, g, b, _] = m.base_color;
                (
                    id,
                    SurfaceFactors {
                        color: [r, g, b],
                        metallic: m.params[0],
                        roughness: m.params[1],
                    },
                )
            })
            .collect()
    }
    /// Validate the whole batch before touching either table. Does not change cutouts,
    /// emitters, texture bindings or mesh classes. Reapply after a descriptor rebuild.
    pub fn edit_surfaces(&mut self, edits: &[(SurfaceId, SurfaceFactors)]) -> Result<()> {
        let slots = edits
            .iter()
            .map(|(id, f)| {
                ensure!(
                    f.color.iter().all(|c| c.is_finite() && *c >= 0.)
                        && (0.0..=1.).contains(&f.metallic)
                        && (0.0..=1.).contains(&f.roughness),
                    "invalid PBR factors"
                );
                self.surface_index(id).context("material no longer loaded")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut features_changed = false;
        for (i, (_, f)) in slots.into_iter().zip(edits) {
            let m = &mut self.sc.tables.materials[i];
            let before = gpu::material_features(m);
            m.base_color[..3].copy_from_slice(&f.color);
            m.params[0] = f.metallic;
            m.params[1] = f.roughness;
            features_changed |= before != gpu::material_features(m);
            let bytes = bytemuck::bytes_of(m);
            self.sc.up.heap.write(
                &self.g.queue,
                Table::Materials,
                (i * bytes.len()) as u64,
                bytes,
            );
        }
        // 批量更新后只汇总一次，关闭最后一块镜面和保留其他镜面都由最终材质表决定。
        if features_changed {
            self.sc.up.kernel.features = self.kernel_features();
        }
        if !edits.is_empty() {
            self.reset_history();
        }
        Ok(())
    }
}
