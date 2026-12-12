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
impl LiveCore {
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
        for (i, (_, f)) in slots.into_iter().zip(edits) {
            let m = &mut self.sc.tables.materials[i];
            m.base_color[..3].copy_from_slice(&f.color);
            m.params[0] = f.metallic;
            m.params[1] = f.roughness;
            let bytes = bytemuck::bytes_of(m);
            self.sc.up.heap.write(
                &self.g.queue,
                Table::Materials,
                (i * bytes.len()) as u64,
                bytes,
            );
        }
        if !edits.is_empty() {
            self.reset_history();
        }
        Ok(())
    }
}
