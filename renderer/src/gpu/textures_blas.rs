//! Texture-page atlases, streaming textures, and hardware/software BLAS & TLAS management.

use super::*;

/// Hardware acceleration structures: a BLAS a mesh, one TLAS over their instances and the procedural objects'.
pub struct Accel {
    pub tlas: wgpu::Tlas,
    /// What the BLASes are built from: the vertices (`Uploaded::vertices`: a record's first 12 bytes its position) and
    /// the triangles' indices (the words' heap, from word `index_first` on). Handles of the scene's buffers as they
    /// are now (`Gpu::rebind_scene` takes them again when one grew).
    pub vertices: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    pub index_first: u32,
    /// By mesh: its first vertex and how many (`indexed::Indexed::meshes`).
    pub mesh_verts: Vec<(u32, u32)>,
    /// One per instanced mesh (model space), referenced by the TLAS's model instances.
    pub(super) meshes: Vec<wgpu::Blas>,
    /// By mesh: its BLAS is a compacted one (`Gpu::upload`: of a mesh that does not deform). wgpu builds no compacted
    /// structure again: an edit that rewrites the mesh where it is takes a new one first (`Gpu::renew_mesh`).
    pub(super) packed: Vec<bool>,
    /// Per mesh: its (first pool triangle, count) geometries and their sizes (`mesh_entries`).
    pub(super) mesh_geo: Vec<(Vec<(u32, u32)>, Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)>,
    /// The build's triangle BLAS bytes per triangle (Metal's sizes): edits' memory estimates (live/mod.rs `room_stats`).
    pub blas_per_tri: f64,
}

/// What is above the triangles for an edit in place: hardware traversal's TLAS and BLASes, or software traversal's
/// units (units.rs). An instance's slot (its TLAS index, its unit's) is its kernel record.
pub enum Top<'a> {
    Hw(&'a mut Accel),
    Sw(&'a mut crate::units::Units),
}

impl Accel {
    /// Whether mesh `k`'s BLAS is a compacted one.
    pub fn packed(&self, k: u32) -> bool {
        self.packed[k as usize]
    }
}

impl<'a> Top<'a> {
    /// The scene's, or None under software traversal without units (edits rebuild then).
    pub fn of(accel: &'a mut Option<Accel>, units: &'a mut Option<crate::units::Units>) -> Option<Top<'a>> {
        match (accel.as_mut(), units.as_mut()) {
            (Some(a), _) => Some(Top::Hw(a)),
            (None, Some(u)) => Some(Top::Sw(u)),
            _ => None,
        }
    }

    pub fn sw(&self) -> bool {
        matches!(self, Top::Sw(_))
    }

    /// No instance at `slot`.
    pub fn clear(&mut self, slot: usize) {
        match self {
            Top::Hw(a) => a.tlas[slot] = None,
            Top::Sw(u) => u.set(slot, None),
        }
    }

    /// An instance of instanced mesh `k` at `slot`, placed by `world`. (Its bounds are the mesh's BLAS's, or its
    /// tree's: units.rs `Unit`.)
    pub fn place(&mut self, slot: usize, k: u32, world: glam::Mat4, mask: u8) {
        match self {
            Top::Hw(a) => a.tlas[slot] = Some(wgpu::TlasInstance::new(&a.meshes[k as usize], tlas_rows(world), slot as u32, mask)),
            Top::Sw(u) => u.set(slot, u.unit(k, world, mask == 0)),
        }
    }

    /// A procedural object's instance at `slot` (its AABB BLAS). Hardware traversal only: software traversal finds
    /// procedural objects by their records (`trace_procs`), and its edits of them rebuild the scene.
    pub fn place_blas(&mut self, slot: usize, blas: &wgpu::Blas, world: glam::Mat4, mask: u8) {
        if let Top::Hw(a) = self {
            a.tlas[slot] = Some(wgpu::TlasInstance::new(blas, tlas_rows(world), slot as u32, mask));
        }
    }

    /// Whether instanced mesh `k` can be placed: always under hardware traversal (its BLAS); under software traversal
    /// if it has a tree (one without is no unit, and is not drawn).
    pub fn has_mesh(&self, k: u32) -> bool {
        match self {
            Top::Hw(_) => true,
            Top::Sw(u) => u.root(k).is_some(),
        }
    }

    /// The instance at `slot`, if there is one, placed by `world` now; with `mask`, its mask too (hidden or not,
    /// casting shadows or not).
    pub fn moved(&mut self, slot: usize, world: glam::Mat4, mask: Option<u8>) {
        match self {
            Top::Hw(a) => {
                if let Some(t) = a.tlas[slot].as_mut() {
                    t.transform = tlas_rows(world);
                    if let Some(mask) = mask {
                        t.mask = mask;
                    }
                }
            }
            Top::Sw(u) => u.moved(slot, world, mask.map(|m| m == 0)),
        }
    }

    /// An instance's kernel record as this traversal reads it: a unit's carries its mesh's tree's root and whether it
    /// casts shadows (hardware traversal has them in the TLAS).
    pub fn record(&self, r: crate::scene::GpuInstance, k: u32, cast_shadow: bool) -> crate::scene::GpuInstance {
        match self {
            Top::Hw(_) => r,
            Top::Sw(u) => crate::units::unit_record(r, u.root(k).unwrap_or(0), cast_shadow),
        }
    }
}

/// A TLAS instance transform: the world matrix's first three rows.
/// TLAS mask of an instance: 1 casts shadows, 2 does not, 0 a hidden instance of an instanced object (no ray sees it).
/// Triangles a batch of the scene's first BLAS build holds at most (`Gpu::upload`): the build's scratch buffer is the sum
/// of its BLASes' (on an RTX GPU about as large as the BLASes themselves).
pub(super) const BLAS_BATCH_TRIS: u64 = 4_000_000;

/// 必须和着色器的 RAY_* 一致；0 表示隐藏，4 只接受首段相机查询。
pub fn mesh_mask(bits: u32, cast_shadow: bool, hidden: bool) -> u8 {
    if !hidden && bits & crate::scene::INST_CAMERA_ONLY != 0 {
        4
    } else {
        instance_mask(cast_shadow, hidden)
    }
}

pub fn instance_mask(cast_shadow: bool, hidden: bool) -> u8 {
    if hidden {
        0
    } else if cast_shadow {
        1
    } else {
        2
    }
}


pub fn tlas_rows(w: glam::Mat4) -> [f32; 12] {
    let row = |r: usize| [w.x_axis[r], w.y_axis[r], w.z_axis[r], w.w_axis[r]];
    let [r0, r1, r2] = [row(0), row(1), row(2)];
    [r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3], r2[0], r2[1], r2[2], r2[3]]
}

/// Entries of the live radiance cache (pathtrace.wgsl CACHE_SIZE).

impl Gpu {
    /// Texture pages for the scene's texture set (see `texpack`), cached across uploads of the same set.
    pub(super) fn texture_pages(&self, scene: &Scene, timings: &mut Vec<(String, f64)>) -> (wgpu::TextureView, std::sync::Arc<Vec<[f32; 4]>>) {
        let key = crate::texpack::set_key(&scene.textures);
        let mut cache = self.pages.lock().unwrap();
        if let Some(p) = cache.as_ref() {
            if p.key == key {
                return (p.view.clone(), p.info.clone());
            }
        }
        let t = Instant::now();
        let packed = crate::texpack::pack(&scene.textures);
        let tex = self.pages_texture(packed.side, packed.layers.len() as u32);
        let mut pending = 0usize;
        for (z, chain) in packed.layers.into_iter().enumerate() {
            for (lvl, img) in chain.into_iter().enumerate() {
                // 限制待提交的暂存数据，不限制场景总量，也不缩小原图。
                if pending > 0 && pending + img.as_raw().len() > 128 << 20 {
                    self.queue.submit([]);
                    // 分批提交不等于已释放暂存，原尺寸图集构建时回收已完成的复制。
                    #[cfg(not(target_arch = "wasm32"))]
                    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                    pending = 0;
                }
                pending += img.as_raw().len();
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: lvl as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: z as u32 }, aspect: wgpu::TextureAspect::All },
                    img.as_raw(),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(img.width() * 4), rows_per_image: Some(img.height()) },
                    wgpu::Extent3d { width: img.width(), height: img.height(), depth_or_array_layers: 1 },
                );
            }
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let info = std::sync::Arc::new(packed.info);
        // Streams show their last picture, not the one the scene was described with.
        let last = self.streams.lock().unwrap();
        for (name, place) in &packed.streams {
            if let Some(img) = last.get(name) {
                self.write_place(&tex, place, img);
            }
        }
        timings.push(("texture_pages_ms".into(), t.elapsed().as_secs_f64() * 1000.0));
        let keys = scene.textures.iter().map(|t| (t.key.clone(), t.width, t.height, t.wrap)).collect();
        *cache = Some(Pages { key, texture: tex, view: view.clone(), info: info.clone(), streams: packed.streams, atlas: packed.atlas, keys });
        (view, info)
    }

    /// The pages' texture: `layers` square layers of `side`, `texpack::MIPS` levels. (A source of copies too: the
    /// pages grow by a copy on the GPU, `place_texture`.)
    pub(super) fn pages_texture(&self, side: u32, layers: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("texture pages"),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: layers },
            mip_level_count: crate::texpack::MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// The slot of texture `t` in the uploaded scene's pages; a texture they have not got is placed in them now
    /// (`texpack::Atlas::place`) and its pixels written there, every level. Nothing is packed again: where the pages
    /// have no room they become a texture with a layer more, or a longer side, and what they hold is copied there
    /// on the GPU. A slot and a rect that a freed texture left (`free_textures`) are taken first.
    pub fn place_texture(&self, t: &crate::scene::Texture) -> Result<PagesEdit> {
        use crate::texpack::{set_key_of, stream_name, MIPS};
        let mut cache = self.pages.lock().unwrap();
        let pages = cache.as_mut().ok_or_else(|| anyhow!("no scene's pages to place a texture in"))?;
        if let Some(slot) = pages.keys.iter().position(|k| !k.0.is_empty() && k.0 == t.key) {
            return Ok(PagesEdit { slot: slot as i32, info: None, view: None });
        }
        let (side, layers) = (pages.atlas.side, pages.atlas.layers());
        // (On a copy: one that finds no room leaves the pages' record as it was.)
        let mut atlas = pages.atlas.clone();
        let (slot, place) = atlas.place(t.width, t.height, t.wrap, self.device.limits().max_texture_array_layers).ok_or_else(|| anyhow!("no room in the texture pages"))?;
        pages.atlas = atlas;
        let mut view = None;
        if (pages.atlas.side, pages.atlas.layers()) != (side, layers) {
            let tex = self.pages_texture(pages.atlas.side, pages.atlas.layers());
            let mut e = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("texture pages grow") });
            for level in 0..MIPS {
                let at = |texture| wgpu::TexelCopyTextureInfo { texture, mip_level: level, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All };
                let s = (side >> level).max(1);
                e.copy_texture_to_texture(at(&pages.texture), at(&tex), wgpu::Extent3d { width: s, height: s, depth_or_array_layers: layers });
            }
            self.queue.submit([e.finish()]);
            pages.view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
            pages.texture = tex;
            view = Some(pages.view.clone());
        }
        // (A stream shows its last picture, as in pages packed whole.)
        let last = stream_name(&t.key).and_then(|n| self.streams.lock().unwrap().get(n).cloned());
        self.write_place(&pages.texture, &place, last.as_deref().unwrap_or(&t.rgba));
        if let Some(n) = stream_name(&t.key) {
            pages.streams.push((n.to_string(), place));
        }
        let k = (t.key.clone(), t.width, t.height, t.wrap);
        if slot < pages.keys.len() {
            pages.keys[slot] = k;
        } else {
            pages.keys.push(k);
        }
        pages.key = set_key_of(pages.keys.iter().map(|k| (k.0.as_str(), k.1, k.2, k.3)));
        pages.info = std::sync::Arc::new(pages.atlas.info());
        Ok(PagesEdit { slot: slot as i32, info: Some(pages.info.clone()), view })
    }

    /// Frees the textures in `slots` (no material names them any more): their slots and rects are the next placed
    /// textures' (`texpack::Atlas::free`), their rows zeros. The texture table's rows as they are now, if any was
    /// freed. A stream's texture is never freed (its name keeps it).
    pub fn free_textures(&self, slots: &[i32]) -> Option<std::sync::Arc<Vec<[f32; 4]>>> {
        let mut cache = self.pages.lock().unwrap();
        let pages = cache.as_mut()?;
        let mut freed = false;
        for &slot in slots {
            let s = slot as usize;
            if slot < 0 || !pages.atlas.holds(s) || crate::texpack::stream_name(&pages.keys[s].0).is_some() {
                continue;
            }
            pages.atlas.free(s);
            pages.keys[s] = (String::new(), 0, 0, false);
            freed = true;
        }
        if !freed {
            return None;
        }
        pages.key = crate::texpack::set_key_of(pages.keys.iter().map(|k| (k.0.as_str(), k.1, k.2, k.3)));
        pages.info = std::sync::Arc::new(pages.atlas.info());
        Some(pages.info.clone())
    }

    /// The slots that hold a texture now.
    pub fn texture_slots(&self) -> Vec<i32> {
        self.pages.lock().unwrap().as_ref().map_or_else(Vec::new, |p| (0..p.atlas.places.len()).filter(|&s| p.atlas.holds(s)).map(|s| s as i32).collect())
    }

    /// The slot of the texture of `key` (`scene::Texture::key_of`) in the uploaded scene's pages, if they have it.
    pub fn texture_slot(&self, key: &str) -> Option<i32> {
        self.pages.lock().unwrap().as_ref()?.keys.iter().position(|k| !k.0.is_empty() && k.0 == key).map(|s| s as i32)
    }

    /// New pixels for the texture in `slot`, written over the old ones in the pages: where their size in the pages
    /// and their wrap are the same. False, and nothing written, where they are not (the texture is then placed as
    /// another: `place_texture`).
    pub fn rewrite_texture(&self, slot: i32, t: &crate::scene::Texture) -> bool {
        let mut cache = self.pages.lock().unwrap();
        let Some(pages) = cache.as_mut() else { return false };
        let Some(place) = pages.atlas.places.get(slot as usize).copied().filter(|_| pages.atlas.holds(slot as usize)) else { return false };
        if crate::texpack::content_size(t.width, t.height) != place.size || t.wrap != place.wrap || crate::texpack::stream_name(&t.key).is_some() {
            return false;
        }
        self.write_place(&pages.texture, &place, &t.rgba);
        pages.keys[slot as usize] = (t.key.clone(), t.width, t.height, t.wrap);
        pages.key = crate::texpack::set_key_of(pages.keys.iter().map(|k| (k.0.as_str(), k.1, k.2, k.3)));
        true
    }

    /// The pages' textures as they are now, by slot: (key, width, height, wrap), their side and their layers.
    #[cfg(test)]
    pub fn pages_state(&self) -> (Vec<(String, u32, u32, bool)>, u32, u32, Vec<crate::texpack::Place>) {
        let cache = self.pages.lock().unwrap();
        let p = cache.as_ref().expect("pages");
        (p.keys.clone(), p.atlas.side, p.atlas.layers(), p.atlas.places.clone())
    }

    pub(super) fn write_place(&self, pages: &wgpu::Texture, place: &crate::texpack::Place, img: &image::RgbaImage) {
        for l in crate::texpack::patch(place, img) {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: pages, mip_level: l.level, origin: wgpu::Origin3d { x: l.x, y: l.y, z: place.layer }, aspect: wgpu::TextureAspect::All },
                &l.rgba,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(l.width * 4), rows_per_image: Some(l.height) },
                wgpu::Extent3d { width: l.width, height: l.height, depth_or_array_layers: 1 },
            );
        }
    }

    /// New pixels for the stream texture `name` (world.rs `TextureSource::Stream`): written into its place in the
    /// texture pages, every mip level, before the next frame's passes. Nothing of the scene is rebuilt. True when the
    /// uploaded scene has the stream; the picture is kept either way, for the pages a later scene packs.
    pub fn write_stream(&self, name: &str, width: u32, height: u32, rgba: &[u8]) -> Result<bool> {
        let img = image::RgbaImage::from_raw(width, height, rgba.to_vec()).ok_or_else(|| anyhow::anyhow!("stream {name}: {} bytes are not {width}x{height} RGBA8 pixels", rgba.len()))?;
        let img = std::sync::Arc::new(img);
        self.streams.lock().unwrap().insert(name.to_string(), img.clone());
        let cache = self.pages.lock().unwrap();
        let Some(pages) = cache.as_ref() else { return Ok(false) };
        let mut found = false;
        for (n, place) in &pages.streams {
            if n == name {
                self.write_place(&pages.texture, place, &img);
                found = true;
            }
        }
        Ok(found)
    }


    pub(super) fn aabb_blas_bytes(&self, boxes: &wgpu::Buffer, count: u32) -> Option<u64> {
        #[cfg(target_vendor = "apple")]
        {
            use wgpu::hal::{api::Metal, Device as _};
            let d = unsafe { self.device.as_hal::<Metal>() }?;
            let b = unsafe { boxes.as_hal::<Metal>() }?;
            let entries = wgpu::hal::AccelerationStructureEntries::AABBs(vec![wgpu::hal::AccelerationStructureAABBs { buffer: Some(&*b), offset: 0, count, stride: 24, flags: wgpu::hal::AccelerationStructureGeometryFlags::OPAQUE }]);
            let s = unsafe { d.get_acceleration_structure_build_sizes(&wgpu::hal::GetAccelerationStructureBuildSizesDescriptor { entries: &entries, flags: wgpu::hal::AccelerationStructureBuildFlags::PREFER_FAST_TRACE }) };
            return Some(s.acceleration_structure_size);
        }
        #[allow(unreachable_code)]
        {
            let _ = (boxes, count);
            None
        }
    }

    /// Bytes Metal allocates for a triangle BLAS over geometries (first vertex, vertices, first triangle, triangles) of
    /// the vertices and the indices from word `index_first` of `words` (flagged opaque, as every triangle
    /// BLAS here; None on other backends).
    pub(super) fn tri_blas_bytes(&self, vertices: &wgpu::Buffer, words: &wgpu::Buffer, index_first: u32, parts: &[(u32, u32, u32, u32)]) -> Option<u64> {
        #[cfg(target_vendor = "apple")]
        {
            use wgpu::hal::{api::Metal, Device as _};
            let d = unsafe { self.device.as_hal::<Metal>() }?;
            let (b, i) = unsafe { (vertices.as_hal::<Metal>()?, words.as_hal::<Metal>()?) };
            let entries = wgpu::hal::AccelerationStructureEntries::Triangles(
                parts
                    .iter()
                    .map(|&(first_vertex, vertex_count, first, count)| wgpu::hal::AccelerationStructureTriangles {
                        vertex_buffer: Some(&*b),
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        first_vertex,
                        vertex_count,
                        vertex_stride: VERTEX_STRIDE,
                        indices: Some(wgpu::hal::AccelerationStructureTriangleIndices { format: wgpu::IndexFormat::Uint32, buffer: Some(&*i), offset: (index_first + first * 3) * 4, count: count * 3 }),
                        transform: None,
                        flags: wgpu::hal::AccelerationStructureGeometryFlags::OPAQUE,
                    })
                    .collect(),
            );
            let s = unsafe { d.get_acceleration_structure_build_sizes(&wgpu::hal::GetAccelerationStructureBuildSizesDescriptor { entries: &entries, flags: wgpu::hal::AccelerationStructureBuildFlags::PREFER_FAST_TRACE }) };
            return Some(s.acceleration_structure_size);
        }
        #[allow(unreachable_code)]
        {
            let _ = (vertices, words, index_first, parts);
            None
        }
    }

    /// The scene's 32-bit arrays (heap.rs `Stream`): the environment's CDF, the procedural region (scene::ProcLayout:
    /// headers and materials, then the geometries' blobs) and the vertex colours, each with its edit room
    /// (`room_words` after the region, as much of it as the binding limit leaves; `room_tris` triangles' colours).
    /// Written straight into the new buffer's mapping; the blobs are copied on the GPU from the last upload when its
    /// geometries are the same. Returns the heap, the region's words in use and the room it got.

    /// `old`'s contents in a new buffer of `size` bytes (its usage and label), copied on the GPU and submitted now, so
    /// writes queued after this land on the copy (live/edits.rs `edit_geometry` growing past its room).
    pub fn grown(&self, old: &wgpu::Buffer, size: u64, label: &str) -> wgpu::Buffer {
        let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: old.usage(), mapped_at_creation: false });
        let mut e = self.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(old, 0, &b, 0, old.size().min(size));
        self.queue.submit([e.finish()]);
        b
    }

    /// The TLAS again with room for `max` instances, its instances as they are (built with the edit's next build).
    pub fn grow_tlas(&self, accel: &mut Accel, max: usize) {
        let mut t = self.device.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: max as u32, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build });
        for (i, inst) in accel.tlas.get().iter().enumerate() {
            if let Some(inst) = inst {
                t[i] = Some(inst.clone());
            }
        }
        accel.tlas = t;
    }

    /// Mesh `k` (one an edit no longer draws) made again over `count` triangles from `first`: a new BLAS in its slot.
    pub fn set_mesh(&self, accel: &mut Accel, k: u32, first: usize, mesh: &crate::scene::InstMesh, sections: &[crate::scene::Section]) {
        let (blas, geo) = self.mesh_blas_for(first, mesh, sections);
        accel.meshes[k as usize] = blas;
        accel.packed[k as usize] = false;
        accel.mesh_geo[k as usize] = geo;
        accel.mesh_verts[k as usize] = (mesh.vfirst, mesh.vcount);
    }

    /// Mesh `k`, whose triangles an edit rewrote where they are, is to be built again: if its BLAS is the upload's
    /// compacted one, a new one in its slot with the same geometries (built fast, as an edit's: a geometry that is
    /// rewritten once is rewritten again). The TLAS instances of the mesh are to be placed again (`Top::place`):
    /// they hold the BLAS they were placed with.
    pub fn renew_mesh(&self, accel: &mut Accel, k: u32) {
        if std::mem::take(&mut accel.packed[k as usize]) {
            let sizes = accel.mesh_geo[k as usize].1.clone();
            accel.meshes[k as usize] = self.device.create_blas(&wgpu::CreateBlasDescriptor { label: Some("edit mesh"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build }, wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes });
        }
    }

    pub(super) fn mesh_blas_for(&self, first: usize, mesh: &crate::scene::InstMesh, sections: &[crate::scene::Section]) -> (wgpu::Blas, (Vec<(u32, u32)>, Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)) {
        let parts: Vec<(u32, u32)> = mesh.parts(sections).into_iter().map(|(at, count)| (first as u32 + at, count)).collect();
        let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = parts
            .iter()
            .map(|&(_, c)| wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: mesh.vcount.max(1),
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(c * 3),
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            })
            .collect();
        let blas = self.device.create_blas(&wgpu::CreateBlasDescriptor { label: Some("edit mesh"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build }, wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() });
        (blas, (parts, sizes))
    }

    /// A new instanced mesh over `count` triangles from GPU-order index `first` (in the edit room; live/edits.rs
    /// `edit_geometry`), its first `opaque` ones opaque: its BLAS, which the commit's build builds (`TopBuild::meshes`). Returns its index.
    pub fn add_mesh(&self, accel: &mut Accel, first: usize, mesh: &crate::scene::InstMesh, sections: &[crate::scene::Section]) -> u32 {
        // Built fast rather than traced fast (edits come every frame under destruction; the batches of pieces are rebuilt
        // every frame): `mesh_blas_for`.
        let (blas, geo) = self.mesh_blas_for(first, mesh, sections);
        accel.meshes.push(blas);
        accel.packed.push(false);
        accel.mesh_geo.push(geo);
        accel.mesh_verts.push((mesh.vfirst, mesh.vcount));
        accel.meshes.len() as u32 - 1
    }

    /// Instanced mesh `k`'s BLAS (a TLAS instance of it).
    pub fn mesh_blas(accel: &Accel, k: u32) -> &wgpu::Blas {
        &accel.meshes[k as usize]
    }

    /// The AABB BLAS of a procedural geometry's boxes (live/edits.rs `edit_geometry`): the one kept by its hash, the
    /// one this commit already made (`pending`), or a new one added to `pending` (`TopBuild::procs`).
    pub fn proc_blas(&self, blob: &crate::procasset::ProcBlob, pending: &mut Vec<PendingProc>) -> wgpu::Blas {
        if let Some((blas, _)) = self.proc_blases.lock().unwrap().get(&blob.hash) {
            return blas.clone();
        }
        if let Some(p) = pending.iter().find(|p| p.hash == blob.hash) {
            return p.blas.clone();
        }
        let d = &self.device;
        let size = wgpu::BlasAABBGeometrySizeDescriptor { primitive_count: (blob.boxes.len() / 6) as u32, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE };
        let blas = d.create_blas(&wgpu::CreateBlasDescriptor { label: Some("proc"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build }, wgpu::BlasGeometrySizeDescriptors::AABBs { descriptors: vec![size.clone()] });
        let boxes = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("proc boxes"), contents: bytemuck::cast_slice(&blob.boxes), usage: wgpu::BufferUsages::BLAS_INPUT });
        let bytes = self.aabb_blas_bytes(&boxes, size.primitive_count).unwrap_or(0);
        pending.push(PendingProc { hash: blob.hash, blas: blas.clone(), boxes, size, bytes });
        blas
    }

    /// The scene's bind group (group 0: pathtrace.wgsl's declarations, the layout `Gpu::new` makes).

    /// unit that is nowhere); nothing was written, and the caller rebuilds the scene.
    pub fn retop(&self, units: &mut crate::units::Units, nodes: &wgpu::Buffer) -> std::result::Result<(), String> {
        let top = units.top()?;
        if !top.is_empty() {
            self.queue.write_buffer(nodes, units.layout.top_first as u64 * 32, bytemuck::cast_slice(&top));
        }
        Ok(())
    }

    /// A mesh tree's nodes into the node buffer at its root (`Units::add_tree` placed it).
    pub fn write_tree(&self, nodes: &wgpu::Buffer, root: u32, tree: &crate::units::MeshTree) {
        self.write_nodes(nodes, root, &tree.nodes);
    }

    /// A tree's nodes written again where they lie (its boxes taken again, `units::refit`: as many, the same shape).
    pub fn write_nodes(&self, nodes: &wgpu::Buffer, root: u32, tree: &[crate::bvh::GpuNode]) {
        self.queue.write_buffer(nodes, root as u64 * 32, bytemuck::cast_slice(tree));
    }

    /// A freed mesh tree's nodes (`Units::drop_tree`: its root and length) are room again: leaves that end a walk
    /// (`units::FILL`), as the room was laid out. (No unit names them: `Units::top` holds that. This is so that the
    /// room never holds a part of an old tree beside a part of a new one.)
    pub fn fill_tree(&self, nodes: &wgpu::Buffer, (root, len): (u32, u32)) {
        self.queue.write_buffer(nodes, root as u64 * 32, bytemuck::cast_slice(&vec![crate::units::FILL; len as usize]));
    }

    /// What a commit left to build above the triangles, once. Hardware traversal: the BLASes named and the TLAS in one
    /// call: on Metal a TLAS built apart from a BLAS it references, in the next submit too, can see it unbuilt and
    /// lose its instance until the TLAS is next built (tests/render/skinning-shared-pose-live). Software traversal:
    /// the top tree over the units as they are now; Err: none can be made (`retop`), nothing was written, and the
    /// caller rebuilds the scene.
    pub fn build_top(&self, up: &mut Uploaded, b: TopBuild) -> std::result::Result<(), String> {
        match Top::of(&mut up.accel, &mut up.units) {
            Some(Top::Hw(accel)) => {
                let mut meshes = b.meshes;
                meshes.sort_unstable();
                meshes.dedup();
                let mut entries = mesh_entries(accel, &meshes);
                entries.extend(b.procs.iter().map(|p| wgpu::BlasBuildEntry { blas: &p.blas, geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry { size: &p.size, stride: 24, aabb_buffer: &p.boxes, primitive_offset: 0 }]) }));
                let mut e = self.device.create_command_encoder(&Default::default());
                e.build_acceleration_structures(entries.iter(), [&accel.tlas]);
                self.queue.submit([e.finish()]);
                drop(entries);
                // Built: kept for reuse (a commit that falls back never builds, and a BLAS never built must not be).
                self.proc_blases.lock().unwrap().extend(b.procs.into_iter().map(|p| (p.hash, (p.blas, p.bytes))));
                Ok(())
            }
            Some(Top::Sw(units)) => self.retop(units, &up.bg_parts.nodes),
            None => Ok(()),
        }
    }

}

#[cfg(test)]
mod camera_domain_tests {
    use super::*;
    use crate::scene::{mesh_bits, INST_CAMERA_ONLY, ROW_UNSAMPLED};

    #[test]
    fn camera_only_is_not_a_non_shadow_caster() {
        let mut rows = [[0u32; 4]; 2];
        assert_eq!(mesh_bits(&mut rows, false), 0);
        assert_eq!(mesh_mask(0, true, false), 1);
        assert_eq!(mesh_mask(0, false, false), 2);
        let bits = mesh_bits(&mut rows, true);
        assert_eq!(bits, INST_CAMERA_ONLY);
        assert!(rows.iter().all(|r| r[3] & ROW_UNSAMPLED != 0));
        assert_eq!(mesh_mask(bits, true, false), 4);
        assert_eq!(mesh_mask(bits, false, false) & 3, 0);
        assert_eq!(mesh_mask(bits, true, true), 0);
    }
}
