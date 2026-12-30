//! A scene loaded for the live view (`load_scene`, `LoadedScene`), and the worker threads its loading and its
//! dynamic sky use (`DynamicSky`).

use super::*;

pub(super) struct LoadedScene {
    pub(super) source_images: Vec<std::sync::Arc<image::RgbaImage>>,
    /// Load phases (parse, bvh, sky, accel build, upload) in ms.
    pub(super) timings: Vec<(String, f64)>,
    /// The meshes' triangles (model space) and their placements, kept on the CPU for picking and selection outlines.
    /// (A mesh the GPU skins has its build's pose here, but for its triangles that which a new pose places:
    /// `repose_skinned`. `LiveCore::mesh_tris` has the mesh as it is now.)
    pub(super) pool_tris: Vec<[glam::Vec3A; 3]>,
    /// The vertices that move, the first and how many (`indexed::Indexed::dynamic`); by skin source, the model's
    /// vertices its meshes are skinned from and their triangles' indices (`Indexed::skins`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) dynamic_verts: (u32, u32),
    pub(super) skins: Vec<(Vec<crate::skin::SkinCorner>, Vec<[u32; 3]>)>,
    /// Software traversal with units: the shape of each skin source's meshes' trees (`scene::Scene::skin_trees`): a
    /// new pose takes a tree's boxes again from its vertices as posed (live/edits.rs `repose_skinned`).
    pub(super) skin_trees: Vec<Vec<crate::bvh::GpuNode>>,
    /// Software traversal: each pool triangle's section and its index in it (a unit's tree orders its mesh's
    /// triangles; live/edits.rs `mesh_places`). Empty under hardware traversal, where they lie by section.
    pub(super) pool_place: Vec<[u32; 2]>,
    pub(super) meshes: Vec<scene::InstMesh>,
    pub(super) instances: Vec<scene::Instance>,
    /// The meshes' sections and the instances' rows as the GPU has them (`scene::Scene::sections`, `rows`); what an
    /// edit places takes its rows from the room (`EditState::take_rows`).
    pub(super) sections: Vec<scene::Section>,
    pub(super) rows: Vec<scene::Row>,
    /// What each run of the cutouts' maps was made from (`cutout::Maps::runs`): a row whose material has changed in
    /// that loses its run (live/edits.rs `forget_stale_maps`).
    pub(super) cutout_runs: std::collections::HashMap<u32, [u32; 7]>,
    /// The instances' kernel records as uploaded (movable ones are rewritten when they move), then the procedural
    /// objects' (from `proc_first`).
    pub(super) gpu_instances: Vec<scene::GpuInstance>,
    /// Procedural geometry (moves, picking): the record `proc_first` + j is `procs[j]`'s, as record i is
    /// `instances[i]`'s. Both hold what edits place too, at its record (hidden fillers at the records between).
    pub(super) procs: Vec<scene::ProcObject>,
    pub(super) proc_first: usize,
    /// Some object's move is an instance's transform (`Retained::moves_instances`: kept where the proxies change,
    /// here and in a geometry edit): the frame's kernel then writes motion vectors.
    pub(super) moving_instances: bool,
    /// Kernel features of the scene's structure (gpu::instance_features), which edits cannot change.
    pub(super) instance_features: u32,
    pub(super) name: String,
    pub(super) triangles: usize,
    /// Bounding-box diagonal of the loaded scene's finite geometry (m; 0 when empty), for scale-free camera-cut checks.
    pub(super) extent: f32,
    pub(super) up: gpu::Uploaded,
    pub(super) base: gpu::Params,
    pub(super) fixed_emitter_budget: bool,
    /// 与本次上传的对象槽同寿命；重建后必须按新槽重新绑定。
    pub(super) camera_clips: Option<camera_clips::Layout>,
    /// GPU table copies that parameter edits rewrite in place (`commit`).
    pub(super) tables: tables::Tables,
    /// Kernel feature inputs of the scene as a whole: whether it has textures, whether it has material functions,
    pub(super) fixed_features: (bool, bool),
    /// The scene's material functions (name, code, helpers), each at its number (`Retained::shaders`): the build's
    /// by name, one that came while the scene runs after them (`set_functions`).
    pub(super) shaders: Vec<(String, String, String)>,
    /// The materials of translucent particles' triangles: their functions are the translucency pass's.
    pub(super) translucent_mats: Vec<u32>,
    /// The functions of those materials the scene's kernel was made with (`LiveCore::remake_functions`).
    pub(super) translucent_used: std::collections::BTreeSet<i32>,
    /// The scene's volume functions (name, code, helpers), each at its number: the build's by name, one that came
    /// while the scene runs after them (`set_volume_functions`).
    pub(super) volume_fns: Vec<(String, String, String)>,
    /// Where in-place geometry edits write next (`edit_geometry`); a rebuild starts it afresh.
    pub(super) edit: EditState,
    /// The light list's path codes as the GPU has them (`GpuEmitterTri::code`, by emitter): the upload's, then what
    /// `write_emitters` wrote, which writes only those that changed since.
    pub(super) codes_sent: Vec<u32>,
}

/// A planet's viewer altitude, when the sky has one (`desc::Sky::Atmosphere::altitude`).
pub(super) fn sky_altitude(sky: &scene::SkyData) -> Option<f32> {
    match sky {
        scene::SkyData::Atmosphere { altitude, .. } => *altitude,
        _ => None,
    }
}

/// Cores the sky's worker thread bakes with: the rest stay with the frame (scripts, uploads, the GPU's driver).
pub(super) const SKY_THREADS: usize = 3;

/// An atmosphere whose sun moves while the scene runs (time of day). The sun's light is rewritten in place at every
/// move, its direction and its colour through the atmosphere (`sky::sun_illuminance`, no bake needed), which carries
/// the direct light and the shadows. The sky's radiance (the environment map and its sampling CDF) is baked again on a
/// worker thread with `SKY_THREADS` cores, the newest sun first, and lands with a later frame (`take_sky`): the sky
/// trails the sun by one bake (~10–40 ms at `sky::DYNAMIC_SKY`). Lockstep runs wait for it, so they repeat.
pub(super) struct DynamicSky {
    pub(super) atm: Arc<crate::sky::Atmosphere>,
    pub(super) ask: mpsc::Sender<SkyAsk>,
    pub(super) done: mpsc::Receiver<SkyBaked>,
}

/// A bake asked of the worker: the sun's direction, its illuminance above the atmosphere, the cloud cover, the
/// viewer's altitude (m: a planet's, `SkyAtmosphere.altitude`, or the camera's when the sky was built).
pub(super) type SkyAsk = (glam::Vec3, glam::Vec3, f32, f32);

/// What the worker baked: the environment map, its CDF, its brightest texel, the limb's row (`sky::SkyBake::horizon_v`).
pub(super) type SkyBaked = (gpu::EnvMap, Vec<f32>, f32, f32);

impl DynamicSky {
    pub(super) fn new(world: &World, (w, h): (u32, u32)) -> Option<DynamicSky> {
        let crate::desc::Sky::Atmosphere { rayleigh_scale, mie_scale, mie_anisotropy, ground_albedo, glow, horizon_glow, sun: Some(_), altitude, .. } = &world.environment.sky else {
            return None;
        };
        let horizon = if altitude.is_some() { crate::sky::Horizon::Planet } else { crate::sky::Horizon::Level };
        let atm = Arc::new(crate::sky::Atmosphere::earth(*rayleigh_scale, *mie_scale, *mie_anisotropy, glam::Vec3::from(*ground_albedo)));
        let glow = crate::sky::glow_of(glow, horizon_glow);
        let (ask, asked) = mpsc::channel::<SkyAsk>();
        let (tx, done) = mpsc::channel();
        let a = atm.clone();
        std::thread::Builder::new()
            .name("sky bake".into())
            .spawn(move || {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(SKY_THREADS).build().ok();
                let tables = match &pool {
                    Some(p) => p.install(|| crate::sky::SkyTables::new(&a)),
                    None => crate::sky::SkyTables::new(&a),
                };
                let bake = |sun: SkyAsk| {
                    let b = crate::sky::bake_atmosphere_tables(&a, &tables, sun.0, sun.1, sun.3, w, h, glow, sun.2, horizon);
                    let env = gpu::EnvMap { width: b.width, height: b.height, texels: b.texels };
                    let cdf = crate::build_env_cdf(&env);
                    let max = env.texels.iter().map(|t| 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2]).fold(0.0f32, f32::max);
                    (env, cdf, max, b.horizon_v)
                };
                // The newest sun only: bakes asked for while one ran are stale.
                while let Ok(mut sun) = asked.recv() {
                    while let Ok(s) = asked.try_recv() {
                        sun = s;
                    }
                    let out = match &pool {
                        Some(p) => p.install(|| bake(sun)),
                        None => bake(sun),
                    };
                    if tx.send(out).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(DynamicSky { atm, ask, done })
    }
}

pub(super) fn load_scene(g: &gpu::Gpu, world: &World, assets: &Path, presets: &Path, w: u32, h: u32, targets: &Targets) -> Result<(LoadedScene, ViewState, Environment)> {
    let t0 = Instant::now();
    let mut sc = scene::build(world, assets, presets, None)?;
    anyhow::ensure!(g.hwrt || !sc.instances.iter().any(|i| i.bits & scene::INST_CAMERA_ONLY != 0), "相机独占网格需要硬件光追");
    sc.width = w;
    sc.height = h;
    // Emitters its edits add get a light-tree subtree of their own (ROADMAP § 6 step 4).
    // (Software traversal with units edits in place as hardware traversal does: `units_wanted`.)
    sc.emitter_slot = gpu::EditRoom::editable(&sc, g.hwrt || crate::units_wanted(g.hwrt, &sc));
    let mut timings = vec![("build_ms".to_string(), t0.elapsed().as_secs_f64() * 1000.0)];
    let mut prep = crate::prepare(g, &mut sc, &mut timings);
    let kernel = g.scene_kernel(&sc);
    // 场景无关管线集 的可见性查询只接受三角形，程序包围盒必须在发布场景前拒绝。
    if g.scene_independent().is_some() && (!sc.procs.is_empty() || !kernel.functions.is_empty() || !kernel.geometry_functions.is_empty() || !kernel.volume_functions.is_empty() || !sc.particles.is_empty() || !sc.gpu_particles.is_empty()) {
        anyhow::bail!("场景无关管线集 不接受场景注入着色器或粒子程序");
    }
    let passes = if g.scene_independent().is_none() {
        let passes = g.viewport_passes(&kernel, false, false);
        g.warm_kernel(&kernel, &passes, false);
        Some(passes)
    } else { None };
    let mut tables = tables::Tables::new(&sc, std::mem::take(&mut prep.emitter_tris), prep.light_tree.take());
    // (THREERT_EDIT_REBUILD=1: every edit rebuilds, a material that starts emitting too: the A/B.)
    tables.emit_in_place = std::env::var("THREERT_EDIT_REBUILD").map_or(true, |v| v != "1");
    tables.moving_mats = std::mem::take(&mut prep.moving_mats);
    let fixed_features = (!sc.textures.is_empty(), !sc.shaders.is_empty());
    let shaders = sc.shaders.clone();
    let volume_fns = sc.volume_fns.clone();
    let translucent_mats = sc.translucent_mats();
    let translucent_used = translucent_mats.iter().filter_map(|&m| sc.materials.get(m as usize)).map(|m| m.tex1[3] - 1).filter(|&f| f >= 0).collect();
    // (The light tree is the tables' by now: its nodes from there.)
    // (The codes the upload writes with the list: `write_emitters` sends those that change after.)
    let codes_sent: Vec<u32> = prep.gpu_emitter_tris.iter().map(|t| t.code).collect();
    let up = g.upload_kernel(kernel, &sc, &targets.accum, bytemuck::cast_slice(&prep.nodes), &prep.emitters, &prep.gpu_emitter_tris, &prep.emitter_runs, crate::ltree::nodes_of(tables.light_tree.as_ref()), &prep.env, &prep.env_cdf, &prep.energy, &mut timings)?;
    if let Some(passes) = passes {
        let _ = g.pipeline(&up.kernel, true);
        for pass in passes { let _ = g.kernel_pass(&up.kernel, pass); }
    }
    let env = Environment {
        sky: SkyState { map: (prep.env.width, prep.env.height), altitude: sky_altitude(&sc.sky).unwrap_or(sc.camera.position.y.max(0.0)), floor: prep.env_nee_floor, cover: sc.environment.cloud_cover, worker: None },
        settings: sc.environment.clone(),
    };
    let view = ViewState::new(&sc.camera, Arc::new(sc.preset.clone()));
    let mut base = prep.params;
    // The live view's own count of light-tree candidates at camera hits (ltree.rs `RIS_LIVE`).
    let emitter_budget = crate::ltree::live_candidates_override();
    if base.ltree[3] > 0.5 {
        base.ltree[3] = emitter_budget.unwrap_or(crate::ltree::RIS_LIVE) as f32;
    }
    base.ltile[3] = super::LIST_CANDIDATES;
    base.cam_fwd[3] = w as f32 / h as f32;
    let instance_features = gpu::instance_features(&sc);
    let pool_place: Vec<[u32; 2]> = if up.units.is_some() { sc.pool_attrs.iter().map(|a| [a.uv[3].to_bits(), a.x[3].to_bits()]).collect() } else { vec![] };
    let (pool_tris, meshes, instances) = (std::mem::take(&mut sc.pool_tris), std::mem::take(&mut sc.meshes), std::mem::take(&mut sc.instances));
    let skin_trees = if up.units.is_some() { std::mem::take(&mut sc.skin_trees) } else { vec![] };
    // (The vertices and the indices themselves are the GPU's now.)
    let ix = std::mem::take(&mut sc.indexed);
    let (vertices, dynamic_verts, skins) = (ix.vertices.len(), ix.dynamic, ix.skins);
    let (sections, rows) = (std::mem::take(&mut sc.sections), std::mem::take(&mut sc.rows));
    let cutout_runs = std::mem::take(&mut sc.cutout_runs);
    let mut gpu_instances = std::mem::take(&mut sc.gpu_instances);
    let proc_first = gpu_instances.len();
    gpu_instances.extend_from_slice(&sc.proc_records);
    let procs = std::mem::take(&mut sc.procs);
    // (A proxy's index in `procs` is the build's: nothing between the build and here may take one out.)
    assert!(tables.retained.proxies.iter().all(|(id, p)| !matches!(p.draw, scene::Draw::Procedural(j) if procs.get(j as usize).map(|q| q.node) != Some(*id))), "a procedural object's proxy names another's place");
    let triangles = sc.stats.get("triangles").map_or(0, |t| *t as usize);
    let extent = {
        let mut lo = glam::Vec3A::splat(f32::INFINITY);
        let mut hi = glam::Vec3A::splat(f32::NEG_INFINITY);
        for inst in instances.iter().filter(|i| !i.hidden) {
            if let Some(m) = meshes.get(inst.mesh as usize) {
                for cx in [m.lo.x, m.hi.x] {
                    for cy in [m.lo.y, m.hi.y] {
                        for cz in [m.lo.z, m.hi.z] {
                            let wp = inst.world.transform_point3a(glam::Vec3A::new(cx, cy, cz));
                            if wp.is_finite() {
                                lo = lo.min(wp);
                                hi = hi.max(wp);
                            }
                        }
                    }
                }
            }
        }
        for p in procs.iter().filter(|p| !p.hidden) {
            for cx in [p.lo[0], p.hi[0]] {
                for cy in [p.lo[1], p.hi[1]] {
                    for cz in [p.lo[2], p.hi[2]] {
                        let wp = p.world.transform_point3a(glam::Vec3A::new(cx, cy, cz));
                        if wp.is_finite() {
                            lo = lo.min(wp);
                            hi = hi.max(wp);
                        }
                    }
                }
            }
        }
        let d = hi - lo;
        if d.is_finite() && d.min_element() >= 0.0 { d.length() } else { 0.0 }
    };
    let blobs = sc.proc_layout.as_ref().map_or_else(Default::default, |l| l.blobs.iter().map(|(b, off)| (b.hash, l.head.len() + off)).collect());
    // (A record's TLAS instance is at it: model instances, then procedural objects, then the room's.)
    let room_base = (prep.tri_verts.len() / 3, gpu_instances.len(), tables.objects.len() / tables.stride, up.region_words);
    let room = up.room;
    let mut users: std::collections::HashMap<u32, u32> = Default::default();
    for i in &instances {
        *users.entry(i.mesh).or_default() += 1;
    }
    let managed = tables.retained.own_mesh.values().copied().collect();
    let edit = EditState {
        tris: Holes::new(room_base.0, room_base.0 + room.tris),
        records: Holes::new(room_base.1, room_base.1 + room.records),
        objects: Holes::new(room_base.2, room_base.2 + room.objects),
        word: room_base.3,
        word_cap: room_base.3 + room.proc_words,
        users,
        managed,
        dead_meshes: vec![],
        remade: Default::default(),
        grows: 0,
        rebind: false,
        base: room_base,
        rows: Holes::new(rows.len(), rows.len() + room.records),
        row_runs: Default::default(),
        blobs,
        // (The previous positions at the build: the vertices that move. No room: it grows with the first deforming
        // mesh an edit places.)
        prev: Holes::new(dynamic_verts.1 as usize, dynamic_verts.1 as usize),
        // (Three vertices a triangle of the room: `Gpu::upload`.)
        verts: Holes::new(vertices, vertices + room.tris * 3),
        free_skinned: vec![],
    };
    Ok((LoadedScene { camera_clips: None, source_images: sc.textures.iter().map(|t|t.rgba.clone()).collect(), timings, triangles, extent, pool_tris, dynamic_verts, skins, skin_trees, pool_place, meshes, instances, sections, rows, cutout_runs, gpu_instances, procs, proc_first, moving_instances: tables.retained.moves_instances(), instance_features, name: sc.name.clone(), up, base, fixed_emitter_budget: emitter_budget.is_some(), tables, fixed_features, shaders, translucent_mats, translucent_used, volume_fns, edit, codes_sent }, view, env))
}
