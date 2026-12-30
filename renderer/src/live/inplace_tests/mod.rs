//! An edit the live view takes in place leaves it as a build of the edited world does: no rebuild, the same
//! parameters and kernel variant, the same picture. So does another size. (GPU tests: skipped without a GPU.)

use super::*;
use crate::world::{Geometry, Kind, Settings};
use glam::Vec3;

/// A wall, a panel before it and an emissive quad that lights both, a directional light (20), no sky; camera 4.
fn world() -> World {
    let mut w = World::default();
    let mat = |color: f32, emissive: f32| serde_json::from_value(serde_json::json!({ "name": "m", "color": [color, color * 0.5, color], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 1, 1], "emissiveIntensity": emissive, "doubleSided": true })).unwrap();
    w.set_material(1, mat(0.8, 0.0));
    w.set_material(5, mat(0.0, 40.0));
    let quad = |s: f32| Geometry { positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] };
    w.set_geometry(2, quad(1.0)).unwrap();
    w.set_geometry(3, quad(0.25)).unwrap();
    let mesh = |geometry, material| Kind::Mesh { geometry, material, own_blas: false, materials: vec![] };
    w.set_object(10, "wall".into(), None, mesh(2, 1), true, false).unwrap();
    w.set_object(11, "panel".into(), None, mesh(3, 1), true, false).unwrap();
    w.set_transform(11, Vec3::new(-0.4, 0.0, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_object(12, "lamp".into(), None, mesh(3, 5), true, false).unwrap();
    w.set_transform(12, Vec3::new(0.6, 0.3, 1.5), glam::Quat::from_rotation_y(2.6), Vec3::ONE).unwrap();
    // (A mesh of two sections behind the camera: an instance's rows are not at its record's index, here and for
    // everything an edit places after.)
    w.set_geometry(9, Geometry { groups: vec![[0, 3, 0], [3, 3, 1]], ..quad(0.05) }).unwrap();
    w.set_object(9, "two".into(), None, Kind::Mesh { geometry: 9, material: 1, own_blas: false, materials: vec![1, 1] }, true, false).unwrap();
    w.set_transform(9, Vec3::new(0.0, 0.0, 9.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let sun = serde_json::from_value(serde_json::json!({ "type": "directional", "color": [1.0, 0.9, 0.8], "castShadow": true, "intensity": 2.0, "angularDiameter": 0.5 })).unwrap();
    w.set_object(20, "sun".into(), None, Kind::Light(sun), true, false).unwrap();
    w.set_transform(20, Vec3::ZERO, glam::Quat::from_rotation_x(-0.5) * glam::Quat::from_rotation_y(0.4), Vec3::ONE).unwrap();
    w.set_object(4, "camera".into(), None, Kind::Camera(camera(50.0, None, manual(0.0))), true, false).unwrap();
    w.set_transform(4, Vec3::new(0.0, 0.0, 5.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_settings(Settings { camera: Some(4), ..Default::default() });
    w
}

fn sky(v: serde_json::Value) -> crate::desc::Sky {
    serde_json::from_value(v).unwrap()
}

/// An atmosphere whose sun is light 20.
fn atmosphere(dynamic: bool) -> serde_json::Value {
    serde_json::json!({ "type": "atmosphere", "sun": 20, "groundAlbedo": [0.3, 0.3, 0.3], "rayleighScale": 1, "mieScale": 1, "mieAnisotropy": 0.8, "skyLightIntensity": 1, "dynamic": dynamic })
}

/// The dynamic atmosphere of a planet seen from `altitude` m, with aerial perspective.
fn planet(altitude: f32) -> serde_json::Value {
    let mut a = atmosphere(true);
    a["altitude"] = serde_json::json!(altitude);
    a["aerial"] = serde_json::json!(1.0);
    a
}

fn manual(ev: f32) -> serde_json::Value {
    serde_json::json!({ "mode": "manual", "ev100": ev })
}

fn camera(fov: f32, dof: Option<f32>, exposure: serde_json::Value) -> crate::desc::Camera {
    let mut c = serde_json::json!({ "fov": fov, "near": 0.1, "far": 100, "exposure": exposure });
    if let Some(focus) = dof {
        c["dof"] = serde_json::json!({ "focusDistance": focus, "fStop": 1.4, "sensorWidth": 36 });
    }
    serde_json::from_value(c).unwrap()
}

/// A view's state: the kernel's parameters whole (as words; not the camera's four vectors and the size, which the frame
/// writes from the view), and what else these edits reach: the lights' table and the sun, the sky's map, what the passes after
/// the kernel take. (After a frame: the frame writes the light LOD's reference.)
fn state(c: &LiveCore) -> (Vec<u32>, String) {
    let (s, v, sky) = (&c.sc, &c.view, &c.env.sky);
    let rest = format!(
        "features {:#x} | sun {:?} lights {:?} | environment {:?} sky {:?} {} {} | exposure {} {:?} | {:?} {:?} | post {} {:?} {} {:?} {:?} {:?} {:?} {:?} {:?} | {}",
        s.up.kernel.features, s.tables.retained.sun, bytemuck::cast_slice::<_, u32>(&s.tables.lights),
        // (Not the altitude the sky was baked for: a view keeps its sky when its camera moves, a build bakes anew.)
        c.env.settings, sky.map, sky.floor, sky.cover,
        v.exposure, v.exposure_settings, v.camera, v.dof,
        c.post_key, c.bloom, c.vignette, c.post, c.lens, c.lens2, c.lens3, c.post_shaders, c.blur, c.scene_name
    );
    assert_eq!((std::mem::offset_of!(gpu::Params, cam_pos), std::mem::offset_of!(gpu::Params, size) + 16), (0, FRAME_WORDS * 4), "the camera's vectors and the size are the parameters' first");
    (bytemuck::cast_slice::<_, u32>(bytemuck::bytes_of(&s.base))[FRAME_WORDS..].to_vec(), rest)
}

/// The parameters' words the frame writes from the view: the camera's four vectors, the size.
const FRAME_WORDS: usize = 20;

/// Holds a view that took an edit in place to one built from the edited world.
fn same_state(what: &str, live: &LiveCore, fresh: &LiveCore) {
    let ((a, ra), (b, rb)) = (state(live), state(fresh));
    let words: Vec<usize> = (0..a.len()).filter(|&k| a[k] != b[k]).map(|k| k + FRAME_WORDS).collect();
    assert!(words.is_empty(), "{what}: the kernel's parameters differ from a build's at words {words:?}");
    assert_eq!(ra, rb, "{what}: the view's state against a build's");
}

/// The output (BGRA8) after `frames` frames in lockstep.
fn picture(core: &mut LiveCore, frames: u32) -> Vec<u8> {
    core.fixed_dt = Some(1.0 / 60.0);
    for _ in 0..frames {
        core.render(1, |_, _| {});
    }
    let (d, out) = (&core.g.device, &core.targets.out);
    let to = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: out.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut e = d.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(out, 0, &to, 0, out.size());
    core.g.queue.submit([e.finish()]);
    to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = to.slice(..).get_mapped_range().unwrap().to_vec();
    bytes
}

/// Whether rows `at .. at + n` are the room's to give again (a hole holds them, or they are past what is in use): what
/// an object an edit placed gives back when it goes.
fn rows_free(c: &LiveCore, at: u32, n: u32) -> bool {
    let rows = &c.sc.edit.rows;
    at as usize >= rows.end || rows.free.iter().any(|(&start, &len)| start <= at as usize && (at + n) as usize <= start + len)
}

/// The view without its histories (the radiance cache emptied, the frames' histories reset), as a new view is.
fn forget(core: &mut LiveCore) {
    core.empty_cache();
    core.reset = true;
}

/// Whether the rays see the instance at `record`: by its mask above the triangles, or its unit.
fn seen_by_rays(c: &LiveCore, record: u32) -> bool {
    match (&c.sc.up.accel, &c.sc.up.units) {
        (Some(a), _) => a.tlas[record as usize].as_ref().is_some_and(|t| t.mask != 0),
        (None, Some(u)) => u.slots.get(record as usize).copied().flatten().is_some_and(|x| !x.hidden),
        _ => false,
    }
}

/// Part of a GPU buffer, read back.
pub(super) fn read_back<T: bytemuck::Pod>(c: &LiveCore, b: &wgpu::Buffer, at: u64, bytes: u64) -> Vec<T> {
    let to = c.g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut e = c.g.device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(b, at, &to, 0, bytes);
    c.g.queue.submit([e.finish()]);
    to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    c.g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let words = bytemuck::pod_collect_to_vec(&to.slice(..).get_mapped_range().unwrap());
    words
}

/// Triangles as the kernel reads them (through their indices): a triangle's corners (9 numbers), their normals (9),
/// their UVs (6), its first vertex's tangent (4; zeros: none), its row (4 words), and its corners' positions of the
/// previous frame (9; a mesh that deforms).
#[derive(Default)]
struct Triangles {
    p: Vec<f32>,
    n: Vec<f32>,
    uv: Vec<f32>,
    t: Vec<f32>,
    rows: Vec<u32>,
    prev: Vec<f32>,
}

/// `n` triangles from `first` as the GPU has them, their vertices counted from `base`; their previous positions from
/// `prev` on (None: not read). Software traversal: each one's leaf is held to the triangle its indices name (v0, e1,
/// e2, bit for bit), and `rows` has the leaves' ids as a row (a mesh's: its section, -, -, its index there).
fn triangles_on_gpu(c: &LiveCore, first: u64, n: u64, base: u32, prev: Option<u32>) -> Triangles {
    use crate::heap::Stream;
    let up = &c.sc.up;
    let index: Vec<u32> = read_back(c, &up.words.buffer, up.words.at(Stream::Indices) + first * 12, n * 12);
    let vertices: Vec<crate::indexed::Vertex> = read_back(c, &up.vertices, 0, up.vertices.size());
    let mut rows = vec![];
    if !c.g.hwrt {
        let size = crate::indexed::LEAF_BYTES as u64;
        let leaves: Vec<crate::indexed::Leaf> = read_back(c, &up.bg_parts.leaves, first * size, n * size);
        let bits = |l: &crate::indexed::Leaf| l.map(|r| r.map(f32::to_bits));
        for (j, (l, tri)) in leaves.iter().zip(index.chunks_exact(3)).enumerate() {
            let p = |k: usize| glam::Vec3A::from_slice(&vertices[(base + tri[k]) as usize][0][..3]);
            let ids = [l[0][3].to_bits(), l[1][3].to_bits()];
            assert_eq!(bits(l), bits(&crate::indexed::leaf([p(0), p(1), p(2)], ids)), "triangle {}: its leaf is the triangle its indices name", first + j as u64);
            rows.extend([ids[0], 0, 0, ids[1]]);
        }
    }
    let before: Vec<crate::indexed::Vertex> = prev.map_or(vec![], |_| read_back(c, &up.prev_vertices, 0, up.prev_vertices.size()));
    let mut out = Triangles { rows, ..Default::default() };
    for tri in index.chunks_exact(3) {
        for &i in tri {
            let v = &vertices[(base + i) as usize];
            out.p.extend(&v[0][..3]);
            out.n.extend(&v[1][..3]);
            out.uv.extend([v[0][3], v[1][3]]);
            out.t.extend(v[2]);
            if let Some(p) = prev {
                out.prev.extend(&before[(p + i) as usize][0][..3]);
            }
        }
    }
    out
}

/// A skinned model's mesh as the CPU skin gives it for a pose, in the same form: a normal where the model has one
/// (else zeros: the triangle's own is made where it is hit), a tangent a corner where the model has them.
fn skinned_on_cpu(c: &LiveCore, sk: &scene::Skinned, a: &crate::desc::Animation) -> Triangles {
    let tris = scene::model_gltf(&sk.uri, Path::new("..")).unwrap().triangles(glam::Mat4::IDENTITY, None, Some(a)).unwrap();
    let (model, index) = &c.sc.skins[sk.source as usize];
    let has = |j: usize, k: usize, bit: u32| model[index[j][k] as usize].t[3].to_bits() & bit != 0;
    let mut out = Triangles::default();
    for (j, &(k, section, rank)) in sk.order.iter().enumerate() {
        let q = &tris[k as usize];
        for corner in 0..3 {
            out.p.extend(q.p[corner].to_array());
            out.n.extend(if has(j, corner, crate::skin::CORNER_NORMAL) { q.n[corner].to_array() } else { [0.0; 3] });
            out.uv.extend(q.uv[corner].to_array());
            out.t.extend(match q.tangent.filter(|_| has(j, corner, crate::skin::CORNER_TANGENT)) {
                Some(t) => [t[corner].0.x, t[corner].0.y, t[corner].0.z, t[corner].1],
                None => [0.0; 4],
            });
        }
        out.rows.extend([section, 0, 0, rank]);
    }
    out
}

/// Numbers within a rounding of each other.
fn same_numbers(what: &str, got: &[f32], want: &[f32], stride: usize) {
    assert_eq!(got.len(), want.len(), "{what}: its length");
    for (i, (g, x)) in got.iter().zip(want).enumerate() {
        assert!((g - x).abs() <= 2e-5 * x.abs().max(1.0), "{what}: number {} of triangle {}: {g} ({:#x}), the CPU's {x} ({:#x})", i % stride, i / stride, g.to_bits(), x.to_bits());
    }
}

/// A posed skinned model's mesh on the GPU against the CPU skin of `now` (corners, normals, UVs, tangents), its
/// vertices' previous positions against that of `before`, and the mesh as the CPU has it when asked (`name`: its
/// node). Its record has where its vertices and their previous positions are, and that its mesh deforms. Which
/// section a triangle is in and its index there: under software traversal the tree's rows, word for word; under
/// hardware traversal the triangle is its section's first (its instance's row's) and its index on. The CPU's corners.
fn skinned_is_the_cpus(what: &str, c: &LiveCore, sk: &scene::Skinned, name: &str, now: &crate::desc::Animation, before: &crate::desc::Animation) -> Vec<f32> {
    let (inst, record, mesh) = (&c.sc.instances[sk.instance as usize], &c.sc.gpu_instances[sk.instance as usize], &c.sc.meshes[sk.mesh as usize]);
    assert_eq!((record.n[2][3].to_bits(), record.info[2], inst.verts), (inst.prev, mesh.vfirst, mesh.vfirst), "{what}: the record has where the mesh's vertices and their previous positions are");
    let got = triangles_on_gpu(c, record.info[0] as u64, sk.order.len() as u64, inst.verts, Some(inst.prev));
    let want = skinned_on_cpu(c, sk, now);
    same_numbers(&format!("{what}: the corners"), &got.p, &want.p, 9);
    same_numbers(&format!("{what}: the normals"), &got.n, &want.n, 9);
    same_numbers(&format!("{what}: the UVs"), &got.uv, &want.uv, 6);
    same_numbers(&format!("{what}: the tangents"), &got.t, &want.t, 12);
    assert!(record.n[1][3].to_bits() & scene::INST_DEFORMS != 0 && inst.bits & scene::INST_DEFORMS != 0, "{what}: the record says its mesh deforms");
    if c.g.hwrt {
        for (j, &(_, section, rank)) in sk.order.iter().enumerate() {
            assert_eq!(c.sc.rows[(inst.rows + section) as usize][1] + rank, record.info[0] + j as u32, "{what}: triangle {j} is its section's first and its index on (section {section}, index {rank})");
        }
    } else {
        assert_eq!(got.rows, want.rows, "{what}: the tree's rows (a triangle's section, -, -, its index in the section)");
    }
    same_numbers(&format!("{what}: the previous frame's positions"), &got.prev, &skinned_on_cpu(c, sk, before).p, 9);
    let asked: Vec<f32> = c.node_tris(name).iter().flatten().flat_map(|p| p.to_array()).collect();
    let placed: Vec<f32> = want.p.chunks_exact(3).flat_map(|p| inst.world.transform_point3(Vec3::new(p[0], p[1], p[2])).to_array()).collect();
    same_numbers(&format!("{what}: the mesh as the CPU has it when asked"), &asked, &placed, 9);
    want.p
}

/// An object's mesh on the GPU, read through its triangles' indices from its instance's first vertex, is the mesh
/// the CPU has (its corners, bit for bit); its record and its mesh agree on where its vertices are.
fn mesh_is_the_cpus(what: &str, c: &LiveCore, id: u32) {
    let i = c.sc.tables.retained.instance(id).expect("an instance").instance as usize;
    let (inst, record) = (&c.sc.instances[i], &c.sc.gpu_instances[i]);
    let m = c.sc.meshes[inst.mesh as usize];
    assert_eq!((record.info[2], inst.verts), (m.vfirst, m.vfirst), "{what}: the record has the mesh's first vertex");
    let got = triangles_on_gpu(c, record.info[0] as u64, m.count as u64, inst.verts, None);
    let want: Vec<f32> = c.sc.pool_tris[m.first as usize..(m.first + m.count) as usize].iter().flatten().flat_map(|p| p.to_array()).collect();
    assert_eq!(got.p, want, "{what}: the mesh's corners through its indices");
}

/// Mean absolute difference of two pictures, in 8-bit steps.
fn apart(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>() / a.len() as f64
}

/// The mean of a picture's colour bytes (BGRA8, 96 pixels a row) over the pixels x0..x1 of the rows y0..y1.
fn region_mean(p: &[u8], [x0, y0, x1, y1]: [usize; 4]) -> f64 {
    assert_eq!(p.len(), 96 * 54 * 4);
    let sum: f64 = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (y * 96 + x) * 4)).map(|k| p[k] as f64 + p[k + 1] as f64 + p[k + 2] as f64).sum();
    sum / (3 * (x1 - x0) * (y1 - y0)) as f64
}

/// A world of a white wall (2 m, at z = 0), a black sky and a camera before the wall at `z`, with three materials:
/// 1 white, 2 black, 3 as given.
fn wall_world(z: f32, third: serde_json::Value) -> World {
    let json = |v: serde_json::Value| serde_json::from_value::<crate::desc::Material>(v).unwrap();
    let plain = |c: f32| serde_json::json!({ "name": "m", "color": [c, c, c], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
    let mut w = World::default();
    w.set_environment(crate::desc::Environment { sky: sky(serde_json::json!({ "type": "color", "color": [0.0, 0.0, 0.0], "intensity": 0, "skyLightIntensity": 0 })), ..w.environment.clone() });
    w.set_material(1, json(plain(0.8)));
    w.set_material(2, json(plain(0.0)));
    w.set_material(3, json(third));
    w.set_geometry(1, Geometry { positions: vec![-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
    w.set_object(10, "wall".into(), None, Kind::Mesh { geometry: 1, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_object(4, "camera".into(), None, Kind::Camera(camera(50.0, None, manual(0.0))), true, false).unwrap();
    w.set_transform(4, Vec3::new(0.0, 0.0, z), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_settings(Settings { camera: Some(4), ..Default::default() });
    w
}

/// Triangles as a geometry of corners of their own, with one normal.
fn soup(t: &[[[f32; 3]; 3]], normal: [f32; 3], groups: Vec<[u32; 3]>) -> Geometry {
    Geometry { positions: t.iter().flatten().flatten().copied().collect(), normals: normal.repeat(3 * t.len()), uvs: vec![0.0; 6 * t.len()], indices: (0..3 * t.len() as u32).collect(), groups, colors: vec![] }
}

/// A wall with a dark triangle and three emitting ones close before it, at right angles to each other (one parallel
/// to the wall, one upright, one level): one mesh of two sections (the emitters its second), or with `apart` a mesh
/// each. (At right angles: light sampling picks between emitters of one material by power, so a ray's weight for
/// one read as another's differs by their cosines alone. Three: whichever entry a wrong index names, one of the
/// first two is not it.)
fn emitters_world(apart: bool) -> World {
    let dark = [[-0.95, -0.95, 0.05], [-0.8, -0.95, 0.05], [-0.8, -0.8, 0.05]];
    let lit = [[[-0.4, -0.1, 0.12], [-0.1, -0.1, 0.12], [-0.25, 0.16, 0.12]], [[0.3, -0.65, 0.02], [0.3, -0.35, 0.02], [0.3, -0.5, 0.3]], [[0.4, 0.6, 0.02], [0.8, 0.6, 0.02], [0.6, 0.6, 0.3]]];
    let mut w = wall_world(2.6, serde_json::json!({ "name": "glow", "color": [0, 0, 0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 1, 1], "emissiveIntensity": 1.5, "doubleSided": true }));
    if apart {
        for (k, (t, material)) in [(dark, 2), (lit[0], 3), (lit[1], 3), (lit[2], 3)].into_iter().enumerate() {
            w.set_geometry(20 + k as u32, soup(&[t], [0.0, 0.0, 1.0], vec![])).unwrap();
            w.set_object(20 + k as u32, format!("part{k}"), None, Kind::Mesh { geometry: 20 + k as u32, material, own_blas: false, materials: vec![] }, true, false).unwrap();
        }
    } else {
        w.set_geometry(20, soup(&[dark, lit[0], lit[1], lit[2]], [0.0, 0.0, 1.0], vec![[0, 3, 0], [3, 9, 1]])).unwrap();
        w.set_object(20, "lamps".into(), None, Kind::Mesh { geometry: 20, material: 2, own_blas: false, materials: vec![2, 3] }, true, false).unwrap();
    }
    w
}

/// The wall beside `emitters_world`'s first two emitters, in a picture of 96 x 54: x0, y0, x1, y1.
const BESIDE_EMITTERS: [[usize; 4]; 2] = [[34, 19, 50, 35], [49, 33, 61, 44]];


/// 直接编辑涂层后可能立刻出图，期间没有世界提交代为刷新特性位。
#[test]
#[ignore = "需要离屏硬件光追"]
fn first_coating_cutout_applies_without_world_commit() {
    let w = world();
    let gpu = gpu::Gpu::new().unwrap();
    let presets = crate::default_presets_dir();
    let mut core = LiveCore::new(gpu, &w, Path::new("."), &presets, 96, 54).unwrap();
    let mut state = core.surface_state(&SurfaceId::World(1)).unwrap();
    assert_eq!(core.sc.up.kernel.features & gpu::F_MASKED, 0);

    // 故意使用贴图而非整面透明，避免空材质剔除直接移走实例。
    let mut mask = state.source.clone();
    mask.cutoff = 0.9;
    mask.maps[0] = Some(std::sync::Arc::new(image::RgbaImage::from_pixel(
        8, 8, image::Rgba([255, 255, 255, 192]),
    )));
    core.set_coating(&w, &mut state, &mask).unwrap();
    assert_ne!(core.sc.up.kernel.features & gpu::F_MASKED, 0);
    assert_eq!(core.more_features.get(), 0, "不应把本次特性遗留给下一次提交");
    let sample = |core: &mut LiveCore| {
        core.render(1, |_, _| {});
        let rgb = core.read_hdr().unwrap();
        rgb[3 * (27 * 96 + 48)]
    };
    let hidden = sample(&mut core);
    mask.cutoff = 0.5;
    core.set_coating(&w, &mut state, &mask).unwrap();
    let visible = sample(&mut core);
    println!("直接编辑首个遮罩：背景 {hidden:.4}，墙面 {visible:.4}");
    assert!(visible > hidden + 0.05);
}

/// 灯与墙之间一块黑卡，不挡相机。直接换底色透明度时遮罩缓存不再有效，
/// 让启用快表的光路与同一场景逐次求材质的光路比较，不能靠让灯消失过关。
#[test]
#[ignore = "需要离屏光追"]
fn edited_cutout_lights_the_receiver_without_a_map() {
    let mut w = wall_world(2.6, serde_json::json!({
        "name": "panel", "color": [0, 0, 0], "opacity": 1, "metalness": 0, "roughness": 1,
        "emissive": [1, 1, 1], "emissiveIntensity": 80, "doubleSided": true
    }));
    for (id, name, mat, x, z, half) in [(11, "card", 2, 0.4, 0.5, 0.23), (12, "panel", 3, 0.8, 1.0, 0.16)] {
        let mesh = Kind::Mesh { geometry: 1, material: mat, own_blas: false, materials: vec![] };
        w.set_object(id, name.into(), None, mesh, true, false).unwrap();
        w.set_transform(id, Vec3::new(x, 0., z), glam::Quat::from_rotation_y(std::f32::consts::PI), Vec3::splat(half)).unwrap();
    }
    let gpu = gpu::Gpu::new().unwrap();
    let mut core = LiveCore::new(gpu, &w, Path::new("."), &crate::default_presets_dir(), 96, 54).unwrap();
    // 固定步长让 choose_kernel 当帧切到指定的近似位；原生底片不混入邻域重建。
    core.fixed_dt = Some(1. / 60.);
    core.set_scale(1.);
    core.path_film = true;
    core.bounces = 1;
    let mut state = core.surface_state(&SurfaceId::World(2)).unwrap();
    let mut card = state.source.clone();
    card.cutoff = 0.5;
    card.maps[0] = Some(std::sync::Arc::new(image::RgbaImage::from_pixel(
        8, 8, image::Rgba([255, 255, 255, 192]),
    )));
    let sample = |core: &mut LiveCore, approx: u32| {
        core.sc.up.kernel.approx = approx;
        forget(core);
        core.reset_history();
        let mut red = 0.;
        for _ in 0..8 {
            core.render(1, |_, _| {});
            let hdr = core.read_hdr().unwrap();
            for y in 25..29 {
                for x in 46..50 {
                    red += hdr[3 * (y * 96 + x)];
                }
            }
        }
        red / (8. * 16.)
    };
    let live = gpu::A_CUTOUT_PATHS | gpu::A_CUTOUT_EMITTERS;
    core.set_coating(&w, &mut state, &card).unwrap();
    let blocked = sample(&mut core, live);
    card.base[3] = 0.4;
    core.set_coating(&w, &mut state, &card).unwrap();
    let open = sample(&mut core, live);
    let exact = sample(&mut core, live & !gpu::A_CUTOUT_EMITTERS);
    card.base[3] = 1.;
    core.set_coating(&w, &mut state, &card).unwrap();
    let restored = sample(&mut core, live);
    println!("受光墙红通道：遮挡 {blocked:.4}，编辑后 {open:.4}，逐次求值 {exact:.4}，恢复 {restored:.4}");
    assert!(exact > 0.1 && blocked < 0.1 * exact && restored < 0.1 * exact);
    assert!((open - exact).abs() < 0.15 * exact, "无快表不等于遮光");
}

/// 等功率的两块灯板照亮漫反射墙。灯在相机两侧，所有像素只看得见墙。
/// 两候选分层应覆盖两块板；若重复选了同一侧，墙的两端会有很大的逐帧方差。
#[test]
#[ignore = "需要离屏硬件光追，读取重建前的单帧样本"]
fn fixed_sensor_stratifies_emitters_without_losing_energy() -> anyhow::Result<()> {
    let mut w = wall_world(1.0, serde_json::json!({
        "name":"panel", "color":[0,0,0], "opacity":1, "metalness":0, "roughness":1,
        "emissive":[1,1,1], "emissiveIntensity":20, "doubleSided":true
    }));
    for (id, x) in [(11, -0.8), (12, 0.8)] {
        let mesh = Kind::Mesh { geometry: 1, material: 3, own_blas: false, materials: vec![] };
        w.set_object(id, format!("panel{id}"), None, mesh, true, false)?;
        w.set_transform(id, Vec3::new(x, 0.0, 0.9), glam::Quat::IDENTITY, Vec3::splat(0.09))?;
    }
    const N: usize = 64 * 64;
    const FRAMES: usize = 32;
    let mut c = LiveCore::new(gpu::Gpu::new()?, &w, Path::new("."), &crate::default_presets_dir(), 64, 64)?;
    c.set_scale(1.0);
    c.bounces = 1;
    let measure = |c: &mut LiveCore, adaptive, reuse: bool| {
        c.adaptive_direct = adaptive;
        c.reset_history();
        // 每像素单独累计，不能把墙面本身的明暗变化计入噪声。
        let mut moments = vec![(0.0, 0.0); N];
        for _ in 0..FRAMES {
            if !reuse { c.emitter_guide_ready = false; }
            c.render_sensor(SensorHistory::Progressive, |_, _| {});
            let samples = read_back::<[f32; 20]>(c, &c.targets.accum, 0, N as u64 * gpu::SAMPLE_BYTES);
            for ((sum, sum2), p) in moments.iter_mut().zip(samples) {
                let y = f64::from(p[0]); // 白光、灰墙，读取去噪前漫反射的一路即可。
                *sum += y;
                *sum2 += y * y;
            }
        }
        let n = FRAMES as f64;
        let mean = moments.iter().map(|(s, _)| s).sum::<f64>() / (N as f64 * n);
        let variance = moments.iter().map(|(s, q)| q - s * s / n).sum::<f64>() / (N as f64 * (n - 1.0));
        (mean, variance)
    };
    let (full, vf) = measure(&mut c, false, false);
    let (stratified, vs) = measure(&mut c, true, true);
    eprintln!("双灯墙面：均值 {full:.7} → {stratified:.7}，逐像素时间方差 {vf:.9} → {vs:.9}");
    assert!(full > 0.0 && (stratified / full - 1.0).abs() < 0.01);
    assert!(vs > 0.0 && vs < vf, "分层应减少等功率双灯重复选取的波动");

    // 挡住左灯而不挡相机。两组每帧都作相同分层，只切换上一帧统计是否可读。
    let screen = Kind::Mesh { geometry: 1, material: 2, own_blas: false, materials: vec![] };
    w.set_object(13, "screen".into(), None, screen, true, false)?;
    w.set_transform(13, Vec3::new(-0.72, 0.0, 0.81), glam::Quat::IDENTITY, Vec3::splat(0.2))?;
    let mut blocked = LiveCore::new(gpu::Gpu::new()?, &w, Path::new("."), &crate::default_presets_dir(), 64, 64)?;
    blocked.set_scale(1.0);
    blocked.bounces = 1;
    let (cold, vc) = measure(&mut blocked, true, false);
    let (guided, vg) = measure(&mut blocked, true, true);
    eprintln!("单侧遮挡：均值 {cold:.7} → {guided:.7}，逐像素时间方差 {vc:.9} → {vg:.9}");
    assert!((cold / full - 0.5).abs() < 0.02, "黑卡应只遮住一盏灯");
    assert!((guided / cold - 1.0).abs() < 0.02, "复用可见性改变了亮度");
    assert!(vg > 0.0 && vg < vc, "历史应减少被挡样本占用的阴影射线");
    assert!(blocked.emitter_guide_ready);
    blocked.render_sensor(SensorHistory::Responsive, |_, _| {});
    assert!(!blocked.emitter_guide_ready);
    blocked.render_sensor(SensorHistory::Progressive, |_, _| {});
    assert!(blocked.emitter_guide_ready);
    blocked.reset_history();
    assert!(!blocked.emitter_guide_ready);
    Ok(())
}

mod assets_media;
mod emitters_instances;
mod meshes_materials;
mod pipeline_radiance;
mod poses_skinning;

use assets_media::weights_as_the_cpus;
use emitters_instances::{kernel_total, list_is_its_triangles, lit_as_a_build, strip};
