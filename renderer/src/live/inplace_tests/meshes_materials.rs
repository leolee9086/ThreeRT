use super::*;

/// 画面右下角的同一块平墙：相机到墙的轴向距离为 5 m，与工作块中心无关。
#[test]
#[ignore = "requires native hardware ray queries"]
fn scene_independent_tile_projection() {
    let mut w = world();
    w.set_transform(10, Vec3::ZERO, glam::Quat::IDENTITY, Vec3::splat(20.)).unwrap();
    let g = gpu::Gpu::new_with(gpu::GpuOptions { pipelines: gpu::PipelineMode::SceneIndependent, ..gpu::GpuOptions::from_env() }).unwrap();
    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 128, 128).unwrap();
    live.path_film = true;
    for origin in [[384, 128], [320, 96]] {
        live.begin_film_window(origin, [512, 256]).unwrap();
        // 每个工作窗独立重启采样序列。与 L.state.x 一致，读刚写入的半区，
        // 不能用跨窗口累加的全局帧号。奇数帧后换窗，同时检查两半的轮换。
        for done in 1..=3 {
            live.render(1, |_, _| {});
            assert_eq!(live.frame.wrapping_sub(live.film_epoch), done);
            let gb = live.targets.buf("gbuffer");
            let pixel = (done & 1) * 128 * 128 + (192 - origin[1]) * 128 + (432 - origin[0]);
            let bytes = read_back::<u8>(&live, &gb.buffer, gb.offset + u64::from(pixel) * 8, 8);
            let z = half::f16::from_le_bytes([bytes[4], bytes[5]]).to_f32();
            eprintln!("tile={origin:?} sample={done} depth={z}");
            assert!((z - 5.).abs() < 0.02, "tile={origin:?} sample={done} depth={z}");
        }
    }
}

// 较粗的金属板反射相机背后的墙；直接读延迟队列，不能只从材质猜测分支覆盖。
#[test]
#[ignore = "requires native hardware ray queries"]
fn scene_independent_reflection_finish() {
    let mut w = world();
    let mut metal = w.materials[&1].clone();
    metal.metalness = 1.0;
    metal.roughness = 0.18;
    w.set_material(77, metal);
    w.set_object(10, "reflector".into(), None, Kind::Mesh { geometry: 2, material: 77, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(10, Vec3::ZERO, glam::Quat::IDENTITY, Vec3::splat(4.)).unwrap();
    w.set_object(78, "receiver".into(), None, Kind::Mesh { geometry: 2, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(78, Vec3::new(0., 0., 6.), glam::Quat::from_rotation_y(std::f32::consts::PI), Vec3::splat(12.)).unwrap();
    let g = gpu::Gpu::new_with(gpu::GpuOptions { pipelines: gpu::PipelineMode::SceneIndependent, ..gpu::GpuOptions::from_env() }).unwrap();
    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 640, 360).unwrap();
    picture(&mut live, 32);
    for i in 0..7 {
        let t = std::time::Instant::now();
        let img = picture(&mut live, 32);
        eprintln!("reflect_batch={i} ms_frame={:.4}", t.elapsed().as_secs_f64() * 1000. / 32.);
        if let Some(dir) = std::env::var_os("THREERT_REFLECTION_AUDIT") {
            std::fs::write(Path::new(&dir).join(format!("{i}.bgra")), img).unwrap();
        }
    }
    // Deferred：16 字节计数头，之后每条六个 vec4，首向量 y 为 DF_* 标志。
    let out = &live.targets.kernel.deferred.as_ref().unwrap().buffer;
    let d = &live.g.device;
    let to = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: out.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut e = d.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(out, 0, &to, 0, out.size());
    live.g.queue.submit([e.finish()]);
    to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = to.slice(..).get_mapped_range().unwrap();
    let count = u32::from_le_bytes(mapped[..4].try_into().unwrap()) as usize;
    assert!(count <= (mapped.len()-16)/96);
    let mut hits = [0usize; 2];
    for rec in mapped[16..].chunks_exact(96).take(count) {
        let flags = u32::from_le_bytes(rec[4..8].try_into().unwrap());
        if flags & 6 == 6 { hits[(flags & 1) as usize] += 1; }
    }
    eprintln!("reflect_records={count} nontrain={} train={}", hits[0], hits[1]);
    assert!(hits.iter().all(|&n| n > 0));
}


/// A material that starts emitting in place lights the instances of the meshes that have it as a build lights them: a
/// mesh of that material alone that two objects share, one of them movable (and moved afterwards: its new emitters
/// follow it), a mesh of two materials of which the other emitted already (its instance's run of the light list
/// grows), and a mesh added in place of a material nothing had. With and without a light tree. After each: no rebuild,
/// the light list is its triangles, the weights and the picture are a build's. A material an instanced object has too
/// rebuilds, one added in place as well.
#[test]
fn a_material_that_starts_emitting_lights_its_meshes_instances_as_a_build_does() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let late = |emissive: f32| serde_json::from_value(serde_json::json!({ "name": "late", "color": [0.2, 0.2, 0.2], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1.0, 0.6, 0.3], "emissiveIntensity": emissive, "doubleSided": true })).unwrap();
    for tree in [false, true] {
        let mut w = world();
        // (The sun away: the meshes will light the scene.)
        w.set_visible(20, false).unwrap();
        w.set_material(6, late(0.0));
        // Sixteen quads in a row in one geometry, four to a group, the groups by turns of the lamp's material, which
        // emits, and of the late one; the geometry has the quads out of the row's order (so that a mesh tree orders a
        // section's triangles its own way under software traversal).
        let (mut positions, mut indices) = (vec![], vec![]);
        for q in 0..16u32 {
            let x = -0.48 + 0.06 * ((q * 7) % 16) as f32;
            positions.extend([x, -0.15, 0.0, x + 0.06, -0.15, 0.0, x + 0.06, 0.15, 0.0, x, 0.15, 0.0]);
            indices.extend([0, 1, 2, 0, 2, 3].map(|i| 4 * q + i));
        }
        let groups = (0..4u32).map(|k| [24 * k, 24, k % 2]).collect();
        // (And the same quads without groups, for the mesh added in place below: one section of 32 triangles.)
        w.set_geometry(8, Geometry { positions: positions.clone(), normals: [0.0, 0.0, 1.0].repeat(64), uvs: vec![0.0; 128], indices: indices.clone(), groups: vec![], colors: vec![] }).unwrap();
        w.set_geometry(7, Geometry { positions, normals: [0.0, 0.0, 1.0].repeat(64), uvs: vec![0.0; 128], indices, groups, colors: vec![] }).unwrap();
        let mesh = |geometry, material, materials| Kind::Mesh { geometry, material, own_blas: false, materials };
        w.set_object(13, "one".into(), None, mesh(3, 6, vec![]), true, false).unwrap();
        w.set_transform(13, Vec3::new(-0.6, -0.5, 0.8), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(33, "third".into(), None, mesh(3, 6, vec![]), true, false).unwrap();
        w.set_transform(33, Vec3::new(-0.1, -0.1, 1.2), glam::Quat::from_rotation_y(-0.4), Vec3::ONE).unwrap();
        w.set_object(14, "other".into(), None, mesh(3, 6, vec![]), true, true).unwrap();
        w.set_transform(14, Vec3::new(0.5, -0.5, 0.9), glam::Quat::from_rotation_y(0.5), Vec3::ONE).unwrap();
        w.set_object(15, "two".into(), None, mesh(7, 5, vec![5, 6]), true, false).unwrap();
        w.set_transform(15, Vec3::new(0.0, 0.6, 0.7), glam::Quat::from_rotation_x(-0.3), Vec3::ONE).unwrap();
        // A material a mesh has and an instanced object too, and one nothing has yet; a mesh the scene says it edits
        // (room for one added in place).
        w.set_material(7, late(0.0));
        w.set_material(8, late(0.0));
        w.set_material(9, late(0.0));
        w.set_object(32, "nine".into(), None, mesh(3, 9, vec![]), true, false).unwrap();
        w.set_transform(32, Vec3::new(-0.9, -0.1, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(26, "both".into(), None, mesh(3, 7, vec![]), true, false).unwrap();
        w.set_transform(26, Vec3::new(-0.9, 0.6, 0.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(27, "copies".into(), None, Kind::Instanced { geometry: 3, procedural: false, materials: vec![7], capacity: 1 }, true, false).unwrap();
        w.set_instances(27, 1, Some(glam::Mat4::from_translation(Vec3::new(0.9, 0.6, 0.6)).to_cols_array().to_vec()), None, None).unwrap();
        w.set_object(28, "own".into(), None, Kind::Mesh { geometry: 3, material: 1, own_blas: true, materials: vec![] }, true, false).unwrap();
        w.set_transform(28, Vec3::new(0.9, -0.1, 0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        if tree {
            strip(&mut w);
        }
        let mut live = match open(&w) {
            Ok(c) => c,
            Err(e) => return eprintln!("skipped: {e}"),
        };
        w.take_changes();
        picture(&mut live, 4);
        let with = if tree { "with" } else { "without" };
        let mesh_of = |c: &LiveCore, id: u32| c.sc.instances[c.sc.tables.retained.instance(id).expect("a mesh is an instance").instance as usize].mesh;
        assert_eq!(mesh_of(&live, 13), mesh_of(&live, 14), "the two objects share their mesh");
        let two = mesh_of(&live, 15) as usize;
        let emitters_of = |c: &LiveCore, id: u32| {
            let i = &c.sc.instances[c.sc.tables.retained.instance(id).unwrap().instance as usize];
            let m = c.sc.meshes[i.mesh as usize];
            scene::rows_emitters(m.sections(&c.sc.sections), &c.sc.rows[i.rows as usize..][..m.sect_count as usize], &c.sc.tables.materials)
        };
        assert_eq!((live.sc.meshes[two].count, live.sc.meshes[two].sect_count, emitters_of(&live, 15)), (32, 4, 16), "the mesh of two materials, a section a group: one emits");
        // (A third object of the shared mesh, hidden when the material starts: it has its emitters when it is shown.)
        w.set_visible(33, false).unwrap();
        assert!(!live.commit(&mut w).unwrap(), "a mesh hidden, {with} a light tree: in place ({:?})", live.fallback);
        w.set_material(6, late(30.0));
        let what = format!("a material started emitting in place, {with} a light tree");
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert_eq!((emitters_of(&live, 15), emitters_of(&live, 13), emitters_of(&live, 14)), (32, 2, 2), "{what}: the instances' emitters");
        list_is_its_triangles(&what, &live);
        let moving = |c: &LiveCore, id: u32| {
            let r = c.sc.tables.retained.instance(id).unwrap().instance;
            c.sc.tables.emitter_tris.iter().filter(|e| e.inst == r && e.area > 0.0).map(|e| e.moves).collect::<Vec<_>>()
        };
        assert_eq!((moving(&live, 13), moving(&live, 14)), (vec![false; 2], vec![true; 2]), "{what}: the movable one's emitters move");
        lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        w.set_visible(33, true).unwrap();
        let what = format!("a mesh hidden when its material started emitting, shown, {with} a light tree");
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        list_is_its_triangles(&what, &live);
        lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        // (A mesh of many triangles added in place: under software traversal its tree orders them its own way.)
        w.set_object(29, "added".into(), None, Kind::Mesh { geometry: 8, material: 8, own_blas: true, materials: vec![] }, true, false).unwrap();
        w.set_transform(29, Vec3::new(-0.2, 0.1, 1.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        assert!(!live.commit(&mut w).unwrap(), "a mesh added, {with} a light tree: in place ({:?})", live.fallback);
        w.set_material(8, late(20.0));
        let what = format!("the material of a mesh added in place started emitting, {with} a light tree");
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        list_is_its_triangles(&what, &live);
        lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        // A material an instanced object added in place has too: its copy's emitters, as the meshes'.
        if live.g.hwrt {
            w.set_object(31, "more".into(), None, Kind::Instanced { geometry: 3, procedural: false, materials: vec![9], capacity: 1 }, true, false).unwrap();
            w.set_instances(31, 1, Some(glam::Mat4::from_translation(Vec3::new(0.4, 0.2, 1.1)).to_cols_array().to_vec()), None, None).unwrap();
            assert!(!live.commit(&mut w).unwrap(), "an instanced object added, {with} a light tree: in place ({:?})", live.fallback);
            w.set_material(9, late(30.0));
            let what = format!("a material an instanced object added in place has too started emitting, {with} a light tree");
            assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
            list_is_its_triangles(&what, &live);
            lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        }
        // One an instanced object of the build has too: its copies', a copy that is not shown at no weight.
        w.set_material(7, late(30.0));
        let what = format!("a material an instanced object has too started emitting, {with} a light tree");
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        list_is_its_triangles(&what, &live);
        lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        w.set_transform(14, Vec3::new(0.2, -0.3, 1.2), glam::Quat::from_rotation_z(0.6), Vec3::ONE).unwrap();
        let what = format!("the movable one of them moved, {with} a light tree");
        assert!(!(live.commit(&mut w).unwrap() && live.g.hwrt), "{what}: in place ({:?})", live.fallback);
        list_is_its_triangles(&what, &live);
        // (A moving emitter's centre is not kept on the CPU: the picture alone.)
        forget(&mut live);
        let (a, b) = (picture(&mut live, 64), picture(&mut open(&w).unwrap(), 64));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
    }
}

/// A mesh hidden or shown by its `visible` is drawn and lit as a build draws it, in place: a still mesh, one that
/// emits, one hidden when the scene was built, a group of two, a movable one moved while it was hidden. With and
/// without a light tree. After each: no rebuild, the light list is its triangles, the weights and the picture are a
/// build's. So for what an edit places unseen: a mesh whose geometry changed while it was hidden, one added hidden,
/// one added without size.
#[test]
fn meshes_hidden_and_shown_in_place_are_drawn_as_a_build_draws_them() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let quad = |s: f32| Geometry { positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] };
    for tree in [false, true] {
        let mut w = world();
        let mesh = |geometry, material, own_blas| Kind::Mesh { geometry, material, own_blas, materials: vec![] };
        let place = |w: &mut World, id: u32, name: &str, parent: Option<u32>, kind: Kind, movable: bool, at: [f32; 3]| {
            w.set_object(id, name.into(), parent, kind, true, movable).unwrap();
            w.set_transform(id, Vec3::from(at), glam::Quat::from_rotation_y(0.3), Vec3::ONE).unwrap();
        };
        // A lamp hidden at the build, a group of two panels, a movable panel, a mesh the scene edits (a geometry of
        // its own).
        place(&mut w, 13, "late", None, mesh(3, 5, false), false, [-0.6, 0.6, 1.2]);
        // (Stretched: the area it has when it is shown is not its mesh's own.)
        w.set_transform(13, Vec3::new(-0.6, 0.6, 1.2), glam::Quat::from_rotation_y(0.3), Vec3::new(1.6, 0.6, 1.0)).unwrap();
        w.set_visible(13, false).unwrap();
        w.set_object(14, "group".into(), None, Kind::Group, true, false).unwrap();
        place(&mut w, 15, "a", Some(14), mesh(3, 1, false), false, [0.5, -0.5, 0.6]);
        place(&mut w, 16, "b", Some(14), mesh(3, 1, false), false, [0.0, -0.6, 0.9]);
        place(&mut w, 21, "mover", None, mesh(3, 1, false), true, [0.7, 0.5, 0.5]);
        w.set_geometry(8, quad(0.2)).unwrap();
        place(&mut w, 22, "own", None, mesh(8, 1, true), false, [-0.7, -0.5, 0.9]);
        if tree {
            strip(&mut w);
        }
        let mut live = match open(&w) {
            Ok(c) => c,
            Err(e) => return eprintln!("skipped: {e}"),
        };
        w.take_changes();
        picture(&mut live, 4);
        let with = if tree { "with" } else { "without" };
        let hidden = |c: &LiveCore, id: u32| {
            let i = &c.sc.instances[c.sc.tables.retained.instance(id).expect("a mesh is an instance").instance as usize];
            (i.hidden, i.masked)
        };
        assert_eq!((hidden(&live, 13), hidden(&live, 12)), ((true, true), (false, false)), "a mesh hidden at the build is an instance no ray sees");
        let emitters = |c: &LiveCore, id: u32| {
            let (t, r) = (&c.sc.tables, c.sc.tables.retained.instance(id).unwrap().instance);
            t.emitter_tris.iter().filter(|e| e.inst == r && e.area > 0.0).map(|e| (crate::emitter_power(e, &t.materials, &t.objects, t.stride) > 0.0, e.moves)).collect::<Vec<_>>()
        };
        assert_eq!((emitters(&live, 13), emitters(&live, 12)), (vec![(false, true); 2], vec![(true, false); 2]), "its emitters weigh nothing, and are the moving subtree's when it is shown");
        type Edit = (&'static str, Box<dyn Fn(&mut World)>);
        let show = |id: u32, on: bool| -> Box<dyn Fn(&mut World)> { Box::new(move |w| w.set_visible(id, on).unwrap()) };
        let edits: Vec<Edit> = vec![
            ("a panel hidden", show(11, false)),
            ("the panel shown", show(11, true)),
            ("the lamp hidden", show(12, false)),
            ("the lamp shown", show(12, true)),
            ("a lamp hidden at the build shown", show(13, true)),
            ("that lamp hidden again", show(13, false)),
            ("a group of two hidden", show(14, false)),
            ("the group shown", show(14, true)),
            ("a movable mesh hidden", show(21, false)),
            ("the movable mesh moved while hidden", Box::new(|w| w.set_transform(21, Vec3::new(-0.1, 0.2, 1.3), glam::Quat::from_rotation_z(0.4), Vec3::ONE).unwrap())),
            ("the movable mesh shown where it moved to", show(21, true)),
        ];
        for (what, edit) in &edits {
            let what = format!("{what}, {with} a light tree");
            edit(&mut w);
            let rebuilt = live.commit(&mut w).unwrap();
            // (Software traversal may rebuild for a move: the picture holds either way.)
            assert!(!rebuilt || (!live.g.hwrt && what.contains("moved")), "{what}: in place ({:?})", live.fallback);
            if live.sc.tables.emitter_tris.iter().any(|e| e.area > 0.0) {
                list_is_its_triangles(&what, &live);
            }
            // (Where each instance stands, hidden or not: its record's too.)
            for id in [11, 12, 13, 15, 16, 21] {
                let r = live.sc.tables.retained.instance(id).unwrap().instance as usize;
                let (at, rec) = (w.world_matrix(id), live.sc.gpu_instances[r].m);
                assert!(live.sc.instances[r].world.abs_diff_eq(at, 1e-5), "{what}: object {id}'s instance stands where the object does");
                let rows = at.transpose().to_cols_array();
                assert!(rec.iter().flatten().zip(&rows[..12]).all(|(a, b)| (a - b).abs() <= 1e-5), "{what}: object {id}'s record stands where the object does");
            }
            lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        }
        assert_eq!((hidden(&live, 13), hidden(&live, 11), hidden(&live, 21)), ((true, true), (false, false), (false, false)), "{with} a light tree: as the world has them");
        // An edit places a mesh that is hidden, or has no size, as the build does: an instance no ray sees. Its geometry
        // changed while it was hidden (its old mesh is left without a user), a mesh added hidden, one added without size:
        // each comes back in place. A hidden mesh removed takes its mesh's user with it.
        if live.g.hwrt {
            let mesh_of = |c: &LiveCore, id: u32| c.sc.instances[c.sc.tables.retained.instance(id).unwrap().instance as usize].mesh;
            w.set_visible(22, false).unwrap();
            assert!(!live.commit(&mut w).unwrap(), "a mesh the scene edits hidden, {with} a light tree: in place ({:?})", live.fallback);
            let its = mesh_of(&live, 22);
            w.set_geometry(8, quad(0.35)).unwrap();
            place(&mut w, 23, "added hidden", None, mesh(3, 5, false), false, [0.3, 0.6, 1.0]);
            w.set_visible(23, false).unwrap();
            w.set_object(24, "added without size".into(), None, mesh(3, 1, false), true, false).unwrap();
            w.set_transform(24, Vec3::new(0.6, -0.1, 0.8), glam::Quat::IDENTITY, Vec3::ZERO).unwrap();
            let what = format!("a hidden mesh's geometry changed, a mesh added hidden, one added without size, {with} a light tree");
            assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
            assert_eq!((hidden(&live, 22), hidden(&live, 23), hidden(&live, 24)), ((true, true), (true, true), (true, true)), "{what}: instances no ray sees");
            // (As many triangles as before: the mesh is written again where it was, and has its one user.)
            assert_eq!((mesh_of(&live, 22), live.sc.edit.users.get(&its).copied().unwrap_or(0)), (its, 1), "{what}: its mesh has its one user");
            lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
            let back: Vec<Edit> = vec![
                ("a mesh shown after its geometry changed while hidden", show(22, true)),
                ("a mesh added hidden shown", show(23, true)),
                ("a mesh added without size given one", Box::new(|w| w.set_transform(24, Vec3::new(0.6, -0.1, 0.8), glam::Quat::from_rotation_y(-0.3), Vec3::ONE).unwrap())),
                ("the added lamp hidden again", show(23, false)),
            ];
            for (what, edit) in &back {
                let what = format!("{what}, {with} a light tree");
                edit(&mut w);
                assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
                if live.sc.tables.emitter_tris.iter().any(|e| e.area > 0.0) {
                    list_is_its_triangles(&what, &live);
                }
                lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
            }
            let its = mesh_of(&live, 22);
            w.set_visible(22, false).unwrap();
            assert!(!live.commit(&mut w).unwrap(), "hidden once more, {with} a light tree: in place ({:?})", live.fallback);
            w.remove(22);
            let what = format!("a hidden mesh removed, {with} a light tree");
            assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
            assert_eq!(live.sc.edit.users.get(&its).copied().unwrap_or(0), 0, "{what}: its mesh has no user left");
            lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        }
    }
}

/// A still mesh's first move is its instance's, in place, and it moves in place from then on: one that emits (its
/// emitters are moving ones from now on), a plain one, a group of two, and a lamp built without size that is given
/// one. With and without a light tree. After each: no rebuild, the light list is its triangles, the picture is a
/// build's.
#[test]
fn a_still_mesh_moves_in_place_from_its_first_move() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    for tree in [false, true] {
        let mut w = world();
        let mesh = |geometry, material| Kind::Mesh { geometry, material, own_blas: false, materials: vec![] };
        w.set_object(14, "group".into(), None, Kind::Group, true, false).unwrap();
        for (id, at) in [(15, Vec3::new(0.5, -0.5, 0.6)), (16, Vec3::new(0.0, -0.6, 0.9))] {
            w.set_object(id, format!("o{id}"), Some(14), mesh(3, 1), true, false).unwrap();
            w.set_transform(id, at, glam::Quat::from_rotation_y(0.3), Vec3::ONE).unwrap();
        }
        // (A lamp built without size: an instance no ray sees, until it is given one.)
        w.set_object(18, "seed".into(), None, mesh(3, 5), true, false).unwrap();
        w.set_transform(18, Vec3::new(-0.7, -0.5, 1.1), glam::Quat::IDENTITY, Vec3::ZERO).unwrap();
        if tree {
            strip(&mut w);
        }
        let mut live = match open(&w) {
            Ok(c) => c,
            Err(e) => return eprintln!("skipped: {e}"),
        };
        w.take_changes();
        picture(&mut live, 4);
        let with = if tree { "with" } else { "without" };
        let moves = |c: &LiveCore, id: u32| {
            let i = c.sc.tables.retained.instance(id).expect("a mesh is an instance");
            (i.moves, c.sc.tables.emitter_tris.iter().filter(|e| e.inst == i.instance && e.area > 0.0).map(|e| e.moves).collect::<Vec<_>>())
        };
        assert_eq!((moves(&live, 12), moves(&live, 11).0, moves(&live, 15).0), ((false, vec![false; 2]), false, false), "still meshes, as built");
        let seed = &live.sc.instances[live.sc.tables.retained.instance(18).expect("a mesh without size is an instance").instance as usize];
        assert!(seed.hidden && seed.masked && seed.world.determinant() != 0.0, "built without size: unseen, at a point");
        type Edit = (&'static str, Box<dyn Fn(&mut World)>);
        let to = |id: u32, at: [f32; 3], turn: f32| -> Box<dyn Fn(&mut World)> { Box::new(move |w| w.set_transform(id, Vec3::from(at), glam::Quat::from_rotation_z(turn), Vec3::ONE).unwrap()) };
        let edits: Vec<Edit> = vec![
            ("the still lamp moved", to(12, [0.3, 0.5, 1.3], 0.4)),
            ("the lamp moved again", to(12, [-0.2, 0.4, 1.4], -0.2)),
            ("a still panel moved", to(11, [-0.6, 0.2, 0.7], 0.3)),
            ("a still group of two moved", to(14, [0.1, 0.15, 0.2], 0.2)),
            ("the group moved again", to(14, [-0.1, 0.1, 0.1], 0.0)),
            ("a lamp built without size given its size", to(18, [-0.7, -0.5, 1.1], 0.3)),
        ];
        for (what, edit) in &edits {
            let what = format!("{what}, {with} a light tree");
            edit(&mut w);
            let builds = live.top_builds;
            let rebuilt = live.commit(&mut w).unwrap();
            // (Software traversal without units has no instance to move, and rebuilds: the picture holds either way.)
            assert!(!(rebuilt && live.g.hwrt), "{what}: in place ({:?})", live.fallback);
            assert_eq!(live.top_builds - builds, u32::from(!rebuilt), "{what}: one build above the triangles");
            list_is_its_triangles(&what, &live);
            forget(&mut live);
            let (a, b) = (picture(&mut live, 64), picture(&mut open(&w).unwrap(), 64));
            assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        }
        if live.g.hwrt {
            assert_eq!((moves(&live, 12), moves(&live, 11).0, moves(&live, 15).0, moves(&live, 16).0), ((true, vec![true; 2]), true, true, true), "{with} a light tree: they move from now on");
        }
    }
}

/// Meshes the scene did not say it edits change in place as those it did: a geometry two of them use replaced (one
/// emits), one re-created with another geometry, a movable one added and moved, a still one added and moved, the
/// movable one hidden, moved and shown, one removed, a group of two removed.
/// With and without a light tree. After each: no rebuild, the light list is its triangles, the weights and the picture
/// are a build's. (Hardware traversal: its room for edits grows from nothing.)
#[test]
fn meshes_change_in_place_whether_or_not_the_scene_said_so() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let quad = |s: f32| Geometry { positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] };
    for tree in [false, true] {
        let mut w = world();
        let mesh = |geometry, material| Kind::Mesh { geometry, material, own_blas: false, materials: vec![] };
        w.set_object(14, "group".into(), None, Kind::Group, true, false).unwrap();
        for (id, at) in [(15, Vec3::new(0.5, -0.5, 0.6)), (16, Vec3::new(0.0, -0.6, 0.9))] {
            w.set_object(id, format!("o{id}"), Some(14), mesh(3, 1), true, false).unwrap();
            w.set_transform(id, at, glam::Quat::from_rotation_y(0.3), Vec3::ONE).unwrap();
        }
        if tree {
            strip(&mut w);
        }
        let mut live = match open(&w) {
            Ok(c) if c.g.hwrt => c,
            Ok(_) => return eprintln!("skipped: no hardware RT"),
            Err(e) => return eprintln!("skipped: {e}"),
        };
        w.take_changes();
        picture(&mut live, 4);
        assert!(!live.sc.tables.retained.has_own_instances(), "the scene said of no mesh that it edits it");
        type Edit = (&'static str, Box<dyn Fn(&mut World)>);
        let edits: Vec<Edit> = vec![
            ("a geometry two meshes use replaced", Box::new(move |w| w.set_geometry(3, quad(0.4)).unwrap())),
            ("a mesh re-created with another geometry", Box::new(move |w| w.set_object(10, "wall".into(), None, mesh(3, 1), true, false).unwrap())),
            (
                "a movable mesh added",
                Box::new(move |w| {
                    w.set_object(13, "mover".into(), None, mesh(3, 1), true, true).unwrap();
                    w.set_transform(13, Vec3::new(-0.7, 0.6, 0.8), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
                }),
            ),
            ("the added mesh moved", Box::new(|w| w.set_transform(13, Vec3::new(-0.3, 0.7, 1.0), glam::Quat::from_rotation_z(0.5), Vec3::ONE).unwrap())),
            // (What an edit placed moves as what the build placed does: a still one from its first move, a hidden one
            // while it is hidden.)
            (
                "a still mesh added",
                Box::new(move |w| {
                    w.set_object(18, "still".into(), None, mesh(3, 1), true, false).unwrap();
                    w.set_transform(18, Vec3::new(0.7, 0.6, 0.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
                }),
            ),
            ("the still added mesh moved", Box::new(|w| w.set_transform(18, Vec3::new(0.6, 0.3, 0.9), glam::Quat::from_rotation_z(-0.3), Vec3::ONE).unwrap())),
            ("the added movable mesh hidden", Box::new(|w| w.set_visible(13, false).unwrap())),
            ("the added movable mesh moved while hidden", Box::new(|w| w.set_transform(13, Vec3::new(-0.6, 0.2, 1.2), glam::Quat::IDENTITY, Vec3::ONE).unwrap())),
            ("the added movable mesh shown", Box::new(|w| w.set_visible(13, true).unwrap())),
            (
                "the lamp removed",
                Box::new(|w| {
                    w.remove(12);
                }),
            ),
            (
                "a group of two meshes removed",
                Box::new(|w| {
                    w.remove(14);
                }),
            ),
        ];
        for (what, edit) in &edits {
            let what = format!("{what}, {} a light tree", if tree { "with" } else { "without" });
            edit(&mut w);
            assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
            if live.sc.tables.emitter_tris.iter().any(|e| e.area > 0.0) {
                list_is_its_triangles(&what, &live);
            }
            lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        }
    }
}

/// A still model whose instance is all of it (tests/render/data/panel.glb: a grey quad and a quad that only emits) is
/// hidden, shown, removed and moved in place as a mesh is. With and without a light tree. After each: no rebuild, the
/// light list is its triangles, the picture is a build's (and the weights, until one has moved).
#[test]
fn a_still_model_is_hidden_removed_and_moved_in_place() {
    let presets = crate::default_presets_dir();
    let open_at_root = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new(".."), &presets, 96, 54));
    let model = || Kind::Model { uri: "tests/render/data/panel.glb".into(), nodes: None, animation: None, functions: vec![] };
    for tree in [false, true] {
        let mut w = world();
        // (The lamp away: the models' panels light the scene.)
        w.set_visible(12, false).unwrap();
        for (id, at) in [(30, Vec3::new(-0.6, -0.5, 0.6)), (31, Vec3::new(0.5, 0.4, 0.7)), (32, Vec3::new(0.0, 0.6, 0.5))] {
            w.set_object(id, format!("m{id}"), None, model(), true, false).unwrap();
            w.set_transform(id, at, glam::Quat::from_rotation_y(0.4), Vec3::splat(0.05)).unwrap();
        }
        if tree {
            strip(&mut w);
        }
        let mut live = match open_at_root(&w) {
            Ok(c) => c,
            Err(e) => return eprintln!("skipped: {e}"),
        };
        w.take_changes();
        picture(&mut live, 4);
        let with = if tree { "with" } else { "without" };
        if live.g.hwrt {
            assert!(matches!(&live.sc.tables.retained.proxies[&30].draw, scene::Draw::Instance(i) if !i.moves && matches!(i.mesh, scene::MeshKind::Model)), "a still model's proxy has its instance");
        }
        type Edit = (&'static str, bool, Box<dyn Fn(&mut World)>);
        let edits: Vec<Edit> = vec![
            ("a still model hidden", true, Box::new(|w| w.set_visible(30, false).unwrap())),
            ("the model shown", true, Box::new(|w| w.set_visible(30, true).unwrap())),
            (
                "a still model removed",
                true,
                Box::new(|w| {
                    w.remove(32);
                }),
            ),
            ("a still model moved", false, Box::new(|w| w.set_transform(31, Vec3::new(0.3, 0.2, 1.0), glam::Quat::from_rotation_y(-0.3), Vec3::splat(0.05)).unwrap())),
            ("the model moved again", false, Box::new(|w| w.set_transform(31, Vec3::new(0.1, 0.3, 1.1), glam::Quat::from_rotation_z(0.3), Vec3::splat(0.05)).unwrap())),
        ];
        for (what, weights, edit) in &edits {
            let what = format!("{what}, {with} a light tree");
            edit(&mut w);
            let rebuilt = live.commit(&mut w).unwrap();
            assert!(!(rebuilt && live.g.hwrt), "{what}: in place ({:?})", live.fallback);
            list_is_its_triangles(&what, &live);
            let mut fresh = open_at_root(&w).unwrap();
            if *weights {
                lit_as_a_build(&what, &mut live, &mut fresh);
            } else {
                // (A moving emitter's centre is not kept on the CPU: the picture alone.)
                forget(&mut live);
                let (a, b) = (picture(&mut live, 64), picture(&mut fresh, 64));
                assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
            }
        }
    }
}

/// Objects of one geometry share its mesh whatever their materials: one that reads the geometry's vertex colours
/// and one that does not, a cutout that lets everything through and one that lets nothing, glass, one that emits. At
/// the build; one more placed in place; an object given another material, which keeps the mesh (none is made, no
/// triangle written). Each time the picture is a build's, and the picture of the same world with a geometry an
/// object, so a mesh an object; it is not the picture of the objects all with one material, nor of the plain one
/// reading the colours too.
#[test]
fn objects_of_one_geometry_share_its_mesh_whatever_their_materials() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let json = |v: serde_json::Value| serde_json::from_value::<crate::desc::Material>(v).unwrap();
    let plain = |extra: serde_json::Value| {
        let mut m = serde_json::json!({ "name": "m", "color": [0.9, 0.9, 0.9], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
        m.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        json(m)
    };
    // (30 + i: the geometry of object 40 + i where each has its own.)
    let tile = || Geometry { positions: vec![-0.4, -0.4, 0.0, 0.4, -0.4, 0.0, 0.4, 0.4, 0.0, -0.4, 0.4, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0] };
    let mats = [61, 62, 63, 64, 65, 5];
    // (`variant` 1: the objects all of the plain material; 2: the plain material reads the colours too.)
    let scene = |own: bool, variant: u32| {
        let mut w = world();
        w.set_material(61, plain(serde_json::json!({ "vertexColors": true })));
        w.set_material(62, plain(serde_json::json!({ "vertexColors": variant == 2 })));
        w.set_material(63, plain(serde_json::json!({ "opacity": 0.3, "alphaTest": 0.5 })));
        w.set_material(64, plain(serde_json::json!({ "opacity": 0.9, "alphaTest": 0.5, "color": [0.2, 0.6, 0.9] })));
        w.set_material(65, plain(serde_json::json!({ "color": [0.5, 0.9, 0.5], "roughness": 0, "transmission": 1, "ior": 1.5 })));
        for (i, mat) in mats.iter().enumerate() {
            let geometry = 30 + if own { i as u32 } else { 0 };
            w.set_geometry(geometry, tile()).unwrap();
            let id = 40 + i as u32;
            w.set_object(id, format!("tile{i}"), None, Kind::Mesh { geometry, material: if variant == 1 { 62 } else { *mat }, own_blas: i == 0, materials: vec![] }, true, false).unwrap();
            w.set_transform(id, Vec3::new(-2.25 + 0.9 * i as f32, 0.55, 0.6), glam::Quat::from_rotation_y(0.2), Vec3::ONE).unwrap();
        }
        w
    };
    let mesh_of = |c: &LiveCore, id: u32| c.sc.instances[c.sc.tables.retained.instance(id).expect("a mesh is an instance").instance as usize].mesh;
    let mut w = scene(false, 0);
    let mut live = match open(&w) {
        Ok(c) if c.g.hwrt => c,
        Ok(_) => return eprintln!("skipped: no hardware RT"),
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let shared = mesh_of(&live, 40);
    assert!((41..46).all(|id| mesh_of(&live, id) == shared), "the six objects of one geometry share its mesh");
    assert!(live.sc.meshes[shared as usize].colored && live.sc.meshes[shared as usize].sect_count == 1);
    let features = live.sc.up.kernel.features;
    assert_eq!(features & (gpu::F_MASKED | gpu::F_VCOLOR), gpu::F_MASKED | gpu::F_VCOLOR);
    let placed = |c: &LiveCore, id: u32| c.sc.instances[c.sc.tables.retained.instance(id).unwrap().instance as usize].clone();
    assert!(!placed(&live, 44).cast_shadow && placed(&live, 43).cast_shadow, "glass alone casts no shadow");
    list_is_its_triangles("objects of one geometry, at the build", &live);
    let mut apart_world = open(&scene(true, 0)).unwrap();
    let meshes: std::collections::HashSet<u32> = (40..46).map(|id| mesh_of(&apart_world, id)).collect();
    assert_eq!(meshes.len(), 6, "a geometry an object: a mesh an object");
    let (a, b) = (picture(&mut live, 64), picture(&mut apart_world, 64));
    assert!(apart(&a, &b) < 0.5, "one mesh for six materials: the picture is {:.2} steps from six meshes'", apart(&a, &b));
    let c = picture(&mut open(&scene(false, 1)).unwrap(), 64);
    assert!(apart(&a, &c) > 0.5, "the materials are in the picture ({:.2} steps from the objects all of one)", apart(&a, &c));
    let c = picture(&mut open(&scene(false, 2)).unwrap(), 64);
    assert!(apart(&a, &c) > 0.5, "the plain material reads no colour of the mesh ({:.2} steps from where it does)", apart(&a, &c));
    // One more of the geometry, glass, placed in place: the mesh it shares, nothing made.
    let (meshes, triangles) = (live.sc.meshes.len(), live.sc.pool_tris.len());
    let place = |w: &mut World, id: u32, material: u32, at: Vec3| {
        w.set_object(id, format!("tile{}", id - 40), None, Kind::Mesh { geometry: 30, material, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(id, at, glam::Quat::from_rotation_y(0.2), Vec3::ONE).unwrap();
    };
    let against_a_build = |what: &str, live: &mut LiveCore, w: &World| {
        list_is_its_triangles(what, live);
        let mut fresh = open(w).unwrap();
        lit_as_a_build(what, live, &mut fresh);
    };
    place(&mut w, 46, 65, Vec3::new(0.2, -0.5, 0.9));
    assert!(!live.commit(&mut w).unwrap(), "an object of the geometry placed: in place ({:?})", live.fallback);
    assert_eq!((mesh_of(&live, 46), live.sc.meshes.len(), live.sc.pool_tris.len()), (shared, meshes, triangles), "it shares the mesh: none made");
    against_a_build("an object of the geometry placed in place", &mut live, &w);
    // Another material for an object: its row, the one it had (the build's, or the room's for the one placed above).
    // The plain one emits now, the one that emitted is a cutout, the glass one placed in place is plain.
    for (id, material, at) in [(41, 5, Vec3::new(-1.35, 0.55, 0.6)), (45, 64, Vec3::new(2.25, 0.55, 0.6)), (46, 62, Vec3::new(0.2, -0.5, 0.9))] {
        let row = placed(&live, id).rows;
        place(&mut w, id, material, at);
        let what = format!("object {id} given material {material}");
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert_eq!((mesh_of(&live, id), live.sc.meshes.len(), live.sc.pool_tris.len()), (shared, meshes, triangles), "{what}: it keeps the mesh, none made");
        assert_eq!(placed(&live, id).rows, row, "{what}: it keeps its row");
        assert_eq!(scene::row_material(&live.sc.rows[row as usize]), live.sc.tables.retained.materials[&material], "{what}: its row names it");
        against_a_build(&what, &mut live, &w);
    }
    // A geometry with colours that no object read at the build: its mesh was made without them, and an object that
    // reads them, placed later, has them by a rebuild.
    let mut w = world();
    w.set_material(61, plain(serde_json::json!({ "vertexColors": true })));
    w.set_material(62, plain(serde_json::json!({})));
    w.set_geometry(30, tile()).unwrap();
    w.set_object(40, "tile0".into(), None, Kind::Mesh { geometry: 30, material: 62, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(40, Vec3::new(-0.6, 0.55, 0.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    // (And a coloured mesh in the scene: the kernel has vertex colours.)
    w.set_geometry(31, tile()).unwrap();
    w.set_object(41, "tile1".into(), None, Kind::Mesh { geometry: 31, material: 61, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(41, Vec3::new(0.9, -0.6, 0.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = open(&w).unwrap();
    w.take_changes();
    assert!(!live.sc.meshes[mesh_of(&live, 40) as usize].colored && live.sc.meshes[mesh_of(&live, 41) as usize].colored);
    place(&mut w, 42, 61, Vec3::new(0.0, 0.55, 0.6));
    assert!(live.commit(&mut w).unwrap(), "colours asked of a mesh made without them: a rebuild");
    assert!(live.sc.meshes[mesh_of(&live, 42) as usize].colored && mesh_of(&live, 42) == mesh_of(&live, 40));
    against_a_build("an object that reads its geometry's colours placed", &mut live, &w);
}

/// Glass among an instance's other sections lets the sky's and the sun's light through as an instance that is all
/// glass does: a pane and its frame as one mesh of two materials, against the two as a mesh each, before a wall, in
/// a scene with a cutout and in one without (the kernel then tests no hit for a cutout, and still steps through the
/// glass). A shadow ray steps through the first's glass by its row and never meets the second's (its mask); a
/// sample of the sky weighs the same against the surface's own rays, which pass the glass either way (glass is no
/// cutout's hole), so the pictures are the same.
#[test]
fn glass_among_an_instances_sections_is_lit_through_as_glass_alone() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let json = |v: serde_json::Value| serde_json::from_value::<crate::desc::Material>(v).unwrap();
    let quads = |q: &[[f32; 4]], groups: Vec<[u32; 3]>| {
        let (mut positions, mut indices) = (vec![], vec![]);
        for (k, &[x0, y0, x1, y1]) in q.iter().enumerate() {
            positions.extend([x0, y0, 0.0, x1, y0, 0.0, x1, y1, 0.0, x0, y1, 0.0]);
            indices.extend([0, 1, 2, 0, 2, 3].map(|i| 4 * k as u32 + i));
        }
        Geometry { normals: [0.0, 0.0, 1.0].repeat(4 * q.len()), uvs: vec![0.0; 8 * q.len()], positions, indices, groups, colors: vec![] }
    };
    let (pane, frame) = ([-1.0, -1.0, 1.0, 0.6], [-1.0, 0.6, 1.0, 1.0]);
    // (`parts` 0: the pane and its frame one mesh; 1: a mesh each; 2: neither.)
    let scene = |parts: u32, cutout: bool| {
        let mut w = world();
        w.set_material(71, json(serde_json::json!({ "name": "pane", "color": [0.6, 0.9, 0.6], "opacity": 1, "metalness": 0, "roughness": 0, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true, "transmission": 1, "ior": 1.5 })));
        w.set_material(72, json(serde_json::json!({ "name": "frame", "color": [0.05, 0.05, 0.05], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true })));
        w.set_material(73, json(serde_json::json!({ "name": "grille", "color": [0.5, 0.5, 0.5], "opacity": 0.9, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true, "alphaTest": 0.5 })));
        // A sky of one colour, and no lamp beside it, so that the sky is sampled as a light (the rays the wall's surface
        // samples find it too); a cutout in a corner.
        w.set_environment(crate::desc::Environment { sky: sky(serde_json::json!({ "type": "color", "color": [1.0, 1.0, 1.0], "intensity": 0.3, "skyLightIntensity": 1 })), ..w.environment.clone() });
        w.set_material(5, json(serde_json::json!({ "name": "off", "color": [0.2, 0.2, 0.2], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true })));
        if cutout {
            w.set_object(13, "grille".into(), None, Kind::Mesh { geometry: 3, material: 73, own_blas: false, materials: vec![] }, true, false).unwrap();
            w.set_transform(13, Vec3::new(-0.8, -0.8, 0.9), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        let at = |w: &mut World, id: u32| w.set_transform(id, Vec3::new(0.0, 0.0, 0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        match parts {
            0 => {
                w.set_geometry(50, quads(&[pane, frame], vec![[0, 6, 0], [6, 6, 1]])).unwrap();
                w.set_object(30, "window".into(), None, Kind::Mesh { geometry: 50, material: 71, own_blas: false, materials: vec![71, 72] }, true, false).unwrap();
                at(&mut w, 30);
            }
            1 => {
                for (id, geometry, q, material) in [(30, 51, pane, 71), (31, 52, frame, 72)] {
                    w.set_geometry(geometry, quads(&[q], vec![])).unwrap();
                    w.set_object(id, format!("part{id}"), None, Kind::Mesh { geometry, material, own_blas: false, materials: vec![] }, true, false).unwrap();
                    at(&mut w, id);
                }
            }
            _ => {}
        }
        w
    };
    for cutout in [true, false] {
        let mut one = match open(&scene(0, cutout)) {
            Ok(c) if c.g.hwrt => c,
            Ok(_) => return eprintln!("skipped: no hardware RT"),
            Err(e) => return eprintln!("skipped: {e}"),
        };
        let window = one.sc.instances.iter().find(|i| i.name == "window").expect("the window is an instance").clone();
        assert_eq!((window.bits, window.cast_shadow, one.sc.meshes[window.mesh as usize].sect_count), (scene::INST_GLASS, true, 2), "glass and a frame: one mesh, which casts");
        let wanted = gpu::F_IGLASS | if cutout { gpu::F_MASKED } else { 0 };
        assert_eq!(one.sc.up.kernel.features & (wanted | gpu::F_MASKED), wanted);
        assert_eq!(one.sc.base.counts2[1], 1, "the sky is sampled as a light");
        let mut two = open(&scene(1, cutout)).unwrap();
        assert!(!two.sc.instances.iter().find(|i| i.name == "part30").unwrap().cast_shadow, "the pane alone casts no shadow");
        let (a, b) = (picture(&mut one, 96), picture(&mut two, 96));
        assert!(apart(&a, &b) < 0.5, "a pane among its mesh's sections, with a cutout in the scene: {cutout}: the picture is {:.2} steps from the pane's as a mesh of its own", apart(&a, &b));
        let c = picture(&mut open(&scene(2, cutout)).unwrap(), 96);
        assert!(apart(&a, &c) > 0.5, "the window is in the picture ({:.2} steps from none)", apart(&a, &c));
    }
}

/// A model of several materials placed in place has its rows from the room: as many as its mesh's sections, the
/// file's materials, each where its section's triangles start, on the GPU as here, its record naming their first.
/// It is drawn as a build draws it. Removed, it gives the rows back, and the next one placed takes them.
#[test]
fn a_model_of_several_materials_placed_in_place_has_its_rows() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new(".."), &presets, 96, 54));
    // (An opaque, a cutout and a glass quad: three sections.)
    let model = || Kind::Model { uri: "tests/render/data/frame-pane.glb".into(), nodes: None, animation: None, functions: vec![] };
    let mut w = world();
    w.set_object(30, "first".into(), None, model(), true, false).unwrap();
    w.set_transform(30, Vec3::new(-0.5, 0.3, 0.8), glam::Quat::IDENTITY, Vec3::splat(0.5)).unwrap();
    // (A mesh the scene says it edits: room for what is placed.)
    w.set_object(28, "own".into(), None, Kind::Mesh { geometry: 3, material: 1, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(28, Vec3::new(0.9, -0.1, 0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let built = live.sc.rows.len();
    let placed = |c: &LiveCore, id: u32| c.sc.instances[c.sc.tables.retained.instance(id).expect("a model is an instance").instance as usize].clone();
    let read = |c: &LiveCore, b: &wgpu::Buffer, at: u64, bytes: u64| -> Vec<u8> {
        let to = c.g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = c.g.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, at, &to, 0, bytes);
        c.g.queue.submit([e.finish()]);
        to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        c.g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = to.slice(..).get_mapped_range().unwrap().to_vec();
        bytes
    };
    let mut check = |live: &mut LiveCore, w: &World, id: u32, what: &str| -> u32 {
        let (first, it) = (placed(live, 30), placed(live, id));
        let im = live.sc.meshes[it.mesh as usize];
        assert_eq!((it.mesh, im.sect_count), (first.mesh, 3), "{what}: an instance of the model's mesh, of three sections");
        assert!(it.rows as usize >= built, "{what}: its rows are the room's");
        let rows = |i: &scene::Instance| live.sc.rows[i.rows as usize..][..3].to_vec();
        assert_eq!((rows(&it), it.bits, it.cast_shadow), (rows(&first), first.bits, first.cast_shadow), "{what}: the mesh's rows, as the first has them");
        let up = &live.sc.up;
        let on_gpu: Vec<scene::Row> = bytemuck::pod_collect_to_vec(&read(live, &up.words.buffer, up.words.at(crate::heap::Stream::Rows) + it.rows as u64 * 16, 48));
        assert_eq!(on_gpu, rows(&it), "{what}: its rows on the GPU");
        let record = live.sc.tables.retained.instance(id).unwrap().instance as u64;
        let size = std::mem::size_of::<scene::GpuInstance>() as u64;
        let rec: scene::GpuInstance = bytemuck::pod_read_unaligned(&read(live, &up.heap.buffer, up.heap.at(Table::Instances) + record * size, size));
        assert_eq!(rec.info[3], it.rows, "{what}: its record names its rows");
        let mut fresh = open(w).unwrap();
        forget(live);
        let (a, b) = (picture(live, 64), picture(&mut fresh, 64));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        it.rows
    };
    let place = |w: &mut World, id: u32, at: Vec3| {
        w.set_object(id, format!("m{id}"), None, model(), true, false).unwrap();
        w.set_transform(id, at, glam::Quat::from_rotation_y(0.3), Vec3::splat(0.5)).unwrap();
    };
    place(&mut w, 31, Vec3::new(0.5, -0.3, 0.9));
    assert!(!live.commit(&mut w).unwrap(), "a model placed: in place ({:?})", live.fallback);
    let rows = check(&mut live, &w, 31, "a model placed in place");
    w.remove(31);
    assert!(!live.commit(&mut w).unwrap(), "the model removed: in place ({:?})", live.fallback);
    assert!(rows_free(&live, rows, 3), "the model removed: its rows are the room's again");
    place(&mut w, 32, Vec3::new(0.2, 0.5, 1.0));
    assert!(!live.commit(&mut w).unwrap(), "another placed: in place ({:?})", live.fallback);
    assert_eq!(check(&mut live, &w, 32, "another placed after the first was removed"), rows, "it takes the rows the first gave back");
}

/// A model with glass among its sections, in a scene where no instance of it casts a shadow: the kernel was built
/// without what has a shadow ray pass such glass. The first instance that casts is placed in place and asks for it
/// (`F_IGLASS`): the picture is a build's.
#[test]
fn the_first_caster_with_glass_among_its_sections_comes_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new(".."), &presets, 96, 54));
    let model = || Kind::Model { uri: "tests/render/data/frame-pane.glb".into(), nodes: None, animation: None, functions: vec![] };
    let mut w = world();
    w.set_object(30, "first".into(), None, model(), false, false).unwrap();
    w.set_transform(30, Vec3::new(-0.5, 0.3, 0.8), glam::Quat::IDENTITY, Vec3::splat(0.5)).unwrap();
    // (A mesh the scene says it edits: room for what is placed.)
    w.set_object(28, "own".into(), None, Kind::Mesh { geometry: 3, material: 1, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(28, Vec3::new(0.9, -0.1, 0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    assert_eq!(live.sc.up.kernel.features & gpu::F_IGLASS, 0, "no caster has glass among its sections");
    // (Upright before the wall, its pane 1 m wide: the pane's shadow is the sun's light through it.)
    w.set_object(31, "caster".into(), None, model(), true, false).unwrap();
    w.set_transform(31, Vec3::new(0.5, 0.0, 0.5), glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2), Vec3::splat(2.0)).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "in place ({:?})", live.fallback);
    let mut fresh = open(&w).unwrap();
    forget(&mut live);
    let (a, b) = (picture(&mut live, 64), picture(&mut fresh, 64));
    assert!(apart(&a, &b) < 0.5, "the picture is {:.2} steps from a build's", apart(&a, &b));
    assert_ne!(live.sc.up.kernel.features & gpu::F_IGLASS, 0, "the kernel passes its glass");
    // So for a mesh of several materials, glass one of them, added where none like it cast a shadow.
    let mut w = world();
    w.set_material(65, serde_json::from_value(serde_json::json!({ "name": "m", "color": [0.5, 0.9, 0.5], "opacity": 1, "metalness": 0, "roughness": 0, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true, "transmission": 1, "ior": 1.5 })).unwrap());
    w.set_object(28, "own".into(), None, Kind::Mesh { geometry: 3, material: 1, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(28, Vec3::new(0.9, -0.1, 0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = open(&w).unwrap();
    w.take_changes();
    assert_eq!(live.sc.up.kernel.features & gpu::F_IGLASS, 0, "no caster has glass among its sections");
    w.set_geometry(30, Geometry { positions: vec![-1.0, -0.5, 0.0, 0.0, -0.5, 0.0, 1.0, -0.5, 0.0, -1.0, 0.5, 0.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0], normals: [0.0, 0.0, 1.0].repeat(6), uvs: vec![0.0; 12], indices: vec![0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4], groups: vec![[0, 6, 0], [6, 6, 1]], colors: vec![] }).unwrap();
    w.set_object(31, "pane".into(), None, Kind::Mesh { geometry: 30, material: 1, own_blas: false, materials: vec![1, 65] }, true, false).unwrap();
    w.set_transform(31, Vec3::new(0.0, 0.0, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "in place ({:?})", live.fallback);
    let mut fresh = open(&w).unwrap();
    forget(&mut live);
    let (a, b) = (picture(&mut live, 64), picture(&mut fresh, 64));
    assert!(apart(&a, &b) < 0.5, "a mesh with glass among its sections: the picture is {:.2} steps from a build's", apart(&a, &b));
    assert_ne!(live.sc.up.kernel.features & gpu::F_IGLASS, 0, "the kernel passes its glass");
}

/// A mesh of several materials (a geometry group each) is edited in place as one of a single material is: added
/// (its mesh made with its sections), given other materials (its rows: nothing made), another of its geometry added
/// (the mesh shared), its geometry changed (the same sections: where it lies; others: a new mesh), removed (its rows
/// the room's again). Each time the light list, the weights and the picture are a build's.
#[test]
fn a_mesh_of_several_materials_is_edited_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let plain = |extra: serde_json::Value| {
        let mut m = serde_json::json!({ "name": "m", "color": [0.9, 0.9, 0.9], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
        m.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<crate::desc::Material>(m).unwrap()
    };
    // Bands side by side, `w` wide each, a group for each run of `groups` of them.
    let bands = |w: f32, groups: &[u32]| {
        let n: u32 = groups.iter().sum();
        let positions: Vec<f32> = (0..=n).flat_map(|i| { let x = (i as f32 - n as f32 / 2.0) * w; [x, -0.4, 0.0, x, 0.4, 0.0] }).collect();
        let indices: Vec<u32> = (0..n).flat_map(|i| [2 * i, 2 * i + 2, 2 * i + 3, 2 * i, 2 * i + 3, 2 * i + 1]).collect();
        let mut at = 0;
        let groups = groups.iter().enumerate().map(|(k, &g)| { at += g * 6; [at - g * 6, g * 6, k as u32] }).collect();
        Geometry { normals: [0.0, 0.0, 1.0].repeat(2 * (n as usize + 1)), uvs: vec![0.0; 4 * (n as usize + 1)], positions, indices, groups, colors: vec![] }
    };
    let mut w = world();
    w.set_material(62, plain(serde_json::json!({})));
    w.set_material(63, plain(serde_json::json!({ "opacity": 0.3, "alphaTest": 0.5 })));
    w.set_material(64, plain(serde_json::json!({ "opacity": 0.9, "alphaTest": 0.5, "color": [0.2, 0.6, 0.9] })));
    w.set_material(65, plain(serde_json::json!({ "color": [0.5, 0.9, 0.5], "roughness": 0, "transmission": 1, "ior": 1.5 })));
    // (At the build: a caster with a cutout and glass among its sections, so the kernel has both; a mesh the scene
    // says it edits, for the room.)
    w.set_geometry(30, bands(0.3, &[1, 1, 1])).unwrap();
    w.set_object(40, "bands".into(), None, Kind::Mesh { geometry: 30, material: 62, own_blas: true, materials: vec![62, 63, 65] }, true, false).unwrap();
    w.set_transform(40, Vec3::new(-0.9, 0.6, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let placed = |c: &LiveCore, id: u32| c.sc.instances[c.sc.tables.retained.instance(id).expect("a mesh is an instance").instance as usize].clone();
    let rows_of = |c: &LiveCore, id: u32| { let i = placed(c, id); c.sc.rows[i.rows as usize..][..c.sc.meshes[i.mesh as usize].sect_count as usize].to_vec() };
    let materials = |c: &LiveCore, id: u32| rows_of(c, id).iter().map(scene::row_material).collect::<Vec<u32>>();
    let of = |c: &LiveCore, ids: &[u32]| ids.iter().map(|k| c.sc.tables.retained.materials[k]).collect::<Vec<u32>>();
    let against_a_build = |what: &str, live: &mut LiveCore, w: &World| {
        list_is_its_triangles(what, live);
        let mut fresh = open(w).unwrap();
        lit_as_a_build(what, live, &mut fresh);
    };
    let place = |w: &mut World, id: u32, geometry: u32, materials: &[u32], at: Vec3| {
        w.set_object(id, format!("bands{id}"), None, Kind::Mesh { geometry, material: materials[0], own_blas: false, materials: materials.to_vec() }, true, false).unwrap();
        w.set_transform(id, at, glam::Quat::from_rotation_y(0.2), Vec3::ONE).unwrap();
    };
    // Added: an emitter, a cutout, a plain band.
    w.set_geometry(31, bands(0.25, &[1, 1, 1])).unwrap();
    place(&mut w, 41, 31, &[5, 64, 62], Vec3::new(0.3, -0.5, 0.9));
    assert!(!live.commit(&mut w).unwrap(), "a mesh of three materials added: in place ({:?})", live.fallback);
    let (mesh, first) = (placed(&live, 41).mesh, placed(&live, 41).rows);
    assert_eq!((live.sc.meshes[mesh as usize].sect_count, materials(&live, 41)), (3, of(&live, &[5, 64, 62])), "its mesh has three sections, its rows their materials");
    against_a_build("a mesh of three materials added in place", &mut live, &w);
    // Other materials: its rows where they are, no mesh made, no triangle written. The emitter is another section's.
    let (meshes, triangles) = (live.sc.meshes.len(), live.sc.pool_tris.len());
    place(&mut w, 41, 31, &[62, 65, 5], Vec3::new(0.3, -0.5, 0.9));
    assert!(!live.commit(&mut w).unwrap(), "its materials changed: in place ({:?})", live.fallback);
    assert_eq!((placed(&live, 41).mesh, placed(&live, 41).rows, live.sc.meshes.len(), live.sc.pool_tris.len()), (mesh, first, meshes, triangles), "it keeps its mesh and its rows: nothing made");
    assert_eq!(materials(&live, 41), of(&live, &[62, 65, 5]));
    against_a_build("a mesh of three materials given others", &mut live, &w);
    // Another object of the geometry, with its own materials: the mesh shared.
    place(&mut w, 42, 31, &[64, 5, 62], Vec3::new(-0.2, 0.55, 1.2));
    assert!(!live.commit(&mut w).unwrap(), "another of the geometry: in place ({:?})", live.fallback);
    assert_eq!((placed(&live, 42).mesh, live.sc.meshes.len()), (mesh, meshes), "it shares the mesh");
    against_a_build("another object of a geometry of three materials", &mut live, &w);
    // The geometry changed, its sections as they were: the mesh rewritten where it lies.
    w.set_geometry(31, bands(0.2, &[1, 1, 1])).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "its geometry changed: in place ({:?})", live.fallback);
    assert_eq!((placed(&live, 41).mesh, placed(&live, 42).mesh, live.sc.meshes.len()), (mesh, mesh, meshes), "the same sections: the mesh where it lies");
    against_a_build("a geometry of three materials changed, its sections as they were", &mut live, &w);
    // Other sections (two groups, the first of two bands): a new mesh, the rows as many as it has now.
    w.set_geometry(31, bands(0.2, &[2, 1])).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "its geometry's groups changed: in place ({:?})", live.fallback);
    let mesh = placed(&live, 41).mesh;
    assert_eq!((live.sc.meshes[mesh as usize].sect_count, placed(&live, 42).mesh, materials(&live, 41), materials(&live, 42)), (2, mesh, of(&live, &[62, 65]), of(&live, &[64, 5])), "two sections: two rows an object");
    against_a_build("a geometry whose groups changed", &mut live, &w);
    // Three sections again, then four: a freed mesh's sections are the next one's only where they are as many.
    for groups in [&[1, 1, 1][..], &[1, 1, 1, 1]] {
        w.set_geometry(31, bands(0.2, groups)).unwrap();
        let what = format!("a geometry of {} groups after one of fewer", groups.len());
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert_eq!(live.sc.meshes[placed(&live, 41).mesh as usize].sect_count as usize, groups.len(), "{what}: as many sections");
        against_a_build(&what, &mut live, &w);
    }
    // Removed: their rows are the room's again.
    let (a, b) = (placed(&live, 41).rows, placed(&live, 42).rows);
    w.remove(41);
    w.remove(42);
    assert!(!live.commit(&mut w).unwrap(), "the two removed: in place ({:?})", live.fallback);
    assert!(rows_free(&live, a, 4) && rows_free(&live, b, 4), "their rows are the room's again");
    against_a_build("meshes of several materials removed", &mut live, &w);
}

/// A mesh of the build's that does not deform is held compacted under hardware traversal (`Gpu::upload`), and wgpu
/// builds no compacted structure again. Its geometry changed, its sections as they were: the mesh is rewritten where
/// it lies and its BLAS is a new one (`Gpu::renew_mesh`), which the next change builds again as it is. Each time the
/// picture is a build's.
#[test]
fn a_mesh_the_build_compacted_is_rewritten_where_it_lies() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let quad = |s: f32| Geometry { positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] };
    let mut w = world();
    w.set_geometry(30, quad(0.3)).unwrap();
    w.set_object(40, "card".into(), None, Kind::Mesh { geometry: 30, material: 1, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(40, Vec3::new(0.3, -0.4, 0.9), glam::Quat::from_rotation_y(0.2), Vec3::ONE).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let mesh = |c: &LiveCore| c.sc.instances[c.sc.tables.retained.instance(40).expect("a mesh is an instance").instance as usize].mesh;
    let (its, meshes) = (mesh(&live), live.sc.meshes.len());
    // (Software traversal has no BLAS: None.)
    let packed = |c: &LiveCore| c.sc.up.accel.as_ref().map(|a| a.packed(its));
    assert_ne!(packed(&live), Some(false), "the build compacted its BLAS");
    for (what, s) in [("a compacted mesh's geometry changed", 0.2), ("and changed again", 0.26)] {
        w.set_geometry(30, quad(s)).unwrap();
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert_eq!((mesh(&live), live.sc.meshes.len()), (its, meshes), "{what}: the mesh where it lies");
        assert_ne!(packed(&live), Some(true), "{what}: its BLAS is one that is built again");
        list_is_its_triangles(what, &live);
        let mut fresh = open(&w).unwrap();
        lit_as_a_build(what, &mut live, &mut fresh);
    }
}

/// A material that becomes a cutout, or stops being one, in place: the instances with a row of it say so (a mesh, a
/// mesh of several materials, an instanced object's copies), and the picture is a build's. In a scene without a
/// cutout the kernel has no alpha test: the first one is a rebuild's. A material created after the build, of any
/// class (a cutout, glass, one that emits), is added in place with the mesh that is drawn with it.
#[test]
fn a_materials_alpha_test_comes_and_goes_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let plain = |extra: serde_json::Value| {
        let mut m = serde_json::json!({ "name": "m", "color": [0.9, 0.9, 0.9], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
        m.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<crate::desc::Material>(m).unwrap()
    };
    let two = || Geometry { positions: vec![-0.5, -0.3, 0.0, 0.0, -0.3, 0.0, 0.5, -0.3, 0.0, -0.5, 0.3, 0.0, 0.0, 0.3, 0.0, 0.5, 0.3, 0.0], normals: [0.0, 0.0, 1.0].repeat(6), uvs: vec![0.0; 12], indices: vec![0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4], groups: vec![[0, 6, 0], [6, 6, 1]], colors: vec![] };
    // (`cutout`: a material of the scene is a cutout at the build, so the kernel has the alpha test.)
    let scene = |cutout: bool| {
        let mut w = world();
        // (Opacity 0.3: with an alpha test at 0.5, nothing of it is there.)
        w.set_material(61, plain(serde_json::json!({ "opacity": 0.3, "color": [0.2, 0.6, 0.9] })));
        w.set_material(62, plain(serde_json::json!({})));
        w.set_material(63, plain(serde_json::json!({ "opacity": 0.9, "alphaTest": if cutout { 0.5 } else { 0.0 } })));
        w.set_object(40, "tile".into(), None, Kind::Mesh { geometry: 3, material: 61, own_blas: true, materials: vec![] }, true, false).unwrap();
        w.set_transform(40, Vec3::new(-0.6, 0.5, 0.6), glam::Quat::IDENTITY, Vec3::splat(1.6)).unwrap();
        w.set_geometry(30, two()).unwrap();
        w.set_object(41, "pair".into(), None, Kind::Mesh { geometry: 30, material: 62, own_blas: false, materials: vec![62, 61] }, true, false).unwrap();
        w.set_transform(41, Vec3::new(0.5, 0.5, 0.7), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(42, "copies".into(), None, Kind::Instanced { geometry: 3, procedural: false, materials: vec![61], capacity: 2 }, true, false).unwrap();
        let at = |x: f32| glam::Mat4::from_translation(Vec3::new(x, -0.5, 0.8)).to_cols_array();
        w.set_instances(42, 2, Some([at(-0.4), at(0.4)].concat()), None, None).unwrap();
        w.set_object(43, "other".into(), None, Kind::Mesh { geometry: 3, material: 63, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(43, Vec3::new(1.2, -0.5, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w
    };
    let against_a_build = |what: &str, live: &mut LiveCore, w: &World| -> Vec<u8> {
        let mut fresh = open(w).unwrap();
        forget(live);
        let (a, b) = (picture(live, 64), picture(&mut fresh, 64));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        a
    };
    let mut w = scene(true);
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let bits = |c: &LiveCore, name: &str| c.sc.instances.iter().filter(|i| i.name == name && (!i.hidden || i.masked)).map(|i| i.bits & scene::INST_CUTOUT).collect::<Vec<u32>>();
    let before = picture(&mut live, 64);
    w.set_material(61, plain(serde_json::json!({ "opacity": 0.3, "color": [0.2, 0.6, 0.9], "alphaTest": 0.5 })));
    assert!(!live.commit(&mut w).unwrap(), "a material becomes a cutout: in place ({:?})", live.fallback);
    assert_eq!((bits(&live, "tile"), bits(&live, "pair"), bits(&live, "copies")), (vec![scene::INST_CUTOUT], vec![scene::INST_CUTOUT], vec![scene::INST_CUTOUT; 2]), "their records say they have a cutout");
    let holes = against_a_build("a material becomes a cutout", &mut live, &w);
    assert!(apart(&before, &holes) > 0.5, "what was drawn with it is gone ({:.2} steps)", apart(&before, &holes));
    w.set_material(61, plain(serde_json::json!({ "opacity": 0.3, "color": [0.2, 0.6, 0.9] })));
    assert!(!live.commit(&mut w).unwrap(), "it stops being one: in place ({:?})", live.fallback);
    assert_eq!((bits(&live, "tile"), bits(&live, "pair"), bits(&live, "copies")), (vec![0], vec![0], vec![0; 2]), "their records say they have none");
    let back = against_a_build("a material stops being a cutout", &mut live, &w);
    assert!(apart(&before, &back) < 0.5, "it is drawn again ({:.2} steps)", apart(&before, &back));
    // Materials made after the build, of every class, and a mesh drawn with them.
    w.set_material(71, plain(serde_json::json!({ "opacity": 0.3, "alphaTest": 0.5 })));
    w.set_material(72, plain(serde_json::json!({ "color": [0.5, 0.9, 0.5], "roughness": 0, "transmission": 1, "ior": 1.5 })));
    w.set_material(73, plain(serde_json::json!({ "color": [0.0, 0.0, 0.0], "emissive": [1.0, 0.6, 0.2], "emissiveIntensity": 30 })));
    for (i, material) in [71, 72, 73].into_iter().enumerate() {
        w.set_object(50 + i as u32, format!("late{i}"), None, Kind::Mesh { geometry: 3, material, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(50 + i as u32, Vec3::new(-1.0 + i as f32, 0.0, 1.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    }
    assert!(!live.commit(&mut w).unwrap(), "materials of every class made after the build, and meshes of them: in place ({:?})", live.fallback);
    list_is_its_triangles("a material that emits, made after the build", &live);
    lit_as_a_build("materials of every class made after the build", &mut live, &mut open(&w).unwrap());
    // Without a cutout at the build, the first is a rebuild's.
    let mut w = scene(false);
    let mut live = open(&w).unwrap();
    w.take_changes();
    assert_eq!(live.sc.up.kernel.features & gpu::F_MASKED, 0, "no cutout: the kernel has no alpha test");
    w.set_material(61, plain(serde_json::json!({ "opacity": 0.3, "color": [0.2, 0.6, 0.9], "alphaTest": 0.5 })));
    live.commit(&mut w).unwrap();
    against_a_build("the scene's first cutout", &mut live, &w);
    assert_ne!(live.sc.up.kernel.features & gpu::F_MASKED, 0, "the kernel has it now");
}

/// An instanced object given another material, in place: every copy's row names it (a copy that is not shown too),
/// with its class, and the copies' emitters go or are made with it. Plain, then one that emits, a third copy shown,
/// a cutout, glass, plain again: each time the light list, the weights and the picture are a build's.
#[test]
fn an_instanced_object_given_another_material_has_it_in_its_copies_rows() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let plain = |extra: serde_json::Value| {
        let mut m = serde_json::json!({ "name": "m", "color": [0.9, 0.9, 0.9], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
        m.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<crate::desc::Material>(m).unwrap()
    };
    let mut w = world();
    w.set_material(62, plain(serde_json::json!({ "color": [0.2, 0.6, 0.9] })));
    w.set_material(63, plain(serde_json::json!({ "opacity": 0.3, "alphaTest": 0.5 })));
    w.set_material(65, plain(serde_json::json!({ "color": [0.5, 0.9, 0.5], "roughness": 0, "transmission": 1, "ior": 1.5 })));
    let copies = |w: &mut World, material: u32| w.set_object(42, "copies".into(), None, Kind::Instanced { geometry: 3, procedural: false, materials: vec![material], capacity: 3 }, true, false).unwrap();
    let at = |x: f32, y: f32| glam::Mat4::from_translation(Vec3::new(x, y, 0.8)).to_cols_array();
    // (`by`: the copies moved that far along x.)
    let placed = |w: &mut World, count: u32, by: f32| w.set_instances(42, count, Some([at(-0.5 + by, -0.5), at(0.4 + by, -0.5), at(by, 0.5)].concat()), None, None).unwrap();
    let shown = |w: &mut World, count: u32| placed(w, count, 0.0);
    copies(&mut w, 62);
    shown(&mut w, 2);
    // (A cutout at the build: the kernel has the alpha test.)
    w.set_object(43, "other".into(), None, Kind::Mesh { geometry: 3, material: 63, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(43, Vec3::new(1.3, 0.6, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let named = |c: &LiveCore, material: u32| {
        let place = *c.sc.tables.retained.instanced(42).expect("the copies are instances");
        (0..3).all(|i| scene::row_material(&c.sc.rows[c.sc.instances[place.first as usize + i].rows as usize]) == c.sc.tables.retained.materials[&material])
    };
    let mut last = picture(&mut live, 64);
    for (material, count, what) in [(5, 2, "one that emits"), (5, 3, "the third copy shown"), (63, 3, "a cutout"), (65, 3, "glass"), (62, 3, "a plain one again")] {
        copies(&mut w, material);
        shown(&mut w, count);
        let what = format!("an instanced object given {what}");
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert!(named(&live, material), "{what}: its copies' rows name it, the one not shown too");
        if live.sc.tables.emitter_tris.iter().any(|e| e.area > 0.0) {
            list_is_its_triangles(&what, &live);
        }
        lit_as_a_build(&what, &mut live, &mut open(&w).unwrap());
        let now = picture(&mut live, 64);
        assert!(apart(&last, &now) > 0.5, "{what}: it is in the picture ({:.2} steps)", apart(&last, &now));
        last = now;
    }
    // Another material and another place in one commit: the emitters are where the copies are now.
    copies(&mut w, 5);
    placed(&mut w, 3, 0.35);
    let what = "an instanced object given a material that emits and moved at once";
    assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
    list_is_its_triangles(what, &live);
    lit_as_a_build(what, &mut live, &mut open(&w).unwrap());
    copies(&mut w, 62);
    assert!(!live.commit(&mut w).unwrap(), "plain again: in place ({:?})", live.fallback);
    // Its material starts emitting while a copy is not shown: that copy's emitters weigh nothing.
    shown(&mut w, 2);
    assert!(!live.commit(&mut w).unwrap(), "a copy hidden: in place ({:?})", live.fallback);
    w.set_material(62, plain(serde_json::json!({ "color": [0.2, 0.6, 0.9], "emissive": [1.0, 0.7, 0.4], "emissiveIntensity": 25 })));
    let what = "the copies' material starts emitting, a copy not shown";
    assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
    list_is_its_triangles(what, &live);
    lit_as_a_build(what, &mut live, &mut open(&w).unwrap());
}

/// What still changes by a rebuild: a particle system's material (its triangles are its pass's: they get no emitters
/// in place) when it starts emitting or becomes a cutout. The same change of a material that only instances' rows
/// name is in place.
#[test]
fn a_material_of_world_space_triangles_changes_by_a_rebuild() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let plain = |extra: serde_json::Value| {
        let mut m = serde_json::json!({ "name": "m", "color": [0.9, 0.9, 0.9], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
        m.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<crate::desc::Material>(m).unwrap()
    };
    let mut w = world();
    w.set_material(62, plain(serde_json::json!({})));
    w.set_material(63, plain(serde_json::json!({ "opacity": 0.9, "alphaTest": 0.5 })));
    w.set_material(64, plain(serde_json::json!({ "opacity": 0.9 })));
    w.set_particle_fn("spark", "fn pf_spark(i: PIn, p: array<vec4<f32>, 8>) -> POut { return POut(vec3<f32>(0.3, 0.2, 1.0), vec3<f32>(0.05, 0.0, 0.0), vec3<f32>(0.0, 0.05, 0.0), true, vec4<f32>(0.0)); }".into(), String::new());
    w.set_object(18, "sparks".into(), None, Kind::Particles { count: 3, emitter: "spark".into(), params: vec![], material: 62, emitter_area: 0.01 }, true, false).unwrap();
    // (A cutout at the build: the kernel has the alpha test. And a mesh of a material of its own.)
    w.set_object(43, "cut".into(), None, Kind::Mesh { geometry: 3, material: 63, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(43, Vec3::new(1.2, -0.5, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_object(44, "tile".into(), None, Kind::Mesh { geometry: 3, material: 64, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(44, Vec3::new(-1.0, -0.5, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let index = |c: &LiveCore, id: u32| c.sc.tables.retained.materials[&id];
    assert!(live.sc.tables.moving_mats.contains(&index(&live, 62)) && !live.sc.tables.moving_mats.contains(&index(&live, 64)), "the particles' material is the pass's, the tile's is not");
    // The tile's material, which rows alone name: a cutout and back, in place.
    for (test, what) in [(0.5, "becomes a cutout"), (0.0, "is none again")] {
        w.set_material(64, plain(serde_json::json!({ "opacity": 0.9, "alphaTest": test })));
        assert!(!live.commit(&mut w).unwrap(), "a material of rows {what}: in place ({:?})", live.fallback);
    }
    // The particles' material: it starts emitting, it becomes a cutout.
    w.set_material(62, plain(serde_json::json!({ "emissive": [1.0, 0.8, 0.6], "emissiveIntensity": 20 })));
    assert!(live.commit(&mut w).unwrap(), "the particles' material starts emitting: a rebuild");
    w.set_material(62, plain(serde_json::json!({ "emissive": [1.0, 0.8, 0.6], "emissiveIntensity": 20, "opacity": 0.9, "alphaTest": 0.5 })));
    assert!(live.commit(&mut w).unwrap(), "the particles' material becomes a cutout: a rebuild");
}

/// A material that turns glass takes its instances' shadows with it, in place, and gives them back when it is
/// plain again: a screen before the wall in the sun, of a material of its own. The picture is a build's each time.
#[test]
fn a_material_turned_glass_stops_casting_its_shadow_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let mut w = screen_world();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let casts = |c: &LiveCore| c.sc.instances.iter().find(|i| i.name == "screen").expect("the screen is an instance").cast_shadow;
    let mut last = picture(&mut live, 64);
    for glass in [true, false, true] {
        w.set_material(66, screen_material(glass));
        let what = if glass { "the screen's material turns glass" } else { "it is plain again" };
        assert!(!live.commit(&mut w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert_eq!(casts(&live), !glass, "{what}: whether it casts a shadow");
        let mut fresh = open(&w).unwrap();
        forget(&mut live);
        let (a, b) = (picture(&mut live, 64), picture(&mut fresh, 64));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last, &a) > 0.5, "{what}: it is in the picture ({:.2} steps)", apart(&last, &a));
        last = a;
    }
}

fn screen_material(glass: bool) -> crate::desc::Material {
    let mut m = serde_json::json!({ "name": "m", "color": [0.9, 0.9, 0.9], "opacity": 1, "metalness": 0, "roughness": if glass { 0.0 } else { 1.0 }, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
    if glass {
        m.as_object_mut().unwrap().extend(serde_json::json!({ "transmission": 1, "ior": 1.5 }).as_object().unwrap().clone());
    }
    serde_json::from_value::<crate::desc::Material>(m).unwrap()
}

fn screen_world() -> World {
    let mut w = world();
    w.set_material(66, screen_material(false));
    w.set_object(45, "screen".into(), None, Kind::Mesh { geometry: 2, material: 66, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(45, Vec3::new(0.3, 0.0, 0.5), glam::Quat::IDENTITY, Vec3::splat(0.5)).unwrap();
    w
}

#[test]
fn interior_rebinding_checks_instanced_geometry() {
    let mut w = screen_world();
    let mut m = screen_material(true);
    m.color = [1.; 3];
    m.interior = Some(crate::desc::Interior { absorption: [0.; 3], scattering: [0.; 3], g: 0., priority: 1 });
    w.set_material(78, m);
    let instance = |material| Kind::Instanced { geometry: 2, procedural: false, materials: vec![material], capacity: 1 };
    w.set_object(79, "batch".into(), None, instance(66), true, false).unwrap();
    w.take_changes();
    w.set_object(79, "batch".into(), None, instance(78), true, false).unwrap();
    assert!(!w.changes.structural);
    let err = crate::scene::validate_interiors(&w, true).unwrap_err();
    assert!(format!("{err:#}").contains("介质对象 79"));
}

#[test]
fn interior_entry_survives_coalesced_edits() {
    let mut w = screen_world();
    w.take_changes();
    let mut m = screen_material(true);
    m.color = [1.; 3];
    let clear = crate::desc::Interior { absorption: [0.; 3], scattering: [0.; 3], g: 0., priority: 2 };
    for g in [0., 0.3] {
        m.interior = Some(crate::desc::Interior { g, ..clear });
        w.set_material(66, m.clone());
    }
    // 同一批中首次声明后再次修改，开放屏幕仍须拒绝，不能当成已有闭合证明。
    let err = crate::scene::validate_interiors(&w, true).unwrap_err();
    assert!(format!("{err:#}").contains("介质对象 45"));
    w.set_geometry(2, super::pipeline_radiance::box_geom(0.9, 0.9, 0.2)).unwrap();
    crate::scene::validate_interiors(&w, true).unwrap();
    w.take_changes();
    m.interior = Some(crate::desc::Interior { g: 1., ..clear });
    w.set_material(66, m);
    assert!(w.changes.interior_entries.is_empty());
    assert!(crate::scene::validate_interiors(&w, true).is_err());
}

#[test]
#[ignore = "requires native hardware ray queries"]
fn scene_independent_interior_edit_recovery() {
    // 两次独立设备从相同帧号启动，重放相同几何修复和提交节奏。
    // 对照也提交清透材质，让历史失效次数相同；只改变中间两段的介质系数。
    let control = interior_sequence(false);
    let edited = interior_sequence(true);
    for (frames, a, b) in [(64, &control.0, &edited.0), (256, &control.1, &edited.1)] {
        let paired = apart(a, b);
        eprintln!("fixed_edit paired frames={frames} delta={paired}");
        assert!(paired < 0.5, "{frames} frames: paired delta {paired}");
    }
}

fn interior_sequence(edit: bool) -> (Vec<u8>, Vec<u8>) {
    let g = gpu::Gpu::new_with(gpu::GpuOptions { pipelines: gpu::PipelineMode::SceneIndependent, ..gpu::GpuOptions::from_env() }).unwrap();
    let main = g.scene_independent().unwrap().main.clone();
    let passes = g.scene_independent().unwrap().passes.clone();
    let mut w = screen_world();
    let slab = super::pipeline_radiance::box_geom(0.9, 0.9, 0.2);
    w.set_geometry(77, slab.clone()).unwrap();
    w.set_object(45, "solid".into(), None, Kind::Mesh { geometry: 77, material: 66, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(45, Vec3::new(0., 0., 2.), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut m = screen_material(true);
    m.color = [1.; 3];
    let clear = crate::desc::Interior { absorption: [0.; 3], scattering: [0.; 3], g: 0., priority: 2 };
    m.interior = Some(clear);
    w.set_material(66, m.clone());
    eprintln!("fixed_edit_begin");
    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 96, 54).unwrap();
    w.take_changes();
    let initial64 = picture(&mut live, 64);
    let initial = picture(&mut live, 192);
    let mut broken = slab.clone();
    broken.indices.truncate(33);
    w.set_geometry(77, broken).unwrap();
    let err = live.commit(&mut w).unwrap_err();
    assert!(format!("{err:#}").contains("介质对象 45"), "{err:#}");
    assert!(w.changes.geometries.contains(&77));
    w.set_geometry(77, slab).unwrap();
    live.commit(&mut w).unwrap();
    let mut last = initial.clone();
    let sequence = if edit {
        [crate::desc::Interior { absorption: [10., 1., 0.], ..clear },
         crate::desc::Interior { scattering: [6.; 3], g: 0.5, ..clear }, clear]
    } else { [clear; 3] };
    let mut short = initial64.clone();
    for medium in sequence {
        m.interior = Some(medium);
        w.set_material(66, m.clone());
        assert!(w.changes.interior_entries.is_empty());
        let rebuilt = live.commit(&mut w).unwrap();
        assert!(!rebuilt);
        short = picture(&mut live, 64);
        eprintln!("fixed_edit 64 baseline={}", apart(&initial64, &short));
        let img = picture(&mut live, 192);
        let delta = apart(&last, &img);
        let baseline = apart(&initial, &img);
        eprintln!("fixed_edit {medium:?} rebuilt={rebuilt} delta={delta} initial_delta={baseline}");
        assert_eq!(main, live.g.scene_independent().unwrap().main);
        assert_eq!(passes, live.g.scene_independent().unwrap().passes);
        if edit { assert!(delta > 0.5); }
        if edit && medium == clear { assert!(baseline < 0.5); }
        last = img;
    }
    (short, last)
}

// 从光纬实际使用的两个直接编辑入口连续跨过镜面阈值。无需世界提交，下一帧就要生效。
#[test]
#[ignore = "requires native hardware ray queries"]
fn scene_independent_surface_edits_follow_live_data() {
    let g = gpu::Gpu::new_with(gpu::GpuOptions { pipelines: gpu::PipelineMode::SceneIndependent, ..gpu::GpuOptions::from_env() }).unwrap();
    let owner = g.for_scene();
    let fixed = owner.scene_independent().unwrap();
    let mut w = screen_world();
    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 96, 54).unwrap();
    w.take_changes();
    let check = |core: &mut LiveCore, bits: u32| {
        let kernel = &core.sc.up.kernel;
        assert_eq!(kernel.features, core.kernel_features(), "实时材质与重新汇总不同");
        assert_eq!(kernel.features & (gpu::F_MIRROR | gpu::F_COAT | gpu::F_COVERAGE), bits);
        assert_eq!(core.g.pipeline(kernel, true), fixed.main);
        if let Some(finish) = fixed.passes.get("finish") {
            assert_eq!(&core.g.kernel_pass(kernel, "finish"), finish);
        }
        let img = picture(core, 3);
        assert!(std::ptr::eq(core.g.scene_independent().unwrap(), fixed));
        assert!(core.kernel.is_none() && core.g.kernel_passes_made().is_empty());
        assert!(core.targets.kernel.first.size >= 96 * 54 * core.first_bytes());
        img
    };
    let id = SurfaceId::World(66);
    let mut state = live.surface_state(&id).unwrap();
    let mut next = state.source.clone();
    let initial = check(&mut live, 0);
    next.params[0] = 1.0;
    next.params[1] = 0.025;
    live.set_coating(&w, &mut state, &next).unwrap();
    check(&mut live, 0);
    next.params[1] = 0.01;
    live.set_coating(&w, &mut state, &next).unwrap();
    let mirror = check(&mut live, gpu::F_MIRROR);
    assert!(apart(&initial, &mirror) > 0.5);
    next.params[0] = 0.9;
    live.set_coating(&w, &mut state, &next).unwrap();
    check(&mut live, 0);
    next.layer[2] = 0.5;
    live.set_coating(&w, &mut state, &next).unwrap();
    check(&mut live, gpu::F_COAT);
    next.layer[2] = 0.;
    next.cutoff = -1.;
    live.set_coating(&w, &mut state, &next).unwrap();
    check(&mut live, gpu::F_COVERAGE);
    assert_ne!(live.sc.up.kernel.features & gpu::F_MASKED, 0);
    let original = state.source.clone();
    live.set_coating(&w, &mut state, &original).unwrap();
    check(&mut live, 0);
    let edit = |n, roughness| (SurfaceId::World(n), SurfaceFactors { color: [0.9; 3], metallic: 1., roughness });
    live.edit_surfaces(&[edit(66, 0.), edit(1, 0.)]).unwrap();
    check(&mut live, gpu::F_MIRROR);
    live.edit_surfaces(&[edit(66, 0.5)]).unwrap();
    check(&mut live, gpu::F_MIRROR);
    live.edit_surfaces(&[edit(1, 0.025)]).unwrap();
    check(&mut live, 0);
    // 整批校验应早于首次写入。第二项无效时，第一项及其镜面位都不能生效。
    assert!(live.edit_surfaces(&[edit(66, 0.), edit(1, f32::NAN)]).is_err());
    check(&mut live, 0);
}

// 将同一受光场景用于场景无关管线集验收。不能跳过设备初始化错误或用缓存命中代替句柄身份。
#[test]
#[ignore = "requires native hardware ray queries"]
fn scene_independent_glass_edits_reuse_pipelines() {
    let g = gpu::Gpu::new_with(gpu::GpuOptions { pipelines: gpu::PipelineMode::SceneIndependent, ..gpu::GpuOptions::from_env() }).unwrap();
    let set = g.scene_independent().unwrap();
    let main = set.main.clone();
    let passes = set.passes.clone();
    let post = set.post.clone();
    let mut w = screen_world();
    eprintln!("fixed_edit_begin");
    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 96, 54).unwrap();
    w.take_changes();
    let initial = picture(&mut live, 64);
    let mut last = initial.clone();
    for glass in [true, false] {
        w.set_material(66, screen_material(glass));
        assert!(!live.commit(&mut w).unwrap(), "unexpected rebuild: {:?}", live.fallback);
        let screen = live.sc.instances.iter().find(|i| i.name == "screen").unwrap();
        assert_eq!(screen.cast_shadow, !glass);
        forget(&mut live);
        let img = picture(&mut live, 64);
        let set = live.g.scene_independent().unwrap();
        assert_eq!(main, set.main);
        assert_eq!(passes, set.passes);
        assert!(std::sync::Arc::ptr_eq(&post, &live.passes));
        eprintln!("fixed_edit glass={glass} delta={} initial_delta={}", apart(&last, &img), apart(&initial, &img));
        assert!(apart(&last, &img) > 0.5);
        if !glass { assert!(apart(&initial, &img) < 0.5); }
        last = img;
    }

    // 贴图资源和灯的拓扑改变允许场景重建，但不能替换设备、重新编译或丢失可见变化。
    let mut check = |world: &mut World, label: &str, restored: bool| {
        let rebuilt = live.commit(world).unwrap();
        forget(&mut live);
        let img = picture(&mut live, 64);
        let set = live.g.scene_independent().unwrap();
        assert_eq!(main, set.main);
        assert_eq!(passes, set.passes);
        assert!(std::sync::Arc::ptr_eq(&post, &live.passes));
        let delta = apart(&last, &img);
        let baseline = apart(&initial, &img);
        eprintln!("fixed_edit {label} rebuilt={rebuilt} delta={delta} initial_delta={baseline}");
        assert!(delta > 0.5, "{label}: no visible change");
        if restored { assert!(baseline < 0.5, "{label}: stale output"); }
        last = img;
    };
    w.set_texture(70, super::assets_media::checker(4, 4, 2, [10, 25, 210], [10, 25, 210])).unwrap();
    let mut mapped = screen_material(false);
    mapped.map = Some(70);
    w.set_material(66, mapped);
    check(&mut w, "map_on", false);
    w.set_material(66, screen_material(false));
    check(&mut w, "map_off", true);
    let sun = serde_json::from_value(serde_json::json!({"type":"directional", "color":[0.1,0.3,1.0], "castShadow":true, "intensity":8.0, "angularDiameter":0.5})).unwrap();
    w.set_object(71, "extra".into(), None, Kind::Light(sun), true, false).unwrap();
    w.set_transform(71, Vec3::ZERO, glam::Quat::from_rotation_x(-0.4), Vec3::ONE).unwrap();
    check(&mut w, "sun_on", false);
    w.remove(71);
    check(&mut w, "sun_off", true);
    let original = w.environment.clone();
    for (label, color) in [("hdr_warm", [4.0, 0.2, 0.1, 1.0]), ("hdr_cool", [0.1, 0.2, 4.0, 1.0])] {
        w.set_texture(72, crate::world::Texture {
            source: crate::world::TextureSource::HdrPixels { width: 16, height: 8, flip_y: false, rgba: std::sync::Arc::new(vec![color; 128]) },
            srgb: false, wrap: true, repeat: [1.0; 2], offset: [0.0; 2],
        }).unwrap();
        let mut environment = original.clone();
        environment.sky = crate::desc::Sky::Hdri { texture: 72, intensity: 1.0, rotation: 0.0, sky_light_intensity: 1.0 };
        environment.background = None;
        w.set_environment(environment);
        check(&mut w, label, false);
    }
    w.set_environment(original);
    check(&mut w, "hdr_off", true);

    // 走完整换场入口而不是增量提交；不手动清历史，验证 open 自身的恢复行为。
    for (next, restored) in [(world(), false), (screen_world(), true)] {
        live.open(&next, Path::new(".")).unwrap();
        let img = picture(&mut live, 64);
        let set = live.g.scene_independent().unwrap();
        assert_eq!(main, set.main);
        assert_eq!(passes, set.passes);
        assert!(std::sync::Arc::ptr_eq(&post, &live.passes));
        let delta = apart(&last, &img);
        let baseline = apart(&initial, &img);
        eprintln!("fixed_edit open restored={restored} delta={delta} initial_delta={baseline}");
        assert!(delta > 0.5);
        if restored { assert!(baseline < 0.5); }
        last = img;
    }
}

#[test]
fn thin_walled_glass_and_unmapped_emission_preserve_straight_rays_and_display_brightness() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));

    // 1. Exposure-adaptive `toneMapped: false` unlit sign stays at the same display brightness across a 10-stop (1024x)
    //    camera exposure change (`ev100 = 0` vs `ev100 = 10`).
    let sign_world = |ev100: f32, tone_mapped: bool| {
        let mut w = World::default();
        let cam = serde_json::from_value(serde_json::json!({
            "fov": 45, "near": 0.1, "far": 100, "exposure": { "mode": "manual", "ev100": ev100 }
        }))
        .unwrap();
        w.set_object(9, "cam".into(), None, Kind::Camera(cam), true, false).unwrap();
        w.set_transform(9, Vec3::new(0.0, 0.0, 2.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_settings(crate::world::Settings { camera: Some(9), ..Default::default() });
        w.set_geometry(
            1,
            crate::world::Geometry {
                positions: vec![-2.0, -2.0, 0.0, 2.0, -2.0, 0.0, 2.0, 2.0, 0.0, -2.0, 2.0, 0.0],
                normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                uvs: vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
                indices: vec![0, 1, 2, 0, 2, 3],
                groups: vec![],
                colors: vec![],
            },
        )
        .unwrap();
        let mat: crate::desc::Material = serde_json::from_value(serde_json::json!({
            "name": "sign", "color": [0.3, 0.15, 0.45], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true,
            "unlit": true, "toneMapped": tone_mapped
        }))
        .unwrap();
        w.set_material(1, mat);
        w.set_object(1, "card".into(), None, Kind::Mesh { geometry: 1, material: 1, own_blas: false, materials: vec![] }, false, false).unwrap();
        w
    };
    let mut c_ev0 = match open(&sign_world(0.0, false)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let mut c_ev10_unmapped = open(&sign_world(10.0, false)).unwrap();
    let mut c_ev10_mapped = open(&sign_world(10.0, true)).unwrap();
    let p_ev0 = picture(&mut c_ev0, 16);
    let p_ev10_unmapped = picture(&mut c_ev10_unmapped, 16);
    let p_ev10_mapped = picture(&mut c_ev10_mapped, 16);
    assert!(
        apart(&p_ev0, &p_ev10_unmapped) < 1.5,
        "toneMapped: false keeps constant display brightness across 10 EV stops ({:.2} steps)",
        apart(&p_ev0, &p_ev10_unmapped)
    );
    assert!(
        apart(&p_ev10_unmapped, &p_ev10_mapped) > 40.0,
        "toneMapped: true dims to near-black at EV100=10 while toneMapped: false stays bright"
    );

    // 2. Thin-walled tilted glass (`thinWalled: true`) transmits a narrow vertical beacon straight through without the
    //    single-interface solid-glass refraction bend of an unmarked single-sheet plane.
    let glass_world = |thin_walled: Option<bool>| {
        let mut w = World::default();
        let cam = serde_json::from_value(serde_json::json!({
            "fov": 40, "near": 0.1, "far": 100, "exposure": { "mode": "manual", "ev100": 0.0 }
        }))
        .unwrap();
        w.set_object(9, "cam".into(), None, Kind::Camera(cam), true, false).unwrap();
        w.set_transform(9, Vec3::new(0.0, 0.0, 3.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_settings(crate::world::Settings { camera: Some(9), ..Default::default() });
        // Narrow vertical glowing bar at x = 0, z = -2.
        w.set_geometry(
            1,
            crate::world::Geometry {
                positions: vec![-0.08, -1.5, -2.0, 0.08, -1.5, -2.0, 0.08, 1.5, -2.0, -0.08, 1.5, -2.0],
                normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                uvs: vec![0.0; 8],
                indices: vec![0, 1, 2, 0, 2, 3],
                groups: vec![],
                colors: vec![],
            },
        )
        .unwrap();
        let bar_mat: crate::desc::Material = serde_json::from_value(serde_json::json!({
            "name": "bar", "color": [0.0, 0.0, 0.0], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
            "emissive": [1.0, 1.0, 1.0], "emissiveIntensity": 4.0, "doubleSided": true
        }))
        .unwrap();
        w.set_material(1, bar_mat);
        w.set_object(1, "bar".into(), None, Kind::Mesh { geometry: 1, material: 1, own_blas: false, materials: vec![] }, false, false).unwrap();

        if let Some(thin) = thin_walled {
            w.set_geometry(
                2,
                crate::world::Geometry {
                    positions: vec![-3.0, -3.0, 0.0, 3.0, -3.0, 0.0, 3.0, 3.0, 0.0, -3.0, 3.0, 0.0],
                    normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                    uvs: vec![0.0; 8],
                    indices: vec![0, 1, 2, 0, 2, 3],
                    groups: vec![],
                    colors: vec![],
                },
            )
            .unwrap();
            let pane_mat: crate::desc::Material = serde_json::from_value(serde_json::json!({
                "name": "pane", "color": [1.0, 1.0, 1.0], "opacity": 1.0, "metalness": 0.0, "roughness": 0.02,
                "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true,
                "transmission": 1.0, "ior": 1.7, "thinWalled": thin
            }))
            .unwrap();
            w.set_material(2, pane_mat);
            w.set_object(2, "pane".into(), None, Kind::Mesh { geometry: 2, material: 2, own_blas: false, materials: vec![] }, false, false).unwrap();
            w.set_transform(2, Vec3::new(0.0, 0.0, 1.0), glam::Quat::from_rotation_y(0.75), Vec3::ONE).unwrap();
        }
        w
    };
    let centroid_x = |px: &[u8]| -> f64 {
        let (mut wx, mut ws) = (0.0f64, 0.0f64);
        for y in 16..38 {
            for x in 0..96 {
                let i = (y * 96 + x) * 4;
                let lum = px[i] as f64 + px[i + 1] as f64 + px[i + 2] as f64;
                if lum > 60.0 {
                    wx += x as f64 * lum;
                    ws += lum;
                }
            }
        }
        wx / ws.max(1.0)
    };
    let cx_ref = centroid_x(&picture(&mut open(&glass_world(None)).unwrap(), 24));
    let cx_thin = centroid_x(&picture(&mut open(&glass_world(Some(true))).unwrap(), 24));
    let cx_solid_plane = centroid_x(&picture(&mut open(&glass_world(Some(false))).unwrap(), 24));
    assert!(
        (cx_thin - cx_ref).abs() < 0.75,
        "thin-walled tilted window keeps background unbent (cx={cx_thin:.2} vs ref={cx_ref:.2})"
    );
    assert!(
        (cx_solid_plane - cx_ref).abs() > 8.0,
        "single-interface refractive plane bends background significantly (cx={cx_solid_plane:.2} vs ref={cx_ref:.2})"
    );

    // 3. `toneMapped: false` on an emissive material: at EV100 = 10 the camera still sees it bright, and the wall
    //    beside it is lit by its emission as the scene states it, not by 1024 times that (the exposure's inverse is
    //    what the camera's own ray is given, and no bounce or emitter sample).
    let gi_world = |tone_mapped: bool| {
        let mut w = World::default();
        let cam = serde_json::from_value(serde_json::json!({
            "fov": 45, "near": 0.1, "far": 100, "exposure": { "mode": "manual", "ev100": 10.0 }
        }))
        .unwrap();
        w.set_object(9, "cam".into(), None, Kind::Camera(cam), true, false).unwrap();
        w.set_transform(9, Vec3::new(0.0, 0.0, 3.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_settings(crate::world::Settings { camera: Some(9), ..Default::default() });
        // Left: a diffuse white wall facing the camera (x = -1.6..-0.1, z = -0.2).
        w.set_geometry(
            1,
            crate::world::Geometry {
                positions: vec![-1.6, -1.5, -0.2, -0.1, -1.5, -0.2, -0.1, 1.5, -0.2, -1.6, 1.5, -0.2],
                normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                uvs: vec![0.0; 8],
                indices: vec![0, 1, 2, 0, 2, 3],
                groups: vec![],
                colors: vec![],
            },
        )
        .unwrap();
        let wall_mat: crate::desc::Material = serde_json::from_value(serde_json::json!({
            "name": "wall", "color": [0.9, 0.9, 0.9], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        }))
        .unwrap();
        w.set_material(1, wall_mat);
        w.set_object(1, "wall".into(), None, Kind::Mesh { geometry: 1, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();

        // Right: a small emitter turned toward both the camera and the wall (x = 0.35..0.95).
        w.set_geometry(
            2,
            crate::world::Geometry {
                positions: vec![0.35, -0.5, 0.4, 0.95, -0.5, -0.1, 0.95, 0.5, -0.1, 0.35, 0.5, 0.4],
                normals: vec![-0.64, 0.0, 0.77, -0.64, 0.0, 0.77, -0.64, 0.0, 0.77, -0.64, 0.0, 0.77],
                uvs: vec![0.0; 8],
                indices: vec![0, 1, 2, 0, 2, 3],
                groups: vec![],
                colors: vec![],
            },
        )
        .unwrap();
        let em_mat: crate::desc::Material = serde_json::from_value(serde_json::json!({
            "name": "lamp", "color": [0.0, 0.0, 0.0], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
            "emissive": [1.0, 0.25, 0.1], "emissiveIntensity": 2.0, "doubleSided": true, "toneMapped": tone_mapped
        }))
        .unwrap();
        w.set_material(2, em_mat);
        w.set_object(2, "lamp".into(), None, Kind::Mesh { geometry: 2, material: 2, own_blas: false, materials: vec![] }, false, false).unwrap();
        w
    };
    let p_gi_unmapped = picture(&mut open(&gi_world(false)).unwrap(), 16);
    let p_gi_mapped = picture(&mut open(&gi_world(true)).unwrap(), 16);
    let region_luma = |px: &[u8], x0: usize, x1: usize| -> f64 {
        let mut s = 0.0;
        let mut n = 0usize;
        for y in 20..34 {
            for x in x0..x1 {
                let i = (y * 96 + x) * 4;
                s += (px[i] as f64 + px[i + 1] as f64 + px[i + 2] as f64) / 3.0;
                n += 1;
            }
        }
        s / n.max(1) as f64
    };
    // (Columns 56..74: the emitter. Columns 16..40: the wall.)
    assert!(
        region_luma(&p_gi_unmapped, 56, 74) > region_luma(&p_gi_mapped, 56, 74) + 30.0,
        "the camera sees a `toneMapped: false` emitter bright at EV100 = 10"
    );
    assert!(
        (region_luma(&p_gi_unmapped, 16, 40) - region_luma(&p_gi_mapped, 16, 40)).abs() < 2.5,
        "the wall is lit alike by the emitter with `toneMapped: false` and without"
    );
}
