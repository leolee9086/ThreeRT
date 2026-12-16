use super::*;

pub(super) fn box_geom(hx: f32, hy: f32, hz: f32) -> Geometry {
    // Closed 6-face outward-normals box `[-hx..hx] x [-hy..hy] x [-hz..hz]`.
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
        ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
    ];
    let mut positions = Vec::with_capacity(72);
    let mut normals = Vec::with_capacity(72);
    let mut uvs = Vec::with_capacity(48);
    let mut indices = Vec::with_capacity(36);
    for (fi, (n, vs)) in faces.iter().enumerate() {
        let base = (fi * 4) as u32;
        for (vi, v) in vs.iter().enumerate() {
            positions.extend_from_slice(v);
            normals.extend_from_slice(n);
            uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
}

/// One emissive wall 50 m before a camera at `at`, in a scene with room for edits (its top-level structure has empty
/// slots): the picture after 16 frames. Wherever the camera stands it sees the wall: at the world's origin too, where
/// an empty slot must not stand in a ray's way.
fn wall_seen_from(at: Vec3, marker: bool) -> Option<(LiveCore, Vec<u8>)> {
    let mut w = World::default();
    w.set_material(5, serde_json::from_value(serde_json::json!({ "name": "wall", "color": [0.0, 0.0, 0.0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 1, 1], "emissiveIntensity": 100.0, "doubleSided": true })).unwrap());
    let s = 50.0;
    w.set_geometry(2, Geometry { positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
    // (A mesh the scene may edit: the scene gets its room.)
    w.set_object(10, "wall".into(), None, Kind::Mesh { geometry: 2, material: 5, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(10, at + Vec3::new(0.0, 0.0, -50.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    if marker {
        // (The scene's first instance stands where the camera does: the empty slots stand at that point. Its quad is 5 m
        // behind the camera, in its own space: a quad through the camera has every camera ray begin on a triangle, and
        // what hardware traversal returns for such a ray differs with the position and with the GPU.)
        w.set_material(1, serde_json::from_value(serde_json::json!({ "name": "m", "color": [0.5, 0.5, 0.5], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0.0, "doubleSided": true })).unwrap());
        w.set_geometry(3, Geometry { positions: vec![-0.1, -0.1, 5.0, 0.1, -0.1, 5.0, 0.1, 0.1, 5.0, -0.1, 0.1, 5.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
        w.set_object(3, "marker".into(), None, Kind::Mesh { geometry: 3, material: 1, own_blas: true, materials: vec![] }, true, false).unwrap();
        w.set_transform(3, at, glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    }
    w.set_object(4, "camera".into(), None, Kind::Camera(camera(50.0, None, manual(8.0))), true, false).unwrap();
    w.set_transform(4, at, glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_settings(Settings { camera: Some(4), ..Default::default() });
    let presets = crate::default_presets_dir();
    let mut live = match gpu::Gpu::new().and_then(|g| LiveCore::new(g, &w, Path::new("."), &presets, 96, 54)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipped: {e}");
            return None;
        }
    };
    let p = picture(&mut live, 16);
    Some((live, p))
}

#[test]
fn the_camera_at_the_worlds_origin_sees_what_it_sees_elsewhere() {
    for marker in [false, true] {
        let what = if marker { "the empty slots at the camera" } else { "the empty slots at the wall" };
        let Some((_, elsewhere)) = wall_seen_from(Vec3::new(0.31, 0.17, 0.23), marker) else { return };
        let Some((live, origin)) = wall_seen_from(Vec3::ZERO, marker) else { return };
        let (a, b) = (region_mean(&origin, [0, 0, 96, 54]), region_mean(&elsewhere, [0, 0, 96, 54]));
        eprintln!("ROOM ({what}): {} records of room, {} instances, hardware traversal {}; picture means {a:.1} at the origin, {b:.1} elsewhere; first instance at {:?}", live.sc.up.room.records, live.sc.instances.len(), live.g.hwrt, live.sc.instances.first().map(|i| i.world.w_axis.truncate()));
        assert!(!live.g.hwrt || live.sc.up.room.records > 0, "{what}: the scene has room for edits: empty slots in its top-level structure");
        assert!(b > 30.0, "{what}: the wall is seen from 0.4 m off the origin: {b}");
        let d = apart(&origin, &elsewhere);
        assert!(d < 1.0, "{what}: from the world's origin the picture is {d:.2} steps from the one seen 0.4 m away (means {a:.1} for {b:.1})");
    }
}

/// A wall lit by thirty-six lamps a centimetre wide (a path's light is one of them: a sample a pixel is noisy), traced
/// at half the output's resolution, the camera drifting a twentieth of a pixel a frame: how much the means of 4 x 4
/// pixels change from one frame to the next. The samples' noise is no finding against the upscaler's history
/// (live.wgsl `reject`: the mean of the samples around counts by its standard error), so the history is neither
/// corrected by it nor dropped for it: 1.10 steps of 255 on an M4, where the mean of the nine nearest, less half its
/// scatter, gave 1.45.
#[test]
fn a_noisy_picture_holds_from_frame_to_frame() {
    let presets = crate::default_presets_dir();
    let mut w = world();
    // (The sun and the lamp away: the small lamps before the wall light it.)
    w.set_visible(20, false).unwrap();
    w.set_visible(12, false).unwrap();
    w.set_material(6, serde_json::from_value(serde_json::json!({ "name": "spark", "color": [0.0, 0.0, 0.0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 0.8, 0.6], "emissiveIntensity": 20000.0, "doubleSided": true })).unwrap());
    w.set_geometry(7, Geometry { positions: vec![-0.005, -0.005, 0.0, 0.005, -0.005, 0.0, 0.005, 0.005, 0.0, -0.005, 0.005, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
    for i in 0..36u32 {
        w.set_object(100 + i, format!("spark {i}"), None, Kind::Mesh { geometry: 7, material: 6, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(100 + i, Vec3::new(-0.75 + 0.3 * (i % 6) as f32, -0.75 + 0.3 * (i / 6) as f32, 0.15), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    }
    let mut live = match gpu::Gpu::new().and_then(|g| LiveCore::new(g, &w, Path::new("."), &presets, 96, 54)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    live.set_scale(0.5);
    w.take_changes();
    let frame = |k: u32, live: &mut LiveCore, w: &mut World| {
        w.set_transform(4, Vec3::new(0.004 * k as f32, 0.0, 5.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        live.commit(w).unwrap();
        picture(live, 1)
    };
    let blocks = |p: &[u8]| -> Vec<f64> { (0..13 * 24).map(|b| region_mean(p, [b % 24 * 4, b / 24 * 4, b % 24 * 4 + 4, b / 24 * 4 + 4])).collect() };
    let mut last = Vec::new();
    for k in 0..48 {
        last = frame(k, &mut live, &mut w);
    }
    let mut change = 0.0;
    for k in 48..64 {
        let next = frame(k, &mut live, &mut w);
        change += (blocks(&last).iter().zip(blocks(&next)).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / (13.0 * 24.0)).sqrt() / 16.0;
        last = next;
    }
    let lit = region_mean(&last, [0, 0, 96, 54]);
    eprintln!("HOLDS: the picture's 4 x 4 means change {change:.3} steps a frame (its mean {lit:.1})");
    assert!(lit > 10.0, "the lamps light the wall: the picture's mean is {lit:.1}");
    assert!(change < 1.25, "the picture's 4 x 4 means change {change:.3} steps from a frame to the next");
}

/// The lights a camera hit resamples, in a pass of their own after the paths (pathtrace.wgsl `direct`, from the
/// surface the paths leave there), light it as the paths did themselves: a wall under thirty-six lamps a centimetre
/// wide and fifteen point lights (twelve cast shadows, more than are summed exactly: resampled), the same picture
/// either way, at the view's size and at half of it. The two take the same samples; the pass has the surface's
/// normals and its material's numbers in fewer bits (0.02 steps of 255 here).
#[test]
fn a_camera_hits_lights_in_their_own_pass_are_the_paths() {
    let presets = crate::default_presets_dir();
    let shot = |apart: bool, scale: f32| -> Option<(Vec<u8>, u64, bool)> {
        let mut w = world();
        w.set_visible(20, false).unwrap();
        w.set_material(6, serde_json::from_value(serde_json::json!({ "name": "spark", "color": [0.0, 0.0, 0.0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 0.8, 0.6], "emissiveIntensity": 4000.0, "doubleSided": true })).unwrap());
        w.set_geometry(7, Geometry { positions: vec![-0.005, -0.005, 0.0, 0.005, -0.005, 0.0, 0.005, 0.005, 0.0, -0.005, 0.005, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
        for i in 0..36u32 {
            w.set_object(100 + i, format!("spark {i}"), None, Kind::Mesh { geometry: 7, material: 6, own_blas: false, materials: vec![] }, true, false).unwrap();
            w.set_transform(100 + i, Vec3::new(-0.75 + 0.3 * (i % 6) as f32, -0.75 + 0.3 * (i / 6) as f32, 0.15), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        // (Twelve that cast shadows: resampled, the pass's. Three that cast none: summed exactly, the paths' still.)
        for i in 0..15u32 {
            let lamp = serde_json::from_value(serde_json::json!({ "type": "point", "color": [0.6, 0.8, 1.0], "castShadow": i < 12, "intensity": 40.0, "radius": 0.02, "range": 0.0 })).unwrap();
            w.set_object(200 + i, format!("lamp {i}"), None, Kind::Light(lamp), true, false).unwrap();
            w.set_transform(200 + i, Vec3::new(-0.8 + 0.5 * (i % 4) as f32, -0.6 + 0.6 * (i / 4) as f32, 0.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        let mut live = match gpu::Gpu::new().and_then(|g| LiveCore::new(g, &w, Path::new("."), &presets, 96, 54)) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipped: {e}");
                return None;
            }
        };
        live.direct_pass = apart;
        live.light_reuse = false;
        live.set_scale(scale);
        let p = picture(&mut live, 32);
        let made = live.g.kernel_passes_made().contains(&"direct");
        Some((p, live.targets.kernel.first.size, made))
    };
    // (At half the size too: the first pass's buffer, of the view's size at first, has the room there unasked.)
    for scale in [1.0, 0.5] {
        let Some((own, room, made)) = shot(true, scale) else { return };
        let Some((paths, room_paths, _)) = shot(false, scale) else { return };
        let Some((again, _, _)) = shot(true, scale) else { return };
        let (lit, d, run) = (region_mean(&own, [0, 0, 96, 54]), apart(&own, &paths), apart(&own, &again));
        eprintln!("OWN PASS at {scale}: the picture's mean {lit:.1}; {d:.3} steps from the paths' own, {run:.3} from another run of itself; the first pass's buffer {room} bytes for {room_paths}");
        assert!(made, "the pass was made");
        assert!(room >= room_paths, "the surfaces' room");
        assert!(lit > 20.0, "the lamps light the wall: the picture's mean is {lit:.1}");
        assert!(d < run + 0.1, "at {scale} the pass's picture is {d:.3} steps from the paths' own ({run:.3} between two runs of the pass)");
    }
}

/// Devices with hardware ray queries and >= 16 storage buffers per stage select `PipelineTier::Native` automatically
/// (binding `KernelBufs::reservoirs` and reporting `"tier": "native"`), while `GpuOptions { tier: Some(WebCompat) }`
/// selects the browser-compatible tier (`reservoirs` unbound, `"tier": "web-compat"`) and renders the same picture.
#[test]
fn tiered_pipeline_routes_native_and_web_automatically() {
    let presets = crate::default_presets_dir();
    let g_auto = match gpu::Gpu::new_with(gpu::GpuOptions::default()) {
        Ok(g) if g.hwrt && !g.merged && g.max_stage_storage_buffers >= 16 => g,
        other => return eprintln!("skipped: {}", other.map_or_else(|e| e.to_string(), |_| "adapter lacks HWRT or >=16 stage storage buffers".into())),
    };
    assert_eq!(g_auto.tier, gpu::PipelineTier::Native);
    assert!(g_auto.is_native_tier());

    let g_web = gpu::Gpu::new_with(gpu::GpuOptions { tier: Some(gpu::PipelineTier::WebCompat), ..Default::default() }).expect("WebCompat tier");
    assert_eq!(g_web.tier, gpu::PipelineTier::WebCompat);
    assert!(!g_web.is_native_tier());

    let w = world();
    let mut native = LiveCore::new(g_auto, &w, Path::new("."), &presets, 96, 54).unwrap();
    let mut compat = LiveCore::new(g_web, &w, Path::new("."), &presets, 96, 54).unwrap();
    assert!(native.targets.kernel.reservoirs.is_some(), "Native tier allocates group-1 reservoir buffer");
    assert!(compat.targets.kernel.reservoirs.is_none(), "WebCompat tier omits group-1 reservoir buffer");
    assert_eq!(native.meta()["tier"], "native");
    assert_eq!(compat.meta()["tier"], "web-compat");

    native.ensure_reservoirs(96 * 54 * 2);
    assert!(native.targets.kernel.reservoirs.as_ref().unwrap().size >= 96 * 54 * 2 * 16, "Native reservoir buffer grows on demand");
    compat.ensure_reservoirs(96 * 54 * 2);
    assert!(compat.targets.kernel.reservoirs.is_none(), "WebCompat ensure_reservoirs stays unbound");

    let (pn, pw) = (picture(&mut native, 24), picture(&mut compat, 24));
    let (mn, mw, diff) = (region_mean(&pn, [0, 0, 96, 54]), region_mean(&pw, [0, 0, 96, 54]), apart(&pn, &pw));
    eprintln!("TIERS: native mean={mn:.2}, web-compat mean={mw:.2}, apart={diff:.3}");
    assert!(native.g.kernel_passes_made().contains(&"direct_temporal"), "Native tier compiles direct_temporal");
    assert!(native.g.kernel_passes_made().contains(&"indirect_temporal"), "Native tier compiles indirect_temporal");
    assert!(native.g.kernel_passes_made().contains(&"indirect_spatial"), "Native tier compiles indirect_spatial");
    assert!(!compat.g.kernel_passes_made().contains(&"direct_temporal"), "WebCompat tier omits direct_temporal");
    assert!(!compat.g.kernel_passes_made().contains(&"indirect_temporal"), "WebCompat tier omits indirect_temporal");
    assert!(!compat.g.kernel_passes_made().contains(&"indirect_spatial"), "WebCompat tier omits indirect_spatial");
    assert!(mn > 15.0 && mw > 15.0, "both tiers render a lit image ({mn:.2} vs {mw:.2})");
    assert!(diff < 2.0, "tiers agree on the rendered image ({diff:.3} steps)");
}

/// Native two-pass spatiotemporal reservoir resampling (`direct_temporal` -> `direct`) lowers 1-spp raw sample flicker
/// across frames in a scene with many shadow-casting local lights and small emitters, preserves the converged mean
/// radiance, and follows an in-place lighting edit without stale history.
#[test]
fn two_pass_reservoir_resampling_cuts_many_light_noise_and_keeps_mean() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let g_probe = match open_gpu() {
        Ok(g) if g.is_native_tier() => g,
        other => return eprintln!("skipped: {}", other.map_or_else(|e| e.to_string(), |_| "not on Native tier".into())),
    };
    drop(g_probe);

    let build_world = || {
        let mut w = world();
        w.set_visible(12, false).unwrap();
        w.set_visible(20, false).unwrap();
        w.set_material(6, serde_json::from_value(serde_json::json!({ "name": "emit", "color": [0.0, 0.0, 0.0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1.0, 0.82, 0.6], "emissiveIntensity": 2500.0, "doubleSided": true })).unwrap());
        w.set_geometry(7, Geometry { positions: vec![-0.01, -0.01, 0.0, 0.01, -0.01, 0.0, 0.01, 0.01, 0.0, -0.01, 0.01, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
        for i in 0..24u32 {
            w.set_object(100 + i, format!("card {i}"), None, Kind::Mesh { geometry: 7, material: 6, own_blas: false, materials: vec![] }, true, false).unwrap();
            w.set_transform(100 + i, Vec3::new(-0.9 + 0.36 * (i % 6) as f32, -0.6 + 0.4 * (i / 6) as f32, 0.25), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        for i in 0..28u32 {
            let lamp = serde_json::from_value(serde_json::json!({ "type": "point", "color": [0.7, 0.85, 1.0], "castShadow": true, "intensity": 18.0, "radius": 0.02, "range": 0.0 })).unwrap();
            w.set_object(200 + i, format!("lamp {i}"), None, Kind::Light(lamp), true, false).unwrap();
            w.set_transform(200 + i, Vec3::new(-1.05 + 0.35 * (i % 7) as f32, -0.65 + 0.43 * (i / 7) as f32, 0.7), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        w
    };

    let measure_raw = |reuse: bool| -> (f64, f64, u32) {
        let w = build_world();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, 96, 54).unwrap();
        live.light_reuse = reuse;
        live.fixed_dt = Some(1.0 / 60.0);
        live.set_reconstruction(Method::Off);
        for _ in 0..8 {
            let _ = picture(&mut live, 1);
        }
        let mut prev = picture(&mut live, 1);
        let mut flicker = 0.0;
        let mut mean_sum = region_mean(&prev, [8, 8, 88, 46]);
        let frames = 16;
        for _ in 0..frames {
            let next = picture(&mut live, 1);
            mean_sum += region_mean(&next, [8, 8, 88, 46]);
            let rms = (prev.chunks_exact(4).zip(next.chunks_exact(4)).map(|(a, b)| {
                let da = (a[0] as f64 + a[1] as f64 + a[2] as f64) / 3.0;
                let db = (b[0] as f64 + b[1] as f64 + b[2] as f64) / 3.0;
                (da - db) * (da - db)
            }).sum::<f64>() / (96.0 * 54.0)).sqrt();
            flicker += rms / frames as f64;
            prev = next;
        }
        (flicker, mean_sum / (frames + 1) as f64, live.lreuse_cap)
    };

    let (fl_on, mean_on, cap_on) = measure_raw(true);
    let (fl_off, mean_off, _) = measure_raw(false);
    eprintln!("RESERVOIRS (1-spp raw): flicker {fl_off:.2} -> {fl_on:.2}, mean {mean_off:.2} vs {mean_on:.2}, cap={cap_on}");
    assert!(cap_on >= 96 * 54, "reservoir capacity covers traced grid ({cap_on})");
    assert!(mean_on > 20.0 && (mean_on - mean_off).abs() < 2.5, "unbiased mean preserved ({mean_on:.2} vs {mean_off:.2})");
    assert!(fl_on < fl_off * 0.88, "1-spp frame-to-frame flicker reduced ({fl_off:.2} -> {fl_on:.2})");

    // Turning off emitters and half the point lights in place lowers the lit picture promptly.
    let mut w = build_world();
    let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, 96, 54).unwrap();
    live.fixed_dt = Some(1.0 / 60.0);
    w.take_changes();
    let before = region_mean(&picture(&mut live, 24), [8, 8, 88, 46]);
    for i in 0..24u32 {
        w.set_power(100 + i, 0.0).unwrap();
    }
    for i in 0..20u32 {
        w.set_power(200 + i, 0.0).unwrap();
    }
    assert!(!live.commit(&mut w).unwrap(), "power edit in place");
    let after = region_mean(&picture(&mut live, 24), [8, 8, 88, 46]);
    eprintln!("RESERVOIRS power edit: {before:.2} -> {after:.2}");
    assert!(after < before * 0.65, "dimmed in place without stale light ({before:.2} -> {after:.2})");
}

/// Primary clear-glass transmission chain (`CHAIN_GLASS`), normal-map mip variance roughness compensation
/// (`A_PATH_REG`), and specular guide fixes (`surface_guides`, `refl_res.w` hit-distance persistence):
/// 1. Through a smooth dielectric pane (`transmission = 1`), `first_hit` records `chain = 1` at the pane while G-Buffer
///    depth and 3D motion vectors track the interior wall behind it, `emit` carries the deterministic outer Fresnel
///    reflection every 1-spp frame without roulette dropout, decoupled output guides (`scale = 0.5`) agree with full
///    resolution, and clearing `A_PATH_REG` compiles the chain out cleanly;
/// 2. Sub-pixel normal-map variance widens filtered microfacet roughness (`emit.w`) under `A_PATH_REG` while leaving
///    `A_LIVE & !A_PATH_REG` at the material's authored roughness;
/// 3. Built-in specular filtering persists reflection hit distance in `refl_res.w`, and `surface_guides` preserves
///    semi-rough glossy hit distance (`rough < 0.65`) and refracts transmitted guides with `1 / eta`.
#[test]
fn glass_chain_normal_variance_and_specular_guides_hold_steady() {
    let presets = crate::default_presets_dir();
    let open_with = |w: &World, approx: Option<u32>, sz: (u32, u32)| {
        gpu::Gpu::new_with(gpu::GpuOptions { approx, ..Default::default() })
            .and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, sz.0, sz.1))
    };

    // 1. Clear-glass pane at z = 2.5 in front of a movable wall at z = 0, with a bright sign at z = 7 behind the camera.
    let mut w = world();
    w.set_visible(11, false).unwrap();
    w.set_object(10, "wall".into(), None, Kind::Mesh { geometry: 2, material: 1, own_blas: false, materials: vec![] }, true, true).unwrap();
    w.set_material(70, serde_json::from_value(serde_json::json!({
        "name": "pane", "color": [1.0, 1.0, 1.0], "opacity": 1.0, "metalness": 0.0, "roughness": 0.01,
        "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "transmission": 1.0, "ior": 1.5, "doubleSided": true
    })).unwrap());
    w.set_object(70, "pane".into(), None, Kind::Mesh { geometry: 2, material: 70, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(70, Vec3::new(0.0, 0.0, 2.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_material(71, serde_json::from_value(serde_json::json!({
        "name": "sign", "color": [0.0, 0.0, 0.0], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
        "emissive": [1.0, 0.5, 0.2], "emissiveIntensity": 80.0, "doubleSided": true
    })).unwrap());
    w.set_object(71, "sign".into(), None, Kind::Mesh { geometry: 2, material: 71, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(71, Vec3::new(0.0, 0.0, 7.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

    let mut live = match open_with(&w, None, (96, 54)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    if !live.g.hwrt {
        return eprintln!("skipped: software traversal");
    }
    w.take_changes();
    live.fixed_dt = Some(1.0 / 60.0);
    live.render(1, |_, _| {});
    let (iw, ih) = live.internal_size();
    let pixels = (iw * ih) as u64;
    let centre = (ih / 2 * iw + iw / 2) as usize;
    let read_glass = |c: &LiveCore| -> (Vec<[f32; 8]>, Vec<[f32; 20]>, Vec<[f32; 4]>) {
        let (f, m) = (&c.targets.kernel.first, &c.targets.kernel.motion);
        (
            read_back(c, &f.buffer, f.offset, pixels * 32),
            read_back(c, &c.targets.accum, 0, pixels * gpu::SAMPLE_BYTES),
            read_back(c, &m.buffer, m.offset, pixels * 16),
        )
    };
    let (hits, samples, _) = read_glass(&live);
    let chain = hits[centre][7] as u32 >> 16;
    assert_eq!(chain, 1, "centre pixel chains through the clear glass pane");
    assert!(
        (hits[centre][0] - 2.5).abs() < 0.08 && (samples[centre][3] - 5.0).abs() < 0.12,
        "glass hit at {}, interior wall optical depth {} (expected ~2.5 and ~5.0)",
        hits[centre][0],
        samples[centre][3]
    );
    assert!(samples[centre][12] > 2.0, "deterministic outer Fresnel reflection carries the sign behind the camera: emit.r = {}", samples[centre][12]);

    // Move the interior wall +0.25 along X behind the stationary pane: G-Buffer motion tracks the interior wall.
    w.set_transform(10, Vec3::new(0.25, 0.0, 0.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "interior wall moved in place");
    live.render(1, |_, _| {});
    let (_, _, motion) = read_glass(&live);
    let mv = Vec3::new(motion[centre][0], motion[centre][1], motion[centre][2]);
    assert!(
        motion[centre][3] > 0.5 && (mv - Vec3::new(-0.25, 0.0, 0.0)).length() < 5e-3,
        "glass pixel motion tracks interior wall (-0.25, 0, 0), got {:?}",
        motion[centre]
    );

    // Decoupled output-grid guides (`scale = 0.5`) follow the same clear-glass chain as full resolution.
    let full_pic = picture(&mut live, 16);
    live.set_scale(0.5);
    let half_pic = picture(&mut live, 16);
    let (m_full, m_half) = (region_mean(&full_pic, [24, 14, 72, 40]), region_mean(&half_pic, [24, 14, 72, 40]));
    assert!(
        m_full > 20.0 && (m_full - m_half).abs() < m_full * 0.12,
        "decoupled output guides agree through clear glass: full={m_full:.2}, half={m_half:.2}"
    );

    // Clearing `A_PATH_REG` disables the glass chain cleanly (`chain == 0`, primary depth stays on the pane).
    let mut exact = open_with(&w, Some(gpu::A_LIVE & !gpu::A_PATH_REG), (96, 54)).unwrap();
    exact.fixed_dt = Some(1.0 / 60.0);
    exact.render(1, |_, _| {});
    let (hits_ex, samples_ex, _) = read_glass(&exact);
    assert_eq!(hits_ex[centre][7] as u32 >> 16, 0, "clearing A_PATH_REG disables glass chain");
    assert!((samples_ex[centre][3] - 2.5).abs() < 0.08, "without A_PATH_REG primary depth stays at the pane ({})", samples_ex[centre][3]);

    // 2. High-frequency normal map mip variance widens roughness under `A_PATH_REG`.
    let mut wn = world();
    let tex_w = 64u32;
    let nmap_rgba: Vec<u8> = (0..tex_w * tex_w)
        .flat_map(|i| if ((i % tex_w) ^ (i / tex_w)) & 1 == 0 { [215u8, 128, 205, 255] } else { [41u8, 128, 205, 255] })
        .collect();
    wn.set_texture(
        9,
        crate::world::Texture {
            source: crate::world::TextureSource::Pixels { width: tex_w, height: tex_w, rgba: std::sync::Arc::new(nmap_rgba) },
            srgb: false,
            wrap: true,
            repeat: [32.0, 32.0],
            offset: [0.0, 0.0],
        },
    ).unwrap();
    wn.set_material(1, serde_json::from_value(serde_json::json!({
        "name": "bumpy", "color": [0.5, 0.5, 0.5], "opacity": 1.0, "metalness": 0.8, "roughness": 0.03,
        "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0,
        "normalMap": 9, "normalScale": [1.0, 1.0], "doubleSided": true
    })).unwrap());
    let mut ln_on = open_with(&wn, None, (96, 54)).unwrap();
    let mut ln_off = open_with(&wn, Some(gpu::A_LIVE & !gpu::A_PATH_REG), (96, 54)).unwrap();
    ln_on.render(1, |_, _| {});
    ln_off.render(1, |_, _| {});
    let s_on: Vec<[f32; 20]> = read_back(&ln_on, &ln_on.targets.accum, 0, pixels * gpu::SAMPLE_BYTES);
    let s_off: Vec<[f32; 20]> = read_back(&ln_off, &ln_off.targets.accum, 0, pixels * gpu::SAMPLE_BYTES);
    let (r_on, r_off) = (s_on[centre][15], s_off[centre][15]);
    eprintln!("NORMAL VARIANCE ROUGHNESS: off={r_off:.3} -> on={r_on:.3}");
    assert!(r_off < 0.05 && r_on > 0.15, "filtered normal-map variance widens microfacet roughness ({r_off:.3} -> {r_on:.3})");

    // 3. Specular hit-distance persistence (`refl_res.w`) and joint-denoiser `surface_guides` (`MetalFxDenoised` where available).
    let mut wg = world();
    wg.set_material(1, serde_json::from_value(serde_json::json!({
        "name": "gloss", "color": [0.8, 0.8, 0.8], "opacity": 1.0, "metalness": 1.0, "roughness": 0.30,
        "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
    })).unwrap());
    wg.set_object(72, "backdrop".into(), None, Kind::Mesh { geometry: 2, material: 5, own_blas: false, materials: vec![] }, true, false).unwrap();
    wg.set_transform(72, Vec3::new(0.0, 0.0, 6.5), glam::Quat::IDENTITY, Vec3::splat(3.0)).unwrap();
    let mut lg = open_with(&wg, None, (256, 144)).unwrap();
    lg.fixed_dt = Some(1.0 / 60.0);
    lg.render(1, |_, _| {});
    let n256 = (256 * 144) as u64;
    let rr = lg.targets.buf("refl_res");
    let refl_res: Vec<[f32; 4]> = read_back(&lg, &rr.buffer, rr.offset, n256 * 16);
    let hit_count = refl_res.iter().filter(|v| v[3] > 0.1 && v[3] < 20.0).count();
    assert!(hit_count > 50, "stemporal persists specular reflection hit distance in refl_res.w ({hit_count} pixels)");

    #[cfg(metalfx)]
    {
        lg.set_reconstruction(Method::MetalFxDenoised);
        lg.render(1, |_, _| {});
        if lg.reconstruction() == Method::MetalFxDenoised {
            let sg_px: Vec<[f32; 20]> = read_back(&lg, &lg.targets.accum, 0, n256 * gpu::SAMPLE_BYTES);
            let kept = sg_px.iter().filter(|p| p[15] > 0.25 && p[15] < 0.50 && p[19] > 0.1 && p[19] < 20.0).count();
            assert!(kept > 50, "surface_guides preserves semi-rough glossy spec.w hit distance ({kept} pixels)");
        }
    }
}

/// Temporal history preservation across idle spark bursts, post-only preset animations, and joint-denoiser dynamic
/// resolution hysteresis:
/// 1. `spark_burst` particle emitters engage `live_lighting()` inside their active emission window (plus decay margin),
///    release it during idle gaps (or when unpowered) so `history_len` climbs past 24, and re-engage on a new burst;
/// 2. Post-only settings overrides (`vignette`, `chromaticAberration`) leave `lit_changed` and the 3D colour-grading
///    LUT untouched, while `native` preset changes mark `lit_changed` and `colorGrading` changes rebuild the LUT;
/// 3. Under a joint denoiser (`Active::Joint`), `govern_resolution` holds its discrete scale tier across minor
///    frame-time jitter (`|target - scale| <= 0.08`) and steps cleanly to a lower discrete tier under heavy load.
#[test]
fn idle_sparks_post_edits_and_joint_hysteresis_preserve_history() {
    let presets = crate::default_presets_dir();
    let open = |w: &World, sz: (u32, u32)| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, sz.0, sz.1));

    // 1. Idle spark_burst window and power gating.
    let mut ws = world();
    ws.set_particle_fn(
        "spark_burst",
        "fn pf_spark_burst(i: PIn, p: array<vec4<f32>, 8>) -> POut { return POut(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.01, 0.0, 0.0), vec3<f32>(0.0, 0.01, 0.0), true, vec4<f32>(0.0)); }".into(),
        String::new(),
    );
    ws.set_object(
        80,
        "sparks".into(),
        None,
        Kind::Particles { count: 4, emitter: "spark_burst".into(), params: vec![0.0, 1.0, 0.0, 1.0, 0.2, 0.0, 0.0, 10.0], material: 5, emitter_area: 0.01 },
        true,
        false,
    ).unwrap();
    let mut ls = match open(&ws, (96, 54)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    ws.take_changes();
    if ls.g.hwrt {
        assert!(ls.live_lighting(), "at t = 0 inside the 0.2 s burst window, live_lighting is active");
        ls.set_time(2.0);
        assert!(!ls.live_lighting(), "at t = 2.0 s during the idle gap, live_lighting is released");
        picture(&mut ls, 40);
        assert!(ls.history_len > 30.0, "history_len ({:.1}) climbs past the 24-frame live-lighting cap when sparks are idle", ls.history_len);

        // Triggering a fresh burst via customData[0] = 2.0 re-engages live_lighting immediately.
        ws.set_custom(80, [2.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(!ls.commit(&mut ws).unwrap(), "particle customData updated in place");
        assert!(ls.live_lighting(), "new burst start at t = 2.0 re-engages live_lighting");

        // Hiding the particle node releases live_lighting once settled; likewise an unpowered emitter at build time.
        ws.set_visible(80, false).unwrap();
        ls.commit(&mut ws).unwrap();
        ls.lit_changed = 0;
        assert!(!ls.live_lighting(), "hidden particle emitter does not clamp history");
        ws.set_visible(80, true).unwrap();
        ws.set_power(80, 0.0).unwrap();
        let ls_zero = open(&ws, (96, 54)).unwrap();
        assert!(!ls_zero.live_lighting(), "zero-power particle emitter at build does not clamp history");
    }

    // 2. Post-only settings tweaks preserve temporal history and skip 3D LUT rebuilds.
    let mut wp = world();
    let mut lp = open(&wp, (96, 54)).unwrap();
    wp.take_changes();
    picture(&mut lp, 40);
    assert!(lp.history_len > 30.0);
    lp.lit_changed = 0;
    let lut_key_before = lp.post_key.clone();

    wp.set_settings(Settings {
        overrides: Some(serde_json::json!({ "post": { "vignette": 0.45, "chromaticAberration": 0.8 } })),
        ..wp.settings.clone()
    });
    assert!(!lp.commit(&mut wp).unwrap(), "post-only settings override in place");
    assert_eq!(lp.lit_changed, 0, "post-only override does not flag lit_changed");
    assert_eq!(lp.post_key, lut_key_before, "vignette / fringe tweak skips 3D LUT rebuild");
    picture(&mut lp, 1);
    assert!(lp.history_len > 31.0, "history_len ({:.1}) continues accumulating across post-only tweaks", lp.history_len);

    wp.set_settings(Settings {
        overrides: Some(serde_json::json!({ "post": { "colorGrading": { "saturation": [1.15, 1.15, 1.15] } } })),
        ..wp.settings.clone()
    });
    assert!(!lp.commit(&mut wp).unwrap(), "colorGrading override in place");
    assert_eq!(lp.lit_changed, 0, "colorGrading override still preserves lighting history");
    assert_ne!(lp.post_key, lut_key_before, "colorGrading change rebuilds the 3D LUT");

    wp.set_settings(Settings {
        overrides: Some(serde_json::json!({ "native": { "maxBounces": 2 } })),
        ..wp.settings.clone()
    });
    assert!(!lp.commit(&mut wp).unwrap(), "native preset override in place");
    assert!(lp.lit_changed > 0, "native path-tracing preset change marks lit_changed");

    // 3. Joint denoiser discrete render-scale hysteresis.
    #[cfg(metalfx)]
    {
        let mut lj = open(&world(), (640, 360)).unwrap();
        lj.view_mode = 0;
        lj.set_scale(0.0);
        lj.render_scale = 1.0;
        lj.set_reconstruction(Method::MetalFxDenoised);
        lj.render(1, |_, _| {});
        if lj.reconstruction() == Method::MetalFxDenoised {
            // Mild fluctuation (`target ~ 0.949`, within 0.08 hysteresis): scale stays pinned at 1.0.
            (lj.gpu_ms, lj.gpu_frame, lj.frame) = (16.65, 200, 211);
            lj.govern_resolution(60);
            assert_eq!(lj.render_scale, 1.0, "small GPU-time swing holds joint scale steady at 1.0");

            // Heavy load (`gpu_ms = 36 ms`, `target ~ 0.645`): steps cleanly to the highest discrete tier <= target (`0.58`).
            (lj.gpu_ms, lj.gpu_frame, lj.frame) = (36.0, 220, 241);
            lj.govern_resolution(60);
            assert!((lj.render_scale - 0.58).abs() < 1e-3, "heavy load steps to discrete 0.58 tier, got {}", lj.render_scale);
        }
    }
}

/// Lens flare, lens dirt, and programmable WGSL `PostFunction`s (single odd pass and chained even passes) apply in
/// place without rebuilding the scene, without resetting temporal lighting history, and restore the baseline once cleared.
#[test]
fn post_optics_and_post_function_apply_in_place() {
    let presets = crate::default_presets_dir();
    let mut w = world();
    // Add an off-centre bright emissive square so bloom / flare / dirt have a crisp source.
    w.set_material(6, serde_json::from_value(serde_json::json!({ "name": "beacon", "color": [0.0, 0.0, 0.0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 0.9, 0.7], "emissiveIntensity": 200.0, "doubleSided": true })).unwrap());
    w.set_geometry(7, Geometry { positions: vec![-0.18, -0.18, 0.0, 0.18, -0.18, 0.0, 0.18, 0.18, 0.0, -0.18, 0.18, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
    w.set_object(90, "beacon".into(), None, Kind::Mesh { geometry: 7, material: 6, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(90, Vec3::new(-0.6, 0.35, 0.2), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let base = picture(&mut live, 8);
    let lit_before = live.lit_changed;
    assert!(live.post_fx.is_none(), "scenes without PostFunction never compile post_fx");

    // 1. Lens flare + lens dirt applied in place: no rebuild, no lit_changed bump, matches a fresh view.
    w.set_settings(Settings {
        overrides: Some(serde_json::json!({ "post": { "lensFlare": { "intensity": 1.2, "threshold": 0.4 }, "lensDirt": { "intensity": 1.4, "tint": [1.0, 0.95, 0.9] } } })),
        ..w.settings.clone()
    });
    assert!(!live.commit(&mut w).unwrap(), "lens optics: in place");
    assert_eq!(live.lit_changed, lit_before, "post-only edit must not reset temporal lighting history");
    let optics = picture(&mut live, 4);
    assert!(apart(&base, &optics) > 1.0, "lens flare + dirt changed the picture ({:.2} steps)", apart(&base, &optics));
    let mut fresh = open(&w).unwrap();
    picture(&mut fresh, 4);
    same_state("lens optics", &live, &fresh);

    // 2. Single PostFunction (odd pass count: fa -> fb -> copy to fa) and dynamic parameter edit.
    let tint_wgsl = "fn post_tint(c_in: vec3<f32>, i: PostIn, p: array<vec4<f32>, 8>) -> vec3<f32> {\n    var c = c_in;\n    c = color(i.uv) * p[0].rgb + bloom(i.uv) * p[0].w;\n    return c;\n}\n".to_string();
    let gain_wgsl = "fn post_gain(c_in: vec3<f32>, i: PostIn, p: array<vec4<f32>, 8>) -> vec3<f32> {\n    var c = c_in;\n    c = c * p[0].x;\n    return c;\n}\n".to_string();
    w.set_post_fn("tint", tint_wgsl, String::new());
    w.set_post_fn("gain", gain_wgsl, String::new());
    w.set_settings(Settings {
        overrides: Some(serde_json::json!({ "post": { "shaders": [{ "id": "tint", "params": [2.0, 0.25, 0.25, 0.5] }] } })),
        ..w.settings.clone()
    });
    assert!(!live.commit(&mut w).unwrap(), "single PostFunction: in place");
    assert!(live.post_fx.is_some());
    let single = picture(&mut live, 2);
    assert!(apart(&base, &single) > 3.0, "single PostFunction tinted the picture ({:.2} steps)", apart(&base, &single));

    // 3. Two chained PostFunctions (even pass count: fa -> fb -> fa, no copy).
    w.set_settings(Settings {
        overrides: Some(serde_json::json!({ "post": { "bloom": { "intensity": 0.0 }, "shaders": [{ "id": "tint", "params": [1.0, 1.0, 1.0, 0.0] }, { "id": "gain", "params": [0.2] }] } })),
        ..w.settings.clone()
    });
    assert!(!live.commit(&mut w).unwrap(), "chained PostFunctions: in place");
    let dimmed = picture(&mut live, 2);
    let (mb, md) = (region_mean(&base, [0, 0, 96, 54]), region_mean(&dimmed, [0, 0, 96, 54]));
    eprintln!("post_fx means: base={mb:.2}, dimmed={md:.2}, single_apart={:.2}", apart(&base, &single));
    assert!(md < mb * 0.75, "chained PostFunction darkened the picture: base={mb:.2}, dimmed={md:.2}");

    // 4. Clearing shaders restores the clean baseline in place.
    w.set_settings(Settings { overrides: None, ..w.settings.clone() });
    assert!(!live.commit(&mut w).unwrap(), "clearing post overrides: in place");
    let restored = picture(&mut live, 2);
    assert!(apart(&base, &restored) < 1.5, "clearing post overrides restored the picture ({:.2} steps)", apart(&base, &restored));
}

/// Multi-interface clear-glass primary chain (`GLASS_CHAIN_MAX = 4`), slab inter-reflection energy conservation,
/// textured glass maps, and deflection-aware reprojection / rollback:
/// 1. Two-face solid glass slabs (`chain == 2`) and four-face double-glazed windows (`chain == 4`) chain all the way to
///    the interior wall even at governed `bounces = 2`, preserve slab inter-reflection transmittance + double-surface
///    outer Fresnel reflection in close agreement with converged `!A_PATH_REG`, and track 3D interior motion;
/// 2. Steep grazing incidence (`~68 deg`) on a parallel two-face solid window (`dot(d_out, d_cam) == 1`) chains cleanly
///    through both faces (`chain == 2`, `albedo.w == 1.0`) despite internal Snell refraction exceeding 28 deg;
/// 3. Mapped glass (`transmissionMap`) chains per-pixel through the clear region (`chain == 2`) and stops at the front
///    face on the opaque mullion region (`chain == 0`);
/// 4. Strongly curved solid glass spheres roll back to `chain == 0` at the front surface rather than stopping on the
///    back face, while moderately bent single-sheet glass (`0.90 <= dot < 0.992`) tags `albedo.w == 1.25` (accumulating
///    full 64-frame history at rest) and switches to `albedo.w == 2.0` if the bent pane itself moves.
#[test]
fn multi_interface_glass_chain_and_deflection_fallback() {
    let presets = crate::default_presets_dir();
    let open_with = |w: &World, approx: Option<u32>, sz: (u32, u32)| {
        gpu::Gpu::new_with(gpu::GpuOptions { approx, ..Default::default() })
            .and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, sz.0, sz.1))
    };

    // 1. Solid 2-face glass slab (and 4-face double glazing) in front of movable wall at z = 0, bright sign behind camera at z = 7.
    let mut w = world();
    w.set_visible(11, false).unwrap();
    w.set_object(10, "wall".into(), None, Kind::Mesh { geometry: 2, material: 1, own_blas: false, materials: vec![] }, true, true).unwrap();
    w.set_geometry(80, box_geom(2.0, 2.0, 0.04)).unwrap();
    w.set_material(80, serde_json::from_value(serde_json::json!({
        "name": "slab_glass", "color": [1.0, 1.0, 1.0], "opacity": 1.0, "metalness": 0.0, "roughness": 0.01,
        "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "transmission": 1.0, "ior": 1.5, "doubleSided": true
    })).unwrap());
    w.set_object(80, "pane_a".into(), None, Kind::Mesh { geometry: 80, material: 80, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(80, Vec3::new(0.0, 0.0, 2.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_material(81, serde_json::from_value(serde_json::json!({
        "name": "sign", "color": [0.0, 0.0, 0.0], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
        "emissive": [1.0, 0.6, 0.3], "emissiveIntensity": 80.0, "doubleSided": true
    })).unwrap());
    w.set_object(81, "sign".into(), None, Kind::Mesh { geometry: 2, material: 81, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(81, Vec3::new(0.0, 0.0, 7.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

    let mut live = match open_with(&w, None, (96, 54)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    if !live.g.hwrt {
        return eprintln!("skipped: software traversal");
    }
    w.take_changes();
    live.fixed_dt = Some(1.0 / 60.0);
    live.bounces = 2; // Even at governed minimum bounces = 2, 2-face and 4-face windows exit cleanly and light the room!
    live.render(1, |_, _| {});
    let (iw, ih) = live.internal_size();
    let pixels = (iw * ih) as u64;
    let centre = (ih / 2 * iw + iw / 2) as usize;
    let read_state = |c: &LiveCore| -> (Vec<[f32; 8]>, Vec<[f32; 20]>, Vec<[f32; 4]>) {
        let (f, m) = (&c.targets.kernel.first, &c.targets.kernel.motion);
        (
            read_back(c, &f.buffer, f.offset, pixels * 32),
            read_back(c, &c.targets.accum, 0, pixels * gpu::SAMPLE_BYTES),
            read_back(c, &m.buffer, m.offset, pixels * 16),
        )
    };
    let (hits, samples, _) = read_state(&live);
    assert_eq!(hits[centre][7] as u32 >> 16, 2, "solid 2-face glass slab chains across both interfaces (chain == 2)");
    assert!((samples[centre][3] - 5.0).abs() < 0.12, "primary depth reaches interior wall at ~5.0m, got {}", samples[centre][3]);
    assert!((samples[centre][7] - 1.0).abs() < 1e-3, "parallel 2-face slab tags static albedo.w = 1.0");
    // Double-face outer + escaped back-face reflection (~7.69% of 80 = ~6.15 nits in emit.r, nearly 2x single-face ~3.2 nits).
    assert!(samples[centre][12] > 5.0 && samples[centre][12] < 7.2, "slab reflection sums front + escaped back Fresnel (~6.15), got {}", samples[centre][12]);

    // Add second solid glass slab at z = 2.2 (4-interface double-glazed window) even with `bounces = 2`!
    w.set_object(82, "pane_b".into(), None, Kind::Mesh { geometry: 80, material: 80, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(82, Vec3::new(0.0, 0.0, 2.2), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    live.commit(&mut w).unwrap();
    live.render(1, |_, _| {});
    let (hits4, samples4, _) = read_state(&live);
    assert_eq!(hits4[centre][7] as u32 >> 16, 4, "double-glazed 2-pane window chains across all 4 interfaces");
    assert!((samples4[centre][3] - 5.0).abs() < 0.12, "4-interface window still reaches interior wall at ~5.0m");

    // Move interior wall behind the 4-interface double-glazed window: 3D motion tracks the wall.
    w.set_transform(10, Vec3::new(0.3, 0.0, 0.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "wall moved in place");
    live.render(1, |_, _| {});
    let (_, _, motion4) = read_state(&live);
    let mv4 = Vec3::new(motion4[centre][0], motion4[centre][1], motion4[centre][2]);
    assert!(motion4[centre][3] > 0.5 && (mv4 - Vec3::new(-0.3, 0.0, 0.0)).length() < 5e-3, "4-interface motion tracks interior wall, got {:?}", motion4[centre]);

    // Converged brightness agreement between multi-interface chain (`A_LIVE`, bounces=4) and unbiased multi-bounce (`!A_PATH_REG`, bounces=6).
    live.bounces = 4;
    let pic_chain = picture(&mut live, 32);
    let mut exact = open_with(&w, Some(gpu::A_LIVE & !gpu::A_PATH_REG), (96, 54)).unwrap();
    exact.fixed_dt = Some(1.0 / 60.0);
    exact.bounces = 6;
    let pic_exact = picture(&mut exact, 64);
    let (m_ch, m_ex) = (region_mean(&pic_chain, [30, 16, 66, 38]), region_mean(&pic_exact, [30, 16, 66, 38]));
    eprintln!("DOUBLE GLAZING (4 interfaces): chained={m_ch:.2} vs unbiased={m_ex:.2}");
    assert!(m_ch > 25.0 && (m_ch - m_ex).abs() < m_ex * 0.12, "4-interface slab inter-reflection energy matches unbiased ({m_ch:.2} vs {m_ex:.2})");

    // 2. Steep ~68-deg grazing angle on a 2-face solid window (`dot(d_out, d_cam) == 1.0`): succeeds with `chain == 2`!
    w.remove(82);
    w.set_transform(80, Vec3::new(0.0, 0.0, 2.5), glam::Quat::from_rotation_y(68.0_f32.to_radians()), Vec3::splat(3.0)).unwrap();
    live.commit(&mut w).unwrap();
    live.render(1, |_, _| {});
    let (hits_gr, samples_gr, _) = read_state(&live);
    assert_eq!(hits_gr[centre][7] as u32 >> 16, 2, "68-deg grazing 2-face slab chains cleanly across both faces");
    assert!((samples_gr[centre][7] - 1.0).abs() < 1e-3, "parallel slab at 68-deg has zero net bend (albedo.w == 1.0)");

    // 3. Mapped 2-face solid glass (`transmissionMap`: top half clear 255, bottom half opaque mullion 0).
    let mut wm = world();
    wm.set_visible(11, false).unwrap();
    wm.set_geometry(80, box_geom(2.0, 2.0, 0.03)).unwrap();
    let mut tmap = Vec::with_capacity(64 * 4);
    for y in 0..64u32 {
        tmap.extend_from_slice(if y < 32 { &[255u8, 255, 255, 255] } else { &[0, 0, 0, 255] });
    }
    wm.set_texture(
        12,
        crate::world::Texture {
            source: crate::world::TextureSource::Pixels { width: 1, height: 64, rgba: std::sync::Arc::new(tmap) },
            srgb: false,
            wrap: false,
            repeat: [1.0, 1.0],
            offset: [0.0, 0.0],
        },
    ).unwrap();
    wm.set_material(83, serde_json::from_value(serde_json::json!({
        "name": "mapped_window", "color": [1.0, 1.0, 1.0], "opacity": 1.0, "metalness": 0.0, "roughness": 0.01,
        "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "transmission": 1.0, "transmissionMap": 12, "ior": 1.5, "doubleSided": true
    })).unwrap());
    wm.set_object(83, "mapped_pane".into(), None, Kind::Mesh { geometry: 80, material: 83, own_blas: false, materials: vec![] }, true, false).unwrap();
    wm.set_transform(83, Vec3::new(0.0, 0.0, 2.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut lm = open_with(&wm, None, (96, 54)).unwrap();
    lm.render(1, |_, _| {});
    let (hits_m, _, _) = read_state(&lm);
    let top_px = (ih / 4 * iw + iw / 2) as usize;
    let bot_px = (ih * 3 / 4 * iw + iw / 2) as usize;
    let (c_top, c_bot) = (hits_m[top_px][7] as u32 >> 16, hits_m[bot_px][7] as u32 >> 16);
    assert!(
        (c_top == 2 && c_bot == 0) || (c_top == 0 && c_bot == 2),
        "2-face transmissionMap chains across both faces on the clear half and stops on the mullion half (top={c_top}, bot={c_bot})"
    );

    // 4. Deflection fallback: 45-deg single-sheet bent refraction (`dot(sd, d) ~ 0.960 < 0.992`) vs 60-deg strong prism rollback (`dot < 0.90`).
    let mut wb = world();
    wb.set_visible(11, false).unwrap();
    wb.set_material(84, serde_json::from_value(serde_json::json!({
        "name": "sheet", "color": [1.0, 1.0, 1.0], "opacity": 1.0, "metalness": 0.0, "roughness": 0.01,
        "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "transmission": 1.0, "ior": 1.5, "doubleSided": true
    })).unwrap());
    wb.set_object(84, "bent_sheet".into(), None, Kind::Mesh { geometry: 2, material: 84, own_blas: false, materials: vec![] }, true, true).unwrap();
    // 45-deg single sheet: `sin(theta_t) = sin(45)/1.5 => theta_t = 28.1 deg`, net bend `16.9 deg` (`cos = 0.957` in `[0.90, 0.992)`).
    wb.set_transform(84, Vec3::new(0.0, 0.0, 2.5), glam::Quat::from_rotation_y(45.0_f32.to_radians()), Vec3::splat(3.0)).unwrap();
    let mut lb = open_with(&wb, None, (96, 54)).unwrap();
    wb.take_changes();
    lb.fixed_dt = Some(1.0 / 60.0);
    lb.render(1, |_, _| {});
    let (hits_b, samples_b, _) = read_state(&lb);
    assert_eq!(hits_b[centre][7] as u32 >> 16, 1, "45-deg single-sheet pane chains (`cos ~ 0.957 >= 0.90`)");
    assert!((samples_b[centre][7] - 1.25).abs() < 1e-3, "stationary bent glass tags albedo.w = 1.25, got {}", samples_b[centre][7]);
    picture(&mut lb, 40);
    assert!(lb.history_len > 30.0, "stationary camera still accumulates >30 frames through bent glass ({:.1})", lb.history_len);

    // Moving the bent sheet itself switches `albedo.w` to `2.0` (`anim = true`) so moving curved windshields leave no trail.
    wb.set_transform(84, Vec3::new(0.05, 0.0, 2.5), glam::Quat::from_rotation_y(45.0_f32.to_radians()), Vec3::splat(3.0)).unwrap();
    assert!(!lb.commit(&mut wb).unwrap(), "bent sheet moved in place");
    lb.render(1, |_, _| {});
    let (_, samples_bm, _) = read_state(&lb);
    assert!((samples_bm[centre][7] - 2.0).abs() < 1e-3, "moving bent glass tags albedo.w = 2.0, got {}", samples_bm[centre][7]);

    // 65-deg high-IOR (`ior = 1.8`, net bend `~32 deg`, `cos ~ 0.848 < 0.90`) rolls back cleanly to `chain == 0`.
    wb.set_material(84, serde_json::from_value(serde_json::json!({
        "name": "prism", "color": [1.0, 1.0, 1.0], "opacity": 1.0, "metalness": 0.0, "roughness": 0.01,
        "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "transmission": 1.0, "ior": 1.8, "doubleSided": true
    })).unwrap());
    wb.set_transform(84, Vec3::new(0.0, 0.0, 2.5), glam::Quat::from_rotation_y(65.0_f32.to_radians()), Vec3::splat(4.0)).unwrap();
    lb.commit(&mut wb).unwrap();
    lb.render(1, |_, _| {});
    let (hits_pr, _, _) = read_state(&lb);
    assert_eq!(hits_pr[centre][7] as u32 >> 16, 0, "strong refractive deflection (`cos < 0.90`) rolls back to chain == 0");
}

/// First-bounce diffuse indirect reservoir resampling (`indirect_temporal` -> `indirect_spatial` on `PipelineTier::Native`):
/// 1. Significantly reduces 1-spp raw frame-to-frame diffuse indirect flicker on a glossy-coated receiver wall lit solely
///    by bounced light off a side reflector (where ~30% of primary rays roll the specular lobe), while conserving mean
///    indirect radiance;
/// 2. Respects a thin occluder partition wall (`x1 -> x2` visibility ray) without leaking bounced light into the shadowed
///    side;
/// 3. Immediately flushes previous-frame indirect radiance on an in-place light power edit (`lit_changed`).
#[test]
fn first_bounce_diffuse_indirect_reservoirs_cut_noise_and_respect_occlusion() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let g_probe = match open_gpu() {
        Ok(g) if g.is_native_tier() => g,
        other => return eprintln!("skipped: {}", other.map_or_else(|e| e.to_string(), |_| "not on Native tier".into())),
    };
    drop(g_probe);

    let box_geom = |hx: f32, hy: f32, hz: f32| -> Geometry {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
            ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ];
        let mut positions = Vec::with_capacity(72);
        let mut normals = Vec::with_capacity(72);
        let mut uvs = Vec::with_capacity(48);
        let mut indices = Vec::with_capacity(36);
        for (fi, (n, vs)) in faces.iter().enumerate() {
            let base = (fi * 4) as u32;
            for (vi, v) in vs.iter().enumerate() {
                positions.extend_from_slice(v);
                normals.extend_from_slice(n);
                uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    let build_world = || {
        let mut w = world();
        // Pitch-black sky & hide default lights + foreground cube so only bounced lamp light reaches the z = 0 receiver wall.
        w.set_environment(crate::desc::Environment { sky: sky(serde_json::json!({ "type": "color", "color": [0.0, 0.0, 0.0], "intensity": 0, "skyLightIntensity": 0 })), ..w.environment.clone() });
        w.set_visible(11, false).unwrap();
        w.set_visible(12, false).unwrap();
        w.set_visible(20, false).unwrap();
        // Glossy-coated white receiver wall at z = 0 (`roughness = 0.24`, so primary BSDF samples split between specular & diffuse).
        w.set_material(1, serde_json::from_value(serde_json::json!({
            "name": "receiver", "color": [0.88, 0.88, 0.88], "opacity": 1.0, "metalness": 0.0, "roughness": 0.24,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        // Bright warm bounce reflector wall on the left (`x = -1.65`, `z = 0..2.8`).
        w.set_geometry(90, box_geom(0.05, 2.2, 1.5)).unwrap();
        w.set_material(90, serde_json::from_value(serde_json::json!({
            "name": "bounce_wall", "color": [0.95, 0.72, 0.45], "opacity": 1.0, "metalness": 0.0, "roughness": 0.85,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_object(90, "bounce_wall".into(), None, Kind::Mesh { geometry: 90, material: 90, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(90, Vec3::new(-1.65, 0.0, 1.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Opaque dark baffle (`x = -0.95`, `z = 0.75..2.35`) shielding the `z = 0` receiver wall (`x > -0.7`) from direct lamp rays,
        // while leaving the left bounce wall (`x = -1.65`) directly exposed to the lamp at `(-1.25, 0.0, 1.55)`!
        w.set_geometry(91, box_geom(0.04, 2.2, 0.85)).unwrap();
        w.set_material(91, serde_json::from_value(serde_json::json!({
            "name": "baffle", "color": [0.02, 0.02, 0.02], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_object(91, "baffle".into(), None, Kind::Mesh { geometry: 91, material: 91, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(91, Vec3::new(-0.95, 0.0, 1.55), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Thin vertical occluder partition (`x = 0.45`, `z = -0.05..1.95`) blocking bounced light from reaching `x > 0.55` on `z = 0`!
        w.set_geometry(92, box_geom(0.03, 2.2, 1.05)).unwrap();
        w.set_object(92, "partition".into(), None, Kind::Mesh { geometry: 92, material: 91, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(92, Vec3::new(0.45, 0.0, 0.95), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Strong point light trapped between `bounce_wall` (`x = -1.65`) and `baffle` (`x = -0.95`) at `z = 1.55`:
        // illuminates `bounce_wall` directly, which reflects 1st-bounce light through the `z = 0..0.70` gap onto `z = 0` (`x < 0.40`).
        let lamp = serde_json::from_value(serde_json::json!({
            "type": "point", "color": [1.0, 0.95, 0.88], "castShadow": true, "intensity": 160.0, "radius": 0.02, "range": 0.0
        })).unwrap();
        w.set_object(93, "hidden_lamp".into(), None, Kind::Light(lamp), true, false).unwrap();
        w.set_transform(93, Vec3::new(-1.25, 0.0, 1.55), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w
    };

    // Indirectly lit receiver ROI (`x in [-0.45 .. 0.30]` on `96x54` image -> pixels `[36..56, 16..38]`)
    // and occluded ROI immediately behind the thin partition (`x in [0.55 .. 1.05]` -> pixels `[64..78, 16..38]`).
    let lit_roi = [36, 16, 56, 38];
    let occ_roi = [64, 16, 78, 38];

    // Measure linear 1-spp diffuse radiance directly from `accum` (`px.color.rgb`, free of nonlinear tonemap Jensen shift).
    let pixels = (96 * 54) as u64;
    let read_diff = |c: &LiveCore| -> Vec<[f32; 3]> {
        read_back::<[f32; 20]>(c, &c.targets.accum, 0, pixels * gpu::SAMPLE_BYTES)
            .into_iter()
            .map(|s| [s[0], s[1], s[2]])
            .collect()
    };
    let roi_mean = |buf: &[[f32; 3]], r: [u32; 4]| -> f64 {
        let mut sum = 0.0;
        let mut n = 0.0;
        for y in r[1]..r[3] {
            for x in r[0]..r[2] {
                let p = buf[(y * 96 + x) as usize];
                sum += (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0;
                n += 1.0;
            }
        }
        sum / n
    };

    let measure_raw = |ireuse: bool| -> (f64, f64, f64) {
        let w = build_world();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, 96, 54).unwrap();
        live.indirect_reuse = ireuse;
        live.fixed_dt = Some(1.0 / 60.0);
        live.set_reconstruction(Method::Off);
        for _ in 0..28 {
            live.render(1, |_, _| {});
        }
        live.render(1, |_, _| {});
        let mut prev = read_diff(&live);
        let mut flicker = 0.0;
        let mut lit_sum = roi_mean(&prev, lit_roi);
        let mut occ_sum = roi_mean(&prev, occ_roi);
        let frames = 24;
        for _ in 0..frames {
            live.render(1, |_, _| {});
            let next = read_diff(&live);
            lit_sum += roi_mean(&next, lit_roi);
            occ_sum += roi_mean(&next, occ_roi);
            let mut sq = 0.0;
            let mut cnt = 0.0;
            for y in lit_roi[1]..lit_roi[3] {
                for x in lit_roi[0]..lit_roi[2] {
                    let k = (y * 96 + x) as usize;
                    let da = (prev[k][0] as f64 + prev[k][1] as f64 + prev[k][2] as f64) / 3.0;
                    let db = (next[k][0] as f64 + next[k][1] as f64 + next[k][2] as f64) / 3.0;
                    sq += (da - db) * (da - db);
                    cnt += 1.0;
                }
            }
            flicker += (sq / cnt).sqrt() / frames as f64;
            prev = next;
        }
        (flicker, lit_sum / (frames + 1) as f64, occ_sum / (frames + 1) as f64)
    };

    let (fl_on, mean_on, occ_on) = measure_raw(true);
    let (fl_off, mean_off, occ_off) = measure_raw(false);
    eprintln!("INDIRECT RESERVOIRS (1-spp linear): flicker {fl_off:.4} -> {fl_on:.4}, lit_mean {mean_off:.4} vs {mean_on:.4}, occ_mean {occ_off:.5} vs {occ_on:.5}");
    assert!(mean_on > 0.05 && (mean_on - mean_off).abs() < mean_off * 0.08, "linear indirect bounce mean preserved ({mean_on:.4} vs {mean_off:.4})");
    assert!(fl_on < fl_off * 0.65, "1-spp linear indirect diffuse flicker cut by >35% ({fl_off:.4} -> {fl_on:.4})");
    assert!(occ_on < mean_on * 0.03 && (occ_on - occ_off).abs() < mean_on * 0.02, "thin partition blocks spatial indirect leak ({occ_on:.5} vs {occ_off:.5})");

    // Switching the hidden lamp off in place flushes stale indirect reservoir immediately without temporal lag.
    let mut w = build_world();
    let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, 96, 54).unwrap();
    live.fixed_dt = Some(1.0 / 60.0);
    w.take_changes();
    for _ in 0..24 {
        live.render(1, |_, _| {});
    }
    let before = roi_mean(&read_diff(&live), lit_roi);
    w.set_power(93, 0.0).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "lamp power edit in place");

    let mut w2 = build_world();
    let mut live_no_ir = LiveCore::new(open_gpu().unwrap(), &w2, Path::new("."), &presets, 96, 54).unwrap();
    live_no_ir.indirect_reuse = false;
    live_no_ir.fixed_dt = Some(1.0 / 60.0);
    w2.take_changes();
    for _ in 0..24 {
        live_no_ir.render(1, |_, _| {});
    }
    w2.set_power(93, 0.0).unwrap();
    live_no_ir.commit(&mut w2).unwrap();

    // On the very first frame after `set_power(0.0)`, `just_lit_edited` flushes last frame's reservoir so `after_ir` matches `after_noir`!
    live.render(1, |_, _| {});
    live_no_ir.render(1, |_, _| {});
    let (f1_ir, f1_noir) = (roi_mean(&read_diff(&live), lit_roi), roi_mean(&read_diff(&live_no_ir), lit_roi));
    for _ in 0..20 {
        live.render(1, |_, _| {});
    }
    let after_20 = roi_mean(&read_diff(&live), lit_roi);
    eprintln!("INDIRECT power-off linear: before={before:.4}, f1_ir={f1_ir:.4} vs f1_noir={f1_noir:.4}, after_20={after_20:.4}");
    assert!((f1_ir - f1_noir).abs() < before * 0.12, "frame 1 after light-off has no stale reservoir boost ({f1_ir:.4} vs {f1_noir:.4})");
    assert!(after_20 < before * 0.15, "indirect light decays promptly as radiance cache drains ({before:.4} -> {after_20:.4})");
}

#[test]
fn adaptive_radiance_cache_resolves_crevices_and_stabilizes_multibounce() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let Ok(g_probe) = open_gpu() else { return };
    drop(g_probe);

    let box_geom = |hx: f32, hy: f32, hz: f32| -> Geometry {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
            ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ];
        let mut positions = Vec::with_capacity(72);
        let mut normals = Vec::with_capacity(72);
        let mut uvs = Vec::with_capacity(48);
        let mut indices = Vec::with_capacity(36);
        for (fi, (n, vs)) in faces.iter().enumerate() {
            let base = (fi * 4) as u32;
            for (vi, v) in vs.iter().enumerate() {
                positions.extend_from_slice(v);
                normals.extend_from_slice(n);
                uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    // Deterministic world-space radiance cache probe (zero rotation quaternions — pure axis-aligned analytic geometry):
    // - Camera at `(0, 0.22, 3.4)` views `target_wall` (`z = 0`, facing `+Z`) above `y = 27`, and a horizontal clear-glass
    //   tabletop (`y = -0.42, z = 1.6`) over a matte floor (`y = -0.55`) below `y = 27`;
    // - Primary rays chain through the clear glass onto the matte floor (`depth = 0`), whose bounce-1 rays (`depth = 1`)
    //   continuously train `target_wall`'s radiance-cache voxels with baffled indirect bounce light;
    // - Grazing outer Fresnel reflection off the horizontal glass (`F ~ 0.30`, `glass_fresnel_refl` -> `px.emit.rgb`)
    //   reflects `(0, -dy, -dz) -> (0, +dy, -dz)` straight onto `target_wall` (`z = 0`), reading `cache_get_cone` with
    //   zero BSDF or spatial-resolve sampling noise!
    let build_multibounce_world = || {
        let mut w = world();
        w.set_environment(crate::desc::Environment {
            sky: sky(serde_json::json!({ "type": "color", "color": [0.0, 0.0, 0.0], "intensity": 0, "skyLightIntensity": 0 })),
            ..w.environment.clone()
        });
        w.set_visible(11, false).unwrap();
        w.set_visible(12, false).unwrap();
        w.set_visible(20, false).unwrap();
        w.set_transform(4, Vec3::new(0.0, 0.22, 3.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Lambertian `target_wall` at `z = 0` (`id = 10` from `world()`, widened to cover `[-2.2..2.2, -1.5..1.8]`):
        w.set_geometry(2, box_geom(2.2, 1.8, 0.05)).unwrap();
        w.set_material(1, serde_json::from_value(serde_json::json!({
            "name": "target_wall", "color": [0.88, 0.88, 0.88], "opacity": 1.0, "metalness": 0.0, "roughness": 0.9,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_transform(10, Vec3::new(0.0, 0.1, 0.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Horizontal clear-glass tabletop (`y = -0.42, z = 0.5..2.7`) reflecting grazing lower-viewport camera rays onto `target_wall`:
        w.set_geometry(88, box_geom(2.0, 0.008, 1.1)).unwrap();
        w.set_material(88, serde_json::from_value(serde_json::json!({
            "name": "fresnel_table", "color": [1.0, 1.0, 1.0], "opacity": 1.0, "metalness": 0.0, "roughness": 0.0,
            "transmission": 1.0, "ior": 1.5,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_object(88, "fresnel_table".into(), None, Kind::Mesh { geometry: 88, material: 88, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(88, Vec3::new(0.0, -0.42, 1.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Matte floor (`y = -0.58, z = 0.0..3.0`) under the glass whose bounce-1 rays (`depth = 1`) train `target_wall`'s voxels:
        w.set_geometry(89, box_geom(2.2, 0.04, 1.6)).unwrap();
        w.set_object(89, "floor".into(), None, Kind::Mesh { geometry: 89, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(89, Vec3::new(0.0, -0.58, 1.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Left bounce reflector wall (`x = -2.15, z = 0..2.8`) + ceiling (`y = 1.75`) carrying baffled indirect light onto `target_wall`:
        w.set_geometry(90, box_geom(0.05, 2.0, 1.5)).unwrap();
        w.set_material(90, serde_json::from_value(serde_json::json!({
            "name": "shaft_wall", "color": [0.95, 0.80, 0.62], "opacity": 1.0, "metalness": 0.0, "roughness": 0.85,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_object(90, "shaft_wall".into(), None, Kind::Mesh { geometry: 90, material: 90, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(90, Vec3::new(-2.15, 0.2, 1.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        w.set_geometry(91, box_geom(2.4, 0.05, 1.6)).unwrap();
        w.set_object(91, "ceiling".into(), None, Kind::Mesh { geometry: 91, material: 90, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(91, Vec3::new(-0.2, 1.75, 1.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        // Baffle (`x = -1.35, z = 0.85..2.65`) shielding `target_wall` (`z = 0, x > -1.0`) from direct lamp rays while leaving
        // `z = 0.0..0.85` open for `shaft_wall`'s indirect bounce to create a smooth gradient across `target_wall`!
        w.set_geometry(92, box_geom(0.05, 2.0, 0.9)).unwrap();
        w.set_material(92, serde_json::from_value(serde_json::json!({
            "name": "dark_baffle", "color": [0.02, 0.02, 0.02], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_object(92, "baffle".into(), None, Kind::Mesh { geometry: 92, material: 92, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(92, Vec3::new(-1.35, 0.2, 1.75), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        let lamp = serde_json::from_value(serde_json::json!({
            "type": "point", "color": [1.0, 0.95, 0.88], "castShadow": true, "intensity": 500.0, "radius": 0.03, "range": 0.0
        })).unwrap();
        w.set_object(93, "shaft_lamp".into(), None, Kind::Light(lamp), true, false).unwrap();
        w.set_transform(93, Vec3::new(-1.75, 0.2, 1.75), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w
    };

    let (tw, th) = (160u32, 90u32);
    let pixels = (tw * th) as u64;
    let roi = [54u32, 56, 114, 80]; // lower-center glass tabletop Fresnel reflection of `target_wall` (`z = 0`)
    let read_emit = |c: &LiveCore| -> Vec<f64> {
        read_back::<[f32; 20]>(c, &c.targets.accum, 0, pixels * gpu::SAMPLE_BYTES)
            .into_iter()
            .map(|s| (s[12] as f64 + s[13] as f64 + s[14] as f64) / 3.0)
            .collect()
    };
    let roi_mean = |buf: &[f64]| -> f64 {
        let mut s = 0.0;
        let mut n = 0.0;
        for y in roi[1]..roi[3] {
            for x in roi[0]..roi[2] {
                s += buf[(y * tw + x) as usize];
                n += 1.0;
            }
        }
        s / n
    };

    let measure_cache = |adaptive: bool| -> (f64, f64, f64) {
        let w = build_multibounce_world();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, tw, th).unwrap();
        live.adaptive_cache = adaptive;
        live.set_reconstruction(Method::Off);
        live.fixed_dt = Some(1.0 / 60.0);
        for _ in 0..100 {
            live.render(1, |_, _| {});
        }
        live.render(1, |_, _| {});
        let mut prev = read_emit(&live);
        let mut mean_sum = roi_mean(&prev);
        let mut roi_osc = 0.0;
        let mut lap_sum = 0.0;
        let frames = 28;
        for _ in 0..frames {
            live.render(1, |_, _| {});
            let next = read_emit(&live);
            let m0 = roi_mean(&prev);
            let m1 = roi_mean(&next);
            roi_osc += (m1 - m0).abs() / frames as f64;
            mean_sum += m1;
            let mut lap = 0.0;
            let mut cnt = 0.0;
            for y in (roi[1] + 1)..(roi[3] - 1) {
                for x in (roi[0] + 1)..(roi[2] - 1) {
                    let b = next[(y * tw + x) as usize];
                    let l2 = (next[(y * tw + x + 1) as usize] - 2.0 * b + next[(y * tw + x - 1) as usize]).abs()
                        + (next[((y + 1) * tw + x) as usize] - 2.0 * b + next[((y - 1) * tw + x) as usize]).abs();
                    lap += l2;
                    cnt += 1.0;
                }
            }
            lap_sum += (lap / cnt) / frames as f64;
            prev = next;
        }
        (roi_osc, lap_sum, mean_sum / (frames + 1) as f64)
    };

    let (osc_on, lap_on, mean_on) = measure_cache(true);
    let (osc_off, lap_off, mean_off) = measure_cache(false);

    // Also verify unbiased multi-bounce energy conservation on `target_wall` directly (`y in [12..34]`) against `cache = None`!
    let wall_roi = [54u32, 12, 114, 34];
    let measure_wall_diff = |cache_enabled: bool, adaptive: bool| -> f64 {
        let w = build_multibounce_world();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, tw, th).unwrap();
        if !cache_enabled {
            live.cache = None;
        }
        live.adaptive_cache = adaptive;
        live.bounces = 5;
        live.set_reconstruction(Method::Off);
        live.fixed_dt = Some(1.0 / 60.0);
        for _ in 0..80 {
            live.render(1, |_, _| {});
        }
        let mut total = 0.0;
        let frames = 32;
        for _ in 0..frames {
            live.render(1, |_, _| {});
            let acc = read_back::<[f32; 20]>(&live, &live.targets.accum, 0, pixels * gpu::SAMPLE_BYTES);
            let mut s = 0.0;
            let mut n = 0.0;
            for y in wall_roi[1]..wall_roi[3] {
                for x in wall_roi[0]..wall_roi[2] {
                    let p = acc[(y * tw + x) as usize];
                    s += (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0;
                    n += 1.0;
                }
            }
            total += s / n / frames as f64;
        }
        total
    };
    let wall_adapt = measure_wall_diff(true, true);
    let wall_exact = measure_wall_diff(false, false);

    eprintln!(
        "ADAPTIVE CACHE Fresnel probe: roi_osc {osc_off:.6} -> {osc_on:.6}, staircase_lap {lap_off:.6} -> {lap_on:.6}, fresnel_mean {mean_off:.5} vs {mean_on:.5}, wall_adapt {wall_adapt:.4} vs exact {wall_exact:.4}"
    );
    assert!(
        wall_exact > 0.5 && (wall_adapt - wall_exact).abs() < wall_exact * 0.08,
        "adaptive multi-bounce wall radiance matches cache-free path tracing within 8% ({wall_adapt:.4} vs {wall_exact:.4})"
    );
    assert!(
        mean_on >= mean_off * 0.92 && mean_on <= mean_off * 1.25,
        "grazing Fresnel reflection preserves energy without low-res cold holes ({mean_on:.5} vs {mean_off:.5})"
    );
    assert!(osc_on < osc_off * 0.65, "adaptive cache cuts multi-bounce temporal pulsing ({osc_off:.6} -> {osc_on:.6})");
    assert!(lap_on < lap_off * 0.65, "tangent-plane bilinear eliminates voxel staircase steps ({lap_off:.6} -> {lap_on:.6})");

    // In-place lamp power-off drains adaptive multi-bounce cache promptly.
    let mut w = build_multibounce_world();
    let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, tw, th).unwrap();
    live.set_reconstruction(Method::Off);
    live.fixed_dt = Some(1.0 / 60.0);
    w.take_changes();
    for _ in 0..90 {
        live.render(1, |_, _| {});
    }
    let lit_before = roi_mean(&read_emit(&live));
    w.set_power(93, 0.0).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "in-place lamp power-off");
    for _ in 0..32 {
        live.render(1, |_, _| {});
    }
    let lit_after = roi_mean(&read_emit(&live));
    eprintln!("ADAPTIVE CACHE power-off: {lit_before:.5} -> {lit_after:.5}");
    assert!(lit_after < lit_before * 0.12, "adaptive cache drains promptly after lighting edit ({lit_before:.5} -> {lit_after:.5})");
}

/// Hardware subgroup wave coalescing (`subgroups = Some(true)` in `pathtrace.wgsl` and `live.wgsl`) and hot-path
/// register/bandwidth optimizations produce the same converged image as scalar mode (`subgroups = Some(false)`),
/// including on non-multiple-of-8 render/output grids with auto-exposure, light tiles, radiance cache training,
/// reservoir reuse, and decoupled half-scale reconstruction.
#[test]
fn subgroup_wave_coalescing_and_hot_passes_preserve_exact_radiance() {
    let Ok(g_nosg) = gpu::Gpu::new_with(gpu::GpuOptions { subgroups: Some(false), ..Default::default() }) else { return };
    let Ok(g_sg) = gpu::Gpu::new_with(gpu::GpuOptions { subgroups: Some(true), ..Default::default() }) else { return };
    assert!(!g_nosg.subgroups, "subgroups=Some(false) disables subgroup codegen");
    if g_sg.adapter.features().contains(wgpu::Features::SUBGROUP) && !g_sg.merged {
        assert!(g_sg.subgroups, "subgroups=Some(true) enables subgroup codegen on SUBGROUP-capable native adapters");
    }

    let build_scene = || {
        let mut w = World::default();
        let mat = |rgb: [f32; 3], rough: f32, metal: f32, emit: f32| {
            serde_json::from_value(serde_json::json!({
                "name": "m",
                "color": rgb,
                "opacity": 1.0,
                "metalness": metal,
                "roughness": rough,
                "emissive": [1.0, 0.9, 0.75],
                "emissiveIntensity": emit,
                "doubleSided": true
            }))
            .unwrap()
        };
        w.set_material(1, mat([0.82, 0.80, 0.76], 0.92, 0.0, 0.0));
        w.set_material(2, mat([0.75, 0.25, 0.20], 0.88, 0.0, 0.0));
        w.set_material(3, mat([0.86, 0.88, 0.92], 0.22, 0.35, 0.0));
        w.set_material(4, mat([0.0, 0.0, 0.0], 1.0, 0.0, 28.0));
        let quad = |s: f32| Geometry {
            positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0],
            normals: [0.0, 0.0, 1.0].repeat(4),
            uvs: vec![0.0; 8],
            indices: vec![0, 1, 2, 0, 2, 3],
            groups: vec![],
            colors: vec![],
        };
        w.set_geometry(1, quad(3.0)).unwrap();
        w.set_geometry(2, quad(0.35)).unwrap();
        let mesh = |g, m| Kind::Mesh { geometry: g, material: m, own_blas: false, materials: vec![] };
        w.set_object(10, "back".into(), None, mesh(1, 1), true, false).unwrap();
        w.set_transform(10, Vec3::new(0.0, 1.2, -2.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(11, "floor".into(), None, mesh(1, 3), true, false).unwrap();
        w.set_transform(11, Vec3::new(0.0, 0.0, 0.0), glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2), Vec3::ONE).unwrap();
        w.set_object(12, "crevice_wall".into(), None, mesh(1, 2), true, false).unwrap();
        w.set_transform(12, Vec3::new(-1.8, 1.2, 0.0), glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2), Vec3::ONE).unwrap();
        w.set_object(13, "emitter_panel".into(), None, mesh(2, 4), true, false).unwrap();
        w.set_transform(13, Vec3::new(1.1, 2.0, -0.8), glam::Quat::from_rotation_y(-0.9), Vec3::ONE).unwrap();
        for k in 0..12u32 {
            let pt = serde_json::from_value(serde_json::json!({
                "type": "point",
                "color": [1.0, 0.85, 0.7],
                "intensity": 1.6,
                "range": 6.0,
                "radius": 0.06,
                "castShadow": true
            }))
            .unwrap();
            w.set_object(30 + k, format!("pt{k}"), None, Kind::Light(pt), true, false).unwrap();
            let x = -1.3 + (k % 4) as f32 * 0.85;
            let z = -2.0 + (k / 4) as f32 * 0.95;
            w.set_transform(30 + k, Vec3::new(x, 1.85, z), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        let sun = serde_json::from_value(serde_json::json!({
            "type": "directional",
            "color": [1.0, 0.96, 0.9],
            "castShadow": true,
            "intensity": 1.8,
            "angularDiameter": 0.53
        }))
        .unwrap();
        w.set_object(60, "sun".into(), None, Kind::Light(sun), true, false).unwrap();
        w.set_transform(60, Vec3::ZERO, glam::Quat::from_rotation_x(-0.65) * glam::Quat::from_rotation_y(0.35), Vec3::ONE).unwrap();
        let auto_exp = serde_json::json!({ "mode": "auto", "compensation": 0.0, "minEv100": -4, "maxEv100": 14 });
        w.set_object(4, "cam".into(), None, Kind::Camera(camera(55.0, None, auto_exp)), true, false).unwrap();
        w.set_transform(4, Vec3::new(0.15, 1.15, 2.55), glam::Quat::from_rotation_x(-0.08), Vec3::ONE).unwrap();
        w.set_settings(Settings { camera: Some(4), ..Default::default() });
        w
    };

    let presets = crate::default_presets_dir();
    // Deliberately non-multiples of 8 (`164 x 94`, traced `82 x 47`) to exercise partial boundary workgroups.
    let (ow, oh) = (164u32, 94u32);
    let run = |g: gpu::Gpu| -> Vec<u8> {
        let mut w = build_scene();
        let mut live = LiveCore::new(g, &w, Path::new("."), &presets, ow, oh).unwrap();
        w.take_changes();
        live.bounces = 3;
        live.post[1] = 0.0;
        live.set_scale(0.5);
        live.set_reconstruction(Method::Builtin);
        let _ = picture(&mut live, 16);
        // Trigger `live_lighting()` (`P.cache.z = 8.0`, `hist <= 48`) while coarse wall voxels receive >48 rays/frame,
        // verifying `cache_resolve` keeps blend factor `a` convex in `[0, 1]` without exponential overshoot.
        let sun2 = serde_json::from_value(serde_json::json!({
            "type": "directional",
            "color": [1.0, 0.96, 0.9],
            "castShadow": true,
            "intensity": 2.1,
            "angularDiameter": 0.53
        }))
        .unwrap();
        w.set_object(60, "sun".into(), None, Kind::Light(sun2), true, false).unwrap();
        assert!(!live.commit(&mut w).unwrap());
        picture(&mut live, 64)
    };

    let img_nosg = run(g_nosg);
    let img_sg = run(g_sg);
    assert_eq!(img_nosg.len(), img_sg.len());
    let npx = (ow * oh) as usize;
    let mut abs_sum = 0.0f64;
    let mut lum_nosg = 0.0f64;
    let mut lum_sg = 0.0f64;
    for p in 0..npx {
        let a = &img_nosg[p * 4..p * 4 + 3];
        let b = &img_sg[p * 4..p * 4 + 3];
        for c in 0..3 {
            abs_sum += (a[c] as f64 - b[c] as f64).abs();
        }
        lum_nosg += 0.0722 * a[0] as f64 + 0.7152 * a[1] as f64 + 0.2126 * a[2] as f64;
        lum_sg += 0.0722 * b[0] as f64 + 0.7152 * b[1] as f64 + 0.2126 * b[2] as f64;
    }
    let mad = abs_sum / (npx * 3) as f64;
    let mean_nosg = lum_nosg / npx as f64;
    let mean_sg = lum_sg / npx as f64;
    eprintln!("SUBGROUP PARITY (164x94, scale=0.5): mean_luma nosg={mean_nosg:.3} sg={mean_sg:.3}, pixel_MAD={mad:.4}/255");
    assert!(mean_sg > 25.0 && mean_sg < 195.0, "scene renders bounded lit auto-exposed image without cache overshoot (mean_sg={mean_sg:.3})");
    assert!((mean_sg - mean_nosg).abs() < 0.35, "subgroup and scalar mean luminance match closely ({mean_nosg:.3} vs {mean_sg:.3})");
    assert!(mad < 1.0, "subgroup and scalar converged images match within 1/255 MAD ({mad:.4})");
}

/// Single-switch end-to-end parity test (`live.adaptive_guides = false` vs `true`, all other pipeline features ON at
/// half-scale `Method::Builtin`): verifies sky early-out, analytic triangle hits, planar glass-chain reuse, depth-coherent
/// umbra/clear directional sunlight, razor-sharp shadow edges, thin foreground wires, and camera motion.
#[test]
fn adaptive_decoupled_guides_preserve_edges_shadows_and_thin_features() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let Ok(g_probe) = open_gpu() else { return };
    drop(g_probe);

    let box_geom = |hx: f32, hy: f32, hz: f32| -> Geometry {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
            ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ];
        let mut positions = Vec::with_capacity(72);
        let mut normals = Vec::with_capacity(72);
        let mut uvs = Vec::with_capacity(48);
        let mut indices = Vec::with_capacity(36);
        for (fi, (n, vs)) in faces.iter().enumerate() {
            let base = (fi * 4) as u32;
            for (vi, v) in vs.iter().enumerate() {
                positions.extend_from_slice(v);
                normals.extend_from_slice(n);
                uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    let build_scene = || {
        let mut w = World::default();
        w.set_environment(crate::desc::Environment {
            sky: sky(serde_json::json!({ "type": "color", "color": [0.22, 0.34, 0.58], "intensity": 1.0, "skyLightIntensity": 1.0 })),
            ..w.environment.clone()
        });
        let mat = |rgb: [f32; 3], rough: f32, metal: f32, emit: f32, trans: f32| {
            serde_json::from_value(serde_json::json!({
                "name": "m",
                "color": rgb,
                "opacity": 1.0,
                "metalness": metal,
                "roughness": rough,
                "transmission": trans,
                "ior": 1.5,
                "emissive": [1.0, 0.92, 0.78],
                "emissiveIntensity": emit,
                "doubleSided": true
            }))
            .unwrap()
        };
        w.set_material(1, mat([0.84, 0.82, 0.78], 0.75, 0.0, 0.0, 0.0));
        w.set_material(2, mat([0.78, 0.32, 0.24], 0.35, 0.1, 0.0, 0.0));
        w.set_material(3, mat([0.96, 0.98, 1.0], 0.0, 0.0, 0.0, 1.0));
        w.set_material(4, mat([1.0, 0.9, 0.7], 0.4, 0.0, 14.0, 0.0));

        w.set_geometry(1, box_geom(4.0, 0.05, 4.0)).unwrap(); // floor
        w.set_geometry(2, box_geom(1.6, 1.1, 0.06)).unwrap(); // low back wall (sky visible above y = 1.1)
        w.set_geometry(3, box_geom(0.45, 1.3, 0.35)).unwrap(); // sharp sun shadow caster block
        w.set_geometry(4, box_geom(0.85, 0.95, 0.012)).unwrap(); // planar clear glass pane
        w.set_geometry(5, box_geom(0.008, 0.95, 0.008)).unwrap(); // thin emissive foreground wire

        let mesh = |g, m| Kind::Mesh { geometry: g, material: m, own_blas: false, materials: vec![] };
        w.set_object(10, "floor".into(), None, mesh(1, 1), true, false).unwrap();
        w.set_transform(10, Vec3::new(0.0, -0.05, -0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(11, "wall".into(), None, mesh(2, 2), true, false).unwrap();
        w.set_transform(11, Vec3::new(-0.35, 0.55, -2.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(12, "caster".into(), None, mesh(3, 2), true, false).unwrap();
        w.set_transform(12, Vec3::new(0.85, 0.65, -0.9), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(13, "glass_pane".into(), None, mesh(4, 3), true, false).unwrap();
        w.set_transform(13, Vec3::new(-0.55, 0.58, -0.7), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(14, "thin_wire".into(), None, mesh(5, 4), true, false).unwrap();
        w.set_transform(14, Vec3::new(1.35, 1.15, -1.2), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        let sun = serde_json::from_value(serde_json::json!({
            "type": "directional",
            "color": [1.0, 0.96, 0.88],
            "castShadow": true,
            "intensity": 3.2,
            "angularDiameter": 0.53
        }))
        .unwrap();
        w.set_object(60, "sun".into(), None, Kind::Light(sun), true, false).unwrap();
        w.set_transform(60, Vec3::ZERO, glam::Quat::from_rotation_x(-0.72) * glam::Quat::from_rotation_y(0.62), Vec3::ONE).unwrap();

        let fixed_exp = serde_json::json!({ "mode": "manual", "ev100": 2.2 });
        w.set_object(4, "cam".into(), None, Kind::Camera(camera(52.0, None, fixed_exp)), true, false).unwrap();
        w.set_transform(4, Vec3::new(0.0, 0.95, 2.35), glam::Quat::from_rotation_x(-0.10), Vec3::ONE).unwrap();
        w.set_settings(Settings { camera: Some(4), ..Default::default() });
        w
    };

    let (ow, oh) = (196u32, 110u32);
    let run = |adaptive: bool| -> (Vec<u8>, Vec<u8>) {
        let mut w = build_scene();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, ow, oh).unwrap();
        w.take_changes();
        live.adaptive_guides = adaptive;
        live.bounces = 3;
        live.post[1] = 0.0;
        live.fixed_dt = Some(1.0 / 60.0);
        live.set_scale(0.5);
        live.set_reconstruction(Method::Builtin);
        let steady = picture(&mut live, 48);
        w.set_transform(4, Vec3::new(0.14, 0.95, 2.35), glam::Quat::from_rotation_x(-0.10), Vec3::ONE).unwrap();
        assert!(!live.commit(&mut w).unwrap());
        let moved = picture(&mut live, 4);
        (steady, moved)
    };

    let (steady_off, moved_off) = run(false);
    let (steady_on, moved_on) = run(true);
    let diff_stats = |a: &[u8], b: &[u8]| -> (f64, f64, f64) {
        let npx = (ow * oh) as usize;
        let mut abs_sum = 0.0f64;
        let mut la = 0.0f64;
        let mut lb = 0.0f64;
        for p in 0..npx {
            for c in 0..3 {
                abs_sum += (a[p * 4 + c] as f64 - b[p * 4 + c] as f64).abs();
            }
            la += 0.2126 * a[p * 4] as f64 + 0.7152 * a[p * 4 + 1] as f64 + 0.0722 * a[p * 4 + 2] as f64;
            lb += 0.2126 * b[p * 4] as f64 + 0.7152 * b[p * 4 + 1] as f64 + 0.0722 * b[p * 4 + 2] as f64;
        }
        (abs_sum / (npx * 3) as f64, la / npx as f64, lb / npx as f64)
    };
    let (mad_steady, l_off, l_on) = diff_stats(&steady_off, &steady_on);
    let (mad_moved, lm_off, lm_on) = diff_stats(&moved_off, &moved_on);
    eprintln!(
        "ADAPTIVE GUIDES PARITY (196x110, scale=0.5, Builtin): steady luma off={l_off:.3} on={l_on:.3} MAD={mad_steady:.4}/255 | motion luma off={lm_off:.3} on={lm_on:.3} MAD={mad_moved:.4}/255"
    );
    assert!(mad_steady < 0.75 && (l_on - l_off).abs() < 0.30, "steady-state adaptive guides match unadapted guides closely (MAD={mad_steady:.4}, {l_off:.3} vs {l_on:.3})");
    assert!(mad_moved < 1.0 && (lm_on - lm_off).abs() < 0.40, "camera-motion adaptive guides preserve silhouette, shadow, glass, and thin-wire edges (MAD={mad_moved:.4}, {lm_off:.3} vs {lm_on:.3})");
}

/// Single-switch end-to-end unbiasedness & disocclusion test (`live.adaptive_direct = false` vs `true`, all production
/// pipeline features ON at `scale = 0.5`, `Method::Builtin`): exercises >256 static emitters (light tree active) + 14
/// shadowed point lights (`F_LISTS` active) + glossy and matte surfaces + abrupt camera disocclusion behind an occluder.
#[test]
fn adaptive_direct_reservoir_preserves_unbiased_radiance_and_disocclusion() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let Ok(g_probe) = open_gpu() else { return };
    drop(g_probe);

    let box_geom = |hx: f32, hy: f32, hz: f32| -> Geometry {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
            ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ];
        let mut positions = Vec::with_capacity(72);
        let mut normals = Vec::with_capacity(72);
        let mut uvs = Vec::with_capacity(48);
        let mut indices = Vec::with_capacity(36);
        for (fi, (n, vs)) in faces.iter().enumerate() {
            let base = (fi * 4) as u32;
            for (vi, v) in vs.iter().enumerate() {
                positions.extend_from_slice(v);
                normals.extend_from_slice(n);
                uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    // Dense 16x10 = 320-triangle emissive ceiling grid (`> ltree::MIN_STATIC = 256` so `lt_on()` is true!).
    let emitter_grid_geom = || -> Geometry {
        let (nx, nz) = (16usize, 10usize);
        let mut positions = Vec::with_capacity(nx * nz * 12);
        let mut normals = Vec::with_capacity(nx * nz * 12);
        let mut uvs = Vec::with_capacity(nx * nz * 8);
        let mut indices = Vec::with_capacity(nx * nz * 6);
        for iz in 0..nz {
            for ix in 0..nx {
                let x = -2.2 + (ix as f32 + 0.5) * (4.4 / nx as f32);
                let z = -2.8 + (iz as f32 + 0.5) * (3.6 / nz as f32);
                let r = 0.055;
                let base = (positions.len() / 3) as u32;
                for p in [[x - r, 0.0, z - r], [x + r, 0.0, z - r], [x + r, 0.0, z + r], [x - r, 0.0, z + r]] {
                    positions.extend_from_slice(&p);
                    normals.extend_from_slice(&[0.0, -1.0, 0.0]);
                    uvs.extend_from_slice(&[0.0, 0.0]);
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    let build_scene = || {
        let mut w = World::default();
        w.set_environment(crate::desc::Environment {
            sky: sky(serde_json::json!({ "type": "color", "color": [0.0, 0.0, 0.0], "intensity": 0.0, "skyLightIntensity": 0.0 })),
            ..w.environment.clone()
        });
        let mat = |rgb: [f32; 3], rough: f32, metal: f32, emit: f32| {
            serde_json::from_value(serde_json::json!({
                "name": "m",
                "color": rgb,
                "opacity": 1.0,
                "metalness": metal,
                "roughness": rough,
                "emissive": [1.0, 0.9, 0.76],
                "emissiveIntensity": emit,
                "doubleSided": true
            }))
            .unwrap()
        };
        w.set_material(1, mat([0.82, 0.80, 0.76], 0.82, 0.0, 0.0)); // matte wall
        w.set_material(2, mat([0.86, 0.88, 0.92], 0.16, 0.35, 0.0)); // glossy floor
        w.set_material(3, mat([0.22, 0.24, 0.28], 0.90, 0.0, 0.0)); // foreground disocclusion pillar
        w.set_material(4, mat([0.0, 0.0, 0.0], 1.0, 0.0, 22.0)); // 320-tri emitter ceiling

        w.set_geometry(1, box_geom(3.2, 2.0, 0.06)).unwrap();
        w.set_geometry(2, box_geom(3.2, 0.06, 3.2)).unwrap();
        w.set_geometry(3, box_geom(0.38, 1.4, 0.18)).unwrap();
        w.set_geometry(4, emitter_grid_geom()).unwrap();

        let mesh = |g, m| Kind::Mesh { geometry: g, material: m, own_blas: false, materials: vec![] };
        w.set_object(10, "back".into(), None, mesh(1, 1), true, false).unwrap();
        w.set_transform(10, Vec3::new(0.0, 1.0, -2.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(11, "floor".into(), None, mesh(2, 2), true, false).unwrap();
        w.set_transform(11, Vec3::new(0.0, -0.06, -0.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(12, "occluder".into(), None, mesh(3, 3), true, false).unwrap();
        w.set_transform(12, Vec3::new(-0.35, 0.75, 0.45), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(13, "emit_grid".into(), None, mesh(4, 4), true, false).unwrap();
        w.set_transform(13, Vec3::new(0.0, 2.15, 0.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        for k in 0..14u32 {
            let pt = serde_json::from_value(serde_json::json!({
                "type": "point",
                "color": [0.95, 0.85, 1.0],
                "intensity": 1.4,
                "range": 6.5,
                "radius": 0.05,
                "castShadow": true
            }))
            .unwrap();
            w.set_object(40 + k, format!("pt{k}"), None, Kind::Light(pt), true, false).unwrap();
            let x = -1.75 + (k % 7) as f32 * 0.58;
            let z = -2.1 + (k / 7) as f32 * 1.15;
            w.set_transform(40 + k, Vec3::new(x, 1.55, z), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }

        let fixed_exp = serde_json::json!({ "mode": "manual", "ev100": 2.4 });
        w.set_object(4, "cam".into(), None, Kind::Camera(camera(54.0, None, fixed_exp)), true, false).unwrap();
        w.set_transform(4, Vec3::new(0.0, 0.95, 2.35), glam::Quat::from_rotation_x(-0.08), Vec3::ONE).unwrap();
        w.set_settings(Settings { camera: Some(4), ..Default::default() });
        w
    };

    let (ow, oh) = (192u32, 108u32);
    let run = |adaptive: bool| -> (Vec<u8>, Vec<u8>) {
        let mut w = build_scene();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, ow, oh).unwrap();
        w.take_changes();
        live.adaptive_direct = adaptive;
        live.bounces = 2;
        live.post[1] = 0.0;
        live.fixed_dt = Some(1.0 / 60.0);
        live.set_scale(0.5);
        live.set_reconstruction(Method::Builtin);
        let steady = picture(&mut live, 56);
        // Step camera laterally to disocclude background behind `occluder` on frame 1!
        w.set_transform(4, Vec3::new(0.42, 0.95, 2.35), glam::Quat::from_rotation_x(-0.08), Vec3::ONE).unwrap();
        assert!(!live.commit(&mut w).unwrap());
        let disocc_f1 = picture(&mut live, 1);
        (steady, disocc_f1)
    };

    let (st_off, dis_off) = run(false);
    let (st_on, dis_on) = run(true);
    let mean_luma = |im: &[u8]| -> f64 {
        let npx = (ow * oh) as usize;
        let mut s = 0.0;
        for p in 0..npx {
            s += 0.2126 * im[p * 4] as f64 + 0.7152 * im[p * 4 + 1] as f64 + 0.0722 * im[p * 4 + 2] as f64;
        }
        s / npx as f64
    };
    let (ls_off, ls_on) = (mean_luma(&st_off), mean_luma(&st_on));
    let (ld_off, ld_on) = (mean_luma(&dis_off), mean_luma(&dis_on));
    eprintln!(
        "ADAPTIVE DIRECT RESERVOIR (192x108, scale=0.5, 320 emitters + 14 lights): steady off={ls_off:.3} on={ls_on:.3} | disocc_f1 off={ld_off:.3} on={ld_on:.3}"
    );
    assert!(ls_off > 20.0 && (ls_on - ls_off).abs() < ls_off * 0.025, "unbiased steady mean luminance matches within 2.5% ({ls_off:.3} vs {ls_on:.3})");
    assert!(ld_off > 20.0 && (ld_on - ld_off).abs() < ld_off * 0.035, "disocclusion frame-1 luminance matches without dark lag ({ld_off:.3} vs {ld_on:.3})");
}

/// Single-switch end-to-end test (`live.adaptive_finish = false` vs `true`, all production pipeline features ON at
/// `scale = 0.5`, `Method::Builtin`): exercises crisp mirror (`roughness = 0.05` + clearcoat), semi-rough brushed metal
/// (`roughness = 0.30`, ray-cone shortcut active), and enclosed multi-bounce walls (warm-root 1-bounce cache bootstrap).
#[test]
fn adaptive_secondary_finish_preserves_mirror_sharpness_and_multibounce_energy() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let Ok(g_probe) = open_gpu() else { return };
    drop(g_probe);

    let box_geom = |hx: f32, hy: f32, hz: f32| -> Geometry {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
            ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ];
        let mut positions = Vec::with_capacity(72);
        let mut normals = Vec::with_capacity(72);
        let mut uvs = Vec::with_capacity(48);
        let mut indices = Vec::with_capacity(36);
        for (fi, (n, vs)) in faces.iter().enumerate() {
            let base = (fi * 4) as u32;
            for (vi, v) in vs.iter().enumerate() {
                positions.extend_from_slice(v);
                normals.extend_from_slice(n);
                uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    let build_scene = || {
        let mut w = World::default();
        w.set_environment(crate::desc::Environment {
            sky: sky(serde_json::json!({ "type": "color", "color": [0.0, 0.0, 0.0], "intensity": 0.0, "skyLightIntensity": 0.0 })),
            ..w.environment.clone()
        });
        let mat = |rgb: [f32; 3], rough: f32, metal: f32, coat: f32, emit: f32| {
            serde_json::from_value(serde_json::json!({
                "name": "m",
                "color": rgb,
                "opacity": 1.0,
                "metalness": metal,
                "roughness": rough,
                "clearcoat": coat,
                "clearcoatRoughness": 0.08,
                "emissive": [1.0, 0.92, 0.80],
                "emissiveIntensity": emit,
                "doubleSided": true
            }))
            .unwrap()
        };
        w.set_material(1, mat([0.85, 0.83, 0.80], 0.82, 0.0, 0.0, 0.0)); // enclosed multi-bounce walls
        w.set_material(2, mat([0.82, 0.85, 0.90], 0.30, 0.85, 0.0, 0.0)); // brushed metal floor (cone shortcut)
        w.set_material(3, mat([0.92, 0.94, 0.96], 0.05, 0.92, 0.6, 0.0)); // sharp coated mirror panel (`hit_light` warm unpack)
        w.set_material(4, mat([0.0, 0.0, 0.0], 1.0, 0.0, 0.0, 28.0)); // bright overhead emitter strip

        w.set_geometry(1, box_geom(2.8, 1.8, 2.8)).unwrap();
        w.set_geometry(2, box_geom(2.7, 0.04, 2.7)).unwrap();
        w.set_geometry(3, box_geom(0.95, 0.95, 0.05)).unwrap();
        w.set_geometry(4, box_geom(0.65, 0.03, 0.35)).unwrap();

        let mesh = |g, m| Kind::Mesh { geometry: g, material: m, own_blas: false, materials: vec![] };
        w.set_object(10, "room".into(), None, mesh(1, 1), true, false).unwrap();
        w.set_transform(10, Vec3::new(0.0, 1.5, -0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(11, "brushed_floor".into(), None, mesh(2, 2), true, false).unwrap();
        w.set_transform(11, Vec3::new(0.0, -0.22, -0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(12, "mirror_panel".into(), None, mesh(3, 3), true, false).unwrap();
        w.set_transform(12, Vec3::new(-0.65, 0.75, -1.75), glam::Quat::from_rotation_y(0.28), Vec3::ONE).unwrap();
        w.set_object(13, "lamp".into(), None, mesh(4, 4), true, false).unwrap();
        w.set_transform(13, Vec3::new(0.45, 2.55, -0.55), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        let pt = serde_json::from_value(serde_json::json!({
            "type": "point",
            "color": [0.9, 0.95, 1.0],
            "intensity": 6.0,
            "range": 8.0,
            "radius": 0.04,
            "castShadow": true
        }))
        .unwrap();
        w.set_object(20, "pt".into(), None, Kind::Light(pt), true, false).unwrap();
        w.set_transform(20, Vec3::new(0.75, 1.65, 0.25), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        let fixed_exp = serde_json::json!({ "mode": "manual", "ev100": 2.6 });
        w.set_object(4, "cam".into(), None, Kind::Camera(camera(54.0, None, fixed_exp)), true, false).unwrap();
        w.set_transform(4, Vec3::new(0.0, 0.72, 1.85), glam::Quat::from_rotation_x(-0.14), Vec3::ONE).unwrap();
        w.set_settings(Settings { camera: Some(4), ..Default::default() });
        w
    };

    let (ow, oh) = (192u32, 108u32);
    let run = |adaptive: bool| -> Vec<u8> {
        let mut w = build_scene();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, ow, oh).unwrap();
        w.take_changes();
        live.adaptive_finish = adaptive;
        live.bounces = 2;
        live.post[1] = 0.0;
        live.fixed_dt = Some(1.0 / 60.0);
        live.set_scale(0.5);
        live.set_reconstruction(Method::Builtin);
        picture(&mut live, 64)
    };

    let off = run(false);
    let on = run(true);
    let mean_luma = |im: &[u8]| -> f64 {
        let npx = (ow * oh) as usize;
        let mut s = 0.0;
        for p in 0..npx {
            s += 0.2126 * im[p * 4] as f64 + 0.7152 * im[p * 4 + 1] as f64 + 0.0722 * im[p * 4 + 2] as f64;
        }
        s / npx as f64
    };
    let (l_off, l_on) = (mean_luma(&off), mean_luma(&on));
    eprintln!("ADAPTIVE SECONDARY FINISH (192x108, scale=0.5): off={l_off:.3} on={l_on:.3}");
    assert!(l_off > 25.0 && (l_on - l_off).abs() < l_off * 0.03, "multi-bounce and specular reflection luminance preserved within 3% ({l_off:.3} vs {l_on:.3})");
}

/// Single-switch end-to-end test (`live.fast_bounce = false` vs `true`, all production pipeline features ON at
/// `scale = 0.5`) exercising simplified non-mirror secondary shading, single-probe tangent-plane cache lookups,
/// unbiased low-throughput diffuse bounce Russian roulette on dark surfaces, and pre-visibility sky sample gating.
#[test]
fn fast_secondary_bounce_preserves_dark_and_skylit_energy() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let Ok(g_probe) = open_gpu() else { return };
    drop(g_probe);

    let box_geom = |hx: f32, hy: f32, hz: f32| -> Geometry {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
            ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ];
        let mut positions = Vec::with_capacity(72);
        let mut normals = Vec::with_capacity(72);
        let mut uvs = Vec::with_capacity(48);
        let mut indices = Vec::with_capacity(36);
        for (fi, (n, vs)) in faces.iter().enumerate() {
            let base = (fi * 4) as u32;
            for (vi, v) in vs.iter().enumerate() {
                positions.extend_from_slice(v);
                normals.extend_from_slice(n);
                uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    let build_scene = || {
        let mut w = World::default();
        w.set_environment(crate::desc::Environment {
            sky: sky(serde_json::json!({ "type": "color", "color": [0.35, 0.45, 0.65], "intensity": 1.0, "skyLightIntensity": 1.0 })),
            ..w.environment.clone()
        });
        let mat = |rgb: [f32; 3], rough: f32, metal: f32, emit: f32| {
            serde_json::from_value(serde_json::json!({
                "name": "m",
                "color": rgb,
                "opacity": 1.0,
                "metalness": metal,
                "roughness": rough,
                "emissive": [1.0, 0.92, 0.80],
                "emissiveIntensity": emit,
                "doubleSided": true
            }))
            .unwrap()
        };
        w.set_material(1, mat([0.74, 0.72, 0.68], 0.85, 0.0, 0.0));
        w.set_material(2, mat([0.045, 0.048, 0.052], 0.62, 0.0, 0.0));
        w.set_material(3, mat([0.82, 0.78, 0.72], 0.14, 0.90, 0.0));
        w.set_material(4, mat([0.0, 0.0, 0.0], 0.90, 0.0, 22.0));

        w.set_geometry(1, box_geom(2.6, 1.8, 2.8)).unwrap();
        w.set_geometry(2, box_geom(2.4, 0.04, 2.4)).unwrap();
        w.set_geometry(3, box_geom(0.55, 0.55, 0.55)).unwrap();
        w.set_geometry(4, box_geom(0.65, 0.04, 0.45)).unwrap();

        let mesh = |g, m| Kind::Mesh { geometry: g, material: m, own_blas: false, materials: vec![] };
        w.set_object(10, "back_wall".into(), None, mesh(1, 1), true, false).unwrap();
        w.set_transform(10, Vec3::new(0.0, 1.45, -2.6), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(11, "dark_floor".into(), None, mesh(2, 2), true, false).unwrap();
        w.set_transform(11, Vec3::new(0.0, -0.10, -0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w.set_object(12, "metal_block".into(), None, mesh(3, 3), true, false).unwrap();
        w.set_transform(12, Vec3::new(-0.55, 0.35, -1.35), glam::Quat::from_rotation_y(0.35), Vec3::ONE).unwrap();
        w.set_object(13, "lamp".into(), None, mesh(4, 4), true, false).unwrap();
        w.set_transform(13, Vec3::new(0.55, 2.25, -0.65), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        let fixed_exp = serde_json::json!({ "mode": "manual", "ev100": 2.4 });
        w.set_object(4, "cam".into(), None, Kind::Camera(camera(54.0, None, fixed_exp)), true, false).unwrap();
        w.set_transform(4, Vec3::new(0.0, 0.78, 1.85), glam::Quat::from_rotation_x(-0.16), Vec3::ONE).unwrap();
        w.set_settings(Settings { camera: Some(4), ..Default::default() });
        w
    };

    let (ow, oh) = (192u32, 108u32);
    let run = |fast: bool| -> Vec<u8> {
        let mut w = build_scene();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, ow, oh).unwrap();
        w.take_changes();
        live.fast_bounce = fast;
        live.bounces = 2;
        live.post[1] = 0.0;
        live.fixed_dt = Some(1.0 / 60.0);
        live.set_scale(0.5);
        live.set_reconstruction(Method::Builtin);
        picture(&mut live, 64)
    };

    let off = run(false);
    let on = run(true);
    let mean_luma = |im: &[u8]| -> f64 {
        let npx = (ow * oh) as usize;
        let mut s = 0.0;
        for p in 0..npx {
            s += 0.2126 * im[p * 4] as f64 + 0.7152 * im[p * 4 + 1] as f64 + 0.0722 * im[p * 4 + 2] as f64;
        }
        s / npx as f64
    };
    let (l_off, l_on) = (mean_luma(&off), mean_luma(&on));
    eprintln!("FAST SECONDARY BOUNCE (192x108, scale=0.5): off={l_off:.3} on={l_on:.3}");
    assert!(l_off > 20.0 && (l_on - l_off).abs() < l_off * 0.03, "dark-surface bounce and sky lighting luminance preserved within 3% ({l_off:.3} vs {l_on:.3})");
}

/// Single-switch end-to-end test (`live.adaptive_indirect = false` vs `true`, all production pipeline features ON at
/// `scale = 0.5`, `Method::Builtin`) verifying steady indirect bounce parity, zero leak behind a thin partition, and
/// dynamic shadow convergence when a blocker slides across the indirect bounce corridor in place.
#[test]
fn adaptive_indirect_reservoir_preserves_occlusion_and_dynamic_response() {
    let presets = crate::default_presets_dir();
    let open_gpu = || gpu::Gpu::new_with(gpu::GpuOptions::default());
    let g_probe = match open_gpu() {
        Ok(g) if g.is_native_tier() => g,
        _ => return,
    };
    drop(g_probe);

    let box_geom = |hx: f32, hy: f32, hz: f32| -> Geometry {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
            ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
            ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
            ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
            ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
            ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ];
        let mut positions = Vec::with_capacity(72);
        let mut normals = Vec::with_capacity(72);
        let mut uvs = Vec::with_capacity(48);
        let mut indices = Vec::with_capacity(36);
        for (fi, (n, vs)) in faces.iter().enumerate() {
            let base = (fi * 4) as u32;
            for (vi, v) in vs.iter().enumerate() {
                positions.extend_from_slice(v);
                normals.extend_from_slice(n);
                uvs.extend_from_slice(&[if vi == 1 || vi == 2 { 1.0 } else { 0.0 }, if vi >= 2 { 1.0 } else { 0.0 }]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Geometry { positions, normals, uvs, indices, groups: vec![], colors: vec![] }
    };

    let build_scene = || {
        let mut w = world();
        w.set_environment(crate::desc::Environment {
            sky: sky(serde_json::json!({ "type": "color", "color": [0.0, 0.0, 0.0], "intensity": 0, "skyLightIntensity": 0 })),
            ..w.environment.clone()
        });
        w.set_visible(11, false).unwrap();
        w.set_visible(12, false).unwrap();
        w.set_visible(20, false).unwrap();
        w.set_material(1, serde_json::from_value(serde_json::json!({
            "name": "receiver", "color": [0.85, 0.85, 0.85], "opacity": 1.0, "metalness": 0.0, "roughness": 0.55,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_geometry(90, box_geom(0.05, 2.2, 1.5)).unwrap();
        w.set_material(90, serde_json::from_value(serde_json::json!({
            "name": "bounce_wall", "color": [0.95, 0.72, 0.45], "opacity": 1.0, "metalness": 0.0, "roughness": 0.85,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_object(90, "bounce_wall".into(), None, Kind::Mesh { geometry: 90, material: 90, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(90, Vec3::new(-1.65, 0.0, 1.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        w.set_geometry(91, box_geom(0.04, 2.2, 0.85)).unwrap();
        w.set_material(91, serde_json::from_value(serde_json::json!({
            "name": "baffle", "color": [0.02, 0.02, 0.02], "opacity": 1.0, "metalness": 0.0, "roughness": 1.0,
            "emissive": [0.0, 0.0, 0.0], "emissiveIntensity": 0.0, "doubleSided": true
        })).unwrap());
        w.set_object(91, "baffle".into(), None, Kind::Mesh { geometry: 91, material: 91, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(91, Vec3::new(-0.95, 0.0, 1.55), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        w.set_geometry(92, box_geom(0.03, 2.2, 1.05)).unwrap();
        w.set_object(92, "partition".into(), None, Kind::Mesh { geometry: 92, material: 91, own_blas: false, materials: vec![] }, true, false).unwrap();
        w.set_transform(92, Vec3::new(0.45, 0.0, 0.95), glam::Quat::IDENTITY, Vec3::ONE).unwrap();

        let lamp = serde_json::from_value(serde_json::json!({
            "type": "point", "color": [1.0, 0.95, 0.88], "castShadow": true, "intensity": 160.0, "radius": 0.02, "range": 0.0
        })).unwrap();
        w.set_object(93, "hidden_lamp".into(), None, Kind::Light(lamp), true, false).unwrap();
        w.set_transform(93, Vec3::new(-1.25, 0.0, 1.55), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        w
    };

    let (ow, oh) = (192u32, 108u32);
    let roi_luma = |im: &[u8], r: [u32; 4]| -> f64 {
        let mut s = 0.0;
        let mut n = 0.0;
        for y in r[1]..r[3] {
            for x in r[0]..r[2] {
                let p = ((y * ow + x) * 4) as usize;
                s += 0.2126 * im[p] as f64 + 0.7152 * im[p + 1] as f64 + 0.0722 * im[p + 2] as f64;
                n += 1.0;
            }
        }
        s / n
    };
    let lit_roi = [72, 32, 112, 76];
    let occ_roi = [128, 32, 156, 76];

    let run = |adapt: bool| -> (f64, f64, f64) {
        let mut w = build_scene();
        let mut live = LiveCore::new(open_gpu().unwrap(), &w, Path::new("."), &presets, ow, oh).unwrap();
        w.take_changes();
        live.adaptive_indirect = adapt;
        live.bounces = 2;
        live.post[1] = 0.0;
        live.fixed_dt = Some(1.0 / 60.0);
        live.set_scale(0.5);
        live.set_reconstruction(Method::Builtin);
        let steady = picture(&mut live, 56);
        let l_lit = roi_luma(&steady, lit_roi);
        let l_occ = roi_luma(&steady, occ_roi);

        // Slide partition left to x = -0.75 so it seals the bounce corridor completely in place.
        w.set_transform(92, Vec3::new(-0.75, 0.0, 0.70), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        assert!(!live.commit(&mut w).unwrap(), "partition moved in place");
        let blocked = picture(&mut live, 28);
        let l_blocked = roi_luma(&blocked, lit_roi);
        (l_lit, l_occ, l_blocked)
    };

    let (lit_off, occ_off, blk_off) = run(false);
    let (lit_on, occ_on, blk_on) = run(true);
    eprintln!(
        "ADAPTIVE INDIRECT (192x108, scale=0.5): lit off={lit_off:.3} on={lit_on:.3} | occ off={occ_off:.3} on={occ_on:.3} | blocked off={blk_off:.3} on={blk_on:.3}"
    );
    assert!(lit_off > 20.0 && (lit_on - lit_off).abs() < lit_off * 0.04, "steady bounce preserved within 4% ({lit_off:.3} vs {lit_on:.3})");
    assert!(occ_on < lit_on * 0.03 && (occ_on - occ_off).abs() < 1.0, "occluded partition shadow preserved ({occ_off:.3} vs {occ_on:.3})");
    assert!(blk_on < lit_on * 0.25 && (blk_on - blk_off).abs() < 3.0, "dynamic occluder clears stale indirect reservoir ({blk_off:.3} vs {blk_on:.3})");
}
