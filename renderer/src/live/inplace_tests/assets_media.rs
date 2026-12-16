use super::*;

/// A bright HDR panel catches clipping before reconstruction, stale bindings after resize, and
/// carrying temporal history through a cut. Both of ThreeRT's own methods, and the providers; MetalFX methods run
/// only where the SDK supports them.
#[test]
fn reconstruction_keeps_hdr_emitters_and_resets_on_a_cut() {
    let Ok(gpu) = gpu::Gpu::new() else { return };
    let mut w = world();
    w.set_material(5, serde_json::from_value(serde_json::json!({
        "name": "HDR panel", "color": [0, 0, 0], "opacity": 1, "metalness": 0, "roughness": 1,
        "emissive": [1, 0.25, 0.5], "emissiveIntensity": 1800, "doubleSided": true,
    })).unwrap());
    w.set_transform(12, Vec3::new(0.0, 0.0, 1.0), glam::Quat::IDENTITY, Vec3::new(5.0, 0.5, 1.0)).unwrap();
    w.set_camera_desc(4, camera(50.0, None, manual(6.0))).unwrap();
    let mut core = LiveCore::new(gpu, &w, Path::new("."), &crate::default_presets_dir(), 320, 180).unwrap();
    let scene_cam = core.cam;
    let center = |c: &LiveCore| {
        let hdr = c.read_hdr().unwrap();
        assert!(hdr.iter().all(|v| v.is_finite() && *v >= 0.0));
        let p = ((c.h / 2 * c.w + c.w / 2) * 3) as usize;
        [hdr[p], hdr[p + 1], hdr[p + 2]]
    };
    let methods = [
        Method::Builtin,
        Method::BuiltinUpscaler,
        Method::Fsr,
        Method::Off,
        #[cfg(metalfx)]
        Method::MetalFx,
        #[cfg(metalfx)]
        Method::MetalFxDenoised,
    ];
    for method in methods {
        core.set_scale(0.5);
        core.set_reconstruction(method.clone());
        core.set_camera(scene_cam);
        for _ in 0..16 { core.render(1, |_, _| {}); }
        if core.reconstruction() != method {
            assert!(!matches!(method, Method::Builtin | Method::BuiltinUpscaler | Method::Fsr | Method::Off));
            eprintln!("{} unsupported on this device: {:?}", method.name(), core.reconstruction_status().skipped);
            continue;
        }
        for (v, reference) in center(&core).into_iter().zip([1800.0, 450.0, 900.0]) {
            assert!((v / reference - 1.0).abs() < 0.2, "{}: {v} of {reference}", method.name());
        }
        core.set_scale(0.0);
        for scale in [0.5, 0.75, 0.625] {
            core.render_scale = scale;
            core.render(1, |_, _| {});
            assert_eq!(core.reconstruction(), method);
            assert!(center(&core)[0] > 1000.0, "{}: missing dynamic input at {scale}", method.name());
        }
        core.set_camera(Camera::look_at(scene_cam.pos, scene_cam.pos + Vec3::Z, scene_cam.tan_half_fov));
        core.render(1, |_, _| {});
        // (The view after the turn sees surfaces the panel lights a little, ~4 here; history carried over reads ~1800.)
        assert!(center(&core).iter().all(|v| *v < 100.0), "{}: bright history after cut", method.name());
        core.resize(257, 161).unwrap();
        core.set_camera(scene_cam);
        core.render(1, |_, _| {});
        assert!(center(&core)[0] > 1000.0, "{}: missing output after resize", method.name());
        core.resize(320, 180).unwrap();
    }
}

/// A bright emitter keeps its level and hue through MetalFX, as through the built-in path, from 1800 to 120 000 nits
/// (at EV 6: 28 to 1900 times display white). The denoised scaler given lighting near display white kept them only to
/// ~30x: Zero Day's orange LEDs (~125x) came out yellow and its frame at 0.68 of the offline reference's luminance; at
/// 20 000 nits this read 0.82 of the level and green / red 0.29, at 120 000, 0.22 and 0.71 (metalfx.rs `white_units`).
#[test]
fn metalfx_keeps_bright_emitters_level_and_hue() {
    #[cfg(metalfx)]
    let methods = [Method::MetalFx, Method::MetalFxDenoised];
    #[cfg(not(metalfx))]
    let methods: [Method; 0] = [];
    for nits in [1800.0f32, 20000.0, 120000.0] {
        let Ok(gpu) = gpu::Gpu::new() else { return };
        let mut w = world();
        w.set_material(5, serde_json::from_value(serde_json::json!({
            "name": "HDR panel", "color": [0, 0, 0], "opacity": 1, "metalness": 0, "roughness": 1,
            "emissive": [1, 0.25, 0.5], "emissiveIntensity": nits, "doubleSided": true,
        })).unwrap());
        w.set_transform(12, Vec3::new(0.0, 0.0, 1.0), glam::Quat::IDENTITY, Vec3::new(5.0, 0.5, 1.0)).unwrap();
        w.set_camera_desc(4, camera(50.0, None, manual(6.0))).unwrap();
        let mut core = LiveCore::new(gpu, &w, Path::new("."), &crate::default_presets_dir(), 320, 180).unwrap();
        for method in methods.clone() {
            core.set_scale(0.5);
            core.set_reconstruction(method.clone());
            for _ in 0..48 { core.render(1, |_, _| {}); }
            if core.reconstruction() == Method::Builtin {
                eprintln!("{} unsupported on this device: {:?}", method.name(), core.reconstruction_status().skipped);
                continue;
            }
            // The panel's middle (a block: one pixel's upscaling does not decide it).
            let hdr = core.read_hdr().unwrap();
            let mut c = [0.0f32; 3];
            for y in core.h / 2 - 5..core.h / 2 + 5 {
                for x in core.w / 2 - 10..core.w / 2 + 10 {
                    let p = ((y * core.w + x) * 3) as usize;
                    for k in 0..3 { c[k] += hdr[p + k] / 200.0; }
                }
            }
            let what = format!("{} at {nits} nits: {c:?}", method.name());
            assert!((c[0] / nits - 1.0).abs() < 0.05, "{what}: level");
            assert!((c[1] / c[0] / 0.25 - 1.0).abs() < 0.03 && (c[2] / c[0] / 0.5 - 1.0).abs() < 0.03, "{what}: hue");
        }
    }
}

/// A request is a preference list: the first method this device runs is used, and the status says why each one
/// before it did not. A typed quality preset is the vendors' exact ratio.
#[test]
fn reconstruction_takes_the_first_method_that_runs_and_says_why() {
    assert_eq!(Reconstruction::parse("metalfx-denoised, builtin").unwrap(), Reconstruction::Prefer(vec![Method::MetalFxDenoised, Method::Builtin]));
    assert_eq!(Reconstruction::from_json(&serde_json::json!(["dlss-rr", "fsr"])).unwrap().name(), "dlss-rr,fsr");
    assert_eq!(Reconstruction::parse("auto").unwrap(), Reconstruction::Auto);
    assert_eq!(Reconstruction::parse("builtin-upscaler,builtin").unwrap(), Reconstruction::Prefer(vec![Method::BuiltinUpscaler, Method::Builtin]));
    assert_eq!(Reconstruction::default(), Reconstruction::Prefer(vec![Method::Builtin]), "the output composed from its own guides is the default");
    assert_eq!(Method::platform()[..2], [Method::Builtin, Method::BuiltinUpscaler]);
    assert!(Reconstruction::parse("dlss-fg").is_err());
    let r = RenderingRequest::from_json(&serde_json::json!({ "quality": "ultra-performance", "latency": "on", "frameGeneration": "2x" })).unwrap();
    assert_eq!(((1920.0 * r.quality.unwrap().scale().unwrap()) as f32).round(), 640.0, "a third of 1080p's width is DLSS's 640");
    assert!(RenderingRequest::from_json(&serde_json::json!({ "upscaler": "dlss" })).is_err(), "unknown settings are errors");

    let Ok(g) = gpu::Gpu::new() else { return };
    let mut live = LiveCore::new(g, &world(), Path::new("."), &crate::default_presets_dir(), 97, 55).unwrap();
    live.view_mode = 0;
    let control = RenderingControl::default();
    live.attach_rendering_control(control.clone());
    control.request(RenderingRequest { reconstruction: Some(Reconstruction::parse("custom:none,fsr").unwrap()), ..r });
    live.render(1, |_, _| {});
    assert_eq!(live.reconstruction(), Method::Fsr);
    let st = control.status();
    assert_eq!(st["reconstruction"]["active"], "fsr");
    assert_eq!(st["reconstruction"]["denoise"], "builtin");
    assert_eq!(st["reconstruction"]["fallback"], "unavailable");
    assert_eq!(st["reconstruction"]["skipped"][0]["method"], "custom:none");
    assert_eq!(st["quality"]["scale"], 1.0 / 3.0f32);
    assert_eq!(st["latency"]["active"], "on");
    assert_eq!(live.frames_in_flight(), 1);
    if st["frameGeneration"]["active"] == "2x" {
        assert_eq!(st["frameGeneration"]["method"], "metalfx");
        assert!(st["frameGeneration"]["fallback"].is_null());
    } else {
        assert!(matches!(st["frameGeneration"]["fallback"].as_str(), Some("unavailable" | "unsupported")));
    }
}

#[test]
fn frame_generation_interpolates_midframes_and_links_latency() {
    let Ok(g) = gpu::Gpu::new() else { return };
    // A bright emissive vertical bar in front of a dark matte backdrop so horizontal camera pans shift a sharp feature.
    let mut w = World::default();
    let dark = serde_json::from_value(serde_json::json!({ "name": "bg", "color": [0.02, 0.02, 0.02], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true })).unwrap();
    let bright = serde_json::from_value(serde_json::json!({ "name": "bar", "color": [0.0, 0.0, 0.0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 1, 1], "emissiveIntensity": 12.0, "doubleSided": true })).unwrap();
    w.set_material(1, dark);
    w.set_material(2, bright);
    let rect = |hx: f32, hy: f32| Geometry {
        positions: vec![-hx, -hy, 0.0, hx, -hy, 0.0, hx, hy, 0.0, -hx, hy, 0.0],
        normals: [0.0, 0.0, 1.0].repeat(4),
        uvs: vec![0.0; 8],
        indices: vec![0, 1, 2, 0, 2, 3],
        groups: vec![],
        colors: vec![],
    };
    w.set_geometry(1, rect(4.0, 4.0)).unwrap();
    w.set_geometry(2, rect(0.08, 0.5)).unwrap();
    w.set_object(10, "backdrop".into(), None, Kind::Mesh { geometry: 1, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_object(11, "bar".into(), None, Kind::Mesh { geometry: 2, material: 2, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(11, Vec3::new(0.0, 0.0, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_object(4, "camera".into(), None, Kind::Camera(camera(50.0, None, manual(0.0))), true, false).unwrap();
    w.set_transform(4, Vec3::new(0.0, 0.0, 3.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_settings(Settings { camera: Some(4), ..Default::default() });

    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 160, 96).unwrap();
    live.fixed_dt = Some(1.0 / 60.0);
    live.post[1] = 0.0; // disable film grain for deterministic pixel centroid checks
    let control = RenderingControl::default();
    live.attach_rendering_control(control.clone());

    // Default: frameGeneration is off, Latency::Auto keeps 2 frames in flight.
    live.render(1, |_, _| {});
    let st0 = control.status();
    assert_eq!(st0["frameGeneration"]["active"], "off");
    assert!(st0["frameGeneration"]["fallback"].is_null());
    assert_eq!(live.frames_in_flight(), 2);
    assert_eq!(st0["latency"]["active"], "off");

    // Request `auto`: activates `2x` where MetalFX Frame Interpolation is supported and switches Latency::Auto -> 1.
    live.set_rendering(RenderingRequest::from_json(&serde_json::json!({ "frameGeneration": "auto", "latency": "auto" })).unwrap());
    live.render(1, |_, _| {});
    let st_auto = control.status();
    if st_auto["frameGeneration"]["active"] != "2x" {
        // Device/OS without MetalFX Frame Interpolation: `auto` reports no fallback error, while `2x` explains why.
        assert!(st_auto["frameGeneration"]["fallback"].is_null());
        live.set_frame_generation(FrameGeneration::Multiply(2));
        live.render(1, |_, _| {});
        let st_2x = control.status();
        assert_eq!(st_2x["frameGeneration"]["active"], "off");
        assert!(matches!(st_2x["frameGeneration"]["fallback"].as_str(), Some("unavailable" | "unsupported")));
        return;
    }
    assert_eq!(st_auto["frameGeneration"]["method"], "metalfx");
    assert!(st_auto["frameGeneration"]["fallback"].is_null());
    assert_eq!(live.frames_in_flight(), 1, "Latency::Auto drops to 1 frame in flight while generating frames");
    assert_eq!(st_auto["latency"]["active"], "on");
    assert_eq!(st_auto["latency"]["framesInFlight"], 1);

    // Explicit Latency::Off overrides the automatic 1-frame cap; Latency::Auto restores it.
    live.set_rendering(RenderingRequest { latency: Some(Latency::Off), ..Default::default() });
    assert_eq!(live.frames_in_flight(), 2);
    live.set_rendering(RenderingRequest { latency: Some(Latency::Auto), ..Default::default() });
    assert_eq!(live.frames_in_flight(), 1);

    // Requesting `3x` runs `2x` on MetalFX and reports `unsupported` rather than failing silently.
    live.set_frame_generation(FrameGeneration::Multiply(3));
    live.render(1, |_, _| {});
    let st_3x = control.status();
    assert_eq!(st_3x["frameGeneration"]["requested"], "3x");
    assert_eq!(st_3x["frameGeneration"]["active"], "2x");
    assert_eq!(st_3x["frameGeneration"]["fallback"], "unsupported");

    // Diagnostic view modes suspend frame generation and report `diagnostic-view`.
    live.set_frame_generation(FrameGeneration::Multiply(2));
    live.view_mode = 1;
    live.render(1, |_, _| {});
    let st_diag = control.status();
    assert_eq!(st_diag["frameGeneration"]["active"], "off");
    assert_eq!(st_diag["frameGeneration"]["fallback"], "diagnostic-view");
    assert!(!live.has_generated_frame());
    live.view_mode = 0;

    let read_out = |core: &LiveCore| -> Vec<u8> {
        let (d, out) = (&core.g.device, &core.targets.out);
        let to = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: out.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = d.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(out, 0, &to, 0, out.size());
        core.g.queue.submit([e.finish()]);
        to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        to.slice(..).get_mapped_range().unwrap().to_vec()
    };
    let bar_moments = |px: &[u8], w: u32, h: u32| -> (f64, f64) {
        let (mut sx, mut sx2, mut sw) = (0.0f64, 0.0f64, 0.0f64);
        for y in (h / 4)..(h * 3 / 4) {
            for x in 0..w {
                let p = &px[((y * w + x) * 4) as usize..][..4];
                let lum = (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0;
                if lum > 80.0 {
                    let xf = x as f64;
                    sx += xf * lum;
                    sx2 += xf * xf * lum;
                    sw += lum;
                }
            }
        }
        assert!(sw > 500.0, "expected bright bar in frame (weight={sw})");
        let mean = sx / sw;
        let std_dev = (sx2 / sw - mean * mean).max(0.0).sqrt();
        (mean, std_dev)
    };

    // Verify true midpoint interpolation AND single-peak sharpness (no half-scale double-ghosting!) at 0.5x render scale.
    let tan = live.scene_camera().tan_half_fov;
    for method in [Method::Builtin, Method::MetalFx, Method::MetalFxDenoised] {
        live.set_rendering(RenderingRequest {
            quality: Some(Quality::Performance),
            reconstruction: Some(method.clone().into()),
            frame_generation: Some(FrameGeneration::Multiply(2)),
            latency: Some(Latency::Auto),
        });
        live.reset_history();
        let mut prev_px = Vec::new();
        for f in 0..4u32 {
            let cx = -0.36 + f as f32 * 0.24;
            live.set_camera(Camera { pos: Vec3::new(cx, 0.0, 3.0), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan });
            let mut had_interp = false;
            live.render_present(1, |_, _, interp| had_interp = interp.is_some());
            let cur_px = read_out(&live);
            if f < 2 {
                assert!(!had_interp && !live.has_generated_frame(), "{}: warmup frame {f} must not emit a duplicate midframe", method.name());
            } else {
                assert!(had_interp && live.has_generated_frame(), "{}: frame {f} should emit an interpolated midframe", method.name());
                let mid_px = live.read_interpolated_bgra().unwrap().expect("interpolated bgra");
                let (x_prev, sd_prev) = bar_moments(&prev_px, live.w, live.h);
                let (x_cur, sd_cur) = bar_moments(&cur_px, live.w, live.h);
                let (x_mid, sd_mid) = bar_moments(&mid_px, live.w, live.h);
                let expected = 0.5 * (x_prev + x_cur);
                let max_ref_sd = sd_prev.max(sd_cur);
                assert!((x_cur - x_prev).abs() > 6.0, "{}: bar must move across frames ({x_prev:.2} -> {x_cur:.2})", method.name());
                assert!(
                    (x_mid - expected).abs() < 1.0,
                    "{} frame {f}: interpolated centroid {x_mid:.2} should be near midpoint {expected:.2} (prev={x_prev:.2}, cur={x_cur:.2})",
                    method.name()
                );
                assert!(
                    sd_mid <= max_ref_sd + 0.9,
                    "{} frame {f}: interpolated spread {sd_mid:.2} px exceeds single-bar spread {max_ref_sd:.2} px (double-ghosting!)",
                    method.name()
                );
            }
            prev_px = cur_px;
        }
    }

    // A camera cut (> 2 m jump) resets frame-generation history instead of blending across the cut.
    live.set_camera(Camera { pos: Vec3::new(4.0, 0.0, 3.0), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan });
    live.render(1, |_, _| {});
    assert!(!live.has_generated_frame(), "camera cut must reset frame-generation history");

    // Resizing rebuilds the frame-generation textures and resumes generating at the new output size.
    live.resize(192, 112).unwrap();
    for f in 0..3u32 {
        let cx = -0.2 + f as f32 * 0.2;
        live.set_camera(Camera { pos: Vec3::new(cx, 0.0, 3.0), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan });
        live.render(1, |_, _| {});
    }
    assert!(live.has_generated_frame());
    assert_eq!(live.read_interpolated_bgra().unwrap().unwrap().len(), 192 * 112 * 4);

    // Midpoint present callback (`render_present_paced`) runs halfway through the GPU trace while `targets.out`
    // still holds the previous real frame F_{k-1}, before post-processing overwrites `targets.out` with F_k.
    let before_out = read_out(&live);
    let out_handle = live.targets.out.clone();
    let mid_staging = live.g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_handle.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut mid_called = false;
    live.set_camera(Camera { pos: Vec3::new(0.45, 0.0, 3.0), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan });
    {
        let mut mid_cb = |g: &gpu::Gpu| {
            mid_called = true;
            let mut me = g.device.create_command_encoder(&Default::default());
            me.copy_buffer_to_buffer(&out_handle, 0, &mid_staging, 0, out_handle.size());
            g.queue.submit([me.finish()]);
        };
        live.render_present_paced(1, Some(&mut mid_cb), |_, _, _| {});
    }
    assert!(mid_called, "mid_present callback must execute during render_present_paced");
    let after_out = read_out(&live);
    mid_staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    live.g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mid_captured = mid_staging.slice(..).get_mapped_range().unwrap().to_vec();
    assert_eq!(mid_captured, before_out, "mid_present must observe untouched previous real frame in targets.out");
    assert_ne!(after_out, before_out, "completed frame must update targets.out after mid_present");

    // Continuous high-speed translation (> 2 m/frame = 192 m/s at 60 Hz) must preserve temporal history and 2x FG.
    live.reset_history();
    for f in 0..8u32 {
        let z = 30.0 - f as f32 * 3.2;
        live.set_camera(Camera { pos: Vec3::new(0.0, 0.0, z), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan });
        live.render(1, |_, _| {});
    }
    assert!(live.history_len >= 6.0, "continuous 3.2 m/frame motion must accumulate temporal history (got {})", live.history_len);
    assert!(live.has_generated_frame(), "continuous 3.2 m/frame motion must keep 2x frame generation active");
}

#[test]
fn camera_cut_detection_is_scale_free_and_kinematic() {
    let Ok(g) = gpu::Gpu::new() else { return };
    let rect = |hx: f32, hy: f32| Geometry {
        positions: vec![-hx, -hy, 0.0, hx, -hy, 0.0, hx, hy, 0.0, -hx, hy, 0.0],
        normals: [0.0, 0.0, 1.0].repeat(4),
        uvs: vec![0.0; 8],
        indices: vec![0, 1, 2, 0, 2, 3],
        groups: vec![],
        colors: vec![],
    };
    let mat = serde_json::from_value(serde_json::json!({
        "name": "m", "color": [0.7, 0.7, 0.7], "opacity": 1, "metalness": 0, "roughness": 0.8,
        "emissive": [0.2, 0.2, 0.2], "emissiveIntensity": 4.0, "doubleSided": true,
    })).unwrap();

    // 1. High-speed flight (3.5 m/frame = 210 m/s) preserves history; unpredicted sideways teleport cuts.
    let mut w = World::default();
    w.set_material(1, mat);
    w.set_geometry(1, rect(20.0, 20.0)).unwrap();
    w.set_object(10, "wall".into(), None, Kind::Mesh { geometry: 1, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_object(4, "camera".into(), None, Kind::Camera(camera(60.0, None, manual(0.0))), true, false).unwrap();
    w.set_transform(4, Vec3::new(0.0, 0.0, 40.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    w.set_settings(Settings { camera: Some(4), ..Default::default() });
    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 96, 54).unwrap();
    live.fixed_dt = Some(1.0 / 60.0);
    let tan60 = (30.0_f32.to_radians()).tan();
    for f in 0..8u32 {
        live.set_camera(Camera { pos: Vec3::new(0.0, 0.0, 40.0 - f as f32 * 3.5), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan60 });
        live.render(1, |_, _| {});
    }
    assert!(live.history_len >= 6.0, "high-speed continuous translation must not cut history (got {})", live.history_len);

    // Unpredicted lateral teleport while moving fast resets history to 1.
    live.set_camera(Camera { pos: Vec3::new(8.0, 0.0, 40.0 - 8.0 * 3.5), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan60 });
    live.render(1, |_, _| {});
    assert_eq!(live.history_len, 1.0, "unpredicted lateral camera teleport must reset history");

    // 2. Smooth zoom preserves history; instantaneous lens switch (60 deg -> 18 deg) cuts history.
    for f in 0..6u32 {
        let fov = 60.0 - f as f32 * 2.0;
        let tan = (0.5 * fov).to_radians().tan();
        live.set_camera(Camera { pos: Vec3::new(8.0, 0.0, 12.0), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan });
        live.render(1, |_, _| {});
    }
    assert!(live.history_len >= 5.0, "smooth zoom must preserve temporal history (got {})", live.history_len);
    let tan18 = (9.0_f32.to_radians()).tan();
    live.set_camera(Camera { pos: Vec3::new(8.0, 0.0, 12.0), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan18 });
    live.render(1, |_, _| {});
    assert_eq!(live.history_len, 1.0, "instantaneous focal-length cut must reset history");

    // 3. Macro-scale scene (3 cm x 3 cm quad, extent ~ 0.042 m < 2.0 m): smooth millimeter orbit accumulates history,
    //    while a 0.08 m (< 2.0 m!) jump across the macro scene triggers a cut.
    let Ok(g_macro) = gpu::Gpu::new() else { return };
    let mut wm = World::default();
    let mat_m: crate::desc::Material = serde_json::from_value(serde_json::json!({
        "name": "m", "color": [0.7, 0.7, 0.7], "opacity": 1, "metalness": 0, "roughness": 0.8,
        "emissive": [0.2, 0.2, 0.2], "emissiveIntensity": 4.0, "doubleSided": true,
    })).unwrap();
    wm.set_material(1, mat_m);
    wm.set_geometry(1, rect(0.015, 0.015)).unwrap();
    wm.set_object(10, "chip".into(), None, Kind::Mesh { geometry: 1, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();
    wm.set_object(4, "camera".into(), None, Kind::Camera(camera(45.0, None, manual(0.0))), true, false).unwrap();
    wm.set_transform(4, Vec3::new(0.0, 0.0, 0.06), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    wm.set_settings(Settings { camera: Some(4), ..Default::default() });
    let mut macro_live = LiveCore::new(g_macro, &wm, Path::new("."), &crate::default_presets_dir(), 96, 54).unwrap();
    macro_live.fixed_dt = Some(1.0 / 60.0);
    assert!(macro_live.sc.extent > 0.03 && macro_live.sc.extent < 0.06, "macro scene extent: {}", macro_live.sc.extent);
    let tan45 = (22.5_f32.to_radians()).tan();
    for f in 0..6u32 {
        macro_live.set_camera(Camera { pos: Vec3::new(f as f32 * 0.002, 0.0, 0.06), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan45 });
        macro_live.render(1, |_, _| {});
    }
    assert!(macro_live.history_len >= 5.0, "smooth macro-scale camera motion must accumulate history");
    macro_live.set_camera(Camera { pos: Vec3::new(0.09, 0.0, 0.06), fwd: -Vec3::Z, right: Vec3::X, up: Vec3::Y, tan_half_fov: tan45 });
    macro_live.render(1, |_, _| {});
    assert_eq!(macro_live.history_len, 1.0, "0.08 m jump on a 0.04 m macro scene must trigger a camera cut");
}

/// A test provider: on prepare, a pipeline that writes (4, 8, 12) into the output; the frame after, it fails.
struct ConstantOnce(Option<wgpu::ComputePipeline>);

impl ConstantOnce {
    fn prepare(&mut self, g: &gpu::Gpu) {
        let d = &g.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(r#"
                @group(0) @binding(0) var image: texture_storage_2d<rgba16float, write>;
                @compute @workgroup_size(8,8) fn put_color(@builtin(global_invocation_id) id: vec3<u32>) {
                    if (all(id.xy < textureDimensions(image))) {
                        textureStore(image, id.xy, vec4<f32>(4.0, 8.0, 12.0, 1.0));
                    }
                }
            "#.into()),
        });
        self.0 = Some(d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("put_color"),
            compilation_options: Default::default(), cache: None,
        }));
    }

    fn encode(&mut self, f: &ReconstructionFrame<'_>, e: &mut wgpu::CommandEncoder) -> Result<Option<wgpu::CommandBuffer>> {
        let Some(pipe) = self.0.take() else { anyhow::bail!("test provider rejected the frame") };
        let bg = f.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(f.output) }],
        });
        let mut pass = e.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(f.size.output[0].div_ceil(8), f.size.output[1].div_ceil(8), 1);
        Ok(None)
    }
}

impl UpscaleProvider for ConstantOnce {
    fn prepare(&mut self, g: &gpu::Gpu, size: ReconstructionSize) -> Result<Prepared> { ConstantOnce::prepare(self, g); Ok(Prepared::ready(size)) }
    fn encode(&mut self, f: ReconstructionFrame<'_>, e: &mut wgpu::CommandEncoder) -> Result<Option<wgpu::CommandBuffer>> { ConstantOnce::encode(self, &f, e) }
}

#[test]
fn reconstruction_falls_back_in_the_frame_a_custom_provider_fails() {
    let Ok(g) = gpu::Gpu::new() else { return };
    let mut live = LiveCore::new(g, &world(), Path::new("."), &crate::default_presets_dir(), 97, 55).unwrap();
    live.view_mode = 0;
    live.set_scale(0.5);
    let control = RenderingControl::default();
    live.attach_rendering_control(control.clone());
    live.register_upscaler("custom:test", ConstantOnce(None)).unwrap();
    control.request(RenderingRequest { reconstruction: Some(Reconstruction::parse("custom:test").unwrap()), ..Default::default() });
    live.render(1, |_, _| {});
    let p = ((live.h / 2 * live.w + live.w / 2) * 3) as usize;
    assert_eq!(&live.read_hdr().unwrap()[p..p+3], &[128.0, 256.0, 384.0]);
    assert_eq!(control.status()["reconstruction"]["active"], "custom:test");
    assert_eq!(control.status()["reconstruction"]["upscale"], "custom:test");

    live.render(1, |_, _| {});
    let hdr = live.read_hdr().unwrap();
    assert!(hdr[p] > 0.01 && hdr[p] < 32.0, "expected scene radiance after failure, got {}", hdr[p]);
    assert_eq!(control.status()["reconstruction"], serde_json::json!({
        "requested": "custom:test", "active": "builtin", "denoise": "builtin", "upscale": "builtin", "fallback": "provider-error",
        "skipped": [{ "method": "custom:test", "reason": "provider-error", "detail": "test provider rejected the frame" }],
    }));
}

/// A joint denoiser gets the noisy signal and every guide, at the input's size in the contract's formats, and the
/// built-in denoiser does not run.
#[test]
fn a_joint_denoiser_gets_the_noisy_signal_and_the_guides() {
    struct Joint(ConstantOnce, std::sync::Arc<std::sync::Mutex<Vec<String>>>);
    impl JointProvider for Joint {
        fn prepare(&mut self, g: &gpu::Gpu, size: ReconstructionSize) -> Result<Prepared> { self.0.prepare(g); Ok(Prepared::ready(size)) }
        fn encode(&mut self, f: ReconstructionFrame<'_>, j: JointGuides<'_>, e: &mut wgpu::CommandEncoder) -> Result<Option<wgpu::CommandBuffer>> {
            let seen = [f.color, f.depth, f.motion, f.reactive, j.overlay, j.bypass, j.diffuse_albedo, j.specular_albedo, j.normal, j.roughness, j.specular_hit_distance]
                .map(|v| { let t = v.texture(); format!("{:?} {}x{}", t.format(), t.width(), t.height()) });
            *self.1.lock().unwrap() = seen.into_iter().chain([f.radiance_unit.to_string()]).collect();
            if self.0.0.is_none() { self.0.prepare(f.gpu); }
            self.0.encode(&f, e)
        }
    }
    let Ok(g) = gpu::Gpu::new() else { return };
    let mut w = world();
    w.set_camera_desc(4, camera(50.0, None, manual(6.0))).unwrap();
    let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 96, 54).unwrap();
    live.view_mode = 0;
    live.set_scale(0.5);
    let seen = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    live.register_joint_denoiser("custom:joint", Joint(ConstantOnce(None), seen.clone())).unwrap();
    live.set_reconstruction(Method::parse("custom:joint").unwrap());
    live.render(1, |_, _| {});
    let st = live.reconstruction_status();
    assert_eq!((st.denoise.as_str(), st.upscale.as_str()), ("custom:joint", "custom:joint"));
    let seen = seen.lock().unwrap().clone();
    let unit: f32 = seen[11].parse().unwrap();
    assert_eq!(seen[..11], ["Rgba16Float 48x27", "R32Float 48x27", "Rg16Float 48x27", "R8Unorm 48x27", "Rgba16Float 48x27",
        "R8Unorm 48x27", "Rgba8Unorm 48x27", "Rgba8Unorm 48x27", "Rgba16Float 48x27", "R16Float 48x27", "R16Float 48x27"]);
    let p = ((live.h / 2 * live.w + live.w / 2) * 3) as usize;
    // The output's (4, 8, 12), in the frame's unit, back in nits.
    let hdr = live.read_hdr().unwrap();
    assert!((hdr[p] / (4.0 * unit) - 1.0).abs() < 0.01 && (hdr[p + 2] / (12.0 * unit) - 1.0).abs() < 0.01, "{:?} at {unit}", &hdr[p..p + 3]);
}

/// Dynamic resolution below a provider's range does not lose it: the governor goes up to the lowest scale the method
/// asked for takes (MetalFX: a third), and from there the method runs.
#[cfg(metalfx)]
#[test]
fn dynamic_resolution_rises_to_the_range_of_the_method_asked_for() {
    let Ok(g) = gpu::Gpu::new() else { return };
    let mut live = LiveCore::new(g, &world(), Path::new("."), &crate::default_presets_dir(), 640, 360).unwrap();
    live.view_mode = 0;
    live.set_scale(0.0);
    live.min_scale = 0.2;
    live.render_scale = 0.25;
    live.set_reconstruction(Method::MetalFxDenoised);
    live.render(1, |_, _| {});
    let st = live.reconstruction_status();
    if st.skipped.first().is_some_and(|s| !s.2.contains("takes outputs")) {
        eprintln!("MetalFX denoised unsupported here: {:?}", st.skipped);
        return;
    }
    assert_eq!(live.reconstruction(), Method::Builtin, "4x is outside MetalFX's range: {:?}", st.skipped);
    let floor = live.reconstructor.scale_floor().expect("a floor from MetalFX's range");
    assert!((floor - 1.0 / 3.0).abs() < 0.01, "{floor}");
    // A frame far over its time: the governor would go down, and goes to the floor instead.
    (live.gpu_ms, live.gpu_frame, live.frame) = (200.0, 1000, 1021);
    live.govern_resolution(60);
    assert!(live.render_scale >= floor, "{} under {floor}", live.render_scale);
    live.render(1, |_, _| {});
    assert_eq!(live.reconstruction(), Method::MetalFxDenoised, "{:?}", live.reconstruction_status().skipped);
}

/// A world texture of `width` x `height` pixels: a checker of `a` and `b`, `cell` pixels a square.
pub(super) fn checker(width: u32, height: u32, cell: u32, a: [u8; 3], b: [u8; 3]) -> crate::world::Texture {
    let rgba: Vec<u8> = (0..width * height).flat_map(|k| if (k % width / cell + k / width / cell) % 2 == 0 { [a[0], a[1], a[2], 255] } else { [b[0], b[1], b[2], 255] }).collect();
    crate::world::Texture { source: crate::world::TextureSource::Pixels { width, height, rgba: std::sync::Arc::new(rgba) }, srgb: true, wrap: true, repeat: [1.0, 1.0], offset: [0.0, 0.0] }
}

/// Of the fine detail of `want` (each pixel's luminance less the mean of the 5 x 5 pixels around it), the share
/// `got` has: 1 where all of it is there, 0 where none is. Pictures of `w` pixels a row, RGB.
fn detail_share(got: &[f32], want: &[f32], w: usize) -> f64 {
    let h = want.len() / 3 / w;
    let fine = |p: &[f32]| -> Vec<f64> {
        let l = |x: usize, y: usize| { let k = (y * w + x) * 3; 0.2126 * p[k] as f64 + 0.7152 * p[k + 1] as f64 + 0.0722 * p[k + 2] as f64 };
        (2..h - 2).flat_map(|y| (2..w - 2).map(move |x| (x, y))).map(|(x, y)| {
            let mean = (y - 2..=y + 2).flat_map(|j| (x - 2..=x + 2).map(move |i| (i, j))).map(|(i, j)| l(i, j)).sum::<f64>() / 25.0;
            l(x, y) - mean
        }).collect()
    };
    let (g, t) = (fine(got), fine(want));
    g.iter().zip(&t).map(|(a, b)| a * b).sum::<f64>() / t.iter().map(|b| b * b).sum::<f64>()
}

/// Under a render scale of 1 `builtin` composes the output from guides of its own: the camera's rays for every
/// output pixel each frame (a surface's colour, its normal and distance, the light that is its own and the sun's),
/// and the lighting from the traced grid. A wall's texture of cells 2 output pixels wide, a traced pixel each, is
/// there in the frame after a cut, lit by an emitter (the traced grid's lighting times the output's colour) and by
/// a sun (the output's own). The upscaler (`builtin-upscaler`) has in that frame what the traced grid has, and the
/// rest as its history gathers the jittered samples.
#[test]
fn builtin_composes_the_output_from_guides_of_its_own() {
    let json = |v: serde_json::Value| serde_json::from_value::<crate::desc::Material>(v).unwrap();
    for sun in [false, true] {
        let Ok(g) = gpu::Gpu::new() else { return };
        let what = if sun { "lit by a sun" } else { "lit by an emitter" };
        let mut w = wall_world(2.2, serde_json::json!({ "name": "glow", "color": [0, 0, 0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 1, 1], "emissiveIntensity": 40, "doubleSided": true }));
        w.set_geometry(1, Geometry { positions: vec![-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
        w.set_texture(30, checker(48, 48, 1, [235, 235, 235], [30, 30, 30])).unwrap();
        w.set_material(1, json(serde_json::json!({ "name": "checks", "color": [1, 1, 1], "map": 30, "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true })));
        if sun {
            let light = serde_json::from_value(serde_json::json!({ "type": "directional", "color": [1.0, 0.9, 0.8], "castShadow": true, "intensity": 2.0, "angularDiameter": 0.5 })).unwrap();
            w.set_object(20, "sun".into(), None, Kind::Light(light), true, false).unwrap();
            w.set_transform(20, Vec3::ZERO, glam::Quat::from_rotation_x(-0.5) * glam::Quat::from_rotation_y(0.4), Vec3::ONE).unwrap();
        } else {
            // (Behind the camera.)
            w.set_geometry(21, Geometry { positions: vec![-0.4, -0.4, 0.0, 0.4, -0.4, 0.0, 0.4, 0.4, 0.0, -0.4, 0.4, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] }).unwrap();
            w.set_object(21, "lamp".into(), None, Kind::Mesh { geometry: 21, material: 3, own_blas: false, materials: vec![] }, true, false).unwrap();
            w.set_transform(21, Vec3::new(0.0, 0.0, 3.2), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        let mut live = LiveCore::new(g, &w, Path::new("."), &crate::default_presets_dir(), 192, 108).unwrap();
        live.view_mode = 0;
        live.fixed_dt = Some(1.0 / 60.0);
        let shot = |live: &mut LiveCore, method: Method, scale: f32, frames: u32| {
            live.set_scale(scale);
            live.set_reconstruction(method.clone());
            forget(live);
            for _ in 0..frames { live.render(1, |_, _| {}); }
            assert_eq!(live.reconstruction(), method);
            live.read_hdr().unwrap()
        };
        // (At scale 1 the two grids are one and both methods are the upscaler's passes.)
        let want = shot(&mut live, Method::Builtin, 1.0, 48);
        assert!(want.iter().all(|v| v.is_finite()) && want.iter().sum::<f32>() > 0.0, "{what}: a picture");
        // Read on an M4: composed 1.32 after one frame (one sample a pixel has the cells' whole contrast, which the
        // picture at scale 1 has less its filter's blur) and 1.18 after eight; upscaled 0.54 and 1.02.
        for (frames, least) in [(1, 0.9), (8, 0.9)] {
            let composed = shot(&mut live, Method::Builtin, 0.5, frames);
            assert_eq!(live.reconstruction_status().upscale, "builtin");
            let share = detail_share(&composed, &want, 192);
            assert!(share > least && share < 1.6, "{what}: {share:.3} of the texture's detail after {frames} frames");
        }
        let upscaled = shot(&mut live, Method::BuiltinUpscaler, 0.5, 1);
        assert_eq!(live.reconstruction_status().upscale, "builtin-upscaler");
        let share = detail_share(&upscaled, &want, 192);
        assert!(share < 0.75, "{what}: the traced grid alone has {share:.3} of the texture's detail in a first frame");
    }
}

/// By world material: the keys of the textures its slots name in the pages (base, normal, roughness, metalness,
/// emissive, occlusion), None where it names none. Where in the pages a texture lies, and its number, are a view's own.
fn textures_named(c: &LiveCore) -> std::collections::BTreeMap<u32, Vec<Option<String>>> {
    let keys = c.g.pages_state().0;
    let t = &c.sc.tables;
    t.retained.materials.iter().map(|(id, &mi)| {
        let m = &t.materials[mi as usize];
        (*id, [m.tex0[0], m.tex0[1], m.tex0[2], m.tex0[3], m.tex1[0], m.tex1[1]].iter().map(|&s| (s >= 0).then(|| keys[s as usize].0.clone())).collect())
    }).collect()
}

/// Textures come and change in place, in a scene that had none: a material given a map, a new material with one, a
/// second texture of pixels the pages have (the same slot), one of those two replaced (another slot: the other
/// keeps its pixels), a texture's pixels replaced by as many (over the old ones, in their slot) and by a picture of
/// another size (another slot), a texture wider than the pages (they get a longer side and a layer more, what they
/// held copied there). After each: no rebuild, every material names the textures a build of the edited world
/// names, and the picture is that build's. A texture set again as it is changes nothing.
#[test]
fn textures_come_and_change_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let mat = |color: f32, maps: serde_json::Value| -> crate::desc::Material {
        let mut m = serde_json::json!({ "name": "m", "color": [color, color, color], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
        m.as_object_mut().unwrap().extend(maps.as_object().unwrap().clone());
        serde_json::from_value(m).unwrap()
    };
    let mut w = world();
    // (The wall and the panel with UVs over them; the panel a mesh the scene edits, with a material of its own.)
    let quad = |s: f32| Geometry { positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] };
    w.set_geometry(2, quad(1.0)).unwrap();
    w.set_geometry(3, quad(0.25)).unwrap();
    w.set_material(6, mat(0.9, serde_json::json!({})));
    w.set_object(11, "panel".into(), None, Kind::Mesh { geometry: 3, material: 6, own_blas: true, materials: vec![] }, true, false).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    assert_eq!((live.sc.up.kernel.features & gpu::F_TEX, live.g.pages_state().0.len()), (0, 0), "a scene without a texture");
    let mut last = picture(&mut live, 24);
    let mut check = |what: &str, live: &mut LiveCore, w: &mut World| {
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        let mut fresh = open(w).unwrap();
        assert_eq!(textures_named(live), textures_named(&fresh), "{what}: the textures the materials name");
        assert_eq!(live.sc.up.kernel.features, fresh.sc.up.kernel.features, "{what}: the kernel's features");
        forget(live);
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last, &b) > 0.2, "{what}: the picture is {:.2} steps from the one before", apart(&last, &b));
        last = b;
    };
    // The wall's material given a map.
    w.set_texture(30, checker(64, 40, 8, [255, 40, 40], [40, 40, 255])).unwrap();
    w.set_material(1, mat(0.8, serde_json::json!({ "map": 30 })));
    check("a material given a map", &mut live, &mut w);
    assert_ne!(live.sc.up.kernel.features & gpu::F_TEX, 0);
    let slot = |live: &LiveCore, texture: u32| live.sc.tables.retained.textures.get(&(texture, true)).copied();
    let (keys, side, layers, places) = live.g.pages_state();
    assert_eq!((keys.len(), side, layers, slot(&live, 30)), (1, 256, 1, Some(0)), "the first texture: slot 0 of one page");
    // A new material with a map of its own, on the panel.
    w.set_texture(31, checker(100, 60, 10, [30, 220, 30], [240, 240, 30])).unwrap();
    w.set_material(8, mat(0.9, serde_json::json!({ "map": 31 })));
    w.set_object(11, "panel".into(), None, Kind::Mesh { geometry: 3, material: 8, own_blas: true, materials: vec![] }, true, false).unwrap();
    check("a new material with a map", &mut live, &mut w);
    assert_eq!((live.g.pages_state().0.len(), live.g.pages_state().3[0]), (2, places[0]), "a second texture beside the first, which stays where it is");
    // Another texture of the same pixels, on a tile of its own: the slot the pages have for them.
    w.set_texture(33, checker(100, 60, 10, [30, 220, 30], [240, 240, 30])).unwrap();
    w.set_material(9, mat(0.9, serde_json::json!({ "map": 33 })));
    w.set_object(13, "tile".into(), None, Kind::Mesh { geometry: 3, material: 9, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(13, Vec3::new(0.45, -0.5, 0.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    check("a texture of pixels the pages have", &mut live, &mut w);
    assert_eq!((live.g.pages_state().0.len(), slot(&live, 31), slot(&live, 33)), (2, Some(1), Some(1)), "one slot for both");
    // The first of the two given other pixels: the slot is the other's too, so it takes another.
    w.set_texture(31, checker(100, 60, 10, [230, 30, 200], [20, 20, 20])).unwrap();
    check("one of two textures in a slot replaced", &mut live, &mut w);
    assert_eq!((live.g.pages_state().0.len(), slot(&live, 31), slot(&live, 33)), (3, Some(2), Some(1)), "another slot; the other texture keeps its own");
    // The same texture again: nothing to do. Its pixels replaced by as many: over the old ones.
    w.set_texture(30, checker(64, 40, 8, [255, 40, 40], [40, 40, 255])).unwrap();
    assert!(!w.changes.any(), "a texture set again as it is changes nothing");
    w.set_texture(30, checker(64, 40, 8, [20, 230, 230], [230, 20, 230])).unwrap();
    check("a texture's pixels replaced", &mut live, &mut w);
    assert_eq!((live.g.pages_state().0.len(), slot(&live, 30)), (3, Some(0)), "written over the old ones, in their slot");
    assert_ne!(live.g.pages_state().0[0].0, keys[0].0, "the slot holds the new pixels' key");
    // A picture of another size: another slot; the material names it.
    w.set_texture(30, checker(128, 128, 16, [250, 250, 250], [10, 10, 10])).unwrap();
    check("a texture replaced by one of another size", &mut live, &mut w);
    assert_eq!((live.g.pages_state().0.len(), slot(&live, 30)), (4, Some(3)));
    let (_, side, layers, before) = live.g.pages_state();
    assert!(side == 256 && layers == 2 && before[3].layer == 1, "the first page was full: the wall's texture lies on a second ({layers} layers of {side})");
    // A texture wider than the pages, on the panel: a longer side and a layer more, what they held copied there
    // (the wall's and the tile's are drawn from the copy).
    w.set_texture(32, checker(2048, 2048, 256, [250, 120, 20], [20, 120, 250])).unwrap();
    w.set_material(8, mat(0.9, serde_json::json!({ "map": 32 })));
    check("a texture wider than the pages", &mut live, &mut w);
    let (keys, side, layers, now) = live.g.pages_state();
    assert_eq!((keys.len(), side, layers, now[4].layer, now[4].size), (5, 2048, 3, 2, (2016, 2016)), "the pages grew by a side and a layer");
    assert_eq!(now[..4], before[..], "the textures there stay where they are");
    // A material that drops its map.
    w.set_material(1, mat(0.8, serde_json::json!({})));
    check("a material without its map", &mut live, &mut w);
}

/// By model file and material of it (`Retained::asset_materials`): the keys of the textures its slots name in the
/// pages, as `textures_named` has a world's materials'.
fn model_textures_named(c: &LiveCore) -> std::collections::BTreeMap<(String, usize), Vec<Option<String>>> {
    let keys = c.g.pages_state().0;
    let t = &c.sc.tables;
    t.retained.asset_materials.iter().map(|(k, &mi)| {
        let m = &t.materials[mi as usize];
        (k.clone(), [m.tex0[0], m.tex0[1], m.tex0[2], m.tex0[3], m.tex1[0], m.tex1[1]].iter().map(|&s| (s >= 0).then(|| keys[s as usize].0.clone())).collect())
    }).collect()
}

/// A still model the scene has not got comes in place (tests/render/data/textured-quads.glb: a quad with a picture
/// and a plain one, two materials of the file): its materials are entries after the scene's, its picture is placed
/// in the pages, its mesh is made in the room; no rebuild, and the view draws what a build of the edited world
/// draws. Another of it is another instance of that mesh. With the last of them gone the mesh is given back, its
/// materials retired and its picture freed (`retire_models`), and the model comes again in place, its materials in
/// the entries it left and its picture in the slot it left.
#[test]
fn a_model_the_scene_has_not_got_comes_in_place() {
    let presets = crate::default_presets_dir();
    let open_at_root = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new(".."), &presets, 96, 54));
    const FILE: &str = "tests/render/data/textured-quads.glb";
    let model = || Kind::Model { uri: FILE.into(), nodes: None, animation: None, functions: vec![] };
    let mut w = world();
    let mut live = match open_at_root(&w) {
        Ok(c) if c.g.hwrt => c,
        Ok(_) => return eprintln!("skipped: no hardware RT"),
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let mut last = picture(&mut live, 24);
    let (materials, meshes) = (live.sc.tables.materials.len(), live.sc.meshes.len());
    assert_eq!((live.sc.up.kernel.features & gpu::F_TEX, live.g.pages_state().0.len()), (0, 0), "a scene without a texture");
    let mut check = |what: &str, live: &mut LiveCore, w: &mut World| {
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        let mut fresh = open_at_root(w).unwrap();
        // (A material of a model that has gone stays in the view: it names what a build's names where a build has it.)
        let named = model_textures_named(live);
        for (k, v) in model_textures_named(&fresh) {
            assert_eq!(named.get(&k), Some(&v), "{what}: the textures the model's material {k:?} names");
        }
        forget(live);
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last, &b) > 0.5, "{what}: the picture is {:.2} steps from the one before", apart(&last, &b));
        last = b;
    };
    let place = |w: &mut World, id: u32, at: Vec3| {
        w.set_object(id, format!("quads{id}"), None, model(), true, false).unwrap();
        w.set_transform(id, at, glam::Quat::from_rotation_y(0.3), Vec3::ONE).unwrap();
    };
    place(&mut w, 40, Vec3::new(-0.3, 0.2, 0.7));
    check("a model the scene has not got", &mut live, &mut w);
    let key = (FILE.to_string(), None);
    let mesh = *live.sc.tables.retained.model_mesh.get(&key).expect("the model's mesh");
    assert_eq!((live.sc.tables.materials.len(), live.sc.meshes.len(), live.g.pages_state().0.len()), (materials + 2, meshes + 1, 1), "two materials, a mesh and a picture more");
    assert_ne!(live.sc.up.kernel.features & gpu::F_TEX, 0, "the kernel's variant that samples textures");
    assert_eq!(live.sc.meshes[mesh as usize].sections(&live.sc.sections).len(), 2, "a section a material of the file");
    // Another of it: an instance of that mesh; nothing else is made.
    place(&mut w, 41, Vec3::new(0.3, -0.5, 0.9));
    check("another of the model", &mut live, &mut w);
    assert_eq!((live.sc.tables.materials.len(), live.sc.meshes.len(), live.sc.edit.users.get(&mesh)), (materials + 2, meshes + 1, Some(&2)));
    // Both gone: the mesh is given back.
    w.remove(40);
    w.remove(41);
    check("the models removed", &mut live, &mut w);
    assert!(!live.sc.tables.retained.model_mesh.contains_key(&key) && !live.sc.tables.retained.mesh_rows.contains_key(&mesh), "the mesh is no model's any more");
    assert_eq!(live.sc.tables.retained.free_materials.len(), 2, "its two materials retired");
    assert!(live.g.texture_slots().is_empty(), "its picture freed: no material names it");
    // It comes again: its mesh made again (in the slot the other left), its materials in the entries they left, its
    // picture in its slot.
    place(&mut w, 42, Vec3::new(0.2, 0.1, 0.8));
    check("the model again", &mut live, &mut w);
    assert_eq!((live.sc.tables.materials.len(), live.sc.meshes.len(), live.g.pages_state().0.len()), (materials + 2, meshes + 1, 1), "nothing made twice");
    // Another model the scene has not got, one of whose materials only emits (tests/render/data/panel.glb): its
    // emitters light the scene as a build's (the lamp away: the panel is what lights it).
    w.set_visible(12, false).unwrap();
    w.set_object(43, "panel43".into(), None, Kind::Model { uri: "tests/render/data/panel.glb".into(), nodes: None, animation: None, functions: vec![] }, true, false).unwrap();
    w.set_transform(43, Vec3::new(-0.5, -0.4, 0.6), glam::Quat::from_rotation_y(0.4), Vec3::splat(0.05)).unwrap();
    check("a model that emits", &mut live, &mut w);
    list_is_its_triangles("a model that emits", &live);
}

/// Places that come and go (EarthRT's GLB places: a model of a file comes, the next replaces it): with each file's
/// last model gone its materials are retired and its pictures freed (`retire_models`), so twelve files one after
/// another take the same material entries, the same texture slot and the same room in the pages, which do not grow.
/// The files are copies of tests/render/data/textured-quads.glb under other names (a picture's key is its file's).
/// After them the view draws what a build of the world draws.
#[test]
fn models_that_come_and_go_do_not_grow_the_pages() {
    let presets = crate::default_presets_dir();
    let open_at_root = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new(".."), &presets, 96, 54));
    let dir = Path::new("../out/test-places");
    std::fs::create_dir_all(dir).unwrap();
    let files: Vec<String> = (0..12)
        .map(|i| {
            let uri = format!("out/test-places/quads-{i}.glb");
            std::fs::copy("../tests/render/data/textured-quads.glb", Path::new("..").join(&uri)).unwrap();
            uri
        })
        .collect();
    let mut w = world();
    let mut live = match open_at_root(&w) {
        Ok(c) if c.g.hwrt => c,
        Ok(_) => return eprintln!("skipped: no hardware RT"),
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let base = live.sc.tables.materials.len();
    let mut first = None;
    for (i, uri) in files.iter().enumerate() {
        if i > 0 {
            w.remove(100 + i as u32 - 1);
        }
        w.set_object(100 + i as u32, format!("place{i}"), None, Kind::Model { uri: uri.clone(), nodes: None, animation: None, functions: vec![] }, true, false).unwrap();
        w.set_transform(100 + i as u32, Vec3::new(-0.3, 0.2, 0.7), glam::Quat::from_rotation_y(0.3), Vec3::ONE).unwrap();
        assert!(!live.commit(&mut w).unwrap(), "place {i}: in place ({:?})", live.fallback);
        let (keys, side, layers, _) = live.g.pages_state();
        let now = (live.sc.tables.materials.len(), live.g.texture_slots(), keys.len(), side, layers);
        assert!(keys.iter().any(|k| k.0.contains(&format!("quads-{i}.glb"))), "place {i}: its picture is in the pages: {keys:?}");
        match &first {
            None => first = Some(now),
            Some(f) => assert_eq!(&now, f, "place {i}: the materials, the slots and the pages as the first place left them"),
        }
    }
    assert_eq!(first.unwrap().0, base + 2, "two material entries in all");
    let mut fresh = open_at_root(&w).unwrap();
    forget(&mut live);
    let (a, b) = (picture(&mut live, 48), picture(&mut fresh, 48));
    assert!(apart(&a, &b) < 0.5, "the picture is {:.2} steps from a build's", apart(&a, &b));
    // The last one gone: nothing names a texture.
    w.remove(100 + files.len() as u32 - 1);
    assert!(!live.commit(&mut w).unwrap());
    assert!(live.g.texture_slots().is_empty() && live.sc.tables.retained.asset_materials.is_empty());
}

/// A kernel variant the device has not is made on another thread while the frames go on: the frame after the edit
/// that brings a feature (a material that is glass) runs the kernel the view had, and the view takes the scene's
/// once it is made. In lockstep a frame is its world's alone: it makes its kernel itself.
#[test]
fn a_new_kernel_variant_is_made_while_the_frames_go_on() {
    let presets = crate::default_presets_dir();
    let mat = |extra: serde_json::Value| -> crate::desc::Material {
        let mut m = serde_json::json!({ "name": "m", "color": [0.5, 0.5, 0.5], "opacity": 1, "metalness": 0, "roughness": 0.2, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true });
        m.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::from_value(m).unwrap()
    };
    let mut w = world();
    let mut live = match gpu::Gpu::new().and_then(|g| LiveCore::new(g, &w, Path::new("."), &presets, 96, 54)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    live.render(1, |_, _| {});
    let key = |k: &gpu::Kernel| (k.features, k.hash);
    let had = key(live.kernel.as_ref().expect("the view's kernel"));
    assert_eq!((had, had.0 & (gpu::F_GLASS | gpu::F_COAT)), (key(&live.sc.up.kernel), 0), "the scene's kernel, without glass or a clear coat");
    w.set_material(7, mat(serde_json::json!({ "transmission": 1 })));
    assert!(!live.commit(&mut w).unwrap(), "a new material: in place ({:?})", live.fallback);
    let wanted = key(&live.sc.up.kernel);
    assert_ne!(wanted.0 & gpu::F_GLASS, 0, "the scene's kernel has glass now");
    live.render(1, |_, _| {});
    assert_eq!(key(live.kernel.as_ref().unwrap()), had, "the frame after the edit ran the kernel the view had");
    let t = Instant::now();
    while key(live.kernel.as_ref().unwrap()) != wanted {
        assert!(t.elapsed().as_secs() < 120, "the scene's kernel was never taken");
        live.render(1, |_, _| {});
    }
    // In lockstep the next frame runs the scene's kernel, whatever it has to make for it.
    live.fixed_dt = Some(1.0 / 60.0);
    w.set_material(8, mat(serde_json::json!({ "clearcoat": 1 })));
    assert!(!live.commit(&mut w).unwrap(), "another new material: in place ({:?})", live.fallback);
    assert_ne!(live.sc.up.kernel.features & gpu::F_COAT, 0);
    live.render(1, |_, _| {});
    assert_eq!(key(live.kernel.as_ref().unwrap()), key(&live.sc.up.kernel), "in lockstep the frame ran the scene's kernel");
}

/// Material functions come and change in place, in a scene that had none: a function and a new material of it on an
/// instance (the kernel's code, `F_FUNC`, and the placement of a function's inputs by an instance, `F_IFUNC`), the
/// function's code changed, a second function whose name sorts before the first (a build numbers them by name, the
/// view in the order they came), a material that drops its function. After each: no rebuild, the kernel's features
/// are a build's, and the picture is that build's.
#[test]
fn material_functions_come_and_change_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let mat = |function: Option<&str>| -> crate::desc::Material {
        let shader = function.map(|id| serde_json::json!({ "id": id, "params": [], "textures": [] }));
        serde_json::from_value(serde_json::json!({ "name": "m", "color": [0.8, 0.8, 0.8], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true, "shader": shader })).unwrap()
    };
    let function = |name: &str, rgb: &str| format!("fn mf_{name}(i: MatIn, m: Material, base: MatOut) -> MatOut {{\n    var o = base;\n    o.base = vec3<f32>({rgb});\n    return o;\n}}\n");
    let mut w = world();
    w.set_material(6, mat(None));
    w.set_object(11, "panel".into(), None, Kind::Mesh { geometry: 3, material: 6, own_blas: true, materials: vec![] }, true, false).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    assert_eq!(live.sc.up.kernel.features & (gpu::F_FUNC | gpu::F_IFUNC), 0, "a scene without a function");
    let mut last = picture(&mut live, 24);
    let mut check = |what: &str, live: &mut LiveCore, w: &mut World| {
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        let mut fresh = open(w).unwrap();
        // (An instance of a function's material: under hardware traversal and with units. A view keeps the feature
        // once it has it.)
        let unkept = !(gpu::F_IFUNC | gpu::F_FUNC);
        assert_eq!(live.sc.up.kernel.features & unkept, fresh.sc.up.kernel.features & unkept, "{what}: the kernel's features");
        assert_eq!(fresh.sc.up.kernel.features & !live.sc.up.kernel.features, 0, "{what}: the view's kernel has what a build's has");
        forget(live);
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last, &b) > 0.5, "{what}: the picture is {:.2} steps from the one before", apart(&last, &b));
        last = b;
    };
    // A function, and a new material of it on the wall.
    w.set_shader("zz_red", function("zz_red", "0.9, 0.05, 0.05"), String::new());
    w.set_material(7, mat(Some("zz_red")));
    w.set_object(10, "wall".into(), None, Kind::Mesh { geometry: 2, material: 7, own_blas: true, materials: vec![] }, true, false).unwrap();
    check("a function and a material of it", &mut live, &mut w);
    assert_ne!(live.sc.up.kernel.features & gpu::F_FUNC, 0, "the kernel has functions");
    let first = live.sc.up.kernel.hash;
    // The same function again: nothing. Other code: another kernel.
    w.set_shader("zz_red", function("zz_red", "0.9, 0.05, 0.05"), String::new());
    assert!(!w.changes.any(), "a function set again as it is changes nothing");
    w.set_shader("zz_red", function("zz_red", "0.05, 0.05, 0.9"), String::new());
    check("the function's code changed", &mut live, &mut w);
    assert_ne!(live.sc.up.kernel.hash, first, "another module");
    // A second function, before the first by name: the panel's material given it.
    w.set_shader("aa_green", function("aa_green", "0.05, 0.9, 0.05"), String::new());
    w.set_material(6, mat(Some("aa_green")));
    check("a second function, on a material the scene had", &mut live, &mut w);
    assert_eq!((live.sc.tables.retained.shaders.get("zz_red"), live.sc.tables.retained.shaders.get("aa_green")), (Some(&0), Some(&1)), "numbered in the order they came");
    // A material that drops its function.
    w.set_material(7, mat(None));
    check("a material without its function", &mut live, &mut w);
}

/// Lights come, change and go in place: a point light with a shadow, a spot light without, the point light without
/// its shadow (another class: the table is sorted again), a rect light without a card, the point light removed, the
/// directional light removed, every light removed; a group that comes and goes draws nothing. After each: no
/// rebuild, the view's state (the light table, the kernel's counts of it) is a build's of the edited world, and so
/// is the picture.
#[test]
fn lights_come_and_go_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let light = |v: serde_json::Value| -> crate::desc::Light { serde_json::from_value(v).unwrap() };
    let point = |shadow: bool| light(serde_json::json!({ "type": "point", "color": [1.0, 0.6, 0.2], "castShadow": shadow, "intensity": 400.0, "radius": 0.02, "range": 0.0 }));
    let mut w = world();
    // (The lamp away: the lights light the scene.)
    w.set_visible(12, false).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let last = std::cell::RefCell::new(picture(&mut live, 24));
    let check = |what: &str, live: &mut LiveCore, w: &mut World, lights: usize| {
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert_eq!((live.sc.tables.lights.len(), live.sc.base.counts[0]), (lights, lights as u32), "{what}: the table's lights and the kernel's count of them");
        let mut fresh = open(w).unwrap();
        forget(live);
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        same_state(what, live, &fresh);
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last.borrow(), &b) > 0.1, "{what}: the picture is {:.2} steps from the one before", apart(&last.borrow(), &b));
        *last.borrow_mut() = b;
    };
    w.set_object(40, "point".into(), None, Kind::Light(point(true)), true, false).unwrap();
    w.set_transform(40, Vec3::new(-0.5, 0.3, 0.8), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    check("a point light", &mut live, &mut w, 2);
    w.set_object(41, "spot".into(), None, Kind::Light(light(serde_json::json!({ "type": "spot", "color": [0.2, 0.5, 1.0], "castShadow": false, "intensity": 900.0, "radius": 0.02, "range": 0.0, "angle": 0.5, "penumbra": 0.3 }))), true, false).unwrap();
    w.set_transform(41, Vec3::new(0.5, -0.2, 1.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    check("a spot light without a shadow", &mut live, &mut w, 3);
    w.set_light(40, point(false)).unwrap();
    assert!(!w.changes.structural, "a light of another class: its entry's change");
    check("the point light without its shadow", &mut live, &mut w, 3);
    w.set_object(42, "rect".into(), None, Kind::Light(light(serde_json::json!({ "type": "rect", "color": [1.0, 1.0, 1.0], "castShadow": true, "intensity": 3000.0, "width": 0.4, "height": 0.4, "visible": false }))), true, false).unwrap();
    w.set_transform(42, Vec3::new(0.0, 0.7, 1.2), glam::Quat::from_rotation_x(-0.8), Vec3::ONE).unwrap();
    check("a rect light without a card", &mut live, &mut w, 4);
    // A group that comes and goes: nothing to do.
    w.set_object(50, "group".into(), None, Kind::Group, true, false).unwrap();
    assert!(!w.changes.structural && !live.commit(&mut w).unwrap(), "a new group: nothing rebuilt");
    w.remove(50);
    assert!(!w.changes.structural && !live.commit(&mut w).unwrap(), "the group removed: nothing rebuilt");
    w.remove(40);
    check("the point light removed", &mut live, &mut w, 3);
    w.remove(20);
    check("the directional light removed", &mut live, &mut w, 2);
    w.remove(41);
    w.remove(42);
    check("every light removed", &mut live, &mut w, 0);
    // One again, in a scene without a light.
    w.set_object(43, "point".into(), None, Kind::Light(point(true)), true, false).unwrap();
    w.set_transform(43, Vec3::new(0.3, 0.3, 0.9), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    check("a light in a scene without one", &mut live, &mut w, 1);
    // As many shadow-casting local lights as the kernel resamples (the light tiles): they come with a rebuild; one
    // more and one fewer among them are in place again.
    for k in 0..gpu::RIS_EXACT as u32 {
        w.set_object(60 + k, format!("p{k}"), None, Kind::Light(point(true)), true, false).unwrap();
        w.set_transform(60 + k, Vec3::new(-0.8 + 0.2 * k as f32, -0.6, 0.7), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    }
    if gpu::light_tiles_on() {
        assert!(live.commit(&mut w).unwrap() && live.sc.up.kernel.features & gpu::F_LISTS != 0, "the light tiles come with a rebuild ({:?})", live.fallback);
        *last.borrow_mut() = picture(&mut live, 24);
        w.set_object(70, "more".into(), None, Kind::Light(point(true)), true, false).unwrap();
        w.set_transform(70, Vec3::new(0.0, 0.7, 0.8), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        check("a light among those resampled", &mut live, &mut w, gpu::RIS_EXACT + 2);
        w.remove(62);
        check("one of them removed", &mut live, &mut w, gpu::RIS_EXACT + 1);
    }
}

/// A translucent particle's material given another function, in place: the translucency pass has the functions of
/// its particles' materials alone, so the kernel is made again with the one the material has now. First a function
/// the scene had (an opaque material's: no function's code changes), then one that comes with the edit. After
/// each: no rebuild, and the picture is a build's of the edited world.
#[test]
fn a_translucent_particles_material_takes_another_function_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let glow = |function: &str| -> crate::desc::Material {
        serde_json::from_value(serde_json::json!({ "name": "glow", "color": [0.5, 0.5, 0.5], "opacity": 0.9, "transparent": true, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true,
            "shader": { "id": function, "params": [], "textures": [] } })).unwrap()
    };
    let function = |name: &str, rgb: &str| format!("fn mf_{name}(i: MatIn, m: Material, base: MatOut) -> MatOut {{\n    var o = base;\n    o.base = vec3<f32>({rgb});\n    o.emissive = vec3<f32>({rgb}) * 40.0;\n    return o;\n}}\n");
    let mut w = wall_world(3.0, serde_json::json!({ "name": "m", "color": [0.5, 0.5, 0.5], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true, "shader": { "id": "fb", "params": [], "textures": [] } }));
    let sun = serde_json::from_value(serde_json::json!({ "type": "directional", "color": [1.0, 1.0, 1.0], "castShadow": true, "intensity": 1.0, "angularDiameter": 0.5 })).unwrap();
    w.set_object(20, "sun".into(), None, Kind::Light(sun), true, false).unwrap();
    w.set_shader("fa", function("fa", "0.9, 0.05, 0.05"), String::new());
    w.set_shader("fb", function("fb", "0.05, 0.9, 0.05"), String::new());
    // (A small mesh of the opaque material with `fb`, out of the particle's way: the scene has both functions.)
    w.set_object(11, "tile".into(), None, Kind::Mesh { geometry: 1, material: 3, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(11, Vec3::new(-0.8, -0.8, 0.2), glam::Quat::IDENTITY, Vec3::splat(0.1)).unwrap();
    w.set_material(5, glow("fa"));
    w.set_particle_fn("card", "fn pf_card(i: PIn, p: array<vec4<f32>, 8>) -> POut { return POut(vec3<f32>(0.0, 0.0, 0.5), vec3<f32>(0.5, 0.0, 0.0), vec3<f32>(0.0, 0.5, 0.0), true, vec4<f32>(0.0)); }".into(), String::new());
    w.set_object(30, "card".into(), None, Kind::Particles { count: 1, emitter: "card".into(), params: vec![], material: 5, emitter_area: 0.0 }, true, false).unwrap();
    let mut live = match open(&w) {
        Ok(c) if c.g.hwrt => c,
        Ok(_) => return eprintln!("skipped: no hardware RT"),
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    assert!(live.sc.up.translucent.is_some(), "the particle is the translucency pass's");
    let mut last = picture(&mut live, 24);
    let mut check = |what: &str, live: &mut LiveCore, w: &mut World| {
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        let mut fresh = open(w).unwrap();
        forget(live);
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last, &b) > 0.5, "{what}: the picture is {:.2} steps from the one before", apart(&last, &b));
        last = b;
    };
    let before = live.sc.up.kernel.hash;
    w.set_material(5, glow("fb"));
    assert!(!w.changes.functions && !w.changes.structural, "a material given a function the scene has: the material's change alone");
    check("a function the scene had", &mut live, &mut w);
    assert_ne!(live.sc.up.kernel.hash, before, "another kernel: the translucency pass's functions are others");
    w.set_shader("fc", function("fc", "0.05, 0.05, 0.9"), String::new());
    w.set_material(5, glow("fc"));
    check("a function that comes with the edit", &mut live, &mut w);
}

/// Volumes come, change and go in place, in a scene that had none: a box of haze (a volume function the scene had
/// not, the scene's first medium), a homogeneous glowing sphere whose function's name sorts before the first's (a
/// build numbers them by name, the view in the order they came), a third (the table grows), the first set again
/// with other parameters, moved where it stood still, the second hidden (the first set again beside it) and shown, each removed. After each: no
/// rebuild, the kernel's count of media and its features are a build's of the edited world, the media are that
/// build's nodes, and so is the picture.
#[test]
fn volumes_come_and_go_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let function = |name: &str, body: &str| format!("fn vf_{name}(i: VIn, p: array<vec4<f32>, 8>) -> VOut {{\n    var o = VOut(0.0, vec3<f32>(1.0), vec3<f32>(0.0));\n    {body}\n    return o;\n}}\n");
    let volume = |function: &str, shape: u32, majorant: f32, homogeneous: bool, params: Vec<f32>| Kind::Volume { function: function.into(), params, shape, majorant, g: 0.0, homogeneous, animated: false, grid: None };
    let mut w = world();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    assert_eq!((live.sc.up.kernel.features & gpu::F_MEDIA, live.sc.base.time[3]), (0, 0.0), "a scene without a medium");
    let last = std::cell::RefCell::new(picture(&mut live, 24));
    let check = |what: &str, live: &mut LiveCore, w: &mut World, nodes: &[u32]| {
        live.lit_changed = 0;
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert!(live.live_lighting(), "{what}: the lighting changed, as after a rebuild (the histories are held short)");
        let mut fresh = open(w).unwrap();
        assert_eq!((&live.sc.up.media_nodes[..], live.sc.base.time[3]), (nodes, nodes.len() as f32), "{what}: the media and the kernel's count of them");
        assert_eq!((&fresh.sc.up.media_nodes[..], fresh.sc.base.time[3]), (nodes, nodes.len() as f32), "{what}: a build's");
        assert_eq!(*live.sc.up.media_hidden.borrow(), *fresh.sc.up.media_hidden.borrow(), "{what}: which are hidden");
        let media = gpu::F_MEDIA | gpu::F_HMEDIA | gpu::F_GRID;
        assert_eq!(live.sc.up.kernel.features & media, fresh.sc.up.kernel.features & media, "{what}: the kernel's media features");
        forget(live);
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last.borrow(), &b) > 0.1, "{what}: the picture is {:.2} steps from the one before", apart(&last.borrow(), &b));
        *last.borrow_mut() = b;
    };
    // The scene's first medium, of a function it had not.
    w.set_volume_fn("haze", function("haze", "o.extinction = p[0].x; o.albedo = vec3<f32>(0.9, 0.6, 0.3);"), String::new());
    w.set_object(40, "haze".into(), None, volume("haze", 0, 4.0, false, vec![2.5]), true, false).unwrap();
    w.set_transform(40, Vec3::new(-0.3, 0.0, 1.2), glam::Quat::IDENTITY, Vec3::splat(0.9)).unwrap();
    check("the scene's first volume", &mut live, &mut w, &[40]);
    assert_ne!(live.sc.up.kernel.features & gpu::F_MEDIA, 0);
    // A homogeneous sphere that glows; its function before the first by name.
    w.set_volume_fn("aglow", function("aglow", "o.extinction = 1.0; o.albedo = vec3<f32>(0.2); o.emission = vec3<f32>(0.2, 1.5, 3.0);"), String::new());
    w.set_object(41, "glow".into(), None, volume("aglow", 1, 1.0, true, vec![]), true, false).unwrap();
    w.set_transform(41, Vec3::new(0.6, -0.3, 1.0), glam::Quat::IDENTITY, Vec3::splat(0.7)).unwrap();
    check("a second volume, homogeneous", &mut live, &mut w, &[40, 41]);
    assert_ne!(live.sc.up.kernel.features & gpu::F_HMEDIA, 0);
    // A third: more than the table had room for (it is another buffer now, which the kernel reads).
    let room = live.sc.up.heap.cap(crate::heap::Table::Media);
    w.set_object(42, "more haze".into(), None, volume("haze", 0, 4.0, false, vec![3.0]), true, false).unwrap();
    w.set_transform(42, Vec3::new(0.0, 0.55, 1.6), glam::Quat::IDENTITY, Vec3::splat(0.5)).unwrap();
    check("a third volume", &mut live, &mut w, &[40, 41, 42]);
    assert!(live.sc.up.heap.cap(crate::heap::Table::Media) > room, "the table grew");
    w.remove(42);
    check("the third volume removed", &mut live, &mut w, &[40, 41]);
    // The first set again: thinner.
    w.set_object(40, "haze".into(), None, volume("haze", 0, 4.0, false, vec![0.6]), true, false).unwrap();
    assert!(!w.changes.structural, "a volume set again: the media table's");
    check("the first volume set again", &mut live, &mut w, &[40, 41]);
    // Moved, where it stood still.
    w.set_transform(40, Vec3::new(0.2, 0.4, 1.4), glam::Quat::from_rotation_y(0.5), Vec3::splat(0.9)).unwrap();
    assert!(!w.changes.structural && w.changes.promoted.is_empty(), "a still volume's move: the media table's");
    check("the first volume moved", &mut live, &mut w, &[40, 41]);
    // Hidden and shown: its entry keeps its place.
    w.set_visible(41, false).unwrap();
    check("the second volume hidden", &mut live, &mut w, &[40, 41]);
    // The first set again beside it: the table is made whole, the hidden one without its shape still.
    w.set_object(40, "haze".into(), None, volume("haze", 0, 4.0, false, vec![1.8]), true, false).unwrap();
    check("a volume set again beside a hidden one", &mut live, &mut w, &[40, 41]);
    w.set_visible(41, true).unwrap();
    check("the second volume shown", &mut live, &mut w, &[40, 41]);
    // The function's code changed.
    w.set_volume_fn("haze", function("haze", "o.extinction = p[0].x * 3.0; o.albedo = vec3<f32>(0.3, 0.6, 0.9);"), String::new());
    check("a volume function's code changed", &mut live, &mut w, &[40, 41]);
    // Each removed.
    w.remove(40);
    check("the first volume removed", &mut live, &mut w, &[41]);
    w.remove(41);
    check("every volume removed", &mut live, &mut w, &[]);
    assert_eq!(live.sc.up.kernel.features & (gpu::F_MEDIA | gpu::F_HMEDIA), 0, "no medium: the kernel without its media code");
}

/// Density grids come, change and go in place with the volumes that name them, in a scene that had none: a volume
/// of a grid the scene had not (the atlas made), a second grid of other cells (the atlas made again, both stacked),
/// the first with another size, new data; a grid with a program (the grids' pass made), its parameters (the same
/// grid still: nothing is made again), another grid beside it and the program's code changed (what it had simulated
/// stays), a program whose name comes first (the programs' numbers move), a simulated grid's volume moved (its
/// program runs in the box as it is now), a second and a third volume of one grid and the first of them removed
/// each time (the grid is the next one's, its program runs in that one's box), every one removed. After each: no rebuild; the
/// grids, the atlas, the media and the kernel's media features are a build's of the edited world, and so is the
/// picture.
#[test]
fn density_grids_come_and_change_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let volume = |grid: u32, density: f32| Kind::Volume { function: "smoke".into(), params: vec![density], shape: 0, majorant: 8.0, g: 0.0, homogeneous: false, animated: false, grid: Some(grid) };
    let place = |w: &mut World, id: u32, grid: u32, density: f32, at: Vec3, size: f32| {
        w.set_object(id, format!("smoke {id}"), None, volume(grid, density), true, false).unwrap();
        w.set_transform(id, at, glam::Quat::IDENTITY, Vec3::splat(size)).unwrap();
    };
    let mut w = world();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    assert_eq!(live.g.grids_state(&live.sc.up).0, vec![], "a scene without a grid");
    let last = std::cell::RefCell::new(picture(&mut live, 24));
    // (The commit alone: what the grids hold before a frame runs their programs.)
    let commit = |what: &str, live: &mut LiveCore, w: &mut World| {
        // (An edit of the scene, not a grid's new data alone, which is uploaded: the lighting changed, as after a
        // rebuild, and the histories are held short.)
        let edit = w.changes.any();
        live.lit_changed = 0;
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert_eq!(live.live_lighting(), edit, "{what}: whether the lighting changed");
    };
    let check = |what: &str, live: &mut LiveCore, w: &mut World, nodes: &[u32]| {
        commit(what, live, w);
        let mut fresh = open(w).unwrap();
        assert_eq!(live.g.grids_state(&live.sc.up), fresh.g.grids_state(&fresh.sc.up), "{what}: the grids and their atlas");
        assert_eq!((&live.sc.up.media_nodes[..], live.sc.base.time[3]), (nodes, nodes.len() as f32), "{what}: the media and the kernel's count of them");
        assert_eq!(&fresh.sc.up.media_nodes[..], nodes, "{what}: a build's");
        let media = gpu::F_MEDIA | gpu::F_HMEDIA | gpu::F_GRID;
        assert_eq!(live.sc.up.kernel.features & media, fresh.sc.up.kernel.features & media, "{what}: the kernel's media features");
        assert_eq!(gpu::Gpu::has_grid_sim(&live.sc.up), gpu::Gpu::has_grid_sim(&fresh.sc.up), "{what}: whether the grids' pass runs");
        // (The programs run to where they stay in both, then the pictures: a build's grids start from their data.)
        for c in [&mut *live, &mut fresh] {
            picture(c, 48);
            forget(c);
        }
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last.borrow(), &b) > 0.1, "{what}: the picture is {:.2} steps from the one before", apart(&last.borrow(), &b));
        *last.borrow_mut() = b;
    };
    let program = |name: &str, body: &str| format!("fn gp_{name}(s_in: Cell, i: CIn, p: array<vec4<f32>, 8>) -> Cell {{\n    var s = s_in;\n    {body}\n    return s;\n}}\n");
    let cells = |dims: [u32; 3], f: &dyn Fn([u32; 3]) -> f32| -> Vec<f32> { (0..dims[2]).flat_map(|z| (0..dims[1]).flat_map(move |y| (0..dims[0]).map(move |x| [x, y, z]))).map(f).collect() };
    // The scene's first grid: dense in its left half.
    w.set_volume_fn("smoke", "fn vf_smoke(i: VIn, p: array<vec4<f32>, 8>) -> VOut {\n    var o = VOut(0.0, vec3<f32>(0.9, 0.6, 0.3), vec3<f32>(0.0));\n    o.extinction = p[0].x * vgrid(i, i.lp).x;\n    return o;\n}\n".into(), String::new());
    w.set_grid(1, [4, 4, 4], 1, Some(&cells([4, 4, 4], &|c| (c[0] < 2) as u32 as f32)), None).unwrap();
    place(&mut w, 40, 1, 4.0, Vec3::new(-0.5, 0.0, 1.2), 0.9);
    assert!(!w.changes.structural, "a new grid and its volume: the media table's");
    check("the scene's first grid", &mut live, &mut w, &[40]);
    assert_ne!(live.sc.up.kernel.features & gpu::F_GRID, 0);
    assert_eq!(live.g.grid_cell(&live.sc.up, 1, [1, 2, 3]), [1.0, 0.0, 0.0, 0.0], "its data");
    assert_eq!(live.g.grid_cell(&live.sc.up, 1, [2, 2, 3]), [0.0; 4]);
    // A second, of other cells: the atlas is wider now, the first below it.
    w.set_grid(2, [8, 2, 2], 1, Some(&[1.0; 32]), None).unwrap();
    place(&mut w, 41, 2, 3.0, Vec3::new(0.6, -0.3, 1.0), 0.7);
    check("a second grid", &mut live, &mut w, &[40, 41]);
    assert_eq!(live.g.grids_state(&live.sc.up).1, [8, 4, 6], "an atlas of both");
    assert_eq!(live.g.grid_cell(&live.sc.up, 1, [1, 2, 3]), [1.0, 0.0, 0.0, 0.0], "the first's data in the new atlas");
    // The first with another size: dense in its upper half.
    w.set_grid(1, [2, 6, 2], 1, Some(&cells([2, 6, 2], &|c| (c[1] >= 3) as u32 as f32)), None).unwrap();
    check("a grid of another size", &mut live, &mut w, &[40, 41]);
    // New data: uploaded, nothing made again.
    w.set_grid(2, [8, 2, 2], 1, Some(&[0.1; 32]), None).unwrap();
    assert!(!w.changes.media && w.grid_dirty.contains(&2));
    check("new data", &mut live, &mut w, &[40, 41]);
    // A grid with a program: it fills up to its first parameter.
    w.set_grid_program("fill", program("fill", "s.a.x = clamp(s.a.x + 0.05, p[0].y, p[0].x);"), String::new());
    w.set_grid(3, [4, 4, 4], 1, None, Some(("fill".into(), vec![1.0, 0.0]))).unwrap();
    place(&mut w, 42, 3, 3.0, Vec3::new(0.1, 0.5, 1.4), 0.6);
    check("a grid with a program", &mut live, &mut w, &[40, 41, 42]);
    assert!(gpu::Gpu::has_grid_sim(&live.sc.up));
    assert_eq!(live.g.grid_cell(&live.sc.up, 3, [1, 1, 1])[0], 1.0, "filled");
    // Its parameters: the same grid still.
    w.set_grid(3, [4, 4, 4], 1, None, Some(("fill".into(), vec![2.0, 0.0]))).unwrap();
    commit("a program's parameters", &mut live, &mut w);
    assert_eq!(live.g.grid_cell(&live.sc.up, 3, [1, 1, 1])[0], 1.0, "what it had simulated stays");
    check("a program's parameters", &mut live, &mut w, &[40, 41, 42]);
    assert_eq!(live.g.grid_cell(&live.sc.up, 3, [1, 1, 1])[0], 2.0, "filled to the new parameter");
    // Another grid beside it: all are made again, and what the program had simulated goes with its grid.
    w.set_grid(4, [2, 2, 2], 1, Some(&[1.0; 8]), None).unwrap();
    place(&mut w, 43, 4, 4.0, Vec3::new(-0.6, -0.5, 1.6), 0.5);
    commit("another grid beside a simulated one", &mut live, &mut w);
    assert_eq!(live.g.grid_cell(&live.sc.up, 3, [1, 1, 1])[0], 2.0, "what it had simulated is in the new atlas");
    check("another grid beside a simulated one", &mut live, &mut w, &[40, 41, 42, 43]);
    // The program's code: it empties now (down to its second parameter).
    w.set_grid_program("fill", program("fill", "s.a.x = clamp(s.a.x - 0.05, p[0].y, p[0].x);"), String::new());
    assert!(!w.changes.structural, "a grid program's code: the media table's");
    commit("a program's code", &mut live, &mut w);
    assert_eq!(live.g.grid_cell(&live.sc.up, 3, [1, 1, 1])[0], 2.0, "what it had simulated stays");
    check("a program's code", &mut live, &mut w, &[40, 41, 42, 43]);
    assert_eq!(live.g.grid_cell(&live.sc.up, 3, [1, 1, 1])[0], 0.0, "emptied");
    // A program whose name comes first (the others' numbers move), and the grid's floor raised: it is its own
    // program that runs on it still.
    w.set_grid_program("an_earlier", program("an_earlier", "s.a.x = 7.0;"), String::new());
    w.set_grid(3, [4, 4, 4], 1, None, Some(("fill".into(), vec![2.0, 1.5]))).unwrap();
    check("a program whose name comes first", &mut live, &mut w, &[40, 41, 42, 43]);
    assert_eq!(live.g.grid_cell(&live.sc.up, 3, [1, 1, 1])[0], 1.5, "its own program");
    // A program that reads the world (dense where x > 0.3 m), then its volume moved, where it stood still.
    let row = |live: &LiveCore| [0, 1, 2, 3].map(|x| live.g.grid_cell(&live.sc.up, 3, [x, 1, 1])[0]);
    w.set_grid_program("fill", program("fill", "s.a.x = select(p[0].y, p[0].x, i.p.x > 0.3);"), String::new());
    w.set_grid(3, [4, 4, 4], 1, None, Some(("fill".into(), vec![2.0, 0.0]))).unwrap();
    check("a program that reads the world", &mut live, &mut w, &[40, 41, 42, 43]);
    assert_eq!(row(&live), [0.0, 0.0, 0.0, 2.0], "the box's last quarter is past x = 0.3");
    w.set_transform(42, Vec3::new(0.6, 0.5, 1.4), glam::Quat::IDENTITY, Vec3::splat(0.6)).unwrap();
    assert!(!w.changes.structural && w.changes.promoted.is_empty(), "a still volume's move: the media table's");
    check("a simulated grid's volume moved", &mut live, &mut w, &[40, 41, 42, 43]);
    assert_eq!(row(&live), [2.0; 4], "its program runs in the box as it is now");
    // A second volume of the simulated grid, then the first of them removed: the grid is the other's now, and its
    // program runs in the other's box (half of it past x = 0.3).
    place(&mut w, 44, 3, 3.0, Vec3::new(0.3, -0.55, 1.8), 0.5);
    check("a second volume of one grid", &mut live, &mut w, &[40, 41, 42, 43, 44]);
    assert_eq!(row(&live), [2.0; 4], "the first's box still");
    w.remove(42);
    commit("the first volume of a grid removed", &mut live, &mut w);
    assert_eq!(row(&live), [2.0; 4], "what it had simulated stays");
    check("the first volume of a grid removed", &mut live, &mut w, &[40, 41, 43, 44]);
    assert_eq!(row(&live), [0.0, 0.0, 2.0, 2.0], "the other's box");
    // A third volume of it after the second, and the second removed: the grids lie as they did, and the grid is the
    // third's (its box is all past x = 0.3).
    place(&mut w, 45, 3, 3.0, Vec3::new(0.75, 0.0, 1.9), 0.4);
    check("a third volume of one grid", &mut live, &mut w, &[40, 41, 43, 44, 45]);
    assert_eq!(row(&live), [0.0, 0.0, 2.0, 2.0], "the second's box still");
    w.remove(44);
    check("a grid's volume removed, the grids lying as they did", &mut live, &mut w, &[40, 41, 43, 45]);
    assert_eq!(row(&live), [2.0; 4], "the third's box");
    // The simulated grid's last volume removed: no program runs.
    w.remove(45);
    check("the simulated grid's volume removed", &mut live, &mut w, &[40, 41, 43]);
    assert!(!gpu::Gpu::has_grid_sim(&live.sc.up));
    // Every one removed.
    for id in [40, 41, 43] {
        w.remove(id);
    }
    check("every volume removed", &mut live, &mut w, &[]);
    assert_eq!((live.g.grids_state(&live.sc.up).0, live.sc.up.kernel.features & (gpu::F_MEDIA | gpu::F_GRID)), (vec![], 0), "no grid: the kernel without its media code");
}

/// Models with material functions the scene's kernel has come in place (a streamed city's far tiles: each tile's
/// ground, buildings and windows a model with the city's functions): another of a model the scene has, and one of a
/// file it has not got, its materials made as a build makes them (its own copies, the function on those its prefix
/// names), and one with a function that comes in the same commit. Each time no rebuild, and the picture is a build's.
#[test]
fn models_with_functions_the_scene_has_come_in_place() {
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new(".."), &presets, 96, 54));
    let function = |name: &str, rgb: &str| format!("fn mf_{name}(i: MatIn, m: Material, base: MatOut) -> MatOut {{\n    var o = base;\n    o.base = vec3<f32>({rgb});\n    return o;\n}}\n");
    let tinted = |uri: &str, id: &str| Kind::Model {
        uri: uri.into(),
        nodes: None,
        animation: None,
        functions: vec![crate::desc::ModelFunction { prefix: String::new(), shader: crate::desc::ShaderRef { id: id.into(), params: vec![], textures: vec![] } }],
    };
    let mut w = world();
    w.set_shader("zz_red", function("zz_red", "0.9, 0.05, 0.05"), String::new());
    w.set_object(30, "first".into(), None, tinted("tests/render/data/panel.glb", "zz_red"), true, false).unwrap();
    w.set_transform(30, Vec3::new(-0.5, 0.3, 0.8), glam::Quat::IDENTITY, Vec3::splat(0.5)).unwrap();
    // (A mesh the scene says it edits: room for what is placed.)
    w.set_object(28, "own".into(), None, Kind::Mesh { geometry: 3, material: 1, own_blas: true, materials: vec![] }, true, false).unwrap();
    w.set_transform(28, Vec3::new(0.9, -0.1, 0.4), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    let mut last = picture(&mut live, 24);
    let mut check = |what: &str, live: &mut LiveCore, w: &mut World| {
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        let mut fresh = open(w).unwrap();
        forget(live);
        let (a, b) = (picture(live, 48), picture(&mut fresh, 48));
        assert!(apart(&a, &b) < 0.5, "{what}: the picture is {:.2} steps from a build's", apart(&a, &b));
        assert!(apart(&last, &b) > 0.5, "{what}: the picture is {:.2} steps from the one before", apart(&last, &b));
        last = b;
    };
    w.set_object(31, "again".into(), None, tinted("tests/render/data/panel.glb", "zz_red"), true, false).unwrap();
    w.set_transform(31, Vec3::new(0.5, -0.3, 0.9), glam::Quat::from_rotation_y(0.3), Vec3::splat(0.5)).unwrap();
    check("another of the model with its function", &mut live, &mut w);
    w.set_object(32, "other file".into(), None, tinted("tests/render/data/quad.glb", "zz_red"), true, false).unwrap();
    w.set_transform(32, Vec3::new(0.3, -0.3, 1.0), glam::Quat::IDENTITY, Vec3::splat(1.2)).unwrap();
    check("a file the scene has not got, with the function", &mut live, &mut w);
    // (a function that comes with the model: the kernel has it by the time the model's materials are made)
    w.set_shader("aa_green", function("aa_green", "0.05, 0.9, 0.05"), String::new());
    w.set_object(33, "new function".into(), None, tinted("tests/render/data/panel.glb", "aa_green"), true, false).unwrap();
    w.set_transform(33, Vec3::new(-0.2, -0.5, 1.1), glam::Quat::IDENTITY, Vec3::splat(0.5)).unwrap();
    check("a model with a function that came in the same commit", &mut live, &mut w);
}

/// A live frame's first pass leaves each pixel's camera hit and its paths start from it. On a ball of 80,000
/// triangles (a triangle's index past 16 bits) the distance the first pass wrote is to the point the normal the
/// paths wrote names, the instance is the ball's, and the samples hold the same distance; a pixel of sky holds a miss.
#[test]
fn the_first_pass_leaves_the_camera_hits() {
    let (mut w, r, n, at, eye) = (world(), 0.5f32, 200u32, Vec3::new(0.3, -0.2, 2.5), Vec3::new(0.0, 0.0, 5.0));
    let mut g = Geometry { positions: vec![], normals: vec![], uvs: vec![], indices: vec![], groups: vec![], colors: vec![] };
    // (Open at the poles: no triangle without area.)
    for (j, i) in (0..=n).flat_map(|j| (0..=n).map(move |i| (j, i))) {
        let (th, ph) = (0.05 + (std::f32::consts::PI - 0.1) * j as f32 / n as f32, std::f32::consts::TAU * i as f32 / n as f32);
        let d = Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
        g.positions.extend((d * r).to_array());
        g.normals.extend(d.to_array());
        g.uvs.extend([0.0, 0.0]);
    }
    for a in (0..n).flat_map(|j| (0..n).map(move |i| j * (n + 1) + i)) {
        g.indices.extend([a, a + 1, a + n + 1, a + 1, a + n + 2, a + n + 1]);
    }
    w.set_geometry(30, g).unwrap();
    w.set_object(30, "ball".into(), None, Kind::Mesh { geometry: 30, material: 1, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(30, at, glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let presets = crate::default_presets_dir();
    let mut live = match gpu::Gpu::new().and_then(|g| LiveCore::new(g, &w, Path::new("."), &presets, 96, 54)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    live.render(1, |_, _| {});
    let (iw, ih) = live.internal_size();
    let pixels = (iw * ih) as u64;
    let ball = live.sc.tables.retained.instance(30).expect("the ball is an instance").instance;
    let f = &live.targets.kernel.first;
    let hits: Vec<[f32; 8]> = read_back(&live, &f.buffer, f.offset, pixels * 32);
    let samples: Vec<[f32; 20]> = read_back(&live, &live.targets.accum, 0, pixels * gpu::SAMPLE_BYTES);
    // (pathtrace.wgsl `first_store`: t, u, v, then the triangle, the instance and the part as 16-bit halves.)
    let (tri, inst) = (|h: &[f32; 8]| h[3] as u32 | (h[4] as u32) << 16, |h: &[f32; 8]| h[5] as u32 | (h[6] as u32) << 16);
    let on: Vec<usize> = (0..pixels as usize).filter(|&k| inst(&hits[k]) == ball && tri(&hits[k]) != u32::MAX).collect();
    assert!(on.len() > 200 && on.iter().any(|&k| tri(&hits[k]) >= 1 << 16), "{} pixels on the ball, the last triangle {:?}", on.len(), on.iter().map(|&k| tri(&hits[k])).max());
    for &k in &on {
        let (t, normal) = (hits[k][0], Vec3::new(samples[k][8], samples[k][9], samples[k][10]));
        let to = (at + normal * r - eye).length();
        assert!((to - t).abs() < 2e-3 && hits[k][1] >= 0.0 && hits[k][2] >= 0.0 && hits[k][1] + hits[k][2] <= 1.0 + 1e-5, "pixel {k}: hit {:?}, its normal {normal} names a point {to} away", hits[k]);
        assert_eq!(samples[k][3].to_bits(), t.to_bits(), "pixel {k}: the samples' distance is the hit's");
    }
    // (No sky in this world: a ray past everything misses.)
    let missed = hits.iter().filter(|h| tri(h) == u32::MAX).count();
    assert!(missed > 200 && hits.iter().filter(|h| tri(h) == u32::MAX).all(|h| inst(h) == u32::MAX), "{missed} pixels of nothing, each a miss whole");
}

/// A pixel on a mirror has the surface the mirror shows. A mirror at 45 degrees before the camera shows a wall to the
/// side: on the mirror's pixels the distance is the whole way to the wall (the camera hit's own stays in its record),
/// the normal is the wall's as the pixel sees it, the albedo the wall's under the mirror's tint, the light the
/// mirror's tint times a white mirror's, and the mirror's own glow is light seen directly. A lamp just before the
/// wall lights what the mirror shows (the path starts where the wall is). A chain leaves the surface it shows a
/// bounce: with one bounce a path no mirror is followed. The wall moved along the view, its motion vectors go
/// sideways: the motion of what the pixel sees. A translucent particle before the mirror is drawn, one behind it is
/// not.
#[test]
fn a_pixel_on_a_mirror_has_the_surface_the_mirror_shows() {
    // (A faint glow: the card below is told by the centre's colour.)
    let (tint, shade, glow) = ([1.0f32, 0.8, 0.6], [0.2f32, 0.6, 0.4], 0.05f32);
    // (The wall a little off the square: its normal as the mirror shows it has every column of the chain's transform.)
    let turned = glam::Quat::from_rotation_y(-110f32.to_radians());
    let scene = |mirror: [f32; 3], card: Option<f32>, bulb: bool| -> World {
        let mut w = world();
        let mat = |color: [f32; 3], metalness: f32, roughness: f32, emissive: f32| serde_json::from_value(serde_json::json!({ "name": "m", "color": color, "opacity": 1, "metalness": metalness, "roughness": roughness, "emissive": [1, 1, 1], "emissiveIntensity": emissive, "doubleSided": true })).unwrap();
        w.set_material(40, mat(mirror, 1.0, 0.0, glow));
        w.set_material(41, mat(shade, 0.0, 1.0, 0.0));
        let quad = |s: f32| Geometry { positions: vec![-s, -s, 0.0, s, -s, 0.0, s, s, 0.0, -s, s, 0.0], normals: [0.0, 0.0, 1.0].repeat(4), uvs: vec![0.0; 8], indices: vec![0, 1, 2, 0, 2, 3], groups: vec![], colors: vec![] };
        w.set_geometry(40, quad(0.5)).unwrap();
        w.set_geometry(41, quad(2.0)).unwrap();
        let mesh = |geometry, material| Kind::Mesh { geometry, material, own_blas: false, materials: vec![] };
        w.set_object(40, "mirror".into(), None, mesh(40, 40), true, false).unwrap();
        w.set_transform(40, Vec3::new(0.0, 0.0, 2.0), glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_4), Vec3::ONE).unwrap();
        // (Movable: what moves has motion vectors.)
        w.set_object(41, "side wall".into(), None, mesh(41, 41), true, true).unwrap();
        w.set_transform(41, Vec3::new(4.0, 0.0, 2.0), turned, Vec3::ONE).unwrap();
        if let Some(z) = card {
            // A translucent card that glows, on the view's axis at this z.
            w.set_shader("glow", "fn mf_glow(i: MatIn, m: Material, base: MatOut) -> MatOut {\n    var o = base;\n    o.base = vec3<f32>(0.9, 0.05, 0.05);\n    o.emissive = vec3<f32>(0.9, 0.05, 0.05) * 40.0;\n    return o;\n}\n".into(), String::new());
            w.set_material(50, serde_json::from_value(serde_json::json!({ "name": "glow", "color": [0.5, 0.5, 0.5], "opacity": 0.9, "transparent": true, "metalness": 0, "roughness": 1, "emissive": [0, 0, 0], "emissiveIntensity": 0, "doubleSided": true, "shader": { "id": "glow", "params": [], "textures": [] } })).unwrap());
            w.set_particle_fn("card", format!("fn pf_card(i: PIn, p: array<vec4<f32>, 8>) -> POut {{ return POut(vec3<f32>(0.0, 0.0, {z:.2}), vec3<f32>(0.12, 0.0, 0.0), vec3<f32>(0.0, 0.12, 0.0), true, vec4<f32>(0.0)); }}"), String::new());
            w.set_object(60, "card".into(), None, Kind::Particles { count: 1, emitter: "card".into(), params: vec![], material: 50, emitter_area: 0.0 }, true, false).unwrap();
        }
        if bulb {
            // A point light 0.4 before the wall, where the mirror's centre shows it (and 3 from where a path that
            // started at the camera would think the wall is).
            let point = serde_json::from_value(serde_json::json!({ "type": "point", "color": [1.0, 1.0, 1.0], "castShadow": true, "intensity": 400.0, "radius": 0.02, "range": 0.0 })).unwrap();
            w.set_object(61, "bulb".into(), None, Kind::Light(point), true, false).unwrap();
            w.set_transform(61, Vec3::new(3.6, 0.0, 2.0), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
        }
        w
    };
    let presets = crate::default_presets_dir();
    let open = |w: &World| gpu::Gpu::new().and_then(|g| LiveCore::new(g, w, Path::new("."), &presets, 96, 54));
    let mut w = scene(tint, None, false);
    let mut live = match open(&w) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    w.take_changes();
    assert_ne!(live.sc.up.kernel.features & gpu::F_MIRROR, 0, "a scene with a mirror has the feature");
    live.fixed_dt = Some(1.0 / 60.0);
    live.render(1, |_, _| {});
    let (iw, ih) = live.internal_size();
    let pixels = (iw * ih) as u64;
    let read = |live: &LiveCore| -> (Vec<[f32; 8]>, Vec<[f32; 20]>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let (f, m, d) = (&live.targets.kernel.first, &live.targets.kernel.motion, &live.targets.kernel.direct);
        (read_back(live, &f.buffer, f.offset, pixels * 32), read_back(live, &live.targets.accum, 0, pixels * gpu::SAMPLE_BYTES), read_back(live, &m.buffer, m.offset, pixels * 16), read_back(live, &d.buffer, d.offset, pixels * 16))
    };
    let (hits, samples, _, direct) = read(&live);
    // (pathtrace.wgsl `first_store`: the chain rides above the part.)
    let chain = |h: &[f32; 8]| h[7] as u32 >> 16;
    let on: Vec<usize> = (0..pixels as usize).filter(|&k| chain(&hits[k]) > 0).collect();
    let centre = (ih / 2 * iw + iw / 2) as usize;
    assert!(on.len() > 100 && on.contains(&centre) && on.iter().all(|&k| chain(&hits[k]) == 1), "{} pixels on the mirror, each through one mirror", on.len());
    assert!((hits[centre][0] - 3.0).abs() < 0.1 && (samples[centre][3] - 7.0).abs() < 0.1, "the centre: the mirror {} away, the wall it shows {} (3 and 3 + 4)", hits[centre][0], samples[centre][3]);
    // (The wall's normal, towards -x turned 20 degrees, as the mirror shows it: x and z changed over, both turned.)
    let (facing, seen) = (Vec3::new(20f32.to_radians().sin(), 0.0, 20f32.to_radians().cos()), Vec3::new(shade[0] * tint[0], shade[1] * tint[1], shade[2] * tint[2]));
    for &k in &on {
        let (s, own) = (&samples[k], hits[k][0]);
        let (normal, albedo, emitted) = (Vec3::new(s[8], s[9], s[10]), Vec3::new(s[4], s[5], s[6]), Vec3::new(s[12], s[13], s[14]));
        assert!(s[3] > own + 2.0 && (normal - facing).length() < 0.02 && (albedo - seen).length() < 0.03, "pixel {k}: the mirror {own} away; shown {} away, normal {normal}, albedo {albedo}", s[3]);
        assert!((emitted - Vec3::splat(glow)).abs().max_element() < 1e-3, "pixel {k}: the mirror's own glow {glow} is seen directly: {emitted}");
    }
    assert!((0..pixels as usize).filter(|&k| chain(&hits[k]) == 0 && samples[k][3] > 0.0).all(|k| samples[k][3].to_bits() == hits[k][0].to_bits()), "off the mirror the distance is the camera hit's");
    // The light of those pixels (the diffuse signal and the sun's direct light) against a white mirror's: the tint
    // at most, and no less than twice the tint (the wall is partly lit by way of the mirror too).
    let light = |samples: &[[f32; 20]], direct: &[[f32; 4]], of: &[usize]| of.iter().fold(Vec3::ZERO, |sum, &k| sum + Vec3::new(samples[k][0] + direct[k][0], samples[k][1] + direct[k][1], samples[k][2] + direct[k][2]));
    let frame = |w: &World| -> Vec3 {
        let mut c = open(w).unwrap();
        c.fixed_dt = Some(1.0 / 60.0);
        c.render(1, |_, _| {});
        let (_, s, _, d) = read(&c);
        light(&s, &d, &on)
    };
    let (lit, plain) = (light(&samples, &direct, &on), frame(&scene([1.0; 3], None, false)));
    let (share, tint_v) = (lit / plain, Vec3::from(tint));
    assert!(plain.min_element() > 0.0 && (share - tint_v).max_element() < 0.03 && (tint_v * tint_v - share).max_element() < 0.03, "the mirror's pixels hold {lit}, a white mirror's {plain}: {share} of it, the tint {tint:?}");
    // A lamp just before the wall: what the mirror shows is lit by it as the wall is.
    let lamped = frame(&scene(tint, None, true));
    assert!(lamped.min_element() > 3.0 * lit.max_element(), "the mirror's pixels with a lamp before the wall hold {lamped}, without {lit}");
    // A chain is all but one of a path's bounces at most, so the surface it shows is lit: with one bounce a path no
    // mirror is followed, with two the mirror is and the wall it shows has light.
    let bounces = std::mem::replace(&mut live.bounces, 1);
    live.render(1, |_, _| {});
    assert!(read(&live).0.iter().all(|h| chain(h) == 0), "with one bounce a path, no mirror is followed");
    live.bounces = 2;
    live.render(1, |_, _| {});
    // (This frame's pixels: another jitter.)
    let (h2, s2, _, d2) = read(&live);
    let mirror: Vec<usize> = (0..pixels as usize).filter(|&k| chain(&h2[k]) > 0).collect();
    assert!(mirror.len() > 100 && light(&s2, &d2, &mirror).min_element() > 0.1, "with two bounces the mirror's {} pixels show the wall lit: {}", mirror.len(), light(&s2, &d2, &mirror));
    live.bounces = bounces;
    // The wall goes 0.3 along the view (z): in the mirror it goes 0.3 sideways (x), and a motion vector is the way back.
    w.set_transform(41, Vec3::new(4.0, 0.0, 2.3), turned, Vec3::ONE).unwrap();
    assert!(!live.commit(&mut w).unwrap(), "the wall moved: in place ({:?})", live.fallback);
    live.render(1, |_, _| {});
    let (hits, _, motion, _) = read(&live);
    let moved: Vec<Vec3> = (0..pixels as usize).filter(|&k| chain(&hits[k]) > 0 && motion[k][3] > 0.5).map(|k| Vec3::new(motion[k][0], motion[k][1], motion[k][2])).collect();
    assert!(moved.len() > 100 && moved.iter().all(|v| (*v - Vec3::new(0.3, 0.0, 0.0)).length() < 2e-3), "{} mirror pixels moved, each by the wall's step as the mirror shows it (the first: {:?})", moved.len(), moved.first());
    // A translucent card on the view's axis: before the mirror (3 away) it is drawn, behind it it is not, though the
    // wall the mirror shows is further than both. (The translucency pass: hardware traversal.)
    if live.g.hwrt {
        let centre = |card: Option<f32>| -> [i32; 3] {
            let mut c = open(&scene(tint, card, false)).unwrap();
            assert_eq!(c.sc.up.translucent.is_some(), card.is_some(), "the card is the translucency pass's");
            let p = picture(&mut c, 8);
            let at = ((c.h / 2 * c.w + c.w / 2) * 4) as usize;
            [p[at] as i32, p[at + 1] as i32, p[at + 2] as i32]
        };
        let (plain, before, behind) = (centre(None), centre(Some(3.5)), centre(Some(1.2)));
        let apart = |a: [i32; 3], b: [i32; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).max().unwrap();
        assert!(apart(before, plain) > 60 && apart(behind, plain) < 12, "the centre without a card {plain:?}; with one before the mirror {before:?} (drawn), behind it {behind:?} (hidden)");
    }
}

/// A planet's altitude alone is not another sky: the world says so apart (`Changes::altitude`), and the view bakes
/// again only past its step (5 %, at least 250 m).
#[test]
fn a_planets_altitude_is_not_another_sky() {
    let mut w = world();
    w.set_environment(crate::desc::Environment { sky: sky(planet(400_000.0)), ..w.environment.clone() });
    let c = w.take_changes();
    assert!(c.sky && !c.altitude, "a planet's sky where there was none: another sky");
    w.set_environment(crate::desc::Environment { sky: sky(planet(380_000.0)), ..w.environment.clone() });
    let c = w.take_changes();
    assert!(c.altitude && !c.sky && c.environment, "the altitude alone");
    w.set_environment(crate::desc::Environment { sky: sky(planet(380_000.0)), ..w.environment.clone() });
    assert!(!w.take_changes().altitude, "the same altitude");
    let mut other = planet(380_000.0);
    other["rayleighScale"] = serde_json::json!(2.0);
    w.set_environment(crate::desc::Environment { sky: sky(other), ..w.environment.clone() });
    let c = w.take_changes();
    assert!(c.sky && !c.altitude, "the altitude and another parameter: another sky");
    use super::edits::altitude_moved;
    assert!(!altitude_moved(400_000.0, 381_000.0) && altitude_moved(400_000.0, 379_000.0));
    assert!(!altitude_moved(2.0, 200.0) && altitude_moved(2.0, 260.0) && altitude_moved(260.0, 2.0));
}

/// The world counts the models of each file (`World::models`): a file's last model gone, by removal or by becoming
/// something else, is `Changes::gone_models`; one that comes back in the same batch is counted again.
#[test]
fn the_world_counts_a_files_models() {
    let mut w = world();
    let model = |uri: &str| Kind::Model { uri: uri.into(), nodes: None, animation: None, functions: vec![] };
    w.set_object(40, "a".into(), None, model("a.glb"), true, false).unwrap();
    w.set_object(41, "a2".into(), None, model("a.glb"), true, false).unwrap();
    w.set_object(42, "b".into(), None, model("b.glb"), true, false).unwrap();
    assert_eq!((w.models.get("a.glb"), w.models.get("b.glb")), (Some(&2), Some(&1)));
    w.take_changes();
    w.remove(40);
    assert!(w.take_changes().gone_models.is_empty(), "one of a.glb is left");
    w.remove(41);
    w.set_object(42, "b".into(), None, model("c.glb"), true, false).unwrap();
    let c = w.take_changes();
    assert_eq!(c.gone_models, ["a.glb".to_string(), "b.glb".to_string()].into(), "the last of a.glb removed, b.glb's turned into c.glb");
    assert!(!w.models.contains_key("a.glb") && !w.models.contains_key("b.glb") && w.models.get("c.glb") == Some(&1));
    w.remove(42);
    w.set_object(43, "c".into(), None, model("c.glb"), true, false).unwrap();
    assert!(w.take_changes().gone_models.contains("c.glb") && w.models.get("c.glb") == Some(&1), "gone and back: counted again (the view keeps its materials)");
}

/// The fog's ambient light on a camera ray is light seen directly. On a black surface in fog, with no light in the
/// scene, the diffuse signal is empty and the emission signal holds what the fog scatters towards the camera, by the
/// distance; and the picture shows it (as the surface's light it was divided by an albedo of nothing, and lost).
#[test]
fn the_fogs_ambient_light_is_seen_directly() {
    let (density, colour) = (0.25f32, Vec3::new(0.4, 0.5, 0.7));
    let mut w = world();
    // (The lamp and the sun away: the fog's own light alone.)
    w.set_visible(12, false).unwrap();
    w.set_visible(20, false).unwrap();
    let fog: crate::desc::Fog = serde_json::from_value(serde_json::json!({ "density": density, "heightFalloff": 0.0, "height": 0.0, "color": colour.to_array(), "intensity": 1.0 })).unwrap();
    w.set_environment(crate::desc::Environment { fog: Some(fog), ..w.environment.clone() });
    w.set_material(42, serde_json::from_value(serde_json::json!({ "name": "black", "color": [0, 0, 0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1, 1, 1], "emissiveIntensity": 0, "doubleSided": true })).unwrap());
    w.set_object(42, "black".into(), None, Kind::Mesh { geometry: 3, material: 42, own_blas: false, materials: vec![] }, true, false).unwrap();
    w.set_transform(42, Vec3::new(0.6, -0.5, 1.5), glam::Quat::IDENTITY, Vec3::ONE).unwrap();
    let presets = crate::default_presets_dir();
    let mut live = match gpu::Gpu::new().and_then(|g| LiveCore::new(g, &w, Path::new("."), &presets, 96, 54)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    live.fixed_dt = Some(1.0 / 60.0);
    live.render(1, |_, _| {});
    let (iw, ih) = live.internal_size();
    let pixels = (iw * ih) as u64;
    let black = live.sc.tables.retained.instance(42).expect("the black quad is an instance").instance;
    let f = &live.targets.kernel.first;
    let hits: Vec<[f32; 8]> = read_back(&live, &f.buffer, f.offset, pixels * 32);
    let samples: Vec<[f32; 20]> = read_back(&live, &live.targets.accum, 0, pixels * gpu::SAMPLE_BYTES);
    // (pathtrace.wgsl `first_store`: the instance as 16-bit halves.)
    let on: Vec<usize> = (0..pixels as usize).filter(|&k| (hits[k][5] as u32 | (hits[k][6] as u32) << 16) == black && hits[k][3] != 65535.0).collect();
    assert!(on.len() > 30, "{} pixels on the black quad", on.len());
    for &k in &on {
        let (s, t) = (&samples[k], hits[k][0]);
        let (diffuse, seen, fogged) = (Vec3::new(s[0], s[1], s[2]), Vec3::new(s[12], s[13], s[14]), colour * (1.0 - (-density * t).exp()));
        assert!(diffuse.max_element() < 1e-4 && (seen - fogged).abs().max_element() < 0.02 * fogged.max_element(), "pixel {k}, {t} away: the diffuse signal {diffuse}, the light seen directly {seen}, the fog's {fogged}");
    }
    if (iw, ih) == (live.w, live.h) {
        let p = picture(&mut live, 8);
        let at = on[on.len() / 2] * 4;
        assert!(p[at..at + 3].iter().all(|&c| c > 20), "the black quad in fog is drawn in the fog's colour: {:?}", &p[at..at + 4]);
    }
}

/// The emitters' table and the light tree's powers as the GPU holds them, against what the CPU makes of the same
/// scene now (`emitter_cdf`, `LightTree::refit`): every weight, area, cumulative weight, node power and the header;
/// and the table against itself: the cumulative weights rise to 1, each guide index is the first entry not below its
/// bucket's start.
pub(super) fn weights_as_the_cpus(what: &str, live: &LiveCore) {
    let (e, b) = (&live.sc.tables, &live.sc.base);
    let n = e.emitter_tris.len();
    let order = crate::emitter_order(&e.emitter_tris, e.light_tree.as_ref());
    let (cdf, total, power) = crate::emitter_cdf(&e.emitter_tris, &order, &e.materials, &e.objects, e.stride, b.light_lod, crate::EmitterCull::of(b));
    let heap = &live.sc.up.heap;
    let table = read_back::<[f32; 4]>(live, &heap.buffer, heap.at(Table::Emitters), (crate::emitter_header(n) as u64 + 1) * 16);
    let rel = |x: f32, y: f32| if x == y { 0.0 } else { (x - y).abs() / x.abs().max(y.abs()) };
    for k in 0..n {
        let (g, c) = (table[k], cdf[k]);
        assert_eq!(g[0].to_bits(), c[0].to_bits(), "{what}: entry {k} is its emitter's");
        assert!(rel(g[2], c[2]) <= 1e-5, "{what}: entry {k} weighs {} on the GPU, {} on the CPU", g[2], c[2]);
        assert!(c[2] <= 0.0 || rel(g[3], c[3]) <= 1e-5, "{what}: entry {k}'s area {} on the GPU, {} on the CPU", g[3], c[3]);
        assert!((g[1] - c[1]).abs() <= 1e-5, "{what}: entry {k}'s cumulative weight {} on the GPU, {} on the CPU", g[1], c[1]);
        assert!(k == 0 || g[1] >= table[k - 1][1], "{what}: the cumulative weights rise at entry {k}");
    }
    let head = table[crate::emitter_header(n)];
    assert!(rel(head[0], total) <= 1e-5, "{what}: the total {} on the GPU, {total} on the CPU", head[0]);
    if total > 0.0 {
        assert_eq!(table[n - 1][1], 1.0, "{what}: the cumulative weights end at 1");
        for k in 0..=crate::EMITTER_GUIDE {
            let u = k as f32 / crate::EMITTER_GUIDE as f32;
            let first = table[..n].partition_point(|t| t[1] < u);
            assert_eq!(table[n + k / 4][k % 4].to_bits() as usize, first, "{what}: guide index {k}");
        }
    }
    let mut tail = 0.0;
    if let Some(t) = &e.light_tree {
        let mut t = t.clone();
        let w: Vec<f32> = t.order.iter().map(|&i| crate::emitter_power(&e.emitter_tris[i as usize], &e.materials, &e.objects, e.stride)).collect();
        t.refit(&|k| w[k]);
        let nodes = read_back::<[f32; 4]>(live, &heap.buffer, heap.at(Table::LightTree), t.nodes.len() as u64 * 16);
        for (i, (g, c)) in nodes.iter().zip(&t.nodes).enumerate() {
            assert!(rel(g[2], c[2]) <= 1e-5, "{what}: node {i}'s power {} on the GPU, {} on the CPU", g[2], c[2]);
            assert!(g[0].to_bits() == c[0].to_bits() && g[1].to_bits() == c[1].to_bits() && g[3].to_bits() == c[3].to_bits(), "{what}: node {i}'s sphere and children are kept");
        }
        tail = if power > 0.0 { ((power - t.power) / power).max(0.0) } else { 0.0 };
    }
    assert!((head[1] - tail).abs() <= 1e-5, "{what}: the tail's share {} on the GPU, {tail} on the CPU", head[1]);
}

/// `count` small emitters before a wall, their weights made on the GPU (emitter_weights.wgsl): as loaded, with some
/// dimmed and some switched off, with all switched off, and back.
fn weights_on_the_gpu(count: u32) {
    let mut w = world();
    for id in [11, 12, 20] {
        w.set_visible(id, false).unwrap();
    }
    w.set_transform(10, Vec3::ZERO, glam::Quat::IDENTITY, Vec3::splat(10.0)).unwrap();
    let mut seed = 12345u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.0
    };
    for i in 0..count {
        w.set_object(100 + i, format!("emitter {i}"), None, Kind::Mesh { geometry: 3, material: 5, own_blas: false, materials: vec![] }, true, false).unwrap();
        let at = Vec3::new((i % 20) as f32 - 9.5 + (next() - 0.5) * 0.4, (i / 20) as f32 - 9.5 + (next() - 0.5) * 0.4, 0.3);
        w.set_transform(100 + i, at, glam::Quat::from_rotation_y(3.14159), Vec3::splat(0.05 + 0.1 * next())).unwrap();
    }
    let presets = crate::default_presets_dir();
    let mut live = match gpu::Gpu::new().and_then(|g| LiveCore::new(g, &w, Path::new("."), &presets, 192, 108)) {
        Ok(c) => c,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    assert_eq!(live.sc.tables.light_tree.is_some(), count >= 256, "a light tree from 256 emitters on");
    w.take_changes();
    // (As loaded the table is the CPU's: made again once by hand. From then on each edit leaves it to the GPU.)
    live.weights_dirty = true;
    picture(&mut live, 1);
    weights_as_the_cpus("as loaded", &live);
    let mut edited = |what: &str, w: &mut World, live: &mut LiveCore| {
        assert!(!live.commit(w).unwrap(), "{what}: in place ({:?})", live.fallback);
        assert!(live.weights_dirty, "{what}: the weights are to be made again");
        picture(live, 1);
        weights_as_the_cpus(what, live);
    };
    for i in 0..count {
        if i % 3 == 0 {
            w.set_power(100 + i, if i % 2 == 0 { 0.25 } else { 0.0 }).unwrap();
        }
    }
    edited("some dimmed, some off", &mut w, &mut live);
    for i in 0..count {
        w.set_power(100 + i, 0.0).unwrap();
    }
    edited("all off", &mut w, &mut live);
    assert_eq!(kernel_total(&live), 0.0, "all off: nothing weighs");
    for i in 0..count {
        w.set_power(100 + i, 1.0 + (i % 5) as f32).unwrap();
    }
    edited("back on", &mut w, &mut live);
    // Their material brighter, and of another colour.
    w.set_material(5, serde_json::from_value(serde_json::json!({ "name": "m", "color": [0.0, 0.0, 0.0], "opacity": 1, "metalness": 0, "roughness": 1, "emissive": [1.0, 0.5, 0.2], "emissiveIntensity": 90.0, "doubleSided": true })).unwrap());
    edited("the material brighter", &mut w, &mut live);
    // Some removed: their runs are retired.
    for i in (0..count).step_by(7) {
        w.remove(100 + i);
    }
    edited("some removed", &mut w, &mut live);
}

#[test]
fn the_gpu_weighs_the_emitters_as_the_cpu_does() {
    weights_on_the_gpu(400);
}

#[test]
fn the_gpu_weighs_the_emitters_as_the_cpu_does_without_a_tree() {
    weights_on_the_gpu(100);
}
