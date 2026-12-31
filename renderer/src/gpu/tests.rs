//! Unit and GPU validation tests for shader variants, bind-group layouts, texel density, and runtime options.

use super::compiler::{guard_limit, kernel_checks_of, writes_field, RECORDS};
use super::effects::{LeafJob, SkinJob, SKIN_BLOCK, SKIN_ROW};
use super::*;

/// 真设备上比较身份而非只验证分支能构造。可写的离线绑定和流纹理不能指回原世界。
#[test]
#[ignore = "需要支持硬件光追的显卡"]
fn independent_scene_reuses_device_not_writable_state() -> Result<()> {
    use std::sync::Arc;
    let a = Gpu::new_with(GpuOptions { pipelines: PipelineMode::SceneIndependent, ..GpuOptions::from_env() })?;
    a.streams.lock().unwrap().insert("source".into(), Arc::new(image::RgbaImage::new(1, 1)));
    let mut b = a.for_scene();
    assert_eq!(a.device, b.device);
    assert_eq!(a.queue, b.queue);
    assert!(Arc::ptr_eq(&a.transfer_gate, &b.transfer_gate));
    assert!(Arc::ptr_eq(&a.pipelines, &b.pipelines));
    let (x, y) = (a.scene_independent().unwrap(), b.scene_independent().unwrap());
    assert!(Arc::ptr_eq(&x.post, &y.post));
    assert_eq!(x.main, y.main);
    assert!(std::ptr::eq(x, y), "同设备的视口与出图必须共享同一套管线");
    assert_eq!(x.passes, y.passes);
    assert_ne!(a.no_live, b.no_live);
    assert!(b.streams.lock().unwrap().is_empty());
    b.approx ^= 1;
    assert_ne!(a.approx, b.approx);
    drop(a);
    b.device.poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

/// 仅计算实际 WESL 生成模块中的静态调用路径；不展开循环，也不等同于驱动机器码。
#[test]
fn scene_independent_call_sites() {
    fn visit(block: &naga::Block, counts: &mut [u64], paths: u64) {
        use naga::Statement as S;
        for stmt in block.iter() {
            match stmt {
                S::Call { function, .. } => counts[function.index()] += paths,
                S::Block(b) => visit(b, counts, paths),
                S::If { accept, reject, .. } => { visit(accept, counts, paths); visit(reject, counts, paths); }
                S::Switch { cases, .. } => for case in cases { visit(&case.body, counts, paths); },
                S::Loop { body, continuing, .. } => { visit(body, counts, paths); visit(continuing, counts, paths); }
                _ => {}
            }
        }
    }
    let v = KernelVariant { runtime_view: true, native_tier: true, subgroups: true, ..KernelVariant::new(true, KernelSwitches::from_env(), F_INTERIOR) };
    let source = kernel_wgsl(&kernel_template(), &v);
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let functions: Vec<_> = module.functions.iter().map(|(_, f)| f).collect();
    // 冷尾不能再复制完整的直接光与透明阴影调用树。
    let train = functions.iter().find(|f| f.name.as_deref() == Some("cache_train")).unwrap();
    let mut calls = vec![0; functions.len()];
    visit(&train.body, &mut calls, 1);
    let direct = functions.iter().position(|f| f.name.as_deref() == Some("direct_light")).unwrap();
    assert_eq!(calls[direct], 1);
    // 只限制重复调用点，不限制阴影内按实际交点进行的多层遍历。
    for (caller, callee) in [("sample_sky_light", "sky_tr"), ("trace_interval", "trace_opaque")] {
        let f = functions.iter().find(|f| f.name.as_deref() == Some(caller)).unwrap();
        calls.fill(0);
        visit(&f.body, &mut calls, 1);
        let idx = functions.iter().position(|f| f.name.as_deref() == Some(callee)).unwrap();
        assert_eq!(calls[idx], 1, "{caller} -> {callee}");
    }
    for name in ["first_hit", "direct", "media_train", "main", "finish"] {
        let entry = module.entry_points.iter().find(|e| e.name == name).unwrap();
        let mut counts = vec![0u64; functions.len()];
        visit(&entry.function.body, &mut counts, 1);
        // Naga 被调函数一定在调用者之前。沿逆序传播各调用点的静态重数。
        for i in (0..functions.len()).rev() {
            let paths = counts[i];
            if paths != 0 { visit(&functions[i].body, &mut counts, paths); }
        }
        let mut costs: Vec<_> = functions.iter().zip(counts).map(|(f,n)| (n * f.expressions.len() as u64, f.name.as_deref().unwrap_or("?"), n)).collect();
        costs.sort_unstable_by(|a,b| b.cmp(a));
        let total = costs.iter().map(|x| x.0).sum::<u64>() + entry.function.expressions.len() as u64;
        eprintln!("ir_sites {name} expanded_expr={total} top={:?}", &costs[..8]);
    }
}

/// 通用宿主仍拿到编译好的基础模块，设备入口的首个普通调用按需补齐它。
#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires a native GPU"]
fn base_kernel_device_only() {
    let eager = Gpu::new().unwrap();
    assert!(eager.base_kernel.initialized());
    drop(eager);
    let gpu = Gpu::new_with(GpuOptions {
        pipelines: PipelineMode::OnDemand, ..GpuOptions::from_env()
    }).unwrap();
    assert!(!gpu.base_kernel.initialized());
    let maker = gpu.maker();
    let _resolve = gpu.cache_resolve_pipeline();
    assert!(gpu.base_kernel.initialized());
    let kernel = Kernel {
        features: 0, functions: String::new(), volume_functions: String::new(),
        geometry_functions: String::new(), hash: 0, approx: gpu.approx,
    };
    // 预热线程的构造器可以早于首次编译，仍应取得同一设备模块。
    assert_eq!(&maker.module(&kernel), gpu.base_kernel.get(&gpu.device, &gpu.source));
}

/// 不读取场景，测量从设备选择到场景无关管线集就绪的总时长。
#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires native hardware ray queries"]
fn scene_independent_device_only() {
    // 仅在隔离的测试子进程内调用驱动；超时时杀掉子进程，不杀其它测试或宿主。
    const CHILD: &str = "THREERT_DEVICE_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "gpu::tests::scene_independent_device_only", "--nocapture"])
            .env(CHILD, "1").spawn().unwrap();
        let limit = std::time::Duration::from_secs(20);
        let start = Instant::now();
        loop {
            if let Some(status) = child.try_wait().unwrap() { assert!(status.success(), "{status}"); return; }
            if start.elapsed() >= limit {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("设备准备超过 20 秒；已停止本次测量，未取得完整耗时");
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    let start = Instant::now();
    let mut notified = false;
    let gpu = pollster::block_on(Gpu::new_async_with_factory(
        GpuOptions { pipelines: PipelineMode::SceneIndependent, ..GpuOptions::from_env() },
        None, |g| {
            assert!(!g.base_kernel.initialized() && g.scene_independent().is_none());
            notified = true;
            eprintln!("device_only adapter={} device_ms={}", g.adapter_info.name, start.elapsed().as_millis());
        },
    )).unwrap();
    assert!(notified);
    assert!(gpu.has_scene_independent_pipelines());
    let set = gpu.scene_independent().unwrap();
    let _resolve = gpu.cache_resolve_pipeline();
    assert!(!gpu.base_kernel.initialized(), "场景无关管线集应跳过基础着色模块");
    assert!(gpu.fill.get().is_some() && gpu.weigh.get().is_some());
    assert!(gpu.pipelines.lock().unwrap().is_empty() && gpu.kernel_passes.lock().unwrap().is_empty());
    eprintln!("device_only entries={} total_ms={}", set.passes.len()+1, start.elapsed().as_millis());
    // 逐一核对真实入口与句柄。仅证明预建表存在不能排除帧提交时换了管线。
    let mut entries = vec!["direct", "first_hit", "guides", "surface_guides", "media_train", "media_composite", "cache_resolve"];
    if !gpu.merged { entries.push("finish"); }
    if gpu.is_native_tier() { entries.extend(["direct_temporal", "indirect_temporal", "indirect_spatial"]); }
    assert_eq!(entries.len(), set.passes.len());
    let mut kernel = Kernel { features: 0, functions: String::new(), volume_functions: String::new(),
        geometry_functions: String::new(), hash: 0, approx: gpu.approx };
    for features in [0, F_TEX | F_GLASS, F_COAT | F_MIRROR | F_LISTS, F_INTERIOR | F_FOG | F_MEDIA, u32::MAX] {
        kernel.features = features;
        gpu.warm_kernel(&kernel, &entries, false);
        assert!(gpu.kernel_ready(&kernel, &entries, false));
        assert_eq!(gpu.pipeline(&kernel, true), set.main);
        for &entry in &entries { assert_eq!(gpu.kernel_pass(&kernel, entry), set.passes[entry]); }
    }
    assert!(gpu.pipelines.lock().unwrap().is_empty() && gpu.kernel_passes.lock().unwrap().is_empty());
    assert!(gpu.warming.lock().unwrap().is_empty());
}

/// A package built before the kernel was WESL carries the scene library's old hash (`a * b ^ c * d`): as it is,
/// WESL refuses it (Daylight Home on ThreeRT 0.4.2: the engine panicked); through `legacy_wgsl` it compiles.
#[test]
fn a_package_with_the_old_scene_library_still_compiles() {
    let old = "fn std_pcg(v: u32) -> u32 {\n    let s = v * 747796405u + 2891336453u;\n    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;\n    return (w >> 22u) ^ w;\n}\nfn std_hashi(x: i32, y: i32, z: i32) -> f32 {\n    return f32(std_pcg(bitcast<u32>(x) * 73856093u ^ bitcast<u32>(y) * 19349663u ^ bitcast<u32>(z) * 83492791u) >> 8u) * (1.0 / 16777216.0);\n}\nfn std_hash3(x: f32, y: f32, z: f32) -> f32 {\n    let v = bitcast<u32>(x) * 73856093u ^ bitcast<u32>(y) * 19349663u ^ bitcast<u32>(z) * 83492791u;\n    return f32(std_pcg(v) >> 8u) * (1.0 / 16777216.0);\n}\n";
    let slot = "fn material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }\nfn translucent_material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }\nfn alpha_material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }\nfn emissive_material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }\n";
    let template = kernel_template();
    let with = |functions: &str| {
        let (head, rest) = template.split_once("// @material-functions-begin").unwrap();
        let (_, tail) = rest.split_once("// @material-functions-end").unwrap();
        format!("{head}{functions}{slot}{tail}")
    };
    let v = KernelVariant::new(false, KernelSwitches::default(), 0);
    assert!(try_kernel_wgsl(&with(old), &v).is_err(), "WESL takes the old hash as written: the shim is no longer needed");
    let fixed = legacy_wgsl(old.to_string());
    assert!(!fixed.contains("73856093u ^ "), "{fixed}");
    let wgsl = try_kernel_wgsl(&with(&fixed), &v).expect("the old library, parenthesised, compiles");
    naga_valid(&wgsl);
    // What is not the old library is left alone.
    assert_eq!(legacy_wgsl("fn f() -> u32 { return 1u ^ 2u; }".into()), "fn f() -> u32 { return 1u ^ 2u; }");
}
#[test]
fn material_functions_by_the_fields_they_write() {
    let f = |body: &str| format!("fn mf_x(i: MatIn, m: Material, base: MatOut) -> MatOut {{\n    var o = base;\n{body}\n    return o;\n}}\n");
    let wet = f("    o.base = base.base * 0.5;\n    o.roughness = 0.1;\n    o.normal = i.ng;");
    assert!(!writes_field(&wet, "emissive") && !writes_field(&wet, "opacity"));
    assert!(writes_field(&f("    o.emissive = vec3<f32>(1.0);"), "emissive"));
    assert!(writes_field(&f("    o.opacity *= 0.5;"), "opacity"));
    // A whole assignment or a pointer passed on may change any field.
    assert!(writes_field(&f("    o = base;"), "emissive"));
    assert!(writes_field(&f("    helper(&o);"), "opacity"));
    assert!(!writes_field(&f("    let no = 1.0;\n    o.base = vec3<f32>(no);"), "opacity"));
}

/// The kernel features are one bit each, no two the same (`override FEAT` gets them all, the source-patching ones
/// too), and pathtrace.wgsl's constants for the ones it switches on are the same bits.
#[test]
fn feature_bits_are_distinct() {
    let all = [
        ("F_MASKED", F_MASKED), ("F_FOG", F_FOG), ("F_VOLUME", F_VOLUME), ("F_TEX", F_TEX), ("F_FUNC", F_FUNC),
        ("F_GLASS", F_GLASS), ("F_COAT", F_COAT), ("F_INST", F_INST), ("F_MEDIA", F_MEDIA), ("F_PEMIT", F_PEMIT),
        ("F_HMEDIA", F_HMEDIA), ("F_PROC", F_PROC), ("F_TINT", F_TINT), ("F_UNLIT", F_UNLIT), ("F_BACKGROUND", F_BACKGROUND),
        ("F_VCOLOR", F_VCOLOR), ("F_AERIAL", F_AERIAL), ("F_GRID", F_GRID), ("F_LISTS", F_LISTS), ("F_IFUNC", F_IFUNC), ("F_IGLASS", F_IGLASS),
        ("F_DEFORM", F_DEFORM), ("F_PART", F_PART), ("F_MIRROR", F_MIRROR),
        ("F_INTERIOR", F_INTERIOR), ("F_COVERAGE", F_COVERAGE),
    ];
    let mut seen = 0u32;
    for (name, bit) in all {
        assert!(bit.is_power_of_two() && seen & bit == 0, "{name} = {bit:#x} is not a bit of its own");
        seen |= bit;
    }
    let wgsl = include_str!("../../shaders/kernel/bindings.wgsl");
    // The live approximations: one bit each, the shader's the same, `A_LIVE` all of them.
    let approx = [("A_GLASS_SHADOWS", A_GLASS_SHADOWS), ("A_MEDIA_SHADOWS", A_MEDIA_SHADOWS), ("A_CUTOUT_PATHS", A_CUTOUT_PATHS), ("A_CUTOUT_EMITTERS", A_CUTOUT_EMITTERS), ("A_FAR_EMITTERS", A_FAR_EMITTERS), ("A_CUTOUT_DEEP", A_CUTOUT_DEEP), ("A_PATH_REG", A_PATH_REG)];
    assert_eq!(approx.iter().fold(0, |all, a| { assert!(a.1.is_power_of_two() && all & a.1 == 0, "{} = {}", a.0, a.1); all | a.1 }), A_LIVE);
    let declared: Vec<&str> = wgsl.lines().filter(|l| l.starts_with("const A_")).collect();
    assert_eq!(declared.len(), approx.len());
    for (name, bit) in approx {
        assert!(declared.iter().any(|l| l.starts_with(&format!("const {name}: u32 = {bit}u;"))), "{name}: pathtrace.wgsl and gpu.rs differ");
    }
    // (The render tests' names for them: tests/render/lib.ts `APPROX`.)
    let lib = include_str!("../../../tests/render/lib.ts");
    for (name, bit) in [("glassShadows", A_GLASS_SHADOWS), ("mediaShadows", A_MEDIA_SHADOWS), ("cutoutPaths", A_CUTOUT_PATHS), ("cutoutEmitters", A_CUTOUT_EMITTERS), ("farEmitters", A_FAR_EMITTERS), ("cutoutDeep", A_CUTOUT_DEEP), ("pathRegularization", A_PATH_REG)] {
        assert!(lib.contains(&format!("{name}: {bit},")), "{name}: tests/render/lib.ts and gpu.rs differ");
    }
    assert!(lib.contains(&format!("all: {A_LIVE},")));
    assert!(wgsl.contains(&format!("const RIS_EXACT: u32 = {RIS_EXACT}u;")), "RIS_EXACT: pathtrace.wgsl and gpu.rs differ");
    for line in wgsl.lines().filter(|l| l.starts_with("const F_")) {
        let name = &line[6..line.find(':').unwrap()];
        let literal = line[line.find('=').unwrap() + 1..line.find("u;").unwrap()].trim();
        let value: u32 = literal.strip_prefix("0x").map_or_else(|| literal.parse(), |hex| u32::from_str_radix(hex, 16)).unwrap();
        let rust = all.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{name}: not in gpu.rs")).1;
        assert_eq!(value, rust, "{name}: pathtrace.wgsl and gpu.rs differ");
    }
}

/// The level the kernel reads a texture at, less the texture's own size (`mesh_density` and `mesh_lod`, their own
/// text, run on the GPU): half the log of a triangle's UV area times the material's repeat over its area, times a
/// footprint's square, over what else divides; the repeat alone for the triangle where it or its UVs have no
/// area. Triangles of every size and UV scale against the same in 64-bit floats.
#[test]
fn the_kernels_texel_density_is_the_triangles() {
    use wgpu::util::DeviceExt;
    let g = match super::Gpu::new() {
        Ok(g) => g,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let part = |src: &'static str, from: &str, to: &str| {
        let at = src.find(from).unwrap_or_else(|| panic!("the kernel has `{from}`"));
        &src[at..at + src[at..].find(to).expect("its end") + to.len()]
    };
    let attr = part(include_str!("../../shaders/records.wgsl"), "struct TriAttr {", "};");
    let kernel = include_str!("../../shaders/kernel/geometry_surface.wgsl");
    let density = part(kernel, "fn mesh_density(e1: vec3<f32>, e2: vec3<f32>, a: TriAttr, m: Material) -> vec2<f32> {", "\n}\n");
    let level = part(kernel, "fn mesh_lod(density: vec2<f32>, footprint2: f32, over: f32) -> f32 {", "}\n");
    // (A row: the two edges, with the footprint's square and the divisor in their fourth words; the attributes; the
    // material's `uv`.)
    let src = format!(
        "{attr}\nstruct Material {{ uv: vec4<f32> }};\nstruct In {{ e1: vec4<f32>, e2: vec4<f32>, a: TriAttr, m: vec4<f32> }};\n\
         @group(0) @binding(0) var<storage, read> input: array<In>;\n@group(0) @binding(1) var<storage, read_write> out: array<f32>;\n{density}\n{level}\n\
         @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n    if (id.x >= arrayLength(&input)) {{ return; }}\n    let i = input[id.x];\n    out[id.x] = mesh_lod(mesh_density(i.e1.xyz, i.e2.xyz, i.a, Material(i.m)), i.e1.w, i.e2.w);\n}}\n"
    );
    // A deterministic stream in [0, 1).
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut f = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32) / (1u64 << 24) as f32
    };
    let (mut rows, mut want): (Vec<[f32; 32]>, Vec<f64>) = (vec![], vec![]);
    for k in 0..512 {
        // Sizes from a millimetre to a hundred metres, UVs from a hundredth of the texture to a hundred repeats,
        // footprints from a tenth of a millimetre to ten metres, a divisor from a thousandth to one.
        let (size, uvs) = (10f32.powf(f() * 5.0 - 3.0), 10f32.powf(f() * 4.0 - 2.0));
        let (fp2, over) = (10f32.powf(f() * 10.0 - 8.0), 10f32.powf(-f() * 3.0));
        let mut v = |s: f32| [(f() - 0.5) * s, (f() - 0.5) * s, (f() - 0.5) * s];
        let (mut e1, mut e2) = (v(size), v(size));
        let (uv0, mut uv1, mut uv2) = ([f() * uvs, f() * uvs], [f() * uvs, f() * uvs], [f() * uvs, f() * uvs]);
        let rep = if k % 4 == 0 { [10f32.powf(f() * 2.0 - 1.0), -10f32.powf(f() * 2.0 - 1.0)] } else { [1.0, 1.0] };
        match k % 16 {
            // A triangle without area (its edges along one line, or none), UVs without area.
            5 => e2 = e1.map(|x| x * 2.0),
            6 => (e1, e2) = ([0.0; 3], [0.0; 3]),
            7 => (uv1, uv2) = (uv0, uv0),
            8 => uv2 = [uv0[0] + (uv1[0] - uv0[0]) * 3.0, uv0[1] + (uv1[1] - uv0[1]) * 3.0],
            _ => {}
        }
        let mut row = [0f32; 32];
        row[..3].copy_from_slice(&e1);
        row[4..7].copy_from_slice(&e2);
        (row[3], row[7]) = (fp2, over);
        // (The attributes' UV words: n0.w, n1.w = uv0; n2.w, uv.x = uv1; uv.y, uv.z = uv2.)
        (row[8 + 3], row[8 + 7], row[8 + 11], row[8 + 12], row[8 + 13], row[8 + 14]) = (uv0[0], uv0[1], uv1[0], uv1[1], uv2[0], uv2[1]);
        // (The attributes: five vec4s; then the material's.)
        (row[28], row[29]) = (rep[0], rep[1]);
        rows.push(row);
        let d = |a: [f32; 3]| a.map(|x| x as f64);
        let (a, b) = (d(e1), d(e2));
        let cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let area = 0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let (d1, d2) = ([(uv1[0] - uv0[0]) as f64, (uv1[1] - uv0[1]) as f64], [(uv2[0] - uv0[0]) as f64, (uv2[1] - uv0[1]) as f64]);
        let uv_area = 0.5 * (d1[0] * d2[1] - d2[0] * d1[1]).abs();
        let ratio = if area > 1e-12 && uv_area > 1e-14 { uv_area / area } else { 1.0 };
        want.push(0.5 * (ratio * ((rep[0] * rep[1]).abs() as f64).max(1e-12) * fp2 as f64 / over as f64).max(1e-30).log2());
    }
    let d = &g.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("texel density"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&rows), usage: wgpu::BufferUsages::STORAGE });
    let bytes = (rows.len() * 4) as u64;
    let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let to = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }] });
    let mut e = d.create_command_encoder(&Default::default());
    {
        let mut pass = e.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(rows.len().div_ceil(64) as u32, 1, 1);
    }
    e.copy_buffer_to_buffer(&out, 0, &to, 0, bytes);
    g.queue.submit([e.finish()]);
    to.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let got: Vec<f32> = bytemuck::pod_collect_to_vec(&to.slice(..).get_mapped_range().unwrap());
    let (mut flat, mut spread) = (0, (f64::MAX, f64::MIN));
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        // (A triangle or UVs at the edge of having an area may fall on either side of it in 32 bits: not those.)
        let edge = matches!(k % 16, 5 | 8);
        assert!(edge || (*g as f64 - w).abs() <= 2e-4 + 2e-5 * w.abs(), "triangle {k}: the kernel's {g}, {w} in 64 bits");
        flat += (k % 16 == 6 || k % 16 == 7) as usize;
        spread = (spread.0.min(*w), spread.1.max(*w));
    }
    assert!(flat > 40 && spread.0 < -8.0 && spread.1 > 8.0, "the triangles span the levels ({spread:?}) and {flat} have no area");
}

fn naga_valid(src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
}

// 即使传入相反的场景标志，也必须生成同一份带完整介质路径的光纬模块。
#[test]
fn scene_independent_runtime_bindings() {
    let v = KernelVariant { runtime_view: true, native_tier: true, ..KernelVariant::new(true, Default::default(), 0) };
    let template = kernel_template();
    let source = kernel_wgsl(&template, &v);
    let all = kernel_wgsl(&template, &KernelVariant { features: u32::MAX, ..v });
    assert!(source == all, "场景标志不得改变光纬的着色模块");
    assert!(source.contains("P.execution.x") && source.contains("P.execution.y"));
    for name in ["FEAT", "APPROX", "OBJECT_STRIDE"] {
        assert!(!source.contains(&format!("override {name}")), "不允许特化 {name}");
    }
    assert!(source.contains("fn interior_delta_factor("));
    assert!(!source.contains("rayQueryGenerateIntersection("));
    assert!(source.contains("rayQueryConfirmIntersection("));
    naga_valid(&source);
}

#[test]
fn interior_contact_uniform_abi() {
    use std::mem::{offset_of, size_of};
    for hwrt in [false, true] {
        let v = KernelVariant::new(hwrt, KernelSwitches::default(), F_INTERIOR);
        let src = kernel_wgsl(&kernel_template(), &v);
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("Params")).unwrap();
        let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!("Params") };
        assert_eq!(*span as usize, size_of::<super::Params>());
        let field = members.last().unwrap();
        assert_eq!(field.name.as_deref(), Some("interior_contact"));
        assert_eq!(field.offset as usize, offset_of!(super::Params, interior_contact));
        assert!(matches!(m.types[field.ty].inner, naga::TypeInner::Vector { size: naga::VectorSize::Quad, scalar: naga::Scalar { kind: naga::ScalarKind::Uint, width: 4 } }));
    }
}

/// The kernel's bind group layouts are what its source declares, in every layout and traversal: a variant's
/// bindings are the layout's, each of its kind (a storage buffer's access too), but for the loop guard's count,
/// which a layout as written has room for and a kernel without the guard does not name.
#[test]
fn the_kernels_layouts_are_its_declarations() {
    use naga::{AddressSpace, ImageClass, ImageDimension as Dim, ScalarKind, StorageAccess, TypeInner};
    use wgpu::TextureViewDimension as View;
    type Entry = (u32, u32, wgpu::BindingType);
    let declared = |v: &KernelVariant| -> Vec<Entry> {
        let src = kernel_wgsl(&kernel_template(), v);
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let mut out: Vec<Entry> = m
            .global_variables
            .iter()
            .filter_map(|(_, g)| {
                let b = g.binding.as_ref()?;
                let name = g.name.as_deref().unwrap_or("");
                let ty = match (g.space, &m.types[g.ty].inner) {
                    (AddressSpace::Uniform, _) => UNIFORM_BUFFER,
                    (AddressSpace::Storage { access }, _) => storage_buffer(!access.contains(StorageAccess::STORE)),
                    (AddressSpace::Handle, TypeInner::Image { dim: Dim::D2, arrayed: false, class: ImageClass::Sampled { kind: ScalarKind::Uint, multi: false } }) => {
                        wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: View::D2, multisampled: false }
                    }
                    (AddressSpace::Handle, TypeInner::Image { dim, arrayed, class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false } }) => float_texture(match (dim, arrayed) {
                        (Dim::D2, true) => View::D2Array,
                        (Dim::D2, false) => View::D2,
                        (Dim::D3, false) => View::D3,
                        other => panic!("{name}: a {other:?} texture"),
                    }),
                    (AddressSpace::Handle, TypeInner::Sampler { comparison: false }) => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    (AddressSpace::Handle, TypeInner::AccelerationStructure { .. }) => ACCELERATION_STRUCTURE,
                    (space, _) => panic!("{name}: a {space:?} binding the layouts do not know"),
                };
                Some((b.group, b.binding, ty))
            })
            .collect();
        out.sort_by_key(|e| (e.0, e.1));
        out
    };
    let mut checked = 0;
    for (hwrt, merged, whole_tables) in [(true, false, false), (true, false, true), (false, false, false), (false, false, true), (false, true, false)] {
        for native_tier in if hwrt && !merged { vec![false, true] } else { vec![false] } {
            for room in [false, true] {
                let mut layout: Vec<Entry> = kernel_layout_entries(LayoutShape { hwrt, native_tier, merged, whole_tables, guard: room }).iter().enumerate().flat_map(|(g, es)| es.iter().map(move |e| (g as u32, e.binding, e.ty))).collect();
                layout.sort_by_key(|e| (e.0, e.1));
                for guard in [None, Some(1 << 16)] {
                    // (As written, a kernel with the guard needs the room.)
                    if guard.is_some() && !room && !merged {
                        continue;
                    }
                    for features in if hwrt { vec![0] } else { vec![0, F_UNITS] } {
                        let mut want = layout.clone();
                        if guard.is_none() && !merged {
                            want.retain(|e| (e.0, e.1) != (1, crate::merged::GUARD_BINDING));
                        }
                        let v = KernelVariant { native_tier, merged, whole_tables, guard, ..KernelVariant::new(hwrt, KernelSwitches::default(), features) };
                        assert_eq!(declared(&v), want, "{v:?} in a layout {} room for the guard", if room { "with" } else { "without" });
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 4 * 3 + 2 * 6 + 8);
}

/// The native default has no loop guard, and the live passes are their file. Every variant the kernel's flags
/// make is valid WGSL (naga, wgpu's front end): each traversal with no switch, each alone and all of them, by no
/// scene feature, each alone and all of them (units are software traversal's), with the tables read whole, and
/// with the loop guard. (The merged layout's: merged.rs.) Prints the default variants'
/// SHA-256 (`--nocapture`).
#[test]
fn every_kernel_variant_is_valid() {
    use sha2::{Digest, Sha256};
    if std::env::var("THREERT_LOOP_GUARD").is_ok() {
        return;
    }
    assert_eq!(loop_guard(), None);
    let sha = |s: &str| Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert!(crate::live::live_source().starts_with(RECORDS) && crate::live::live_source().len() > RECORDS.len());
    let template = kernel_template();
    let all = KernelSwitches { strict: true, cutout_lite: 2, last_direct: true, last_sun: false, light_pick: true };
    let switches = [
        KernelSwitches::default(),
        KernelSwitches { strict: true, ..Default::default() },
        KernelSwitches { cutout_lite: 1, ..Default::default() },
        KernelSwitches { cutout_lite: 2, ..Default::default() },
        KernelSwitches { last_direct: true, ..Default::default() },
        KernelSwitches { last_sun: true, ..Default::default() },
        KernelSwitches { light_pick: true, ..Default::default() },
        all,
    ];
    for hwrt in [false, true] {
        println!("source kernel hwrt={hwrt} {}", sha(&kernel_wgsl(&template, &KernelVariant::new(hwrt, KernelSwitches::default(), 0))));
        for &k in &switches {
            for f in [0, F_UNITS] {
                naga_valid(&kernel_wgsl(&template, &KernelVariant::new(hwrt, k, if hwrt { f & !F_UNITS } else { f })));
            }
            let all_features = KernelVariant::new(hwrt, k, if hwrt { F_SOURCE & !F_UNITS } else { F_SOURCE });
            naga_valid(&kernel_wgsl(&template, &KernelVariant { whole_tables: true, ..all_features }));
            naga_valid(&kernel_wgsl(&template, &KernelVariant { guard: Some(1 << 16), ..all_features }));
            if hwrt {
                naga_valid(&kernel_wgsl(&template, &KernelVariant { native_tier: true, ..all_features }));
                naga_valid(&kernel_wgsl(&template, &KernelVariant { native_tier: true, subgroups: true, ..all_features }));
            }
        }
    }
}

/// A kernel with units has the loop guard natively with nothing set, at the browser's limit; THREERT_LOOP_GUARD=0
/// takes it out, a limit set is the limit, a page's limit comes first. A kernel without units has it only where
/// one is set, or in a browser.
#[test]
fn a_kernel_with_units_has_the_loop_guard() {
    assert_eq!(guard_limit(0, None, true, false), Some(65536));
    assert_eq!(guard_limit(0, None, false, false), None);
    assert_eq!(guard_limit(0, Some(0), true, false), None);
    assert_eq!(guard_limit(0, Some(0), true, true), None);
    assert_eq!(guard_limit(0, Some(16), true, false), Some(16));
    assert_eq!(guard_limit(0, Some(16), false, false), Some(16));
    assert_eq!(guard_limit(0, None, false, true), Some(65536));
    assert_eq!(guard_limit(8192, Some(0), false, false), Some(8192));
    if std::env::var("THREERT_LOOP_GUARD").is_ok() {
        return;
    }
    // As compiled: the source with units has every loop bounded and the count's buffer; hardware traversal, which
    // never has units, has room for the count only when a limit is set.
    let v = KernelVariant { guard: loop_guard_of(true), ..KernelVariant::new(false, KernelSwitches::default(), F_UNITS) };
    assert_eq!((v.guard, loop_guard_of(false)), (Some(65536), None), "units told to have no guard: the source as written");
    // What a native session with units compiles with nothing set, to naga (wgpu's front end); the unit walk's loops
    // are bounded too (that every loop is: merged.rs `the_guard_bounds_every_loop`).
    let wgsl = kernel_wgsl(&kernel_template(), &v);
    assert!(wgsl.contains("const LOOP_GUARD_LIMIT = 65536u;") && wgsl.contains("var<storage, read_write> loop_guard_trips: array<atomic<u32>, GUARD_WORDS>;"), "the guard and its count");
    naga_valid(&wgsl);
    let walk = &wgsl[wgsl.find("fn trace_units(").expect("the unit walk")..];
    assert!(walk[..walk[1..].find("\nfn ").unwrap_or(walk.len() - 1)].contains("loop_guard()"));
    assert!(guard_room(false) && !guard_room(true));
}

/// Software traversal's units are in a kernel only when the scene has them (F_UNITS, `units`): without, there is
/// no unit walk; with, `trace` calls `trace_units`, whose stack is the module's (the procedural objects' walk
/// keeps its own). Hardware traversal has neither software walk.
#[test]
fn units_are_software_traversals_only() {
    let t = kernel_template();
    let sw = kernel_wgsl(&t, &KernelVariant::new(false, KernelSwitches::default(), 0));
    let u = kernel_wgsl(&t, &KernelVariant::new(false, KernelSwitches::default(), F_UNITS));
    let hw = kernel_wgsl(&t, &KernelVariant::new(true, KernelSwitches::default(), 0));
    assert!(!sw.contains("trace_units") && !hw.contains("trace_units") && !hw.contains("fn trace_procs("));
    assert_eq!((u.matches("fn trace_units(").count(), u.matches("hit = trace_units(").count()), (1, 1));
    let stacks = |s: &str| (s.matches("var<private> stack: array<u32, 64>").count(), s.matches("var stack: array<u32, 48>").count());
    assert_eq!((stacks(&sw), stacks(&u)), ((0, 1), (1, 1)));
}

/// With nothing set, every platform but Android opens the device as it was before the options existed: no
/// pipeline cache, the kernel's source the files (`every_kernel_variant_is_valid` prints the default variants'
/// hashes). Android's defaults are the tables read whole and the switches its GPUs needed; the environment
/// overrides either way, and the merged layout never has the views.
#[test]
fn the_options_default_to_the_device_as_written() {
    let vars = |set: &'static [(&'static str, &'static str)]| move |name: &str| set.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string());
    let desktop = GpuOptions::from_vars(&vars(&[]), false);
    assert_eq!(desktop, GpuOptions::default());
    assert_eq!(desktop.kernel, KernelSwitches { strict: false, cutout_lite: 0, last_direct: false, last_sun: false, light_pick: false });
    assert!(desktop.table_views_on(false, false));
    for hwrt in [false, true] {
        assert!(KernelVariant::new(hwrt, desktop.kernel, 0).flags().iter().all(|&(name, on)| on == (name == "hwrt" && hwrt)));
    }
    let android = GpuOptions::from_vars(&vars(&[]), true);
    assert_eq!(android.kernel, KernelSwitches { strict: true, cutout_lite: 1, last_direct: true, last_sun: false, light_pick: false });
    // `sun`: the directional lights alone at the last vertex, in place of all of them, on either platform.
    let sun = GpuOptions::from_vars(&vars(&[("THREERT_LAST_DIRECT", "sun")]), true);
    assert_eq!((sun.kernel.last_direct, sun.kernel.last_sun), (false, true));
    assert_eq!((android.table_views, android.pipeline_cache.clone()), (None, None));
    // Android reads the tables whole; with the views asked for, the views.
    assert!(!android.table_views_on(false, true));
    let views = GpuOptions::from_vars(&vars(&[("THREERT_TABLE_VIEWS", "1")]), true);
    assert!(views.table_views_on(false, true) && !views.table_views_on(true, true));
    // Set: what is asked, on either platform.
    let off = GpuOptions::from_vars(&vars(&[("THREERT_KERNEL_STRICT", "0"), ("THREERT_CUTOUT_LITE", "0"), ("THREERT_LAST_DIRECT", "0")]), true);
    assert_eq!(off.kernel, KernelSwitches::default());
    let on = GpuOptions::from_vars(&vars(&[("THREERT_CUTOUT_LITE", "2"), ("THREERT_LIGHT_PICK", "1"), ("THREERT_PIPELINE_CACHE", "/data/cache/pipelines")]), false);
    // Elsewhere the views unless asked otherwise.
    assert!(on.table_views_on(false, false) && !on.table_views_on(true, false));
    let whole = GpuOptions::from_vars(&vars(&[("THREERT_TABLE_VIEWS", "0")]), false);
    assert!(!whole.table_views_on(false, false));
    assert_eq!(on.kernel, KernelSwitches { strict: false, cutout_lite: 2, last_direct: false, last_sun: false, light_pick: true });
    assert_eq!(on.pipeline_cache.as_deref(), Some(std::path::Path::new("/data/cache/pipelines")));
    assert_eq!(GpuOptions::from_vars(&vars(&[("THREERT_PIPELINE_CACHE", "")]), true).pipeline_cache, None);
    assert_eq!(GpuOptions::from_vars(&vars(&[("THREERT_TIER", "native")]), false).tier, Some(PipelineTier::Native));
    assert_eq!(GpuOptions::from_vars(&vars(&[("THREERT_TIER", "web")]), false).tier, Some(PipelineTier::WebCompat));
    assert_eq!(GpuOptions::from_vars(&vars(&[("THREERT_TIER", "web-compat")]), false).tier, Some(PipelineTier::WebCompat));
    assert_eq!(GpuOptions::from_vars(&vars(&[("THREERT_TIER", "auto")]), false).tier, None);
    // The light tiles: everywhere but Android unless asked.
    assert_eq!([light_tiles_of(None, false), light_tiles_of(None, true), light_tiles_of(Some("1"), true), light_tiles_of(Some("0"), false)], [true, false, true, false]);
    // (And the environment map's light sampling, which is the scene's preparation's: lib.rs `env_nee_on`.)
    assert_eq!([crate::env_nee_of(None, false), crate::env_nee_of(None, true), crate::env_nee_of(Some("1"), true), crate::env_nee_of(Some("0"), false)], [true, false, true, false]);
}

/// The other shader files are WGSL as the specification writes it: wesl's parser is as strict as a browser's
/// (Chrome's Tint) where naga is not. naga took `a * b ^ c`, which WGSL's grammar forbids (a bitwise operator's
/// operands are unary expressions): the scene library's surface materials and both particle passes would not
/// compile in a browser until 2026-11-14. (The kernel's files: `every_kernel_variant_is_valid`.)
#[test]
fn the_other_shaders_are_wgsl_as_the_specification_writes_it() {
    wesl_wgsl(crate::live::live_source(), &[], &[]);
    for src in [include_str!("../../shaders/particles.wgsl"), include_str!("../../shaders/gpu_particles.wgsl")] {
        wesl_wgsl(&[RECORDS, src].concat(), &[], &[]);
    }
    wesl_wgsl(include_str!("../../shaders/grid_sim.wgsl"), &[], &[]);
    wesl_wgsl(include_str!("../../shaders/post_fx.wgsl"), &[], &[]);
    wesl_wgsl(include_str!("../../shaders/skin.wgsl"), &[], &[]);
    wesl_wgsl(include_str!("../../shaders/leaf_gather.wgsl"), &[], &[]);
}

/// The kernel is compiled with its loops bounded and nothing else checked, unless asked.
#[test]
fn the_kernels_loops_are_bounded() {
    let of = |v| { let c = kernel_checks_of(v); (c.force_loop_bounding, c.bounds_checks, c.ray_query_initialization_tracking) };
    assert_eq!([of(None), of(Some(0)), of(Some(1)), of(Some(2)), of(Some(12))], [(true, false, false), (false, false, false), (true, true, true), (false, true, false), (true, false, true)]);
}

/// The skinning pass is valid WGSL, and its block size and dispatch row are the ones the CPU lays its work out by.
#[test]
fn the_skinning_pass_is_valid_and_its_sizes_are_the_cpus() {
    let src = include_str!("../../shaders/skin.wgsl");
    let module = naga::front::wgsl::parse_str(src).expect("skin.wgsl parses");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("skin.wgsl validates");
    assert!(src.contains(&format!("@compute @workgroup_size({SKIN_BLOCK})")) && src.contains(&format!("const ROW: u32 = {SKIN_ROW}u;")));
    assert_eq!((std::mem::size_of::<SkinJob>(), std::mem::size_of::<crate::skin::SkinCorner>(), std::mem::size_of::<crate::skin::PaletteRows>()), (16, 64, 48));
    // (The pass that takes the leaves again after it: the same blocks and rows.)
    let src = include_str!("../../shaders/leaf_gather.wgsl");
    let module = naga::front::wgsl::parse_str(src).expect("leaf_gather.wgsl parses");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("leaf_gather.wgsl validates");
    assert!(src.contains(&format!("@compute @workgroup_size({SKIN_BLOCK})")) && src.contains(&format!("const ROW: u32 = {SKIN_ROW}u;")));
    assert_eq!(std::mem::size_of::<LeafJob>(), 16);
}

/// Each switch changes what it says, under both traversals (that every combination is valid WGSL:
/// `every_kernel_variant_is_valid`). Strict guards every ray query the hardware kernel makes; software traversal
/// has none and takes only `env_pdf`'s index; the cutout switches are hardware traversal's.
#[test]
fn the_kernel_switches_change_what_they_say() {
    let t = kernel_template();
    let v = |hwrt: bool, k: KernelSwitches| kernel_wgsl(&t, &KernelVariant::new(hwrt, k, 0));
    for hwrt in [false, true] {
        let plain = v(hwrt, KernelSwitches::default());
        let strict = v(hwrt, KernelSwitches { strict: true, ..Default::default() });
        let queries = strict.matches("rayQueryInitialize(").count();
        assert_eq!(queries, if hwrt { 2 } else { 0 });
        assert_eq!(strict.matches("ray_bad(o, d, tmax").count(), queries, "every ray query is guarded");
        assert_eq!(strict.matches("fn ray_bad(").count(), hwrt as usize);
        assert!(!strict.contains("env_cdf_at(y - 1u)") && !strict.contains("env_cdf_at(base + x - 1u)") && plain.contains("env_cdf_at(y - 1u)"));
        let lit = v(hwrt, KernelSwitches { strict: true, cutout_lite: 2, last_direct: true, last_sun: false, light_pick: true });
        assert_eq!(lit.matches("radiance += dz;").count(), 1);
        assert!(!lit.contains("fn sun_light("), "last_direct takes the directional lights already");
        let sun = v(hwrt, KernelSwitches { last_sun: true, ..Default::default() });
        assert_eq!((sun.matches("radiance += dz;").count(), sun.matches("fn sun_light(").count(), sun.matches("sun_light(s, lobes(").count()), (1, 1, 1));
        assert!(!plain.contains("sun_light"));
        assert_eq!(lit.matches("env_on = take_env && has_env && !lights_only && dl_part != DL_SAMPLED;").count(), 1);
        assert_eq!(lit.contains("let steps = 4u;"), hwrt);
        assert_eq!(v(hwrt, KernelSwitches { cutout_lite: 2, ..Default::default() }) == plain, !hwrt);
    }
}

/// The order of a layout's entries and of a bind group's is not the device's to see: wgpu puts both in binding
/// order before its backend gets them (wgpu-core 30: `bgl::EntryMap::from_entries` sorts a layout's, and
/// `create_bind_group` its entries), and takes two layouts of the same entries as one. So the kernel's layout,
/// whose acceleration structure (binding 13) is pushed last, needs no sorting here for a driver that minds the
/// order. Held on this machine's GPU: a bind group made of one order runs with a pipeline laid out in another,
/// without a validation error, and each binding reads its own buffer. (Skipped without a GPU.)
#[test]
fn wgpu_takes_bind_group_entries_in_any_order() {
    let g = match Gpu::new_with(GpuOptions::default()) {
        Ok(g) => g,
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let d = &g.device;
    let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
    let (uni, read, write) = (entry(0, wgpu::BufferBindingType::Uniform), entry(5, wgpu::BufferBindingType::Storage { read_only: true }), entry(9, wgpu::BufferBindingType::Storage { read_only: false }));
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
    let ordered = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[uni, read, write] });
    let shuffled = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[write, uni, read] });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<uniform> a: vec4<u32>;\n@group(0) @binding(5) var<storage, read> b: array<u32>;\n@group(0) @binding(9) var<storage, read_write> c: array<u32>;\n@compute @workgroup_size(1) fn main() { c[0] = a.x; c[1] = b[0]; }\n".into()),
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&ordered)], immediate_size: 0 });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&layout), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let buf = |words: [u32; 4], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&words), usage });
    let (a, b, c) = (buf([11, 0, 0, 0], wgpu::BufferUsages::UNIFORM), buf([22, 0, 0, 0], wgpu::BufferUsages::STORAGE), buf([0; 4], wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC));
    fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
    }
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &shuffled, entries: &[e(9, &c), e(5, &b), e(0, &a)] });
    let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&c, 0, &out, 0, 16);
    g.queue.submit([enc.finish()]);
    assert!(pollster::block_on(scope.pop()).is_none(), "a layout's entries in another order are another layout to wgpu");
    out.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let words: Vec<u32> = bytemuck::cast_slice(&out.slice(..).get_mapped_range().unwrap()).to_vec();
    assert_eq!(words[..2], [11, 22]);
}

/// Features outside F_SOURCE are `FEAT` bits, not source: the kernel's text is the same for each, and
/// what they switch is fixed when a pipeline sets `FEAT` (naga's override processing; `OBJECT_STRIDE` from F_TINT).
#[test]
fn scene_features_are_feat_bits() {
    let t = kernel_template();
    let v = |f: u32| kernel_wgsl(&t, &KernelVariant::new(false, KernelSwitches::default(), f));
    let base = v(0);
    for f in [F_TINT, F_UNLIT, F_BACKGROUND, F_VCOLOR, F_GRID] {
        assert_eq!(v(f), base, "{f:#x}");
    }
    assert_ne!(v(F_UNITS), base);
    assert!(!base.contains("interior_cross(interiors"));
    assert!(v(F_INTERIOR).contains("interior_cross(interiors"));
    let m = naga::front::wgsl::parse_str(&base).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap();
    for (feat, stride) in [(0, 3.0), (F_TINT, 4.0)] {
        let c = naga::back::PipelineConstants::from([("LIVE".to_string(), 0.0), ("FEAT".to_string(), feat as f64)]);
        let (m, _) = naga::back::pipeline_constants::process_overrides(&m, &info, None, &c).unwrap();
        let (_, k) = m.constants.iter().find(|(_, k)| k.name.as_deref() == Some("OBJECT_STRIDE")).expect("OBJECT_STRIDE");
        assert_eq!(m.global_expressions[k.init], naga::Expression::Literal(naga::Literal::U32(stride as u32)));
    }
}
