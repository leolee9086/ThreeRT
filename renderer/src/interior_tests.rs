#[test]
#[ignore = "需要 GPU，显式执行时设备不可用即失败"]
fn rgb_flight_and_phase() {
    let src = concat!(
        include_str!("../shaders/kernel/interior.wgsl"),
        r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i=id.x;
    let u=(f32(i/3u)+0.5)/32768.0;
    let xi=vec2<f32>((f32(i%3u)+0.5)/3.0,u);
    let a=vec3<f32>(0.0,0.25,1.5);
    let s=vec3<f32>(0.0,0.75,0.5);
    let f=interior_flight(a,s,2.0,xi);
    let b=interior_flight(a,vec3<f32>(0.0),2.0,xi);
    out[3u*i]=vec4<f32>(f.weight,select(0.0,1.0,f.scatter));
    out[3u*i+1u]=vec4<f32>(b.weight,f.distance_m);
    out[3u*i+2u]=vec4<f32>(interior_hg_cos(-0.8,u),interior_hg_cos(0.0,u),interior_hg_cos(0.0005,u),interior_hg_cos(0.8,u));
}
"#
    );
    check_flight(src);
}

// 独立验收：折射率匹配的单位厚平板，余弦加权入射。无吸收时平均路程应为 4V/S=2。
// 路径长度截断只作测试故障报警，未逃逸样本不能从统计中剔除。
#[test]
#[ignore = "需要 GPU，显式执行时设备不可用即失败"]
fn nested_media_and_slab_walk() {
    let src = concat!(
        include_str!("../shaders/kernel/interior.wgsl"),
        r#"
@group(0) @binding(0) var<storage,read_write> out:array<vec4<f32>>;
fn uniform01(p:ptr<function,u32>)->f32 {
    *p = (*p)*747796405u+2891336453u;
    let v = (((*p) >> (((*p)>>28u)+4u))^(*p))*277803737u;
    return f32(((v>>22u)^v)>>8u)*(1.0/16777216.0);
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;
    var state:InteriorSet;
    let wall=InteriorLayer(1u,1u,0u,1.5);
    // 玻璃和水在同一硬件实例中，仍需支持玻璃先退出。
    let water=InteriorLayer(1u,2u,1u,1.333);
    let ice=InteriorLayer(3u,3u,0u,1.31);
    let a=interior_cross(state,wall,true);
    let b=interior_cross(a.after,water,true);
    let c=interior_cross(b.after,wall,false);
    let e=interior_cross(c.after,ice,true);
    let f=interior_cross(e.after,ice,false);
    let h=interior_cross(f.after,water,false);
    out[3u*i]=vec4<f32>(a.eta_i_over_t,c.eta_i_over_t,e.eta_i_over_t,h.eta_i_over_t);
    let bad=interior_cross(c.after,water,true);
    // 实例号相同但介质不符的退出不得误删水层。
    let miss=interior_cross(c.after,wall,false);
    var full:InteriorSet;
    for(var j=0u;j<INTERIOR_SLOTS;j++){full=interior_cross(full,InteriorLayer(j+10u,2u,1u,1.333),true).after;}
    let overflow=interior_cross(full,wall,true);
    let ok=!b.changed && c.changed && h.after.count==0u && interior_top(c.after).medium==2u && bad.status==1u && miss.status==1u && overflow.status==2u && overflow.after.count==INTERIOR_SLOTS;
    out[3u*i+1u]=vec4<f32>(select(0.,1.,ok),f.eta_i_over_t,b.eta_i_over_t,f32(b.after.count));
    var seed=i+1u;
    var mu=sqrt(uniform01(&seed));
    var z=0.0;var total=0.0;var escaped=0.0;var steps=0u;
    let g=select(0.0,0.7,(i&1u)==1u);
    for(var j=0u;j<256u;j++){
        var limit=1e30;
        if(mu>0.){limit=(1.-z)/mu;}else if(mu<0.){limit=-z/mu;}
        let channel=uniform01(&seed);let distance_u=uniform01(&seed);
        let flight=interior_flight(vec3<f32>(0.),vec3<f32>(2.),limit,vec2<f32>(channel,distance_u));
        total+=flight.distance_m;
        if(!flight.scatter){escaped=1.;break;}
        steps++;z=clamp(z+mu*flight.distance_m,0.,1.);
        let ct=interior_hg_cos(g,uniform01(&seed));
        let phi=6.28318530718*uniform01(&seed);
        mu=clamp(mu*ct+sqrt(max(0.,(1.-mu*mu)*(1.-ct*ct)))*cos(phi),-1.,1.);
    }
    out[3u*i+2u]=vec4<f32>(total,f32(steps),escaped,select(0.,1.,mu>0.));
}
"#
    );
    let words = dispatch(src, 131072);
    let mut sums = [[0f64; 3]; 2];
    for (i, row) in words.chunks_exact(12).enumerate() {
        for (&got, want) in row[..8].iter().zip([
            1. / 1.5,
            1.5 / 1.333,
            1.333 / 1.31,
            1.333,
            1.,
            1.31 / 1.333,
            1.,
            2.,
        ]) {
            assert!((got - want).abs() < 1e-5);
        }
        assert_eq!(row[10], 1.);
        for (k, j) in [8, 9, 11].into_iter().enumerate() {
            sums[i % 2][k] += row[j] as f64 / 65536.;
        }
    }
    println!("平均路程、碰撞次数、透过率 {sums:?}");
    for [length, steps, _] in sums {
        assert!((length - 2.).abs() < 0.04 && (steps - 4.).abs() < 0.08);
    }
    assert!(sums[1][2] > sums[0][2]);
}

// 显式三角形 BLAS/TLAS，实例编号来自求交结果，不用解析盒子决定散射或逃逸。
fn unit_cube(g: &crate::gpu::Gpu) -> wgpu::Tlas {
    use wgpu::util::DeviceExt;
    use wgpu::*;
    assert!(g.hwrt);
    let d = &g.device;
    let mut points = Vec::<[f32; 3]>::new();
    for axis in 0..3 {
        for side in [0., 1.] {
            for [u, v] in [[0., 0.], [1., 0.], [1., 1.], [1., 1.], [0., 1.], [0., 0.]] {
                let mut p = [side, u, v];
                if side == 0. {
                    p.swap(1, 2);
                }
                p.rotate_right(axis);
                points.push(p);
            }
        }
    }
    let vertices = d.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&points),
        usage: BufferUsages::BLAS_INPUT,
    });
    let size = BlasTriangleGeometrySizeDescriptor {
        vertex_format: VertexFormat::Float32x3,
        vertex_count: 36,
        index_format: None,
        index_count: None,
        flags: AccelerationStructureGeometryFlags::OPAQUE,
    };
    let flags = AccelerationStructureFlags::PREFER_FAST_TRACE;
    let update_mode = AccelerationStructureUpdateMode::Build;
    let blas = d.create_blas(
        &CreateBlasDescriptor {
            label: None,
            flags,
            update_mode,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size.clone()],
        },
    );
    let geom = BlasTriangleGeometry {
        size: &size,
        vertex_buffer: &vertices,
        first_vertex: 0,
        vertex_stride: 12,
        index_buffer: None,
        first_index: None,
        transform_buffer: None,
        transform_buffer_offset: None,
    };
    let entry = BlasBuildEntry {
        blas: &blas,
        geometry: BlasGeometries::TriangleGeometries(vec![geom]),
    };
    let mut top = d.create_tlas(&CreateTlasDescriptor {
        label: None,
        flags,
        update_mode,
        max_instances: 1,
    });
    top[0] = Some(TlasInstance::new(
        &blas,
        [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
        17,
        255,
    ));
    let mut enc = d.create_command_encoder(&Default::default());
    enc.build_acceleration_structures([&entry].into_iter(), [&top].into_iter());
    g.queue.submit([enc.finish()]);
    top
}

#[test]
#[ignore = "需要硬件光追设备"]
fn triangle_mesh_walk() {
    let src = concat!(
        "enable wgpu_ray_query; ",
        include_str!("../shaders/kernel/interior.wgsl"),
        r#"
@group(0) @binding(0) var<storage,read_write> out:array<vec4<f32>>;
@group(0) @binding(1) var acc:acceleration_structure;
fn rnd(s:ptr<function,u32>)->f32 {
    *s=(*s)*747796405u+2891336453u;
    let v=(((*s)>>(((*s)>>28u)+4u))^(*s))*277803737u;
    return (f32(((v>>22u)^v)>>9u)+0.5)/8388608.0;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;var seed=i+3271u;
    let x=rnd(&seed);let y=rnd(&seed);
    var p=vec3<f32>(x,y,0.0);
    let mu=sqrt(rnd(&seed));let phi=6.28318530718*rnd(&seed);
    var d=vec3<f32>(sqrt(1.-mu*mu)*vec2<f32>(cos(phi),sin(phi)),mu);
    let asym=select(0.,0.7,(i&1u)==1u);
    var state:InteriorSet;
    state=interior_cross(state,InteriorLayer(17u,1u,1u,1.),true).after;
    var length_m=0.;var collisions=0u;
    for(var step=0u;step<128u;step++){
        var rq:ray_query;
        rayQueryInitialize(&rq,acc,RayDesc(1u,255u,select(0.,1e-7,step==0u),4.,p,d));
        rayQueryProceed(&rq);
        let hit=rayQueryGetCommittedIntersection(&rq);
        if(hit.kind==0u){break;}
        let u=rnd(&seed);let v=rnd(&seed);
        let f=interior_flight(vec3<f32>(0.),vec3<f32>(3.),hit.t,vec2<f32>(u,v));
        p+=d*f.distance_m;length_m+=f.distance_m;
        if(!f.scatter){
            let exit=interior_cross(state,InteriorLayer(hit.instance_custom_data,1u,1u,1.),false);
            if(exit.status==0u && exit.after.count==0u){
                out[3u*i]=vec4<f32>(p,1.);
                out[3u*i+1u]=vec4<f32>(length_m,f32(collisions),f.weight.xy);
            }
            return;
        }
        collisions++;
        let ct=interior_hg_cos(asym,rnd(&seed));let az=6.28318530718*rnd(&seed);
        let axis=select(vec3<f32>(0,0,1),vec3<f32>(1,0,0),abs(d.z)>0.9);
        let a=normalize(cross(axis,d));
        d=normalize(d*ct+sqrt(max(0.,1.-ct*ct))*(a*cos(az)+cross(d,a)*sin(az)));
    }
}
"#
    );
    let rows = dispatch_with_mesh(src, 131072, true);
    let mut stats = [[0f64; 2]; 2];
    let mut lost = 0;
    for (i, r) in rows.chunks_exact(12).enumerate() {
        if r[3] != 1. {
            lost += 1;
            continue;
        }
        let dist = r[..3].iter().map(|x| (x - 0.5).abs()).fold(0f32, f32::max);
        assert!((dist - 0.5).abs() < 2e-5);
        for j in 0..2 {
            stats[i % 2][j] += r[4 + j] as f64 / 65536.;
        }
    }
    println!("三角网格平均路程和碰撞次数 {stats:?}，未闭合路径 {lost}");
    assert_eq!(lost, 0);
    // 立方体六面等价；单面均匀余弦入射的平均弦长仍为 4V/S。
    for [l, n] in stats {
        assert!((l - 2. / 3.).abs() < 0.015 && (n - 2.).abs() < 0.05);
    }
}
// 独立的工作量探针，不把计数器、回读或诊断上限放进生产着色器。
// 条件为法向已入射；入射和最终出射的 n² 因子抵消。
#[test]
#[ignore = "需要硬件光追设备"]
fn mesh_walk_tail() {
    const N: usize = 65536;
    let lighting = include_str!("../shaders/kernel/bsdf_lighting.wgsl");
    let start = lighting.find("fn fresnel_dielectric(").unwrap();
    let fresnel = lighting[start..].split_once("\n}").unwrap().0;
    let src = [
        "enable wgpu_ray_query; ",
        include_str!("../shaders/kernel/interior.wgsl"),
        fresnel,
        "\n}\n",
        include_str!("mesh_walk_tail.wgsl"),
    ]
    .concat();
    let cases = [
        "匹配 3",
        "玻璃 0",
        "玻璃 3",
        "玻璃 12",
        "玻璃 12 前向",
        "玻璃 12 吸收",
    ];
    let rows = dispatch_with_mesh(&src, (N * cases.len()) as u32, true);
    for (case, name) in cases.iter().enumerate() {
        let mut steps = Vec::with_capacity(N);
        let mut sums = [0.0f64; 6];
        let mut invalid = 0;
        for r in rows.chunks_exact(12).skip(case * N).take(N) {
            if r[6] != 1.0 || r[7] != 0.0 {
                if invalid < 3 {
                    eprintln!("{name} 失败坐标与状态 {:?}", &r[4..8]);
                }
                invalid += 1;
                continue;
            }
            assert_eq!(r[0], r[1] + r[2] + r[3] + 1.0 - r[4]);
            steps.push(r[0] as usize);
            for (s, &x) in sums.iter_mut().zip(r) {
                *s += x as f64;
            }
        }
        assert_eq!(invalid, 0, "{name} 未分类或达到诊断上限");
        // 32 条路径若锁步执行，以最长的一条决定组成本。不是 GPU 实测利用率。
        let slots: usize = steps
            .chunks_exact(32)
            .map(|g| 32 * g.iter().max().unwrap())
            .sum();
        let busy = sums[0] / slots as f64;
        steps.sort_unstable();
        let pct = [50, 95, 99, 100].map(|p| steps[(N * p).div_ceil(100) - 1]);
        let [mean, scatter, tir, reflect, rr, energy] = sums.map(|s| s / N as f64);
        println!(
            "{name}: 段数 {mean:.3} 分位50/95/99/最大 {pct:?} 散射 {scatter:.3} 全反射 {tir:.3} 反射 {reflect:.3} 轮盘 {rr:.4} 有效槽 {busy:.3} 能量 {energy:.5}"
        );
        if case == 0 {
            assert_eq!(tir + reflect, 0.0);
        }
        if case == 1 {
            assert_eq!(scatter + tir, 0.0);
            assert!((mean - 1.0 / 0.96).abs() < 0.004);
        }
        if case == 5 {
            assert!(energy > 0. && energy < 1.);
        } else {
            assert!((energy - 1.).abs() < 0.02);
        }
    }
}

fn dispatch(src: &str, n: u32) -> Vec<f32> {
    dispatch_with_mesh(src, n, false)
}
fn dispatch_with_mesh(src: &str, n: u32, mesh: bool) -> Vec<f32> {
    let g = crate::gpu::Gpu::new_with(crate::gpu::GpuOptions::default()).unwrap();
    let d = &g.device;
    let buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: n as u64 * 48,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: n as u64 * 48,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let top = mesh.then(|| unit_cube(&g));
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: buf.as_entire_binding(),
    }];
    if let Some(t) = &top {
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: t.as_binding(),
        });
    }
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n / 64, 1, 1);
    }
    enc.copy_buffer_to_buffer(&buf, 0, &read, 0, n as u64 * 48);
    g.queue.submit([enc.finish()]);
    read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let words: Vec<f32> =
        bytemuck::cast_slice(&read.slice(..).get_mapped_range().unwrap()).to_vec();
    words
}
fn check_flight(src: &str) {
    let n = 32768u32 * 3;
    let words = dispatch(src, n);
    let mut sums = [[0.0f64; 3]; 2];
    let mut moments = [0.0f64; 4];
    for row in words.chunks_exact(12) {
        assert!(row.iter().all(|x| x.is_finite()));
        assert!((0.0..=2.0).contains(&row[7]));
        for j in 0..3 {
            sums[row[3] as usize][j] += row[j] as f64 / n as f64;
            assert!((row[4 + j] as f64 - (-2.0 * [0.0f64, 0.25, 1.5][j]).exp()).abs() < 1e-6);
        }
        for j in 0..4 {
            moments[j] += row[8 + j] as f64 / n as f64;
        }
    }
    println!("穿界、散射 {sums:?}；方向一阶矩 {moments:?}");
    for j in 0..3 {
        let tr = (-2.0 * j as f64).exp();
        assert!((sums[0][j] - tr).abs() < 1e-4);
        assert!((sums[1][j] - (1.0 - tr) * [0., 0.75, 0.25][j]).abs() < 1e-4);
    }
    for (got, want) in moments.into_iter().zip([-0.8, 0., 0.0005, 0.8]) {
        assert!((got - want).abs() < 1e-5);
    }
}
