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
    let water=InteriorLayer(2u,2u,1u,1.333);
    let ice=InteriorLayer(3u,3u,0u,1.31);
    let a=interior_cross(state,wall,true);
    let b=interior_cross(a.after,water,true);
    let c=interior_cross(b.after,wall,false);
    let e=interior_cross(c.after,ice,true);
    let f=interior_cross(e.after,ice,false);
    let h=interior_cross(f.after,water,false);
    out[3u*i]=vec4<f32>(a.eta_i_over_t,c.eta_i_over_t,e.eta_i_over_t,h.eta_i_over_t);
    let bad=interior_cross(c.after,water,true);
    let miss=interior_cross(state,wall,false);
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
fn dispatch(src: &str, n: u32) -> Vec<f32> {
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
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buf.as_entire_binding(),
        }],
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
