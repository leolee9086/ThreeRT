#[test]
#[ignore = "需要 GPU，显式执行时设备不可用即失败"]
fn rgb_flight_and_phase() {
    let g = crate::gpu::Gpu::new_with(crate::gpu::GpuOptions::default()).unwrap();
    let d = &g.device;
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
    let n = 32768u32 * 3;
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
