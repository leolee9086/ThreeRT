// 每组连续 65536 条，所有材质复用同一组起始种子。
@group(0) @binding(0) var<storage,read_write> out:array<vec4<f32>>;
@group(0) @binding(1) var acc:acceleration_structure;
fn rnd(s:ptr<function,u32>)->f32 {
    *s=(*s)*747796405u+2891336453u;
    let v=(((*s)>>(((*s)>>28u)+4u))^(*s))*277803737u;
    return (f32(((v>>22u)^v)>>9u)+0.5)/8388608.0;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
    let k=id.x/65536u; var seed=id.x%65536u+3271u;
    let ior=select(1.5,1.,k==0u);
    let s=vec3<f32>(array<f32,6>(3.,0.,3.,12.,12.,12.)[k]);
    let a=vec3<f32>(select(0.,0.5,k==5u));
    let g=select(0.,0.8,k==4u);
    let x=rnd(&seed); let y=rnd(&seed);
    // 与内反射一致，起点置于入射面内侧，避免 t=0 再命中入口三角形。
    // 仅此 1 m 测试盒：1e-7 时硬件在 x=0 面发生反向自交。
    // 用单位尺度的 8 个 f32 ULP，不能作为任意场景的固定世界偏移。
    let inset=8.0/8388608.0;
    var p=vec3<f32>(x,y,inset); var d=vec3<f32>(0,0,1);
    var counts=vec4<f32>(0.); var weight=1.; var killed=0.;
    for(var j=0u;j<2048u;j++){
        if(j>=8u){
            let q=min(weight,0.99);
            if(rnd(&seed)>=q){ killed=1.; weight=0.; break; }
            weight/=q;
        }
        if(j==2047u){out[id.x*3u+1u]=vec4<f32>(p,-1.);return;}
        counts.x+=1.;
        let u=rnd(&seed); let v=rnd(&seed);
        let limit=interior_distance(a+s,vec2<f32>(u,v),4.);
        var rq:ray_query;
        rayQueryInitialize(&rq,acc,RayDesc(1u,255u,0.,limit,p,d));
        rayQueryProceed(&rq);
        let hit=rayQueryGetCommittedIntersection(&rq);
        let scatter=hit.kind==0u;
        // 单位立方体内任意弦长不超过 sqrt(3)，超出说明漏交。
        if(scatter && limit>1.733){out[id.x*3u+1u]=vec4<f32>(p,-2.);return;}
        let f=interior_event(a,s,select(hit.t,limit,scatter),scatter);
        p+=d*f.distance_m; weight*=f.weight.x;
        if(scatter){
            counts.y+=1.;
            let ct=interior_hg_cos(g,rnd(&seed)); let az=6.28318530718*rnd(&seed);
            let axis=select(vec3<f32>(0,0,1),vec3<f32>(1,0,0),abs(d.z)>0.9);
            let b=normalize(cross(axis,d));
            d=normalize(d*ct+sqrt(max(0.,1.-ct*ct))*(b*cos(az)+cross(d,b)*sin(az)));
            continue;
        }
        // unit_cube 每个轴负、正面各两个三角形，法向指向内部。
        let axis=hit.primitive_index/4u;
        var n=vec3<f32>(0.); n[axis]=select(1.,-1.,(hit.primitive_index&2u)!=0u);
        let ct=-dot(d,n);
        if(ct<=0.){out[id.x*3u+1u]=vec4<f32>(p,-3.);return;}
        if(ior==1.){break;}
        if(all(refract(d,n,ior)==vec3<f32>(0.))){ counts.z+=1.; }
        else if(rnd(&seed)<fresnel_dielectric(ct,1./ior)){ counts.w+=1.; }
        else {break;}
        d=reflect(d,n); p[axis]=select(1.-inset,inset,n[axis]>0.);
    }
    out[id.x*3u]=counts;
    out[id.x*3u+1u]=vec4<f32>(killed,weight,1.,0.);
}
