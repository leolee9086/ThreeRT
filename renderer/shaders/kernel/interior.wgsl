// 均匀实体内部，距离用米，吸收和散射系数均为非负的每米值。
struct InteriorFlight {
    distance_m: f32,
    scatter: bool,
    weight: vec3<f32>,
}

// u.x 均匀选通道，u.y 采样光学距离，均为 [0,1)。零消光通道可直接逃逸。
// 碰撞密度和穿界概率质量必须分开归一化；不能以平均消光替代 RGB 透射。
fn interior_flight(a: vec3<f32>, s: vec3<f32>, boundary_m: f32, u: vec2<f32>) -> InteriorFlight {
    let rate = a + s;
    if (all(s == vec3<f32>(0.0))) {
        return InteriorFlight(boundary_m, false, exp(-a * boundary_m));
    }
    let k = rate[min(2u, u32(3.0 * u.x))];
    var t = boundary_m;
    if (k > 0.0) {
        t = min(boundary_m, -log(1.0 - u.y) / k);
    }
    let collision = t < boundary_m;
    // 提取共用指数，长光程下避免分子、分母同时下溢。
    let m = min(rate.x, min(rate.y, rate.z));
    let tr = exp(-(rate - vec3<f32>(m)) * t);
    let density = select(tr, rate * tr, collision);
    let numerator = select(tr, s * tr, collision);
    return InteriorFlight(t, collision, (numerator / dot(density, vec3<f32>(1.0))) * 3.0);
}

// HG 逆分布。按 g 的符号镜像，重排 1-cos 避免 g 接近零时相近数相减再除以 g。
fn interior_hg_cos(g: f32, u: f32) -> f32 {
    let h = abs(g);
    let x = select(2.0*u-1.0, 1.0-2.0*u, g < 0.0);
    let d = 1.0 + h*x;
    let z = (1.0-h)/d;
    let c = 1.0 - 0.5*z*z*(1.0-x)*(2.0+h*(1.0+x));
    return clamp(select(c, -c, g < 0.0), -1.0, 1.0);
}
