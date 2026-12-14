// 均匀实体内部，距离用米，吸收和散射系数均为非负的每米值。
struct InteriorFlight {
    distance_m: f32,
    scatter: bool,
    weight: vec3<f32>,
}

// u.x 均匀选通道，u.y 采样光学距离，均为 [0,1)。零消光通道可直接逃逸。
// 碰撞密度和穿界概率质量必须分开归一化；不能以平均消光替代 RGB 透射。
fn interior_distance(rate: vec3<f32>, u: vec2<f32>, limit: f32) -> f32 {
    let k = rate[min(2u, u32(3.0*u.x))];
    if (k <= 0.0) { return limit; }
    return min(limit, -log(1.0-u.y)/k);
}

fn interior_flight(a: vec3<f32>, s: vec3<f32>, boundary_m: f32, u: vec2<f32>) -> InteriorFlight {
    var t = boundary_m;
    if (any(s > vec3<f32>(0.0))) { t = interior_distance(a+s,u,boundary_m); }
    return interior_event(a,s,t,t<boundary_m);
}

fn interior_event(a: vec3<f32>, s: vec3<f32>, t: f32, collision: bool) -> InteriorFlight {
    let rate = a+s;
    if (all(s == vec3<f32>(0.0))) { return InteriorFlight(t,false,exp(-a*t)); }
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

// 边界 ID 与介质 ID 分离，同一材质的两个实例可独立退出。0 号介质代表外部。
// 私有工作集容量只约束同时重叠的实体数，不是路径长度；异常返回状态，禁止静默覆盖。
const INTERIOR_SLOTS: u32 = 8u;
struct InteriorLayer { boundary: u32, medium: u32, priority: u32, ior: f32 }
struct InteriorSet { layers: array<InteriorLayer, INTERIOR_SLOTS>, count: u32 }
struct InteriorCrossing {
    after: InteriorSet,
    eta_i_over_t: f32,
    changed: bool,
    status: u32, // 0 成功，1 进出不匹配，2 容量不足
}
fn interior_top(state: InteriorSet) -> InteriorLayer {
    var top = InteriorLayer(0u,0u,0xffffffffu,1.0);
    for (var j=0u; j<state.count; j++) {
        let layer = state.layers[j];
        // 小值优先；同级时最近进入者优先。删除中间层必须保持剩余顺序。
        if (layer.priority <= top.priority) { top = layer; }
    }
    return top;
}

// 只计算候选。反射（包括全反射）沿用原集合；透射或被高优先级遮蔽的边界才提交 after。
fn interior_cross(state: InteriorSet, layer: InteriorLayer, entering: bool) -> InteriorCrossing {
    var pos = state.count;
    for (var j=0u; j<state.count; j++) {
        // 一个硬件实例可合批多个封闭材质。不能把实例号当成唯一边界，
        // 也不能只比材质：不同实例可共享同一个介质。直接比较二元组，避免哈希冲突。
        let active_layer = state.layers[j];
        if (active_layer.boundary == layer.boundary && active_layer.medium == layer.medium) {
            pos=j; break;
        }
    }
    if (entering == (pos < state.count)) { return InteriorCrossing(state,1.0,false,1u); }
    var next = state;
    if (entering) {
        if (state.count == INTERIOR_SLOTS) { return InteriorCrossing(state,1.0,false,2u); }
        next.layers[pos] = layer;
        next.count++;
    } else {
        next.count--;
        for (var j=pos; j<next.count; j++) { next.layers[j]=state.layers[j+1u]; }
    }
    let a = interior_top(state);
    let b = interior_top(next);
    return InteriorCrossing(next,a.ior/b.ior,a.medium!=b.medium,0u);
}
