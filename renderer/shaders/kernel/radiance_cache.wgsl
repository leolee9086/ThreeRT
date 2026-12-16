// ------------------------------------------------------------------------------------------------
// World-space radiance cache (live; docs/ROADMAP.md § 1, step 1). Spatially hashed voxels, sized by distance to the
// camera (CACHE_ANGLE, rounded down to a power of two), x 6 normal directions. Each holds the cosine-weighted incident
// radiance (irradiance / π, direct + indirect) at its surfaces: a surface that ends a path there reflects its diffuse +
// directional specular albedo times that. Training paths start at those surfaces: white-Lambert next-event estimation
// plus one cosine-sampled ray per vertex, CACHE_DEPTH vertices deep, ending in the cache again (so it holds every
// bounce); each vertex's estimate is added. Sums are fixed point with stochastic rounding (`cache_acc`);
// `cache_resolve` folds them into `cache_val` once per frame.

const CACHE_SIZE: u32 = 262144u;     // entries, a power of two (gpu.rs CACHE_SIZE)
const CACHE_PROBE: u32 = 8u;         // linear probing window
const CACHE_ANGLE: f32 = 0.02;       // voxel size / distance to the camera
const CACHE_MIN_VOXEL: f32 = 0.0625; // m
const CACHE_FACE: f32 = 0.0625;      // a surface's key is taken this far (in voxels) in front of it
const CACHE_WARM: f32 = 4.0;         // samples before lookups trust an entry
const CACHE_TRAIN_MASK: u32 = 7u;    // 1 in 8 tiles of 8x4 pixels (one SIMD group: the others really skip) per frame
const CACHE_FRAME_CAP: u32 = 255u;   // samples per entry per frame (fixed-point headroom)
const CACHE_TRAIN_CLAMP: f32 = 4.0;  // training samples' clamp, in indirect clamps (cache_fixed's headroom)
const CACHE_DEPTH: u32 = 2u;         // vertices per training path
const CACHE_EVICT: f32 = 120.0;      // frames without samples before an entry is freed

// cache_keys[i]: checksum of the voxel key (0 = free). cache_acc[8i ..]: this frame's sums (fixed point) of the total
// r, g, b, of its indirect part r, g, b, and the sample count. cache_val[2i] = (irradiance / π, history samples),
// cache_val[2i + 1] = (its indirect part: all but the lights' samples there, the sky's light in it; frames since the
// last sample).
// (Declared with the trace's outputs, group 1, above `resolve_bound`.)

fn cache_on() -> bool { return LIVE && P.cache.x > 0.5; }
fn cache_adaptive() -> bool { return P.cache.x > 1.5; }
fn adaptive_finish_on() -> bool { return (P.procs.x & 2u) != 0u; }

fn cache_raw_lvl(p: vec3<f32>) -> f32 {
    let fov_s = select(1.0, clamp(P.cam_pos.w / 0.42, 0.25, 1.5), cache_adaptive());
    return log2(max(length(p - P.cam_pos.xyz) * CACHE_ANGLE * fov_s, CACHE_MIN_VOXEL));
}

fn cache_dir_code(ng: vec3<f32>) -> u32 {
    if (cache_adaptive()) {
        // 26-direction ternary normal bucket: separates 45-degree slopes, chamfers, and curved sides from cardinal walls
        // while keeping < 24.6-degree gentle curvature unified; globally invariant across all integer cascade levels.
        let nq = vec3<i32>(round(clamp(ng, vec3<f32>(-1.0), vec3<f32>(1.0)) * 1.2)) + vec3<i32>(1);
        return 64u | u32(nq.x + nq.y * 3 + nq.z * 9);
    }
    let a = abs(ng);
    let axis = select(select(2u, 1u, a.y >= a.z), 0u, a.x >= a.y && a.x >= a.z);
    let neg = select(select(ng.z, ng.y, axis == 1u), ng.x, axis == 0u) < 0.0;
    return axis * 2u + u32(neg);
}

fn cache_key_q(q: vec3<i32>, lvl: i32, dir_code: u32) -> vec2<u32> {
    let qu = bitcast<vec3<u32>>(q);
    let tag = select((u32(lvl + 64) << 3u) | dir_code, (u32(lvl + 64) << 7u) | dir_code, cache_adaptive());
    let h = pcg(qu.x ^ pcg(qu.y ^ pcg(qu.z ^ pcg(tag))));
    let c = pcg((qu.x * 73856093u) ^ (qu.y * 19349663u) ^ (qu.z * 83492791u) ^ (tag * 2654435761u)) | 1u;
    return vec2<u32>(h, c);
}

fn cache_key_lvl(p: vec3<f32>, ng: vec3<f32>, lvl: i32) -> vec2<u32> {
    let q = vec3<i32>(floor(p * exp2(f32(-lvl)) + ng * CACHE_FACE));
    return cache_key_q(q, lvl, cache_dir_code(ng));
}

fn cache_encode_prox(prox: f32) -> f32 {
    return clamp(prox, 0.0, 1.0) * 0.992 + 0.002;
}

fn cache_decode_prox(iw: f32) -> f32 {
    let f = fract(iw);
    return select(0.0, clamp((f - 0.002) / 0.992, 0.0, 1.0), f >= 0.001);
}

// (slot hash, checksum) of the voxel holding p, on the side ng faces most.
fn cache_key(p: vec3<f32>, ng: vec3<f32>) -> vec2<u32> {
    return cache_key_at(p, ng, 0.0);
}

// The key `step` levels coarser (negative: finer) than p's own. The voxel is the one just in front of the surface
// (CACHE_FACE): a floor at y = 0 lies on a face of every level's voxels, and the rounding of its hits put them on
// either side, two keys sharing its samples (a floor's bounce 16 % dark at 160 x 90 for 11 % a little higher up).
fn cache_key_at(p: vec3<f32>, ng: vec3<f32>, step: f32) -> vec2<u32> {
    let lvl = i32(floor(cache_raw_lvl(p) + step));
    return cache_key_lvl(p, ng, lvl);
}

// Slot of voxel `k`; 0xffffffff when absent (or, inserting, when its probe window is full). Lookups scan the whole
// window: eviction leaves holes in it.
fn cache_find(k: vec2<u32>, insert: bool) -> u32 {
    var free = 0xffffffffu;
    for (var i = 0u; i < CACHE_PROBE; i++) {
        let s = (k.x + i) & (CACHE_SIZE - 1u);
        let c = cache_key_load(s);
        if (c == k.y) { return s; }
        if (c == 0u && free == 0xffffffffu) { free = s; }
    }
    if (!insert || P.cache.z < 0.0 || free == 0xffffffffu) { return 0xffffffffu; }
    if (cache_key_claim(free, k.y)) { return free; }
    return 0xffffffffu;
}

fn cache_entry(k: vec2<u32>, indirect: bool) -> vec4<f32> {
    let i = cache_find(k, false);
    if (i == 0xffffffffu) { return vec4<f32>(0.0); }
    let v = cache_val_load(i * 2u);
    let w = floor(v.w);
    if (indirect) { return vec4<f32>(cache_val_load(i * 2u + 1u).rgb, w); }
    return vec4<f32>(v.rgb, w);
}

// 同法线、同一切平面不意味着两个缓存格连通。仅对已有数据的跨格插值测试短线段。
// 这里决定能否借用估计值，不计算透光率；透明界面也保守地中止共享。
// 同格没有独立的位置记录，不能据此保证格内无串色。
fn cache_tap_visible(p: vec3<f32>, ng: vec3<f32>, tap: vec3<f32>, q: vec3<i32>, inv_cell: f32) -> bool {
    if (all(q == vec3<i32>(floor(p * inv_cell + ng * CACHE_FACE)))) { return true; }
    let delta = tap - p;
    let dist = length(delta);
    if (dist == 0.0) { return true; }
    let origin = offset_origin(p, ng);
    @if(hwrt) {
        // 只有三角形时，只读是否命中；不解码材质、实例行，也不写 hit_row。
        // 和原查询一样强制不透明，不能借用会穿过遮罩的普通阴影遍历。
        @if(runtime_view) {
            let dir = delta / dist;
            @if(strict) if (ray_bad(origin, dir, dist)) { return true; }
            var rq: ray_query;
            rayQueryInitialize(&rq, acc, RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xffu, 0.0, dist, origin, dir));
            rayQueryProceed(&rq);
            return rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE;
        }
        @if(!runtime_view) {
            let saved_row = hit_row;
            let h = trace_opaque(origin, delta / dist, 0.0, dist, 0xffu, true, false);
            hit_row = saved_row;
            return h.tri == 0xffffffffu;
        }
    }
    @if(!hwrt) { return trace(origin, delta / dist, dist, TRACE_ANY).tri == 0xffffffffu; }
}

// 剔除不可达邻格后重新归一化，避免将缺失的样本当作黑色能量。
fn cache_sample_plane_d(p: vec3<f32>, ng: vec3<f32>, lvl: i32, dir_code: u32, indirect: bool) -> vec4<f32> {
    let cell = exp2(f32(lvl));
    let inv_cell = exp2(f32(-lvl));
    let a = abs(ng);
    let sng = select(vec3<f32>(-1.0), vec3<f32>(1.0), ng >= vec3<f32>(0.0)) * max(a, vec3<f32>(0.5));
    var t1: vec3<f32>;
    var t2: vec3<f32>;
    var uv: vec2<f32>;
    if (a.x >= a.y && a.x >= a.z) {
        t1 = vec3<f32>(-ng.y / sng.x, 1.0, 0.0);
        t2 = vec3<f32>(-ng.z / sng.x, 0.0, 1.0);
        uv = p.yz * inv_cell;
    } else if (a.y >= a.z) {
        t1 = vec3<f32>(1.0, -ng.x / sng.y, 0.0);
        t2 = vec3<f32>(0.0, -ng.z / sng.y, 1.0);
        uv = p.xz * inv_cell;
    } else {
        t1 = vec3<f32>(1.0, 0.0, -ng.x / sng.z);
        t2 = vec3<f32>(0.0, 1.0, -ng.y / sng.z);
        uv = p.xy * inv_cell;
    }
    let c0 = floor(uv - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = uv - c0;
    let d0 = c0 - uv;
    let face_off = ng * CACHE_FACE;
    var rgb_sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    var hist_sum = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let ox = f32(j & 1u);
        let oy = f32(j >> 1u);
        let bw = select(1.0 - f.x, f.x, ox > 0.5) * select(1.0 - f.y, f.y, oy > 0.5);
        if (bw <= 1e-4) { continue; }
        let p_tap = p + (t1 * (d0.x + ox) + t2 * (d0.y + oy)) * cell;
        let q = vec3<i32>(floor(p_tap * inv_cell + face_off));
        let e = cache_entry(cache_key_q(q, lvl, dir_code), indirect);
        if (e.w > 0.0 && cache_tap_visible(p, ng, p_tap, q, inv_cell)) {
            let conf = select(e.w * (0.03 / CACHE_WARM), clamp(e.w / (CACHE_WARM * 4.0), 0.25, 1.0), e.w >= CACHE_WARM);
            let w = bw * conf;
            rgb_sum += e.rgb * w;
            w_sum += w;
            hist_sum += e.w * w;
        }
    }
    if (w_sum <= 0.0) { return vec4<f32>(0.0); }
    return vec4<f32>(rgb_sum / w_sum, hist_sum / w_sum);
}

// Cached irradiance / π at the surface (or its indirect part), w = history samples (0: none), adapting cascade
// resolution to local geometric crevice proximity (`prox`), ray-cone spread (`cone_w`), and continuous distance shells.
fn cache_get_cone(s: Surface, indirect: bool, cone_w: f32) -> vec4<f32> {
    if (!cache_adaptive()) {
        var best = cache_entry(cache_key(s.p, s.ng), indirect);
        if (best.w >= CACHE_WARM) { return best; }
        for (var k = 0u; k < 2u; k++) {
            let e = cache_entry(cache_key_at(s.p, s.ng, select(-1.0, 1.0, k == 0u)), indirect);
            if (e.w > best.w) { best = e; }
        }
        if (best.w < CACHE_WARM) {
            let e = cache_entry(cache_key_at(s.p, s.ng, 2.0), indirect);
            if (e.w > best.w) { best = e; }
        }
        if (best.w < CACHE_WARM) {
            let e = cache_entry(cache_key_at(s.p, s.ng, 4.0), indirect);
            if (e.w > best.w) { best = e; }
        }
        return best;
    }

    let raw_lvl = cache_raw_lvl(s.p);
    let lvl0 = i32(floor(raw_lvl));
    let cell0 = exp2(f32(lvl0));
    let inv_cell0 = exp2(f32(-lvl0));
    let dir_code = cache_dir_code(s.ng);
    let q0 = vec3<i32>(floor(s.p * inv_cell0 + s.ng * CACHE_FACE));
    let center_slot = cache_find(cache_key_q(q0, lvl0, dir_code), false);
    var prox = 0.0;
    if (center_slot != 0xffffffffu) {
        prox = cache_decode_prox(cache_val_load(center_slot * 2u + 1u).w);
    }

    // 每次只访问当前需要的一级。共用一个双线性/可见性查询调用点，避免驱动
    // 对八个调用点分别内联哈希探测、四个 tap 和硬件查询。保持原先的顺序与早退。
    let refine = prox > 0.14 && cone_w < 2.5 * cell0;
    var target_lvl = raw_lvl;
    if (!indirect && cone_w > 0.0 && prox < 0.12) {
        let open_gain = 1.0 - prox / 0.12;
        let fp = cone_w * 0.14 * open_gain;
        let cone_lvl = log2(max(fp, CACHE_MIN_VOXEL));
        target_lvl = clamp(max(raw_lvl, cone_lvl), raw_lvl, f32(lvl0) + 1.5);
    }
    let lo_lvl = i32(floor(target_lvl));
    let f_lvl = fract(target_lvl);
    let hi_blend = smoothstep(0.45, 1.0, f_lvl);
    let levels = array<i32, 8>(lvl0, lvl0 - 1, lvl0 - 2, lo_lvl, lo_lvl + 1, lvl0 - 1, lvl0 + 2, lvl0 + 4);
    var base = vec4<f32>(0.0);
    var fine = vec4<f32>(0.0);
    var best = vec4<f32>(0.0);
    var fine_mat = 0.0;
    for (var i = select(3u, 0u, refine); i < 8u; i++) {
        if (i == 4u && !(hi_blend > 0.01 || best.w < CACHE_WARM * 2.5)) { break; }
        let e = cache_sample_plane_d(s.p, s.ng, levels[i], dir_code, indirect);
        if (i == 0u) { base = e; continue; }
        if (i == 1u) {
            fine = e;
            fine_mat = smoothstep(10.0, 36.0, e.w);
            if (prox > 0.35) { continue; }
            i = 2u; // 不需要第二级细化，直接合成。
        } else if (i == 2u) {
            let sub2_mat = smoothstep(12.0, 44.0, e.w);
            if (sub2_mat > 0.0) {
                let t2 = clamp((prox - 0.35) / 0.18, 0.0, 1.0) * sub2_mat;
                fine = select(e, vec4<f32>(mix(fine.rgb, e.rgb, t2), max(fine.w, e.w)), fine.w >= CACHE_WARM);
                fine_mat = max(fine_mat, sub2_mat);
            }
        }
        if (i == 2u) {
            if (fine_mat > 0.0) {
                if (base.w < CACHE_WARM) { return fine; }
                let tf = clamp((prox - 0.14) / 0.20, 0.0, 1.0) * fine_mat;
                return vec4<f32>(mix(base.rgb, fine.rgb, tf), max(base.w, fine.w));
            }
            if (base.w >= CACHE_WARM) { return base; }
            continue;
        }
        if (i == 3u) { best = e; continue; }
        if (i == 4u && e.w >= CACHE_WARM && best.w >= CACHE_WARM) {
            let warm_pull = clamp(1.0 - best.w / (CACHE_WARM * 3.0), 0.0, 0.65);
            return vec4<f32>(mix(best.rgb, e.rgb, max(hi_blend, warm_pull)), max(best.w, e.w));
        }
        if (e.w > best.w) { best = e; }
        if (best.w >= CACHE_WARM) { break; }
    }
    return best;
}

fn cache_get(s: Surface, indirect: bool) -> vec4<f32> {
    return cache_get_cone(s, indirect, 0.0);
}

// Single-probe tangent-plane jittered + stochastic-level-dithered cache lookup for diffuse and matte secondary bounces,
// matching `cache_sample_plane_d` and cascade blending in expectation while replacing 9..13 hash scans with 1..2.
// 随机和常规查询共用一个非随机调用点；仅在真正选择随机采样时派生维度。
fn cache_lookup(s: Surface, indirect: bool, cone_w: f32, stochastic: bool, stream: u32) -> vec4<f32> {
    if (!stochastic || !cache_adaptive()) {
        return cache_get_cone(s, indirect, cone_w);
    }
    let rd = rng_sub(rng_dim(D_CACHE), stream);
    let raw_lvl = cache_raw_lvl(s.p);
    let lvl0 = i32(floor(raw_lvl));
    let cell0 = exp2(f32(lvl0));
    let inv_cell0 = exp2(f32(-lvl0));
    let dir_code = cache_dir_code(s.ng);
    let face_off = s.ng * CACHE_FACE;
    let q0 = vec3<i32>(floor(s.p * inv_cell0 + face_off));
    let center_slot = cache_find(cache_key_q(q0, lvl0, dir_code), false);
    var prox = 0.0;
    var e0 = vec4<f32>(0.0);
    if (center_slot != 0xffffffffu) {
        let v0 = cache_val_load(center_slot * 2u);
        let w0 = floor(v0.w);
        let iv0 = cache_val_load(center_slot * 2u + 1u);
        prox = cache_decode_prox(iv0.w);
        e0 = vec4<f32>(select(v0.rgb, iv0.rgb, vec3<bool>(indirect)), w0);
    }
    let u4 = rng4(rd);
    if (prox > 0.14 && cone_w < 2.5 * cell0) {
        let t2_raw = clamp((prox - 0.35) / 0.18, 0.0, 1.0);
        let use_sub2 = prox > 0.35 && u4.z < t2_raw;
        let fine_lvl = select(lvl0 - 1, lvl0 - 2, use_sub2);
        let q_fine = vec3<i32>(floor(s.p * exp2(f32(-fine_lvl)) + face_off));
        let e_fine = cache_entry(cache_key_q(q_fine, fine_lvl, dir_code), indirect);
        let fine_mat = select(smoothstep(10.0, 36.0, e_fine.w), smoothstep(12.0, 44.0, e_fine.w), use_sub2);
        if (fine_mat > 0.0 && e_fine.w >= CACHE_WARM) {
            let tf = clamp((prox - 0.14) / 0.20, 0.0, 1.0) * fine_mat;
            if (e0.w >= CACHE_WARM) {
                return vec4<f32>(mix(e0.rgb, e_fine.rgb, tf), max(e0.w, e_fine.w));
            }
            return e_fine;
        }
        if (e0.w >= CACHE_WARM) { return e0; }
    }

    var target_lvl = raw_lvl;
    if (!indirect && cone_w > 0.0 && prox < 0.12) {
        let open_gain = 1.0 - prox / 0.12;
        let fp = cone_w * 0.14 * open_gain;
        let cone_lvl = log2(max(fp, CACHE_MIN_VOXEL));
        target_lvl = clamp(max(raw_lvl, cone_lvl), raw_lvl, f32(lvl0) + 1.5);
    }
    let lo_lvl = i32(floor(target_lvl));
    let f_lvl = fract(target_lvl);
    var p_hi = smoothstep(0.45, 1.0, f_lvl);
    if (lo_lvl == lvl0 && e0.w >= CACHE_WARM) {
        p_hi = max(p_hi, clamp(1.0 - e0.w / (CACHE_WARM * 3.0), 0.0, 0.65));
    }
    let use_lvl = select(lo_lvl, lo_lvl + 1, u4.w < p_hi || (lo_lvl == lvl0 && e0.w < CACHE_WARM));
    let cell = exp2(f32(use_lvl));
    let inv_cell = exp2(f32(-use_lvl));
    let a = abs(s.ng);
    let sng = select(vec3<f32>(-1.0), vec3<f32>(1.0), s.ng >= vec3<f32>(0.0)) * max(a, vec3<f32>(0.5));
    var t1: vec3<f32>;
    var t2: vec3<f32>;
    var uv: vec2<f32>;
    if (a.x >= a.y && a.x >= a.z) {
        t1 = vec3<f32>(-s.ng.y / sng.x, 1.0, 0.0);
        t2 = vec3<f32>(-s.ng.z / sng.x, 0.0, 1.0);
        uv = s.p.yz * inv_cell;
    } else if (a.y >= a.z) {
        t1 = vec3<f32>(1.0, -s.ng.x / sng.y, 0.0);
        t2 = vec3<f32>(0.0, -s.ng.z / sng.y, 1.0);
        uv = s.p.xz * inv_cell;
    } else {
        t1 = vec3<f32>(1.0, 0.0, -s.ng.x / sng.z);
        t2 = vec3<f32>(0.0, 1.0, -s.ng.y / sng.z);
        uv = s.p.xy * inv_cell;
    }
    let c0 = floor(uv - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = uv - c0;
    let d0 = c0 - uv;
    let ox = select(0.0, 1.0, u4.x < f.x);
    let oy = select(0.0, 1.0, u4.y < f.y);
    let p_tap = s.p + (t1 * (d0.x + ox) + t2 * (d0.y + oy)) * cell;
    let q_tap = vec3<i32>(floor(p_tap * inv_cell + face_off));
    var best = e0;
    if (use_lvl == lvl0 && all(q_tap == q0)) {
        if (best.w >= CACHE_WARM) { return best; }
    } else {
        let e_tap = cache_entry(cache_key_q(q_tap, use_lvl, dir_code), indirect);
        if (e_tap.w > 0.0 && cache_tap_visible(s.p, s.ng, p_tap, q_tap, inv_cell)) {
            if (e_tap.w >= CACHE_WARM) { return e_tap; }
            if (e_tap.w > best.w) { best = e_tap; }
        }
        if (best.w >= CACHE_WARM) { return best; }
    }
    if (use_lvl != lo_lvl + 1) {
        let e_hi = cache_entry(cache_key_lvl(s.p, s.ng, lo_lvl + 1), indirect);
        if (e_hi.w > best.w) { best = e_hi; }
        if (best.w >= CACHE_WARM) { return best; }
    }
    let e_finer = cache_entry(cache_key_lvl(s.p, s.ng, lvl0 - 1), indirect);
    if (e_finer.w > best.w) { best = e_finer; }
    if (best.w < CACHE_WARM) {
        let e_c2 = cache_entry(cache_key_lvl(s.p, s.ng, lvl0 + 2), indirect);
        if (e_c2.w > best.w) { best = e_c2; }
    }
    if (best.w < CACHE_WARM) {
        let e_c4 = cache_entry(cache_key_lvl(s.p, s.ng, lvl0 + 4), indirect);
        if (e_c4.w > best.w) { best = e_c4; }
    }
    return best;
}

// Fixed point: 2^21 units per firefly clamp, so 255 samples of up to 4 clamps per channel fit 32 bits.
fn cache_fixed(e: vec3<f32>, rd: u32) -> vec3<u32> {
    return vec3<u32>(min(e, vec3<f32>(4.0 * P.misc.x)) * (2097152.0 / P.misc.x) + rng3(rd));
}

fn cache_add_prox(i: u32, total: vec3<f32>, indirect: vec3<f32>, prox: f32) {
    if (P.cache.z < 0.0) { return; }
    var rem_i = select(i, 0xffffffffu, i == 0xffffffffu || non_finite(total) || non_finite(indirect));
    @if(subgroups) {
        if (subgroupAll(rem_i == 0xffffffffu)) { return; }
    }
    @if(!subgroups) {
        if (rem_i == 0xffffffffu) { return; }
    }
    var a = vec3<u32>(0u);
    var b = vec3<u32>(0u);
    var pq = 0u;
    if (rem_i != 0xffffffffu) {
        a = cache_fixed(total, rng_sub(rng_dim(D_CACHE), rem_i * 2u));
        b = cache_fixed(indirect, rng_sub(rng_dim(D_CACHE), rem_i * 2u + 1u));
        pq = u32(clamp(prox, 0.0, 1.0) * 4096.0 + 0.5);
    }
    @if(subgroups) {
        // Contention-gated wave coalescing: only runs cross-lane reduction when >= 4 lanes in the SIMD group collide on
        // the exact same voxel (`coarse` / coherent training tiles), leaving non-conflicting scattered updates on parallel L2 atomics.
        let tgt = subgroupMin(rem_i);
        if (tgt == 0xffffffffu) { return; }
        let hit = rem_i == tgt;
        let cnt = subgroupAdd(select(0u, 1u, hit));
        if (cnt >= 4u) {
            let rank = subgroupExclusiveAdd(select(0u, 1u, hit));
            var prev = 0u;
            if (hit && rank == 0u) {
                prev = cache_acc_add(tgt * 8u + 6u, cnt);
            }
            let base_n = subgroupOr(select(0u, prev, hit && rank == 0u));
            let fit = hit && (base_n + rank < CACHE_FRAME_CAP);
            let sa = subgroupAdd(select(vec3<u32>(0u), a, vec3<bool>(fit)));
            let sb = subgroupAdd(select(vec3<u32>(0u), b, vec3<bool>(fit)));
            let sp = subgroupAdd(select(0u, pq, fit));
            if (fit && rank == 0u) {
                let dst = tgt * 8u;
                cache_acc_add(dst, sa.x);
                cache_acc_add(dst + 1u, sa.y);
                cache_acc_add(dst + 2u, sa.z);
                cache_acc_add(dst + 3u, sb.x);
                cache_acc_add(dst + 4u, sb.y);
                cache_acc_add(dst + 5u, sb.z);
                if (sp > 0u) { cache_acc_add(dst + 7u, sp); }
            }
            if (hit) { return; }
        }
    }
    if (cache_acc_add(rem_i * 8u + 6u, 1u) >= CACHE_FRAME_CAP) { return; }
    let dst = rem_i * 8u;
    cache_acc_add(dst, a.x);
    cache_acc_add(dst + 1u, a.y);
    cache_acc_add(dst + 2u, a.z);
    cache_acc_add(dst + 3u, b.x);
    cache_acc_add(dst + 4u, b.y);
    cache_acc_add(dst + 5u, b.z);
    if (pq > 0u) { cache_acc_add(dst + 7u, pq); }
}

fn cache_add(i: u32, total: vec3<f32>, indirect: vec3<f32>) {
    cache_add_prox(i, total, indirect, 0.0);
}

// White Lambertian lobes: lighting gathered with them is irradiance / π, and a cosine-sampled ray has weight 1.
fn white_lobes() -> Lobes {
    var l: Lobes;
    l.diffuse = vec3<f32>(1.0);
    l.f0 = vec3<f32>(0.0);
    l.f90 = vec3<f32>(0.0);
    l.w = vec3<f32>(1.0);
    l.e_spec = vec3<f32>(0.0);
    l.kd = vec3<f32>(1.0);
    l.a2 = 1.0;
    l.p_spec = 0.0;
    l.coat_alpha = 1.0;
    return l;
}

// What a surface reflects of irradiance / π toward the viewer, the lighting taken as uniform over the hemisphere:
// diffuse + directional specular albedo, under the coat's (as `eval_bsdf_k` layers them; without the coat's term a
// coated surface reflected e_coat (1 - the rest) too little).
fn cache_reflectance(lb: Lobes) -> vec3<f32> {
    var r = lb.diffuse * lb.kd + lb.e_spec;
    if (has(F_GLASS)) { r += vec3<f32>(lb.e_glass); }
    if (has(F_COAT)) { return r * (1.0 - lb.e_coat) + lb.e_coat; }
    return r;
}

// Analytic surface reflectance for secondary cache termination without materializing `Lobes` or reading `energy_at`.
fn fast_cache_reflectance(s: Surface, nov: f32) -> vec3<f32> {
    let t = select(0.0, s.transmission * (1.0 - s.metallic), has(F_GLASS));
    let diffuse = s.base * (1.0 - s.metallic) * (1.0 - t);
    var f0_s = 0.08 * s.specular;
    if (has(F_GLASS) && t > 0.0) {
        let rr = (s.ior - 1.0) / (s.ior + 1.0);
        f0_s = rr * rr;
    }
    let f0 = select(mix(vec3<f32>(f0_s), s.base, s.metallic), s.sg_f0.rgb, s.sg_f0.w > 0.0);
    var e_spec = spec_terms(f0, env_brdf_approx(s.roughness, nov), P.misc.z).e;
    let kd = 1.0 - e_spec;
    if (has(F_GLASS) && t > 0.0) { e_spec *= 1.0 - t; }
    var r = diffuse * kd + e_spec;
    if (has(F_GLASS) && t > 0.0) {
        let eta = select(1.0 / s.ior, s.ior, s.front);
        r += vec3<f32>(t * fresnel_dielectric(nov, eta));
    }
    if (has(F_COAT) && s.coat > 0.0) {
        let ec = env_brdf_approx(s.coat_rough, nov);
        let e_coat = s.coat * (0.04 * ec.x + ec.y);
        return r * (1.0 - e_coat) + e_coat;
    }
    return r;
}

struct Fresh { total: vec3<f32>, direct: vec3<f32>, highlight: vec3<f32> };

struct TrainVtx {
    slot: u32,
    sub1: u32,
    sub2: u32,
    coarse1: u32,
    c2: u32,
    c4: u32,
    prox: f32,
    direct: vec3<f32>,
    gather: vec3<f32>,
    refl: vec3<f32>,
};

fn cache_commit_vtx(vx: TrainVtx, valid_v: bool, adapt: bool, e_in: vec3<f32>) -> vec3<f32> {
    var e = e_in;
    var ind_e = vec3<f32>(0.0);
    var px = 0.0;
    if (valid_v) {
        e = vx.gather + vx.refl * e;
        let lum = luminance(e);
        let tcl = CACHE_TRAIN_CLAMP * P.misc.x;
        if (lum > tcl) { e *= tcl / lum; }
        ind_e = max(e - vx.direct, vec3<f32>(0.0));
        px = vx.prox;
    }
    // 顺序与原来的六次写回一致。每个槽仍以自身索引派生舍入维度，
    // 无效槽仍进入子组归并；仅统一跳过非自适应模式下的三个细分槽。
    let slots = array<u32, 6>(vx.slot, vx.sub1, vx.sub2, vx.coarse1, vx.c2, vx.c4);
    for (var j = 0u; j < 6u; j++) {
        if (!adapt && j > 0u && j < 4u) { continue; }
        let proximity = select(select(px, px * 0.5, j == 3u), 0.0, j >= 4u);
        cache_add_prox(select(0xffffffffu, slots[j], valid_v), e, ind_e, proximity);
    }
    return e;
}

// A fresh irradiance / π estimate at surface s0 (reached along d0; ray-cone width there + spread) and its direct part,
// by a path of `depth` (1 ..= CACHE_DEPTH) vertices, also added to the cache at each of them.
// `insert`: whether the path's voxels are inserted when absent (training tiles), or only trained when present (a
// cold pixel's fresh estimate).
fn cache_train(s0: Surface, d0: vec3<f32>, cone0: vec2<f32>, depth: u32, insert: bool, spec_hit: bool, path_depth: u32) -> Fresh {
    var vtx0 = TrainVtx(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0.0, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var vtx1 = vtx0;
    let wl = white_lobes();
    let adapt = cache_adaptive();
    RNG_PATH = 1u;
    var s = s0;
    var d = d0;
    var cone = cone0;
    var tail = vec3<f32>(0.0);
    var n = 0u;
    // 冷尾只求一次直接光，不是额外的训练顶点。它复用循环内的灯光与阴影遍历，
    // 不申请槽位、不采样 BSDF、不增加 n；2 + depth 正好是上一段命中时的 3 + k。
    // depth=0 表示只求原始命中的高光。额外一轮不进入训练，也不改变写回的随机维度。
    var highlight = vec3<f32>(0.0);
    var done = depth == 0u;
    var train_depth = cur_depth;
    for (var k = 0u; k <= depth + 1u; k++) {
        if (done && !spec_hit) { break; }
        let terminal = !done && k == depth;
        var lb = wl;
        if (done) {
            train_depth = cur_depth;
            RNG_PATH = 0u;
            cur_depth = path_depth;
            mirror_path = false;
            s = s0;
            d = d0;
            lb = lobes(s, max(dot(s.n, -d), 1e-4));
        } else { cur_depth = 2u + k; }
        let v = -d;
        var vx: TrainVtx;
        var cell0 = 0.0;
        if (!terminal && !done) {
            let lvl0 = i32(floor(cache_raw_lvl(s.p)));
            cell0 = exp2(f32(lvl0));
            let sl = cache_find(cache_key_lvl(s.p, s.ng, lvl0), insert);
            var prev_prox = 0.0;
            if (adapt && sl != 0xffffffffu) {
                prev_prox = cache_decode_prox(cache_val_load(sl * 2u + 1u).w);
            }
            // Crevice subdivision depends strictly on prior-frame `prev_prox` (never the current ray's `hit.t`) so sky-escape
            // and close-wall rays enter sub-voxels with identical probability (zero selection bias).
            let sb1 = select(0xffffffffu, cache_find(cache_key_lvl(s.p, s.ng, lvl0 - 1), insert), adapt && prev_prox > 0.10);
            let sb2 = select(0xffffffffu, cache_find(cache_key_lvl(s.p, s.ng, lvl0 - 2), insert), adapt && prev_prox > 0.32);
            let cr1 = select(0xffffffffu, cache_find(cache_key_lvl(s.p, s.ng, lvl0 + 1), insert), adapt);
            let cr2 = cache_find(cache_key_lvl(s.p, s.ng, lvl0 + 2), insert);
            let cr4 = cache_find(cache_key_lvl(s.p, s.ng, lvl0 + 4), insert);
            vx = TrainVtx(sl, sb1, sb2, cr1, cr2, cr4, 0.0, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
        }
        lights_only = !terminal;
        nee_alone = terminal;
        var g = direct_light(s, lb, v);
        nee_alone = false;
        lights_only = false;
        if (done) {
            highlight = g;
            cur_depth = train_depth;
            RNG_PATH = 1u;
            break;
        }
        if (terminal) { tail = g; done = true; continue; }
        vx.direct = g;
        if (env_sampled()) { g += sample_sky_light(s, wl, v, offset_origin(s.p, s.ng), true); }
        vx.gather = g;
        n = k + 1u;
        let l = sample_bsdf(s, wl, v);
        let pdf = pdf_bsdf(s, wl, v, l);
        if (pdf <= 0.0) {
            if (k == 0u) { vtx0 = vx; } else { vtx1 = vx; }
            done = true; continue;
        }
        let o = offset_origin(s.p, s.ng);
        let hit = trace(o, l, INF, TRACE_CLOSEST);
        let miss = hit.tri == 0xffffffffu;
        if (!miss) {
            vx.prox = clamp(1.0 - hit.t / (1.6 * cell0), 0.0, 1.0);
        }
        // Height fog on the segment (attenuation + ambient inscattering; no lit volumetrics off camera rays).
        var tr = 1.0;
        if (has(F_FOG) && P.fog.x > 0.0) {
            tr = max(exp(-fog_depth(o, l, 0.0, select(hit.t, 2.0e4, miss))), 1.0 - P.fog_color.w);
            g += (1.0 - tr) * P.fog_color.rgb;
        }
        if (has(F_AERIAL) && !miss) {
            let ta = aerial_tr(o, l, hit.t);
            g += tr * (1.0 - ta) * aerial_light(l);
            tr *= dot(ta, vec3<f32>(1.0 / 3.0));
        }
        // Homogeneous media (water) on the segment, as on the paths: without them the voxels under water gathered
        // their surroundings unattenuated (a canal bed read 2.4x the offline image).
        if (LIVE && has(F_HMEDIA)) {
            let mh = media_homogeneous(o, l, select(hit.t, 1.0e30, miss), true, rng_sub(rng_dim(D_MEDIA), 1u));
            g += tr * mh.light;
            tr *= mh.tr;
        }
        if (miss) {
            vx.gather = g + tr * sky_mis_from(l, pdf, vec4<f32>(s.p, 1.0));
            if (k == 0u) { vtx0 = vx; } else { vtx1 = vx; }
            done = true; continue;
        }
        cur_depth = 3u + k;
        cone = vec2<f32>(cone.x + (cone.y + 2.0) * hit.t, cone.y + 2.0);
        let s2 = surface(o, l, hit, cone.x);
        if (any(s2.emissive > vec3<f32>(0.0)) && (s2.front || !s2.card)) {
            g += tr * s2.emissive * emit_mis(hit, l, pdf);
        }
        vx.gather = g;
        if (s2.card) {
            if (k == 0u) { vtx0 = vx; } else { vtx1 = vx; }
            done = true; continue;
        }
        if (fast_bounce_on()) {
            vx.refl = tr * fast_cache_reflectance(s2, max(dot(s2.n, -l), 1e-4));
        } else {
            vx.refl = tr * cache_reflectance(lobes(s2, max(dot(s2.n, -l), 1e-4)));
        }
        if (k == 0u) { vtx0 = vx; } else { vtx1 = vx; }
        // Every vertex is traced (each update carries `depth` more bounces into the cache, so multiple bounces build up
        // quickly); the path ends in the cache, or on a cold voxel in that vertex's direct light.
        if (k + 1u == depth) {
            let c = cache_lookup(s2, false, cone.x, fast_bounce_on(), 0x40000010u + k);
            if (c.w >= CACHE_WARM) {
                tail = c.rgb;
                done = true; continue;
            }
        }
        s = s2;
        d = l;
    }
    if (depth == 0u) { return Fresh(vec3<f32>(0.0), vec3<f32>(0.0), highlight); }
    // 必须先回传远端辐亮度；不要把两次提交展开成两棵子组原子写回树。
    var e = tail;
    for (var i = 2u; i > 0u; i--) {
        var vertex = vtx0;
        if (i == 2u) { vertex = vtx1; }
        e = cache_commit_vtx(vertex, n >= i, adapt, e);
    }
    return Fresh(e, min(vtx0.direct, e), highlight);
}

// What a live path ends with at its first bounce, surface `s` (reached along d; ray-cone width there + spread; path
// weight `thr`): what `s` reflects of the cache. Surfaces seen in mirror-like reflections (`hit_light`: specular lobe
// below roughness 0.4, where UE traces reflections) get direct light of their own, as UE's hit lighting does, and the
// cache's indirect part; others reflect the cache's total. Rotating tiles train the cache (`train`). A pixel that
// finds its voxel cold at every level (`cache_get`) traces a fresh estimate and uses it, without inserting the voxel:
// the low-sample entries such pixels inserted kept later frames slower until evicted (the crowd's square ~2 ms).
// (Until 2026-11-16 that held for a view's first 30 frames; later a cold voxel was read as it was, black where there
// was none. With the coarser levels few lookups are cold, and the rule's own test cost more than their traces:
// Bistro 9.05 ms with it, 8.87 without.)
fn cache_end(s: Surface, d: vec3<f32>, cone: vec2<f32>, thr: vec3<f32>, depth: u32, train: bool, hit_light: bool, straight: bool, e_pre: vec4<f32>, have_e: bool) -> vec3<f32> {
    let v1 = -d;
    var e = e_pre;
    if (!have_e) {
        e = cache_lookup(s, hit_light, cone.x, fast_bounce_on() && !hit_light, 0x40000001u);
    }
    if (train || e.w < CACHE_WARM) {
        // Training tiles trace deep (coherent: whole SIMD groups); scattered cold pixels one vertex.
        let fresh = cache_train(s, d, cone, select(1u, CACHE_DEPTH, train), train, false, depth);
        RNG_PATH = 0u;
        if (e.w < CACHE_WARM) { e = vec4<f32>(select(fresh.total, fresh.total - fresh.direct, hit_light), 1.0); }
    }
    cur_depth = depth;
    let nov1 = max(dot(s.n, v1), 1e-4);
    var c: vec3<f32>;
    if (fast_bounce_on() && !hit_light) {
        c = thr * fast_cache_reflectance(s, nov1) * e.rgb;
    } else {
        let lb1 = lobes(s, nov1);
        c = thr * cache_reflectance(lb1) * e.rgb;
        if (hit_light) {
            lights_only = true;
            c += thr * direct_light(s, lb1, v1);
            lights_only = false;
        }
    }
    // Resampled lights, not the exact loop camera hits get (that costs 2x here: mirror pixels are scattered).
    mirror_path = false;
    let lum = luminance(c);
    if (lum > P.misc.x && !straight) { c *= P.misc.x / lum; }
    return c;
}

// A pixel `main` left for `finish`, DEFERRED_VECS vec4<u32>s (floats as their bits): (pixel, DF_ flags | depth << 8
// (255 at most) | an instance's hit's section << 16 (scene.rs `MESH_SECTIONS`), light list + its length, hit triangle)
// (hit instance, u, v, k_spec.x) (hit point, cone width) (ray direction, cone spread) (path weight, k_spec.y) (the
// specular ray's weight, k_spec.z).
const DEFERRED_VECS: u32 = 6u;
const DEFERRED_ROW: u32 = 16384u; // `finish` invocations a dispatch row (gpu.rs DEFERRED_ROW)
const DF_TRAIN: u32 = 1u;     // of a training tile
const DF_OUT: u32 = 2u;       // its light is still to add (a cold voxel, a reflection hit's lights)
const DF_HIT_LIGHT: u32 = 4u;
const DF_STRAIGHT: u32 = 8u;
const DF_MIRROR: u32 = 16u;
const DF_RESOLVE: u32 = 32u;  // the reflection resolve takes the specular share
const DF_REFL_RAY: u32 = 64u; // the camera hit's sample was a specular-lobe ray
const DF_JRESOLVE: u32 = 128u; // joint-denoiser specular ray resolve in `surface_guides`
const DF_WARM_SURF: u32 = 16384u; // `main` pre-packed `s` + warm `e.rgb` directly into `deferred.recs`

const IREUSE_M_MAX: f32 = 10.0;
const IREUSE_J_MAX: f32 = 3.0;

@if(native_tier) {
    fn ireuse_on() -> bool {
        let cap = P.ltile2.w >> 7u;
        if (!LIVE || !approx(A_PATH_REG) || !cache_on() || P.counts.z < 2u || P.misc.w >= 0.5 || (P.ltile2.w & 32u) == 0u || cap < P.size.x * P.size.y) { return false; }
        return res_len() >= 21u * cap;
    }
    fn ireuse_hist_slot(bank: u32, pix: u32) -> u32 {
        let cap = P.ltile2.w >> 7u;
        return 11u * cap + (bank * cap + pix) * 3u;
    }
    fn ireuse_cand_slot(pix: u32) -> u32 {
        let cap = P.ltile2.w >> 7u;
        return 17u * cap + pix * 4u;
    }
} @else {
    fn ireuse_on() -> bool { return false; }
    fn ireuse_hist_slot(_bank: u32, _pix: u32) -> u32 { return 0u; }
    fn ireuse_cand_slot(_pix: u32) -> u32 { return 0u; }
}

// Live, after each sample's trace: the pixels that had more to trace than a warm voxel's lookup (`cache_end`: a
// training path, a cold voxel's fresh estimate, a reflection hit's lights), one invocation each. `main` left them a
// record and wrote the pixel without that light; this adds it, split as the epilogue of `main` splits it. Such pixels
// are few and scattered (a third of a glossy scene's, an eighth for training): traced in `main`, the others' lanes
// idled beside them, and the code cost every pixel (Bistro 8.06 -> 6.54 ms without it, before this pass's own work).
// The layout as written only: the merged one ends its paths in `main`.
@if(!merged) @compute @workgroup_size(64, 1, 1)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = (gid.y * DEFERRED_ROW + gid.x) * DEFERRED_VECS;
    if (gid.y * DEFERRED_ROW + gid.x >= atomicLoad(&deferred.n) || at + DEFERRED_VECS > arrayLength(&deferred.recs)) { return; }
    let r0 = deferred.recs[at];
    let r1 = deferred.recs[at + 1u];
    let r2 = bitcast<vec4<f32>>(deferred.recs[at + 2u]);
    let r3 = bitcast<vec4<f32>>(deferred.recs[at + 3u]);
    let r4 = bitcast<vec4<f32>>(deferred.recs[at + 4u]);
    let r5 = bitcast<vec4<f32>>(deferred.recs[at + 5u]);
    let pix = r0.x;
    let fl = r0.y;
    rng_start(vec2<u32>(pix % P.size.x, pix / P.size.x) + P.film_window.xy, P.size.z, P.size.w, 0u);
    let depth = (fl >> 8u) & 0x3fu;
    cur_depth = depth;
    mirror_path = (fl & DF_MIRROR) != 0u;
    rays_off = LIVE && P.jitter.z > 0.5;
    if (has(F_LISTS)) {
        lt_list = r0.z & ~(LT_LIST - 1u);
        lt_list_n = r0.z & (LT_LIST - 1u);
        lt_fb = LT_NONE;
    }
    let need_out = (fl & DF_OUT) != 0u;
    let train = (fl & DF_TRAIN) != 0u;
    let hit_light = (fl & DF_HIT_LIGHT) != 0u;
    let warm_surf = (fl & DF_WARM_SURF) != 0u;
    var s: Surface;
    var e = vec4<f32>(0.0, 0.0, 0.0, CACHE_WARM);
    var thr_v = r4.xyz;
    var ks_v = vec3<f32>(bitcast<f32>(r1.w), r4.w, r5.w);
    var rw_v = r5.xyz;
    if (!need_out) {
        // Warm training-tile pixel: `main` already evaluated `s` and folded `cache_get_cone` into `radiance`; unpack the
        // surface directly without re-running `surface` fetches or `cache_get_cone`, then share the unified `cache_train`
        // call below so mixed SIMD waves never serialize two separate bounce loops.
        let n_r = bitcast<vec4<f32>>(r1);
        s.p = r2.xyz;
        s.n = n_r.xyz;
        s.ng = r4.xyz;
        s.base = r5.xyz;
        s.roughness = n_r.w;
        s.metallic = r4.w;
        s.specular = r5.w;
        s.front = r0.w != 0u;
    } else if (warm_surf) {
        // Warm deferred `hit_light` pixel: unpack pre-evaluated surface attributes, path throughput, split weights, and
        // warm cache radiance directly from `r0..r5` without re-fetching geometry/textures or re-probing the spatial hash.
        let r4u = bitcast<vec4<u32>>(r4);
        let r5u = bitcast<vec4<u32>>(r5);
        let rm = unpack2x16float(r1.y);
        let bxy = unpack2x16float(r1.z);
        let bzs = unpack2x16float(r1.w);
        let cc = unpack2x16float(r4u.x);
        let exy = unpack2x16float(r4u.y);
        let ezkx = unpack2x16float(r4u.z);
        let kyz = unpack2x16float(r4u.w);
        let txy = unpack2x16float(r5u.x);
        let tzrx = unpack2x16float(r5u.y);
        let ryz = unpack2x16float(r5u.z);
        s.p = r2.xyz;
        s.n = dir_unpack(bitcast<f32>(r0.w));
        s.ng = dir_unpack(bitcast<f32>(r1.x));
        s.roughness = rm.x;
        s.metallic = rm.y;
        s.base = vec3<f32>(bxy, bzs.x);
        s.specular = bzs.y;
        s.coat = cc.x;
        s.coat_rough = cc.y;
        s.front = (fl >> 16u) != 0u;
        e = vec4<f32>(exy, ezkx.x, CACHE_WARM);
        thr_v = vec3<f32>(txy, tzrx.x);
        ks_v = vec3<f32>(ezkx.y, kyz);
        rw_v = vec3<f32>(tzrx.y, ryz);
    } else {
        s = surface(r2.xyz, r3.xyz, Hit(0.0, r0.w, bitcast<f32>(r1.y), bitcast<f32>(r1.z), r1.x, fl >> 16u), r2.w);
        e = cache_get_cone(s, hit_light, r2.w);
    }
    let gather = train || e.w < CACHE_WARM;
    var highlight = vec3<f32>(0.0);
    if (gather || (need_out && hit_light)) {
        let steps = select(0u, select(1u, CACHE_DEPTH, train), gather);
        let fresh = cache_train(s, r3.xyz, vec2<f32>(r2.w, r3.w), steps, train, need_out && hit_light, depth);
        highlight = fresh.highlight;
        RNG_PATH = 0u;
        if (need_out && e.w < CACHE_WARM) { e = vec4<f32>(select(fresh.total, fresh.total - fresh.direct, hit_light), 1.0); }
    }
    if (!need_out) { return; }
    cur_depth = depth;
    let v1 = -r3.xyz;
    let lb1 = lobes(s, max(dot(s.n, v1), 1e-4));
    var c = thr_v * cache_reflectance(lb1) * e.rgb;
    mirror_path = false;
    if (hit_light) { c += thr_v * highlight; }
    let lum_c = luminance(c);
    if (lum_c > P.misc.x && (fl & DF_STRAIGHT) == 0u) { c *= P.misc.x / lum_c; }
    if (non_finite(c)) { return; }
    let cs = c * ks_v;
    var px = accum[pix];
    px.color = vec4<f32>(px.color.rgb + (c - cs), px.color.w);
    if ((fl & (DF_RESOLVE | DF_JRESOLVE)) == 0u) {
        px.spec = vec4<f32>(px.spec.rgb + cs, px.spec.w);
    } else if ((fl & DF_RESOLVE) != 0u && P.misc.w < 0.5 && resolve_bound()) {
        var li = cs;
        if ((fl & DF_REFL_RAY) != 0u) { li = select(c / rw_v, vec3<f32>(0.0), rw_v < vec3<f32>(1e-6)); }
        if (!non_finite(li)) { refl[pix * 2u] += vec4<f32>(li, 0.0); }
    } else if ((fl & DF_JRESOLVE) != 0u && jspec_on()) {
        var li = cs;
        if ((fl & DF_REFL_RAY) != 0u) { li = select(c / rw_v, vec3<f32>(0.0), rw_v < vec3<f32>(1e-6)); }
        if (!non_finite(li)) {
            let ja = jspec_at(pix);
            res_store(ja, res_load(ja) + vec4<f32>(li, 0.0));
        }
    }
    accum[pix] = px;
}

// The way to the viewer at a pixel's shaded camera hit (`direct_temporal`, `direct`): `.xyz` is `v`, `.w` is `1.0`
// when seen through a metallic mirror chain (`0.0` directly or through a clear pane).
fn direct_view(at: Lit, pix: u32, gid_xy: vec2<u32>) -> vec4<f32> {
    var v = -camera_ray(gid_xy, vec4<f32>(0.0)).d;
    var mirror_ch = 0.0;
    if (at.chain) {
        let ch = hit_load(chain_at(pix));
        let x = first_vec_load(chain_at(pix) + 3u).xyz;
        if ((ch.chain & CHAIN_GLASS) != 0u) {
            v = -x;
        } else {
            mirror_ch = 1.0;
            let y = first_vec_load(chain_at(pix) + 4u).xyz;
            v = transpose(mat3x3<f32>(x, y, cross(x, y) * select(1.0, -1.0, at.odd))) * v;
        }
    }
    return vec4<f32>(v, mirror_ch);
}

@if(native_tier) {
const LREUSE_M_MAX: f32 = 20.0;

fn lreuse_on() -> bool {
    let cap = P.ltile2.w >> 7u;
    if (!LIVE || !approx(A_PATH_REG) || P.misc.w >= 0.5 || (P.ltile2.w & 1u) == 0u || cap < P.size.x * P.size.y) { return false; }
    return res_len() >= 9u * cap;
}

fn lreuse_slot(bank: u32, pix: u32) -> u32 {
    return (bank * (P.ltile2.w >> 7u) + pix) * 3u;
}

fn local_target_ph(p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, base_lum: f32, rough: f32, metal: f32, spec: f32, idx: u32, uv: vec2<f32>) -> f32 {
    let li = light_at(idx);
    if (all(li.color.rgb <= vec3<f32>(0.0))) { return 0.0; }
    let ls = local_light(li, p, uv);
    let lum = luminance(ls.c);
    if (lum <= 0.0) { return 0.0; }
    return lum * fast_bsdf_lum(n, ng, v, ls.l, base_lum, rough, metal, spec, li.x.y, false);
}
