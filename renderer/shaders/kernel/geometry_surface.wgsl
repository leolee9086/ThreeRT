// ------------------------------------------------------------------------------------------------
// Intersection

// `inst`: the instance whose triangle `tri` is, in its mesh's space (a procedural hit's: its object's record; no
// hit: NO_INST). `part`: the section of its mesh the triangle is in (the acceleration structure's geometry; a
// unit's tree's leaf's id): its instance's row for it has its material.
// (What reads a hit's record tests `inst != NO_INST`, which every hit passes: without the test a frame is 1 to 3 %
// longer in some scenes, a crowd under the sky 6.36 -> 6.57 ms.)
struct Hit { t: f32, tri: u32, u: f32, v: f32, inst: u32, part: u32 };
const NO_INST: u32 = 0xffffffffu;

// ------------------------------------------------------------------------------------------------
// Procedural geometry (F_PROC; scene::ProcObject): a game's boxes and its geometry function (`gf_<name>`), which
// intersects the object-space ray with what one box holds; the hardware (or the software loop below) finds the boxes.
// A procedural object's record in `instances` follows the model instances': world rows, normal rows, info = (header
// word in proc_data, object, geometry function, casts shadows), the previous frame's world rows. Its hits are
// Hit(t, PROC_BIT | material << 23 | box, the object-space normal octahedral in (u, v), record).
const PROC_BIT: u32 = 0x80000000u;

// The geometry function's input: the ray in the object's space (d is not normalised: t is the world ray's parameter)
// and the interval a hit must lie in, the box (its index, min, max), where the object's data starts and its length in
// words (read it with `gdata` / `gdataf`), the object's customData and the scene time.
struct GIn { o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32, prim: u32, lo: vec3<f32>, hi: vec3<f32>, data: u32, count: u32, custom: vec4<f32>, time: f32 };
// Its output: t (none: outside (tmin, tmax), e.g. the default -1), the object-space normal (any length, facing either
// way), the material (an index into the mesh's materials; past the last: the last).
struct GOut { t: f32, normal: vec3<f32>, material: u32, attr: vec2<f32> };

// Procedural data (scene::proc_data): per object its header (`proc_vec`), materials, boxes (min xyz, max xyz) and the
// game's own data, 32-bit words.
// `pword`: the renderer's own reads (headers, boxes, materials). `gdata`: the geometry function's, of its object's data
// only, word i.data .. i.data + i.count - 1; anything else reads 0. The kernel is compiled without bounds checks (its
// indices come from the scene build) and the function is game code: it must not reach past its data.
fn pword(k: u32) -> u32 { return words[P.word_first[0].y + k]; }
fn pwordf(k: u32) -> f32 { return bitcast<f32>(pword(k)); }
var<private> gdata_first: u32;
var<private> gdata_count: u32;
fn gdata(k: u32) -> u32 {
    if (k - gdata_first >= gdata_count) { return 0u; }
    return pword(k);
}
fn gdataf(k: u32) -> f32 { return bitcast<f32>(gdata(k)); }

// @geometry-functions-begin
fn geometry_function(f: u32, i: GIn) -> GOut { return GOut(-1.0, vec3<f32>(0.0, 1.0, 0.0), 0u, vec2<f32>(0.0)); }
// @geometry-functions-end

@if(runtime_view) fn is_proc(h: Hit) -> bool { return false; }
@if(!runtime_view) fn is_proc(h: Hit) -> bool { return has(F_PROC) && h.tri != 0xffffffffu && (h.tri & PROC_BIT) != 0u; }

// Header words of a procedural object (scene::PROC_HEADER): box count, first box word, first data word, material count,
// bounds min xyz, first material word, bounds max xyz, data length.
fn proc_vec(w: u32) -> vec3<f32> { return vec3<f32>(pwordf(w), pwordf(w + 1u), pwordf(w + 2u)); }

// Octahedral unit vector in two floats (a hit's u, v).
fn proc_oct(v: vec3<f32>) -> vec2<f32> {
    let n = v / max(abs(v.x) + abs(v.y) + abs(v.z), 1e-30);
    let w = (1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
    return select(w, n.xy, n.z >= 0.0);
}
fn proc_unoct(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

// World -> object space of a record: its world rows' inverse (the normal rows are the inverse transpose of its 3 x 3).
fn proc_dir(r: Instance, d: vec3<f32>) -> vec3<f32> { return r.n0.xyz * d.x + r.n1.xyz * d.y + r.n2.xyz * d.z; }
fn proc_point(r: Instance, p: vec3<f32>) -> vec3<f32> { return proc_dir(r, p - vec3<f32>(r.m0.w, r.m1.w, r.m2.w)); }

// Box `prim` of record `rec` against the object-space ray: the geometry function's hit in (tmin, tmax), else t = -1.
fn proc_box(rec: u32, prim: u32, o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32) -> GOut {
    let info = instance_at(rec).info;
    let b = pword(info.x + 1u) + prim * 6u;
    gdata_first = pword(info.x + 2u);
    gdata_count = pword(info.x + 11u);
    let g = geometry_function(info.z, GIn(o, d, tmin, tmax, prim, proc_vec(b), proc_vec(b + 3u), gdata_first, gdata_count, object_at(info.y * object_stride() + 2u), P.time.x));
    if (!(g.t > tmin && g.t < tmax)) { return GOut(-1.0, g.normal, 0u, g.attr); }
    return g;
}

// (u, v) carry 30 bits each as an ordinary float: exponent bits 01xxxxxx (64..127: never NaN, infinite or denormal,
// whose bits WGSL does not promise to keep through a bitcast), the payload in the sign bit and bits 28..0. u: the
// octahedral normal, 15 bits per component; v: the attribute, two half floats rounded to 15 bits (9-bit mantissa).
fn proc_word(p: u32) -> f32 { return bitcast<f32>(((p >> 29u) << 31u) | 0x20000000u | (p & 0x1fffffffu)); }
fn proc_bits(f: f32) -> u32 { let w = bitcast<u32>(f); return ((w >> 31u) << 29u) | (w & 0x1fffffffu); }

fn proc_hit(t: f32, g: GOut, prim: u32, rec: u32) -> Hit {
    let q = vec2<u32>(round(clamp(proc_oct(g.normal) * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0)) * 32767.0));
    let a = pack2x16float(g.attr);
    // Each half rounded to its upper 15 bits (a carry into the exponent is the right rounding; 0x7fff stays put).
    let ha = min(((a & 0xffffu) + 1u) >> 1u, 0x7fffu);
    let hb = min(((a >> 16u) + 1u) >> 1u, 0x7fffu);
    return Hit(t, PROC_BIT | (min(g.material, 255u) << 23u) | prim, proc_word(q.x | (q.y << 15u)), proc_word(ha | (hb << 15u)), rec, 0u);
}

// A procedural hit's attribute (GOut.attr): its material function's `i.uv`.
fn proc_attr(h: Hit) -> vec2<f32> {
    let p = proc_bits(h.v);
    return unpack2x16float(((p & 0x7fffu) << 1u) | (((p >> 15u) & 0x7fffu) << 17u));
}

// A procedural hit's world normal (geometric = shading) through its record's normal rows.
fn proc_normal(h: Hit) -> vec3<f32> {
    let r = instance_at(h.inst);
    let p = proc_bits(h.u);
    let n = proc_unoct(vec2<f32>(f32(p & 0x7fffu), f32(p >> 15u)) / 32767.0 * 2.0 - 1.0);
    return normalize(vec3<f32>(dot(r.n0.xyz, n), dot(r.n1.xyz, n), dot(r.n2.xyz, n)));
}

// Software traversal (without `hwrt`: trace_hw.wgsl's traversal is the hardware's).

@if(!hwrt) fn ray_aabb(o: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (bmin - o) * inv_d;
    let t1 = (bmax - o) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tn = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tf = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, tmax));
    return select(INF, tn, tn <= tf);
}

@if(!hwrt) fn intersect_tri(o: vec3<f32>, d: vec3<f32>, i: u32, tmax: f32) -> vec3<f32> {
    let k = i * 3u;
    let v0 = leaves[k].xyz;
    let e1 = leaves[k + 1u].xyz;
    let e2 = leaves[k + 2u].xyz;
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if (abs(det) < 1e-12) { return vec3<f32>(INF, 0.0, 0.0); }
    let inv = 1.0 / det;
    let tv = o - v0;
    let u = dot(tv, pv) * inv;
    if (u < 0.0 || u > 1.0) { return vec3<f32>(INF, 0.0, 0.0); }
    let qv = cross(tv, e1);
    let v = dot(d, qv) * inv;
    if (v < 0.0 || u + v > 1.0) { return vec3<f32>(INF, 0.0, 0.0); }
    let t = dot(e2, qv) * inv;
    if (t <= 0.0 || t >= tmax) { return vec3<f32>(INF, 0.0, 0.0); }
    return vec3<f32>(t, u, v);
}

// mode: TRACE_CLOSEST, TRACE_SHADOW (any hit among shadow casters), TRACE_ANY (any hit on any surface). The scene's
// triangles are its units' (trace_units.wgsl), then the procedural objects.
@if(!hwrt) fn trace(o: vec3<f32>, d: vec3<f32>, tmax_in: f32, mode: u32) -> Hit {
    var hit = Hit(tmax_in, 0xffffffffu, 0.0, 0.0, NO_INST, 0u);
    if (rays_off) { return hit; }
    @if(units) hit = trace_units(o, d, 1.0 / select(d, vec3<f32>(1e-20), abs(d) < vec3<f32>(1e-20)), hit, mode);
    if (has(F_PROC)) { return trace_procs(o, d, hit, mode); }
    return hit;
}

// Procedural geometry, software traversal (the reference the hardware one is checked against): each object's bounds,
// then its boxes through the object's BVH (scene::ProcLayout with `sw`: nodes as bvh::GpuNode words, and the box of
// each leaf slot, so the geometry function gets the box's own index).
@if(!hwrt) fn trace_procs(o: vec3<f32>, d: vec3<f32>, hit_in: Hit, mode: u32) -> Hit {
    var hit = hit_in;
    let first = P.procs.z;
    for (var k = 0u; k < P.procs.y; k++) {
        let rec = first + k;
        let r = instance_at(rec);
        if (mode == TRACE_SHADOW && r.info.w == 0u) { continue; }
        let lo = proc_point(r, o);
        let ld = proc_dir(r, d);
        let inv = 1.0 / select(ld, vec3<f32>(1e-20), abs(ld) < vec3<f32>(1e-20));
        let h = r.info.x;
        if (ray_aabb(lo, inv, proc_vec(h + 4u), proc_vec(h + 8u), hit.t) == INF) { continue; }
        let bw = pword(h + 1u);
        let nb = pword(h + 12u);
        let ob = pword(h + 13u);
        var stack: array<u32, 48>;
        var sp = 0u;
        var node = 0u;
        loop {
            let w = nb + node * 8u;
            let first_or_left = pword(w + 3u);
            let count = pword(w + 7u);
            if (count > 0u) {
                for (var q = 0u; q < count; q++) {
                    let p = pword(ob + first_or_left + q);
                    if (ray_aabb(lo, inv, proc_vec(bw + p * 6u), proc_vec(bw + p * 6u + 3u), hit.t) == INF) { continue; }
                    let g = proc_box(rec, p, lo, ld, 0.0, hit.t);
                    if (g.t >= 0.0) {
                        hit = proc_hit(g.t, g, p, rec);
                        if (mode != TRACE_CLOSEST) { return hit; }
                    }
                }
                if (sp == 0u) { break; }
                sp--;
                node = stack[sp];
                continue;
            }
            let wl = nb + first_or_left * 8u;
            var tl = ray_aabb(lo, inv, proc_vec(wl), proc_vec(wl + 4u), hit.t);
            var tr = ray_aabb(lo, inv, proc_vec(wl + 8u), proc_vec(wl + 12u), hit.t);
            if (tl == INF && tr == INF) {
                if (sp == 0u) { break; }
                sp--;
                node = stack[sp];
                continue;
            }
            var near = first_or_left;
            var far = first_or_left + 1u;
            if (tr < tl) {
                near = far;
                far = first_or_left;
                let tmp = tl; tl = tr; tr = tmp;
            }
            node = near;
            if (tr != INF && sp < 48u) {
                stack[sp] = far;
                sp++;
            }
        }
    }
    return hit;
}


// What a shadow ray keeps of its light: a weight, 0 where a surface stops it, and every caller multiplies by it.
// (Until 2026-11-16 a pass / stop decision; the glass's colour then reached only the callers that asked for it, and
// fog and volume points took its largest channel.)
//
// 解析灯和天空先查遮挡，再沿原区间逐层累计玻璃透射，最后只算一次介质。
fn shadow_tr(o: vec3<f32>, d: vec3<f32>, tmax: f32, sky: bool, rd: u32) -> vec3<f32> {
    shadow_hole = false;
    let tr = shadow_surfaces(o, d, tmax, sky);
    if (all(tr <= vec3<f32>(0.0))) { return tr; }
    return tr * media_shadow(o, d, tmax, rd);
}

// Whether a shadow ray's light can be less than whole in this kernel (glass that tints, media). Elsewhere the weight
// is 0 or 1, and `tr3` / `tr1` make it a constant 1 past the caller's test for 0, which the compiler folds away: such
// scenes' code is as it was with a decision (Bistro's trace is 2 % slower with the products left in, and 1 % with
// the callers' two tests side by side instead of nested).
fn shadow_weighted() -> bool { return (!approx(A_GLASS_SHADOWS) && has(F_GLASS)) || has(F_MEDIA) || has(F_HMEDIA); }
fn tr3(v: vec3<f32>) -> vec3<f32> {
    if (shadow_weighted()) { return v; }
    return vec3<f32>(1.0);
}
fn tr1(v: f32) -> f32 {
    if (shadow_weighted()) { return v; }
    return 1.0;
}

// The media's transmittance along a shadow ray: every medium's (ratio tracking: an unbiased estimate), or with
// A_MEDIA_SHADOWS the homogeneous ones' (water) alone, analytic.
fn media_shadow(o: vec3<f32>, d: vec3<f32>, tmax: f32, rd: u32) -> f32 {
    if (media_shadows()) { return media_tr(o, d, tmax, rd); }
    if (approx(A_MEDIA_SHADOWS) && has(F_HMEDIA)) { return media_homogeneous(o, d, tmax, false, rd).tr; }
    return 1.0;
}

// 首次查询只看投影物；后续最多八次查询按距离取最近表面。两阶段共享求交，
// 不能用首个任意命中的距离推进玻璃射线，也不能重置首段的 shadow_hole。

// Without A_GLASS_SHADOWS: what the glass a shadow ray crosses lets through (it has passed every opaque caster). At
// each glass surface the share of the BSDF's transmission lobe, transmission x (1 - the specular directional albedo)
// at the crossing angle, times the glass's colour. The ray goes straight (no refraction, no caustics), so a light seen from under
// water at more than the critical angle still lights through the surface, as its refracted light does. `sky`: an odd
// number of glass surfaces lets nothing through (sky_tr). Unattenuated, light under a water surface came both
// through it and from the paths it reflects back (a white furnace through water read 1.25).
fn shadow_surfaces(o_in: vec3<f32>, d: vec3<f32>, tmax: f32, sky: bool) -> vec3<f32> {
    var o = o_in;
    var left = tmax;
    var tr = vec3<f32>(1.0);
    var odd = false;
    var t0 = 0.0;
    for (var k = 0u; k <= 8u; k++) {
        let h = trace(o, d, left, select(TRACE_CLOSEST, TRACE_SHADOW, k == 0u));
        if (k == 0u) {
            if (h.tri != 0xffffffffu) { return vec3<f32>(0.0); }
            if (approx(A_GLASS_SHADOWS) || !has(F_GLASS)) { break; }
            continue;
        }
        if (h.tri == 0xffffffffu) { break; }
        t0 += h.t;
        let g = glass_hit(h, d, t0);
        if (g.share > 0.0) {
            tr *= g.share * g.tint;
            if (!g.thin) { odd = !odd; }
        }
        o = offset_origin(o + d * h.t, select(g.ng, -g.ng, dot(g.ng, d) < 0.0));
        left -= h.t;
        if (left <= 0.0 || all(tr <= vec3<f32>(0.0))) { break; }
    }
    if (sky && odd) { return vec3<f32>(0.0); }
    return tr;
}

// What reaches a lit point from an analytic light (`shadow_tr`). `shadows` false (a light that casts none): 1, no ray.
fn light_vis(shadows: bool, o: vec3<f32>, d: vec3<f32>, tmax: f32, rd: u32) -> vec3<f32> {
    if (!shadows) {
        shadow_hole = false;
        return vec3<f32>(1.0);
    }
    return shadow_tr(o, d, tmax, false, rd);
}

// Glass at a hit along d, `t` from the ray's start (texture LOD): its geometric normal, the share of the ray its
// transmission takes at that angle (transmission (x its texture) x (1 - a Schlick specular albedo); 0: not glass), its
// tint (base colour x texture: what the transmission lobe passes), and whether a ray from that side is totally
// reflected.
struct GlassAt { ng: vec3<f32>, share: f32, tir: bool, thin: bool, tint: vec3<f32> };

// `glass_at` of any hit: procedural surfaces are opaque (`surface_proc`). (Kept out of glass_at itself: there, even
// compiled out, it changed how Metal compiled the glass path, and glass scenes rendered 0.08 % of values differently.)
fn glass_hit(h: Hit, d: vec3<f32>, t: f32) -> GlassAt {
    if (is_proc(h)) { return GlassAt(proc_normal(h), 0.0, false, false, vec3<f32>(1.0)); }
    return glass_at(h, d, t);
}

fn glass_at(h: Hit, d: vec3<f32>, t: f32) -> GlassAt {
    let td = tri_data(h.tri, h.inst, h.part);
    var a = td.a;
    var e1 = td.e1;
    var e2 = td.e2;
    var side = 1.0;
    if (has(F_INST) && h.inst != NO_INST) {
        let r = instance_at(h.inst);
        e1 = inst_vec(r, e1);
        e2 = inst_vec(r, e2);
        a = inst_attr(r, a);
        side = inst_sign(r);
    }
    let m = material_at(material_of(a, h.inst));
    var g = GlassAt(normalize(cross(e1, e2)) * side, 0.0, false, (m.tex1.z & MAT_THIN_WALLED) != 0, vec3<f32>(1.0));
    var tr = clamp(m.layer.x, 0.0, 1.0);
    var rough = m.params.y;
    var metal = m.params.x;
    if (tr <= 0.0) { return g; }
    g.tint = m.base_color.rgb;
    if ((m.tex1.z & MAT_INTERIOR) != 0) { return g; }
    if (has(F_TINT)) { g.tint *= obj_tint(object_of(a)); }
    if (has(F_VCOLOR) && m.uv.w > 0.0) { g.tint *= vcolor(h.tri, h.u, h.v); }
    if (has(F_TEX) && (m.tex0.x >= 0 || m.uv.z > 0.5 || m.tex0.z >= 0 || m.tex0.w >= 0)) {
        let uv = mesh_uv(a, m, h.u, h.v);
        let fp = max(t * 2.0 * P.cam_pos.w / lod_height(), 1e-7);
        let lod = mesh_lod(mesh_density(e1, e2, a, m), fp * fp, 1.0) - LOD_BIAS;
        if (m.tex0.x >= 0) { g.tint *= srgb_to_linear(tex(m.tex0.x, uv, lod).rgb); }
        if (m.uv.z > 0.5) { tr *= tex(i32(m.uv.z) - 1, uv, lod).r; }
        if (m.tex0.z >= 0) {
            let rm = tex(m.tex0.z, uv, lod);
            rough = select(rough * rm.g, 1.0 - m.mp[0].a * rm.a, (m.tex1.z & 32) != 0);
        }
        if (m.tex0.w >= 0) { metal *= tex(m.tex0.w, uv, lod).b; }
    }
    tr *= 1.0 - clamp(metal, 0.0, 1.0);
    let c = abs(dot(g.ng, d));
    let ior = max(m.layer.y, 1.0001);
    let eta = select(1.0 / ior, ior, dot(g.ng, d) > 0.0);
    g.tir = !g.thin && eta * eta * (1.0 - c * c) >= 1.0;
    // 光滑薄片使用与相机相同的双界面 Fresnel，而非在斜入射角套用正入射近似。
    if (g.thin && rough <= GLASS_DELTA) {
        g.share = tr * (1.0 - fresnel_dielectric_thin(c, ior));
        return g;
    }
    // (Schlick from either side, no total reflection: the ray goes straight where the light it stands for refracts,
    // glass_tr. With the dielectric's own reflectance a surface seen past the critical angle let the whole sky
    // through: water/furnace 1.16.)
    let r = (ior - 1.0) / (ior + 1.0);
    let f0 = r * r;
    let f0_eff = select(f0, (2.0 * f0) / (1.0 + f0), g.thin);
    // What the interface lets through: all but the specular lobe's directional albedo at this roughness and angle (as
    // `lobes` has it: `spec_terms`).
    g.share = tr * (1.0 - spec_terms(vec3<f32>(f0_eff), energy_lookup(clamp(rough, 0.02, 1.0), c), P.misc.z).e.x);
    return g;
}

// Shadow rays toward the environment: `shadow_tr` with `sky`, where glass that bends the ray (an odd number of glass
// surfaces: a water surface, the shading point inside a glass solid) blocks it. The sky there is the refracted paths'
// (the path loop counts it in full past such glass), which find it where it is (Snell's window from under water).
fn sky_tr(o: vec3<f32>, d: vec3<f32>, rd: u32) -> vec3<f32> {
    return shadow_tr(o, d, INF, true, rd);
}

// Live homogeneous media (VolumeMesh `homogeneous`: constant coefficients, Coeff = albedo rgb + extinction, Emission rgb,
// in the function's first parameters) along o + d t, t < tmax, without the volume function: transmittance, and with
// `light` the emission and the in-scattering from the volume voxels at each crossing's middle. The live megakernel's
// only media code: water and other constant media attenuate reflection, refraction and shadow rays; other media are
// the camera rays' alone (media_composite).
fn media_homogeneous(o: vec3<f32>, d: vec3<f32>, tmax: f32, light: bool, rd: u32) -> March {
    var r = March(1.0, vec3<f32>(0.0), vec2<f32>(1.0, 0.0));
    let n = min(u32(P.time.w), 32u);
    if (!light) {
        // Transmittance alone: the media's product, in any order.
        for (var k = 0u; k < n; k++) {
            let m = medium_at(k);
            if (m.a.z == 0u) { continue; }
            let sp = medium_span(m, o, d);
            let a = max(sp.x, 0.0);
            let b = min(sp.y, tmax);
            if (a < b) { r.tr *= exp(-m.p[0].w * (b - a)); }
        }
        return r;
    }
    // With their light: along the ray, a stretch at a time between the points where it enters or leaves a medium, the
    // coefficients of the media it is in there summed (media may overlap, and the table's order is not the ray's).
    var t = 0.0;
    for (var s = 0u; s <= 2u * n; s++) {
        var st = 0.0;
        var sc = vec3<f32>(0.0);
        var em = vec3<f32>(0.0);
        var end = tmax;
        var inside = false;
        for (var k = 0u; k < n; k++) {
            let m = medium_at(k);
            if (m.a.z == 0u) { continue; }
            let sp = medium_span(m, o, d);
            let a = max(sp.x, 0.0);
            let b = min(sp.y, tmax);
            if (a >= b) { continue; }
            if (a > t) {
                end = min(end, a);
            } else if (b > t) {
                inside = true;
                end = min(end, b);
                st += m.p[0].w;
                sc += m.p[0].rgb * m.p[0].w;
                em += m.p[1].rgb;
            }
        }
        if (inside) {
            let len = end - t;
            let tr = exp(-st * len);
            // In-scattering at two points stratified by transmittance (half of what scatters toward o happens before
            // the first, ...): one lookup in the middle lit a deep crossing with its dimmer depth.
            var lin = vec3<f32>(0.0);
            if (cache_on()) {
                let u2 = rng2(rng_sub(rd, 0x100u + s));
                for (var j = 0u; j < 2u; j++) {
                    let q = (f32(j) + u2[j]) * 0.5 * (1.0 - tr);
                    let tt = select(-log(1.0 - q) / st, (f32(j) + 0.5) * 0.5 * len, st <= 1e-6);
                    lin += 0.5 * cache_point(o + d * (t + tt)).rgb;
                }
            }
            let w = select(len, (1.0 - tr) / st, st > 1e-6);
            r.light += r.tr * (sc * lin + em) * w;
            r.tr *= tr;
        }
        if (end >= tmax) { break; }
        t = end;
    }
    return r;
}

// Every medium on a shadow ray (`media_tr`): without A_MEDIA_SHADOWS, and in the live media voxel training
// (media_train sets `media_voxels`). With it a live trace's shadow rays run no volume function: inlined at every
// shadow ray they cost Kabukichō 0.4 ms with a smoke column out of view (the homogeneous ones are what is left: `media_shadow`).
var<private> media_voxels: bool = false;
fn media_shadows() -> bool { return (!approx(A_MEDIA_SHADOWS) || media_voxels) && has(F_MEDIA) && P.time.w > 0.5; }

// Shadow rays toward emissive surfaces: every surface blocks them, as it blocks the BSDF rays that find the same
// emitters (their MIS partner; a pass-through here counted light that no path can reach, and more of it the larger
// the emitter's sampling share). UE's path tracer, too, reaches emissive surfaces only through rays that every mesh
// blocks.
// 相机首段发光面采样优先查遮罩快表；行失效时求当前 alpha，不把缺失的快表当实心。
// 间接光的简化仍由 cutouts_opaque 控制，离线光路仍直接测材质。
// Until 2026-12-02 every cutout was opaque to these rays at camera hits too, the leaves of a tree blocking as whole
// cards: a bias accepted on 2026-11-09 for the Bistro crowd's 60 fps (the alpha tests of these rays were ~0.9 ms of
// its frame), measured then at ~1.7 % of the light under foliage at one pose. Beside the potted bushes and the hedge
// of Bistro's walk it was more: 0.78 and 0.71 of the offline render's light there (an M4 at half resolution), and
// by the maps 0.97 and 0.99, which is what the alpha test itself reads. The frame at the street's first view and
// over the walk: 15.5 and 16.8 ms as it was, 16.0 and 17.9 by the maps, 18.2 and 20.6 with the alpha tested, each
// hole then passed by a query of its own (Bistro's leaf cards are 2,200 texels across and three fifths hole).
fn emitter_tr(o: vec3<f32>, d: vec3<f32>, tmax: f32, rd: u32) -> f32 {
    shadow_hole = false;
    if (trace(o, d, tmax, select(TRACE_ANY, TRACE_ANY_OPAQUE, approx(A_CUTOUT_EMITTERS))).tri != 0xffffffffu) { return 0.0; }
    return media_shadow(o, d, tmax, rd);
}

// A shadow ray any surface stops (fog and volume points toward emitters).
fn any_tr(o: vec3<f32>, d: vec3<f32>, tmax: f32, rd: u32) -> f32 {
    shadow_hole = false;
    if (trace(o, d, tmax, TRACE_ANY).tri != 0xffffffffu) { return 0.0; }
    return media_shadow(o, d, tmax, rd);
}

// ------------------------------------------------------------------------------------------------
// Surface

const MAT_GLTF_SPECULAR: i32 = 128;

fn specular_proxy(f0: vec3<f32>) -> f32 {
    return dot(f0, vec3<f32>(0.2126, 0.7152, 0.0722)) / 0.08;
}
// 两种缓存都保存已求值的介质 RGB，而非截短 IOR 或亮度均值。平方根编码给暗色更多精度。
fn pack_gltf_f0(f0: vec3<f32>) -> u32 {
    let q = vec3<u32>(round(sqrt(saturate(f0)) * 1023.0));
    return q.x | (q.y << 10u) | (q.z << 20u);
}
fn unpack_gltf_f0(v: u32) -> vec3<f32> {
    let q = vec3<f32>(vec3<u32>(v, v >> 10u, v >> 20u) & vec3<u32>(1023u)) / 1023.0;
    return q * q;
}

struct Surface {
    optical_id: u32,
    optical_object: u32,
    optical_error: f32,
    p: vec3<f32>,
    ng: vec3<f32>,
    n: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    specular: f32,
    // w=0 普通标量；1 旧镜面光泽；[2,3] 为 glTF 非金属 F0.rgb、2 + F90。
    // 不提前混入金属，以免镜面权重或颜色贴图衰减了金属本身。
    sg_f0: vec4<f32>,
    emissive: vec3<f32>,
    front: bool,
    card: bool,
    // Shading changes over time (animated emission, rain ripples): the live viewport keeps a short history here.
    anim: bool,
    // Glass (transmission share, index of refraction, thin-walled sheet) and clearcoat (amount, perceptual roughness).
    transmission: f32,
    ior: f32,
    thin: bool,
    coat: f32,
    coat_rough: f32,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// Texture pages: `lod` is log2 of the ray footprint in texture-UV units; the mip level adds the texture's resolution.
fn tex_level(id: i32, uv: vec2<f32>, level: f32) -> vec4<f32> {
    let a = tex_info_at(u32(id) * 2u);
    let b = tex_info_at(u32(id) * 2u + 1u);
    let f = select(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), fract(uv), b.y > 0.5);
    return textureSampleLevel(textures, samp, a.xy + f * a.zw, i32(b.x), clamp(level, 0.0, TEX_MAX_LEVEL));
}

fn tex(id: i32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let b = tex_info_at(u32(id) * 2u + 1u);
    return tex_level(id, uv, lod + 0.5 * log2(b.z * b.w));
}

fn mesh_uv(a: TriAttr, m: Material, u: f32, v: f32) -> vec2<f32> {
    let w = 1.0 - u - v;
    let source = vec2<f32>(a.n0.w, a.n1.w) * w + vec2<f32>(a.n2.w, a.uv.x) * u + a.uv.yz * v;
    return mapped_uv(source, m);
}
fn mapped_uv(source: vec2<f32>, m: Material) -> vec2<f32> {
    let q = source * m.uv.xy;
    if (m.uv2.z == 0.0) { return q + m.uv2.xy; }
    let c = cos(m.uv2.z); let s = sin(m.uv2.z);
    return vec2<f32>(c*q.x-s*q.y, s*q.x+c*q.y) + m.uv2.xy;
}

// The square of a triangle's texel density (texture-UV units per metre, incl. material repeat) as the two it is the
// ratio of, from the triangle where it is hit: (its UV area x the repeat, its area), its edges e1, e2 as it stands in
// the world; (the repeat, 1) where one of the two has no size.
fn mesh_density(e1: vec3<f32>, e2: vec3<f32>, a: TriAttr, m: Material) -> vec2<f32> {
    let uv0 = vec2<f32>(a.n0.w, a.n1.w);
    let d1 = vec2<f32>(a.n2.w, a.uv.x) - uv0;
    let d2 = a.uv.yz - uv0;
    // (Twice each area: the halves cancel.)
    let uv_area = abs(d1.x * d2.y - d2.x * d1.y);
    let area = length(cross(e1, e2));
    let rep = max(abs(m.uv.x * m.uv.y), 1e-12);
    let sized = area > 2e-12 && uv_area > 2e-14;
    return vec2<f32>(select(rep, uv_area * rep, sized), select(1.0, area, sized));
}
// The level a texture is read at, less its own size's: half the log of the density times a footprint's square (m^2)
// over `over` (1: nothing more).
fn mesh_lod(density: vec2<f32>, footprint2: f32, over: f32) -> f32 { return 0.5 * log2(max(density.x * footprint2 / (density.y * over), 1e-30)); }

// ------------------------------------------------------------------------------------------------
// Material functions: scene-supplied WGSL (like a UE Custom-HLSL material), docs/MATERIAL_FUNCTIONS.md.
// Inputs in world space (metres, Y up); helpers convert to UE space (cm, Z up) for ported UE code.

struct MatIn {
    wp: vec3<f32>,   // world position, m
    n: vec3<f32>,    // vertex normal (facing the viewer)
    ng: vec3<f32>,   // geometric normal (facing the viewer)
    t: vec3<f32>,    // tangent (+u)
    b: vec3<f32>,    // bitangent (image up = -v)
    uv: vec2<f32>,   // mesh UV0 (image convention: v down)
    uvd: f32,        // log2(mesh UV units per metre): msample(..., exp2(i.uvd)) for mesh-UV lookups
    view: vec3<f32>, // unit vector toward the viewer / ray origin
    op: vec3<f32>,   // object pivot, m
    ob: vec3<f32>,   // object world bounds size, m
    time: f32,
    wetness: f32,
    rain: f32,
    lod: f32,        // log2 of the ray footprint, m
    depth: u32,      // path vertex (0 = camera hit)
    power: f32,      // instance power (UE "Power"): scale the emission by it
    near: bool,      // seen directly or in mirror-like reflections (puddles, glass): where fine detail shows
    custom: vec4<f32>, // per-instance data (UE PerInstanceCustomData): the object's `customData`, or its particle's
};

struct MatOut {
    base: vec3<f32>,
    roughness: f32,
    metallic: f32,
    specular: f32,
    emissive: vec3<f32>,
    normal: vec3<f32>, // world-space shading normal
    opacity: f32,      // alpha-tested against the material's alphaTest
    animated: bool,    // the shading here moves with time (live: short history, as for animated emission)
};

// Texture slot `slot` of the material function at `uv`, mip from the ray footprint and `uv_per_m` (uv units / m).
fn msample(m: Material, i: MatIn, slot: u32, uv: vec2<f32>, uv_per_m: f32) -> vec4<f32> {
    let id = m.mt[slot];
    if (id < 0) { return vec4<f32>(1.0); }
    return tex(id, uv, i.lod + log2(max(uv_per_m, 1e-9)) - LOD_BIAS);
}

// Colour texture (sRGB-encoded) -> linear rgb, alpha as stored.
fn msample_color(m: Material, i: MatIn, slot: u32, uv: vec2<f32>, uv_per_m: f32) -> vec4<f32> {
    let c = msample(m, i, slot, uv, uv_per_m);
    return vec4<f32>(srgb_to_linear(c.rgb), c.a);
}

// Tangent-space normal (x along +u, y image-up, z out) -> world.
fn tangent_normal(i: MatIn, tn: vec3<f32>) -> vec3<f32> {
    let w = i.t * tn.x + i.b * tn.y + i.n * tn.z;
    if (dot(w, w) < 1e-12) { return i.n; }
    let nn = normalize(w);
    return select(i.n, nn, dot(nn, i.ng) > 0.0);
}

// Unreal space: (X, Y, Z) cm, Z up = ours (x, z, y) * 100.
fn ue_pos(p: vec3<f32>) -> vec3<f32> { return vec3<f32>(p.x, p.z, p.y) * 100.0; }
fn ue_vec(v: vec3<f32>) -> vec3<f32> { return vec3<f32>(v.x, v.z, v.y); }
fn from_ue_vec(v: vec3<f32>) -> vec3<f32> { return vec3<f32>(v.x, v.z, v.y); }

// @material-functions-begin
fn material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }
fn translucent_material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }
fn alpha_material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }
fn emissive_material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut { return base; }
// @material-functions-end

fn object_of(a: TriAttr) -> u32 { return bitcast<u32>(a.x.y); }
// vec4s per object (scene.rs OBJECT_STRIDE): (pivot, power), (bounds size, time of the last power edit), per-instance
// data (`MatIn.custom`).
// 普通宿主沿用特化常量；固定 View 只从本帧绑定读取步幅。
@if(!runtime_view) override OBJECT_STRIDE: u32 = select(3u, 4u, (FEAT & F_TINT) != 0u);
@if(!runtime_view) fn object_stride() -> u32 { return OBJECT_STRIDE; }
@if(runtime_view) fn object_stride() -> u32 { return select(3u, 4u, has(F_TINT)); }
// An instanced object's instance colour (three.js `instanceColor`), white for every other object.
fn obj_tint(oi: u32) -> vec3<f32> { return object_at(oi * object_stride() + 3u).rgb; }
// Instance power (UE material "Power", scripts animate it): scales the emission of everything the node draws.
fn obj_power(a: TriAttr) -> f32 { return object_at(object_of(a) * object_stride()).w; }

// Inputs at a point of triangle ti (barycentrics u, v) for material functions outside full shading (alpha, NEE).
// `inst`: the instance the triangle is placed by (as `surface` places it); `part`: as a hit's. (By F_IFUNC, not by
// F_INST: where no instanced mesh has a function the placement is not compiled in.)
fn mat_in_at(ti: u32, inst: u32, part: u32, u: f32, v: f32, view: vec3<f32>, lod: f32) -> MatIn {
    let td = tri_data(ti, inst, part);
    var a = td.a;
    var v0 = td.v0;
    var e1 = td.e1;
    var e2 = td.e2;
    var side = 1.0;
    if (has(F_IFUNC) && inst != NO_INST) {
        let r = instance_at(inst);
        v0 = inst_vec(r, v0) + vec3<f32>(r.m0.w, r.m1.w, r.m2.w);
        e1 = inst_vec(r, e1);
        e2 = inst_vec(r, e2);
        a = inst_attr(r, a);
        side = inst_sign(r);
    }
    let m = material_at(material_of(a, inst));
    let w = 1.0 - u - v;
    let p = v0 + e1 * u + e2 * v;
    let ng = normalize(cross(e1, e2)) * side;
    var n = normalize(a.n0.xyz * w + a.n1.xyz * u + a.n2.xyz * v);
    // (Its frame placed as its attributes are: by F_IFUNC.)
    var placed = NO_INST;
    if (has(F_IFUNC)) { placed = inst; }
    let tw = hit_tangent(td, placed, u, v);
    let t = normalize(tw.xyz - n * dot(n, tw.xyz) + vec3<f32>(1e-9));
    let oi = object_of(a);
    return MatIn(p, n, ng, t, cross(n, t) * tw.w, mesh_uv(a, m, u, v), mesh_lod(mesh_density(e1, e2, a, m), 1.0, 1.0), view, object_at(oi * object_stride()).xyz, object_at(oi * object_stride() + 1u).xyz,
                 P.time.x, P.time.y, P.time.z, lod, cur_depth, object_at(oi * object_stride()).w, cur_depth == 0u || mirror_path,
                 object_at(oi * object_stride() + 2u));
}

// three.js `toneMapped: false` (MAT_NO_TONEMAP): what such a material shows is a display value, so where the camera
// sees it its emission is divided by the frame's exposure scale (P.misc.y) and the exposure that follows gives the
// value back. Only there. The light it sheds is its emission as the scene states it, whether a bounce finds it or an
// emitter sample does (the two are weighed against each other, and the emitter table's weights are made from the
// same value): scaled, a sign would light a street by day as thousands of its own power.
fn no_tonemap_scale(m: Material) -> f32 {
    if ((m.tex1.z & MAT_NO_TONEMAP) != 0 && P.misc.y > 0.0) { return 1.0 / max(P.misc.y, 1e-6); }
    return 1.0;
}

fn mat_base(m: Material) -> MatOut {
    return MatOut(m.base_color.rgb, m.params.y, m.params.x, m.params.z, m.emissive.rgb, vec3<f32>(0.0, 1.0, 0.0), m.base_color.a, false);
}

// A_CUTOUT_PATHS: rays past the camera ray and its own light samples, off mirror-like paths (whose image is still seen), take
// alpha-cutout triangles as opaque: no alpha test, no stepping through the leaves behind. The leaves of a tree are then
// solid cards to indirect light and to the light samples of later bounces. Through foliage that was most of the trace:
// Bistro along its camera path, frame GPU 16.1 / 19.9 ms -> 14.2 / 16.0 at its first pose / 15 s in; against the
// unbiased offline render the live image 0.3 % darker, ΔE +0.02–0.04 (the clamps' darkening is 9–13 %). Offline
// rendering always tests.
fn cutouts_opaque() -> bool {
    return approx(A_CUTOUT_PATHS) && cur_depth >= 1u && !mirror_path;
}

// A path stays mirror-like (`mirror_path`) through specular samples off surfaces smoother than this.
const MIRROR_ROUGHNESS: f32 = 0.3;

// Whether a cutout let the last shadow ray through (the shadow rays' functions clear it, `trace` sets it).
var<private> shadow_hole: bool = false;

// Set around a `direct_light` that no BSDF ray follows (where a path ends without the cache): its light samples
// take the whole of their light. Weighed against a BSDF ray that is never traced they kept their MIS share alone:
// of a uniform sky on a Lambert surface, ln 17 / 16 = 18 %.
var<private> nee_alone: bool = false;

// Which of a vertex's direct light `direct_light` takes: all of it; or, where a live frame's camera hit has the lights
// it resamples (one of many chosen, then its shadow ray: the emitters, and the local lights past those summed
// exactly, `local_lights`) in a pass of their own (`direct`), all but those (`main`: the directional lights, the
// local lights summed exactly, the sky) or those alone (the pass).
const DL_ALL: u32 = 0u;
const DL_REST: u32 = 1u;
const DL_SAMPLED: u32 = 2u;
// (The directional lights alone: the guides' pass, each output pixel's own.)
const DL_SUN: u32 = 3u;
var<private> dl_part: u32 = 0u;

// `direct_light` without the sky: a surface seen in a reflection lights itself from the lights, the sky's light
// there is the radiance cache's.
var<private> lights_only: bool = false;

// Alpha-cutout test for candidate hits on masked triangles (mesh UVs, footprint of a camera ray at distance t). `inst`:
// the instance the triangle belongs to (it places the triangle's edges: its texel density); `part`: as a hit's.
fn alpha_pass(ti: u32, inst: u32, part: u32, u: f32, v: f32, t: f32) -> bool {
    let td = tri_data(ti, inst, part);
    let a = td.a;
    let m = material_at(material_of(a, inst));
    var alpha = m.base_color.a;
    if (has(F_TEX) && m.tex0.x >= 0) {
        var e1 = td.e1;
        var e2 = td.e2;
        if (has(F_INST) && inst != NO_INST) {
            let r = instance_at(inst);
            e1 = inst_vec(r, e1);
            e2 = inst_vec(r, e2);
        }
        let fp = max(t * 2.0 * P.cam_pos.w / lod_height(), 1e-7);
        let lod = mesh_lod(mesh_density(e1, e2, a, m), fp * fp, 1.0) - LOD_BIAS;
        alpha *= tex(m.tex0.x, mesh_uv(a, m, u, v), lod).a;
    }
    if (has(F_FUNC) && m.tex1.w > 0) {
        let i = mat_in_at(ti, inst, part, u, v, vec3<f32>(0.0, 1.0, 0.0), log2(max(t * 2.0 * P.cam_pos.w / lod_height(), 1e-7)));
        var b = mat_base(m);
        b.opacity = alpha;
        alpha = alpha_material_function(m.tex1.w - 1, i, m, b).opacity;
    }
    if (has(F_COVERAGE) && m.uv2.w < 0.0) {
        // Bernoulli 覆盖：命中时着色，否则沿原射线继续；不重复乘 alpha。
        // 同一采样在同一图元位置保持一致，换层、实例、帧独立。不要使用局部块坐标。
        let layer = pcg(ti ^ pcg(inst) ^ pcg(part + 0x59c3af27u));
        let point = pcg(bitcast<u32>(u) ^ pcg(bitcast<u32>(v)));
        let bits = pcg(layer ^ point ^ pcg(P.size.z ^ P.size.w));
        return f32(bits >> 8u) * (1.0 / 16777216.0) < clamp(alpha, 0.0, 1.0);
    }
    return alpha >= m.uv2.w;
}

// Emitted radiance at `uv`: factor x emissive map.
fn emission(m: Material, uv: vec2<f32>, lod: f32) -> vec3<f32> {
    var em = m.emissive.rgb;
    if (all(em <= vec3<f32>(0.0))) { return em; }
    if (has(F_TEX) && m.tex1.x >= 0) { em *= srgb_to_linear(tex(m.tex1.x, uv, lod).rgb); }
    return em;
}

// Surface emission integrated by both NEE and BSDF sampling is the same
// function of the hit point. Interpolate *linear* radiance, not the atlas’s
// sRGB bytes. Its gutters already implement repeat and clamp at the boundary.
fn emission_at_point(m: Material, uv: vec2<f32>) -> vec3<f32> {
    let id = m.tex1.x;
    if (!has(F_TEX) || id < 0 || all(m.emissive.rgb <= vec3<f32>(0.0))) { return m.emissive.rgb; }
    let tile = tex_info_at(u32(id) * 2u);
    let info = tex_info_at(u32(id) * 2u + 1u);
    let f = select(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), fract(uv), info.y > 0.5);
    let p = (tile.xy + tile.zw * f) * vec2<f32>(textureDimensions(textures, 0)) - 0.5;
    let ij = vec2<i32>(floor(p));
    let layer = i32(info.x);
    let a = srgb_to_linear(textureLoad(textures, ij, layer, 0).rgb);
    let b = srgb_to_linear(textureLoad(textures, ij + vec2<i32>(1, 0), layer, 0).rgb);
    let c = srgb_to_linear(textureLoad(textures, ij + vec2<i32>(0, 1), layer, 0).rgb);
    let d = srgb_to_linear(textureLoad(textures, ij + vec2<i32>(1, 1), layer, 0).rgb);
    let w = fract(p);
    return m.emissive.rgb * mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// 候选阶段只需介质身份与几何朝向，避免访问完整表面的纹理、切线和着色模型。
struct OpticalCandidate { optical_id: u32, optical_object: u32, front: bool, ng: vec3<f32> }
@if(hwrt) fn optical_candidate(h: Hit,d: vec3<f32>) -> OpticalCandidate {
    let r = instance_at(h.inst);
    let mi = row_word(r.info.w,h.part,0u) & ROW_MATERIAL;
    let optical = (material_at(mi).tex1.z & MAT_INTERIOR) != 0;
    let td = tri_data(h.tri,h.inst,h.part);
    let n = normalize(cross(inst_vec(r,td.e1),inst_vec(r,td.e2))) * inst_sign(r);
    let front = dot(n,d) < 0.0;
    return OpticalCandidate(select(0u,mi+1u,optical),h.inst,front,select(-n,n,front));
}

// `width` = ray-cone footprint (m) at the hit, for texture LOD.
fn surface(o: vec3<f32>, d: vec3<f32>, h: Hit, width: f32) -> Surface {
    if (is_proc(h)) { return surface_proc(o, d, h, width); }
    let i = h.tri;
    let td = tri_data(i, h.inst, h.part);
    var e1 = td.e1;
    var e2 = td.e2;
    var a = td.a;
    var side = 1.0;
    if (has(F_INST) && h.inst != NO_INST) {
        let r = instance_at(h.inst);
        e1 = inst_vec(r, e1);
        e2 = inst_vec(r, e2);
        a = inst_attr(r, a);
        side = inst_sign(r);
    }
    let w = 1.0 - h.u - h.v;
    var ng = normalize(cross(e1, e2)) * side;
    var n = normalize(a.n0.xyz * w + a.n1.xyz * h.u + a.n2.xyz * h.v);
    let mi = material_of(a, h.inst);
    let m = material_at(mi);
    let front = dot(ng, d) < 0.0;
    if (!front) { ng = -ng; }
    if (dot(n, ng) < 0.0) { n = -n; }
    let p = o + d * h.t;

    let near = cur_depth == 0u || mirror_path;
    let fast_b = fast_bounce_on();
    let fast_sec = fast_b && !near;
    var uv = mesh_uv(a, m, h.u, h.v);
    let editable = m.tex1.w == 0 && m.mp[7].w == 1.0;
    if (editable && m.mp[7].y > 0.0) {
        let axis = abs(ng);
        var plane = p.xy;
        if (axis.x > max(axis.y, axis.z)) { plane = p.zy; } else if (axis.y > axis.z) { plane = p.xz; }
        uv = mapped_uv(plane, m);
    }
    let density = mesh_density(e1, e2, a, m);
    let fp = max(width, 1e-7);
    let lod = mesh_lod(density, fp * fp, max(abs(dot(ng, d)), 1e-3)) - LOD_BIAS + select(0.0, 2.5, fast_sec);

    var s: Surface;
    s.p = p;
    if (has(F_INTERIOR) && (m.tex1.z & MAT_INTERIOR) != 0) {
        s.optical_id = mi+1u;
        s.optical_object = select(object_of(a),h.inst,h.inst!=NO_INST);
        // 从重心坐标重建界面，避免远处相机 o + t*d 相消。平移最后加。
        var q = td.v0 + (td.e1*h.u + td.e2*h.v);
        if (has(F_INST) && h.inst != NO_INST) {
            let r = instance_at(h.inst);
            q = inst_vec(r,q) + vec3<f32>(r.m0.w,r.m1.w,r.m2.w);
        }
        s.p = q;
        // f32 舍入余量：世界坐标逐轴投影到几何法向，另留局部三角形求交误差。
        // 这是数值估计而非任意实例变换的严格界，不能从实际自由程扣除。
        let extent = max(abs(e1),abs(e2));
        let scale = max(extent.x,max(extent.y,extent.z));
        s.optical_error = (4.0*dot(abs(ng),abs(q)) + 8.0*scale) * 1.1920929e-7;
    }
    s.front = front;
    s.card = (m.tex1.z & MAT_EMITTER_CARD) != 0;
    s.thin = false;
    var base = m.base_color.rgb;
    if (has(F_TINT)) { base *= obj_tint(object_of(a)); }
    if (has(F_VCOLOR) && m.uv.w > 0.0) { base *= vcolor(i, h.u, h.v); }
    var rough = m.params.y;
    var metal = m.params.x;
    var spec = m.params.z;
    if (!has(F_TEX) && (m.tex1.z & 32) != 0) {
        s.sg_f0 = vec4<f32>(m.mp[0].rgb, 1.0);
        spec = dot(m.mp[0].rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) / 0.08;
    }
    if (has(F_TEX)) {
        if (m.tex0.x >= 0) { base *= srgb_to_linear(tex(m.tex0.x, uv, lod).rgb); }
        if ((m.tex1.z & 32) != 0) {
            var sg = m.mp[0];
            if (m.tex0.z >= 0) {
                let q = tex(m.tex0.z, uv, lod);
                sg *= vec4<f32>(srgb_to_linear(q.rgb), q.a);
            }
            rough = 1.0 - sg.a;
            spec = dot(sg.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) / 0.08;
            s.sg_f0 = vec4<f32>(sg.rgb, 1.0);
        } else if (fast_b && m.tex0.z >= 0 && m.tex0.z == m.tex0.w) {
            let rm = tex(m.tex0.z, uv, lod);
            rough *= rm.g;
            metal *= rm.b;
        } else {
            if (m.tex0.z >= 0) { rough *= tex(m.tex0.z, uv, lod).g; }
            if (m.tex0.w >= 0) { metal *= tex(m.tex0.w, uv, lod).b; }
        }
    }
    if (has(F_TEX) && editable) {
        if (m.tex1.y >= 0) { base *= mix(1.0, tex(m.tex1.y, uv, lod).r, m.mp[7].x); }
        if (m.mt[7] >= 0) { spec *= tex(m.mt[7], uv, lod).r; }
    }
    // Only visible primary emitters use the camera footprint. A path hitting
    // a mesh light must not get a different texture from light sampling.
    if (cur_depth != 0u && m.tex1.w == 0) {
        s.emissive = emission_at_point(m, uv) * obj_power(a);
    } else {
        s.emissive = emission(m, uv, lod) * obj_power(a);
    }
    // Where what the surface shows is a display value (`no_tonemap_scale`): to the camera's own ray.
    var shown = cur_depth == 0u;
    // three.js MeshBasicMaterial: its colour to camera rays and mirror-like paths, lit by nothing, lighting nothing
    // (so shown wherever it shows at all).
    if (has(F_UNLIT) && (m.tex1.z & MAT_UNLIT) != 0) {
        s.emissive = select(vec3<f32>(0.0), base, cur_depth == 0u || mirror_path);
        shown = true;
        base = vec3<f32>(0.0);
        spec = 0.0;
        metal = 0.0;
    }
    // Power just changed by a script / gameplay (objects[1].w = scene time of the edit): short history.
    if (fast_sec) {
        s.anim = false;
    } else {
        s.anim = P.time.x - object_at(object_of(a) * object_stride() + 1u).w < 0.5;
    }
    // Detail that only matters where it is seen directly or in mirror-like reflections (puddles, glass, chrome).
    var nvar_a2 = 0.0;
    var pn_dev = 0.0;
    if (has(F_TEX) && m.tex0.y >= 0 && near) {
        let tn = tex(m.tex0.y, uv, lod).xyz * 2.0 - 1.0;
        // 交互时用法线长度近似像素内方差。静止首命中已有逐帧亚像素积分，
        // 8 位法线量化造成的长度误差若再转为斜率方差，会在光滑地砖上变成碎高光。
        // 透射界面的粗糙度还决定玻璃链路，沿用原判据。
        let sampled_surface = P.execution.z != 0u && cur_depth == 0u && m.layer.x <= 0.0;
        if (LIVE && approx(A_PATH_REG) && !sampled_surface) {
            let r_len = clamp(length(tn), 0.1, 1.0);
            nvar_a2 = clamp(2.0 * m.params.w * m.params.w * (1.0 - r_len) / r_len, 0.0, 1.0);
        }
        let tw = hit_tangent(td, h.inst, h.u, h.v);
        let tp = tw.xyz - n * dot(n, tw.xyz);
        if (dot(tp, tp) > 1e-12) {
            let t = normalize(tp);
            let b = cross(n, t) * tw.w;
            let pn = t * (tn.x * m.params.w) + b * (tn.y * m.params.w) + n * tn.z;
            if (dot(pn, pn) > 1e-12 && dot(pn, ng) > 0.0) { n = normalize(pn); }
        }
        pn_dev = length(n - ng);
    }
    if (has(F_FUNC) && m.tex1.w > 0) {
        let oi = object_of(a);
        var t: vec3<f32>;
        var b: vec3<f32>;
        if (fast_sec) {
            let bm = basis(n);
            t = bm[0];
            b = bm[1];
        } else {
            let tw = hit_tangent(td, h.inst, h.u, h.v);
            t = normalize(tw.xyz - n * dot(n, tw.xyz) + vec3<f32>(1e-9));
            b = cross(n, t) * tw.w;
        }
        let nv = normalize(a.n0.xyz * w + a.n1.xyz * h.u + a.n2.xyz * h.v) * select(-1.0, 1.0, front || dot(a.n0.xyz, ng) > 0.0);
        let i = MatIn(p, select(-nv, nv, dot(nv, ng) >= 0.0), ng, t, b, mesh_uv(a, m, h.u, h.v), mesh_lod(density, 1.0, 1.0), -d,
                      object_at(oi * object_stride()).xyz, object_at(oi * object_stride() + 1u).xyz, P.time.x, P.time.y, P.time.z,
                      log2(max(width, 1e-7)) - 0.5 * log2(max(abs(dot(ng, d)), 1e-3)) + select(0.0, 2.5, fast_sec), cur_depth, object_at(oi * object_stride()).w, near,
                      object_at(oi * object_stride() + 2u));
        let r = material_function(m.tex1.w - 1, i, m, MatOut(base, rough, metal, spec, s.emissive, n, m.base_color.a, false));
        base = r.base;
        rough = r.roughness;
        metal = r.metallic;
        spec = r.specular;
        s.emissive = r.emissive;
        n = r.normal;
        // Shading the function says moves with time (wave normals) is as animated as emission is: short history.
        s.anim = s.anim || any(r.emissive > vec3<f32>(0.0)) || r.animated;
        if (nvar_a2 > 0.0) {
            nvar_a2 *= clamp(length(n - ng) / max(pn_dev, 1e-4), 0.0, 1.0);
        }
    }
    if (shown) { s.emissive *= no_tonemap_scale(m); }
    if (nvar_a2 > 0.0 && !(has(F_GLASS) && m.layer.x > 0.0 && rough < GLASS_DELTA)) {
        let rc = clamp(rough, 0.02, 1.0);
        // 方差只会拓宽波瓣；上限只能限制增量，不能把粗糙表面磨亮。
        let a2_new = min(rc * rc * rc * rc + nvar_a2, 0.25);
        rough = max(rc, sqrt(sqrt(a2_new)));
    }
    s.ior = 1.5;
    if (has(F_GLASS)) {
        s.transmission = clamp(m.layer.x, 0.0, 1.0);
        // glTF transmissionTexture (R), its index + 1 in uv.z.
        if (has(F_TEX) && m.uv.z > 0.5) { s.transmission *= tex(i32(m.uv.z) - 1, uv, lod).r; }
        s.ior = max(m.layer.y, 1.0001);
        s.thin = (m.tex1.z & MAT_THIN_WALLED) != 0;
    }
    // After a non-mirror scattering bounce, bound secondary opaque non-delta microfacet lobes away from mirror
    // sharpness so glossy-after-rough bounces do not produce isolated 1-spp spikes (leaving transmissive glass and
    // pure delta mirrors intact).
    if (LIVE && approx(A_PATH_REG) && cur_depth >= 1u && !mirror_path && s.transmission <= 0.0 && !(metal >= 0.99 && rough < DELTA_ROUGHNESS)) {
        rough = max(rough, min(0.16 * f32(cur_depth), 0.42));
    }
    s.base = base;
    s.roughness = clamp(rough, 0.02, 1.0);
    s.metallic = clamp(metal, 0.0, 1.0);
    if ((m.tex1.z & MAT_GLTF_SPECULAR) != 0 && s.transmission == 0.0) {
        var tint = m.mp[0].rgb;
        if (has(F_TEX)) {
            let color_map = m.mt[0];
            let weight_map = m.mt[1];
            if (color_map >= 0) {
                let c = tex(color_map, uv, lod);
                tint *= srgb_to_linear(c.rgb);
                if (weight_map == color_map) { spec *= c.a; }
            }
            if (weight_map >= 0 && weight_map != color_map) { spec *= tex(weight_map, uv, lod).a; }
        }
        // 不透明场景可能根本没有 F_GLASS，必须直接读取原始 IOR。
        let eta = max(m.layer.y, 1.0);
        let r = (eta - 1.0) / (eta + 1.0);
        let weight = saturate(spec);
        let f0 = saturate((r * r) * tint) * weight;
        s.sg_f0 = vec4<f32>(f0, 2.0 + weight);
        // 标量只给 RIS 的亮度代理。真实求值、采样和能量划分共用 RGB 与 F90。
        spec = specular_proxy(f0);
    }
    s.specular = spec;
    s.ng = ng;
    s.n = n;
    if (has(F_COAT)) {
        s.coat = clamp(m.layer.z, 0.0, 1.0);
        s.coat_rough = clamp(m.layer.w, 0.02, 1.0);
    }
    return s;
}

// A procedural hit's surface: the material its geometry function picked, the normal it gave (geometric and shading,
// two-sided), the object's power and customData. No textures (no uv: material functions get uv 0 and can work from
// `i.wp`), no transmission.
fn surface_proc(o: vec3<f32>, d: vec3<f32>, h: Hit, width: f32) -> Surface {
    let r = instance_at(h.inst);
    let hd = r.info.x;
    let mi = pword(pword(hd + 7u) + min((h.tri >> 23u) & 0xffu, pword(hd + 3u) - 1u));
    let m = material_at(mi);
    let oi = r.info.y;
    var ng = proc_normal(h);
    let front = dot(ng, d) < 0.0;
    if (!front) { ng = -ng; }
    var n = ng;
    let p = o + d * h.t;
    var s: Surface;
    s.p = p;
    s.front = front;
    s.card = false;
    s.thin = false;
    var base = m.base_color.rgb;
    if (has(F_TINT)) { base *= obj_tint(oi); }
    var rough = m.params.y;
    var metal = m.params.x;
    var spec = m.params.z;
    s.emissive = m.emissive.rgb * object_at(oi * object_stride()).w;
    s.anim = P.time.x - object_at(oi * object_stride() + 1u).w < 0.5;
    if (has(F_FUNC) && m.tex1.w > 0) {
        let near = cur_depth == 0u || mirror_path;
        let a = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        let t = normalize(cross(a, n));
        let i = MatIn(p, n, ng, t, cross(n, t), proc_attr(h), 0.0, -d, object_at(oi * object_stride()).xyz, object_at(oi * object_stride() + 1u).xyz,
                      P.time.x, P.time.y, P.time.z, log2(max(width, 1e-7)) - 0.5 * log2(max(abs(dot(ng, d)), 1e-3)), cur_depth,
                      object_at(oi * object_stride()).w, near, object_at(oi * object_stride() + 2u));
        let f = material_function(m.tex1.w - 1, i, m, MatOut(base, rough, metal, spec, s.emissive, n, m.base_color.a, false));
        base = f.base;
        rough = f.roughness;
        metal = f.metallic;
        spec = f.specular;
        s.emissive = f.emissive;
        n = f.normal;
        s.anim = s.anim || any(f.emissive > vec3<f32>(0.0)) || f.animated;
    }
    if (cur_depth == 0u) { s.emissive *= no_tonemap_scale(m); }
    if (LIVE && approx(A_PATH_REG) && cur_depth >= 1u && !mirror_path && !(metal >= 0.99 && rough < DELTA_ROUGHNESS)) {
        rough = max(rough, min(0.16 * f32(cur_depth), 0.42));
    }
    s.base = base;
    s.roughness = clamp(rough, 0.02, 1.0);
    s.metallic = clamp(metal, 0.0, 1.0);
    s.specular = spec;
    s.ng = ng;
    s.n = n;
    s.ior = 1.5;
    if (has(F_COAT)) {
        s.coat = clamp(m.layer.z, 0.0, 1.0);
        s.coat_rough = clamp(m.layer.w, 0.02, 1.0);
    }
    return s;
}
