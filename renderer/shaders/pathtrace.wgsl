// ------------------------------------------------------------------------------------------------

// What a live frame's first pass follows: a surface with a mirror's lobe alone (no diffuse lobe, no glass, no coat).
fn mirror_alone(s: Surface) -> bool {
    return s.roughness < DELTA_ROUGHNESS && s.metallic >= 1.0 && s.transmission <= 0.0 && s.coat <= 0.0 && !s.card;
}
// Whether a material's own numbers leave that possible (gpu.rs `mirror_possible`, which makes F_MIRROR of it): read
// before its textures and its function are, which the surfaces of other materials so never are for this. A material
// that is a mirror by its texture or its function alone is not followed.
fn mirror_possible(m: Material) -> bool {
    return m.params.y < DELTA_ROUGHNESS && m.params.x >= 1.0 && m.layer.x <= 0.0;
}
fn in_hmedia(p: vec3<f32>) -> bool {
    if (!has(F_HMEDIA) || P.time.w < 0.5) { return false; }
    let n = min(u32(P.time.w), 32u);
    for (var k = 0u; k < n; k++) {
        let md = medium_at(k);
        if (md.a.z == 0u || md.a.y >= 2u) { continue; }
        let lo = medium_local(md, p);
        if (md.a.y == 0u && all(abs(lo) <= vec3<f32>(0.5))) { return true; }
        if (md.a.y == 1u && dot(lo, lo) <= 0.25) { return true; }
    }
    return false;
}
// Clear architectural glass followed by `follow_mirrors`: smooth single-sheet, solid two-face, and double-glazed
// dielectric windows (`GLASS_CHAIN_MAX` interfaces) without homogeneous water media behind them, so primary G-Buffer
// depth and 3D motion track the interior surface seen through the window.
fn glass_chain_possible(m: Material) -> bool {
    if ((m.tex1.z & MAT_INTERIOR) != 0) { return false; }
    // 完整介质路径不预折叠反射，后续命中仍走正常的直接和间接光计算。
    return (P.procs.x & 16u) == 0u && has(F_GLASS) && approx(A_PATH_REG) && m.layer.x >= 0.8
        && (m.params.y < GLASS_DELTA || (has(F_TEX) && m.tex0.z >= 0))
        && (m.params.x <= 0.01 || (has(F_TEX) && m.tex0.w >= 0))
        && m.layer.z <= 0.01 && m.tex1.w == 0 && m.tex0.y < 0 && m.tex1.x < 0
        && (m.tex1.z & (MAT_EMITTER_CARD | MAT_UNLIT)) == 0;
}
fn glass_pane_surface(o: vec3<f32>, d: vec3<f32>, h: Hit, m: Material, width: f32) -> Surface {
    let td = tri_data(h.tri, h.inst, h.part);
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
    let front = dot(ng, d) < 0.0;
    if (!front) { ng = -ng; }
    if (dot(n, ng) < 0.0) { n = -n; }
    let oi = object_of(a);
    var base = m.base_color.rgb;
    if (has(F_TINT)) { base *= obj_tint(oi); }
    if (has(F_VCOLOR) && m.uv.w > 0.0) { base *= vcolor(h.tri, h.u, h.v); }
    var rough = m.params.y;
    var metal = m.params.x;
    var trans = clamp(m.layer.x, 0.0, 1.0);
    if (has(F_TEX) && (m.tex0.x >= 0 || m.tex0.z >= 0 || m.tex0.w >= 0 || m.uv.z > 0.5)) {
        let uv = mesh_uv(a, m, h.u, h.v);
        let fp = max(width, 1e-7);
        let lod = mesh_lod(mesh_density(e1, e2, a, m), fp * fp, max(abs(dot(ng, d)), 1e-3)) - LOD_BIAS;
        if (m.tex0.x >= 0) { base *= srgb_to_linear(tex(m.tex0.x, uv, lod).rgb); }
        if (fast_bounce_on() && m.tex0.z >= 0 && m.tex0.z == m.tex0.w) {
            let rm = tex(m.tex0.z, uv, lod);
            rough *= rm.g;
            metal *= rm.b;
        } else {
            if (m.tex0.z >= 0) { rough *= tex(m.tex0.z, uv, lod).g; }
            if (m.tex0.w >= 0) { metal *= tex(m.tex0.w, uv, lod).b; }
        }
        if (m.uv.z > 0.5) { trans *= tex(i32(m.uv.z) - 1, uv, lod).r; }
    }
    var s: Surface;
    s.p = o + d * h.t;
    s.ng = ng;
    s.n = n;
    s.base = base;
    s.metallic = clamp(metal, 0.0, 1.0);
    s.roughness = clamp(rough, 0.02, 1.0);
    s.specular = m.params.z;
    s.emissive = m.emissive.rgb * no_tonemap_scale(m) * object_at(oi * object_stride()).w;
    s.front = front;
    s.card = false;
    s.anim = P.time.x - object_at(oi * object_stride() + 1u).w < 0.5;
    s.transmission = trans;
    s.ior = max(m.layer.y, 1.0001);
    s.thin = (m.tex1.z & MAT_THIN_WALLED) != 0;
    s.coat = 0.0;
    s.coat_rough = 1.0;
    return s;
}
fn glass_chain_alone(s: Surface) -> bool {
    return has(F_GLASS) && approx(A_PATH_REG) && s.transmission >= 0.8 && s.roughness < GLASS_DELTA
        && s.metallic <= 0.01 && s.coat <= 0.01 && !s.card && !s.anim && !in_hmedia(s.p - s.ng * 1e-3);
}
// Lightweight shading of a deterministic outer-pane Fresnel reflection ray without a second inline expansion of
// `surface()` / `material_function()` inside `main` or `guides`.
fn glass_refl_shade(o: vec3<f32>, d: vec3<f32>, h: Hit, width: f32) -> vec3<f32> {
    let rp = o + d * h.t;
    var rng = -d;
    var base = vec3<f32>(0.0);
    var em = vec3<f32>(0.0);
    var card = false;
    var front = true;
    if (is_proc(h)) {
        let r = instance_at(h.inst);
        let hd = r.info.x;
        let mi = pword(pword(hd + 7u) + min((h.tri >> 23u) & 0xffu, pword(hd + 3u) - 1u));
        let m = material_at(mi);
        rng = proc_normal(h);
        if (dot(rng, d) >= 0.0) { rng = -rng; }
        base = m.base_color.rgb;
        em = m.emissive.rgb * no_tonemap_scale(m) * object_at(r.info.y * object_stride()).w;
    } else {
        let td = tri_data(h.tri, h.inst, h.part);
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
        rng = normalize(cross(e1, e2)) * side;
        front = dot(rng, d) < 0.0;
        if (!front) { rng = -rng; }
        let m = material_at(material_of(a, h.inst));
        card = (m.tex1.z & MAT_EMITTER_CARD) != 0;
        let uv = mesh_uv(a, m, h.u, h.v);
        let lod = mesh_lod(mesh_density(e1, e2, a, m), max(width * width, 1e-14), max(abs(dot(rng, d)), 1e-3)) - LOD_BIAS;
        base = m.base_color.rgb;
        if (has(F_TINT)) { base *= obj_tint(object_of(a)); }
        if (has(F_TEX) && m.tex0.x >= 0) { base *= srgb_to_linear(tex(m.tex0.x, uv, lod).rgb); }
        em = emission(m, uv, lod) * no_tonemap_scale(m) * obj_power(a);
    }
    var rad = vec3<f32>(0.0);
    if (any(em > vec3<f32>(0.0)) && (front || !card)) { rad += em; }
    if (!card && cache_on()) {
        var cs: Surface;
        cs.p = rp;
        cs.ng = rng;
        rad += clamp(base, vec3<f32>(0.02), vec3<f32>(1.0)) * cache_get_cone(cs, false, width).rgb;
    }
    if (has(F_FOG) && P.fog.x > 0.0) {
        let tr_f = max(exp(-fog_depth(o, d, 0.0, h.t)), 1.0 - P.fog_color.w);
        rad = rad * tr_f + (1.0 - tr_f) * P.fog_color.rgb;
    }
    if (has(F_AERIAL)) {
        let ta = aerial_tr(o, d, h.t);
        rad = rad * ta + (1.0 - ta) * aerial_light(d);
    }
    return rad;
}
fn glass_fresnel_refl(o_pane: vec3<f32>, r_vec: vec3<f32>, pane_t: f32, cone_a: f32) -> vec3<f32> {
    let r_len = length(r_vec);
    if (P.jitter.z > 0.5 || r_len <= 1e-3) { return vec3<f32>(0.0); }
    let r_dir = r_vec / r_len;
    let o_glass = offset_origin(o_pane, r_dir);
    let rh = trace(o_glass, r_dir, INF, TRACE_CLOSEST);
    var r_rad = vec3<f32>(0.0);
    if (rh.tri == 0xffffffffu) {
        r_rad = sky_mis(r_dir, 0.0);
        if (has(F_FOG) && P.fog.x > 0.0) {
            let tr_f = max(exp(-fog_depth(o_glass, r_dir, 0.0, 2.0e4)), 1.0 - P.fog_color.w);
            r_rad = r_rad * tr_f + (1.0 - tr_f) * P.fog_color.rgb;
        }
    } else {
        r_rad = glass_refl_shade(o_glass, r_dir, rh, cone_a * (pane_t + rh.t));
    }
    let r_c = r_len * r_rad;
    return select(r_c, vec3<f32>(0.0), non_finite(r_c));
}

// The camera hit's motion: from the hit point `p` to where that surface point was the previous frame (w = 1), zeros
// where it stands still.
fn first_motion(hit: Hit, p: vec3<f32>) -> vec4<f32> {
    var mv = vec4<f32>(0.0);
    // A deforming mesh keeps its previous vertices in model space, where its instance's record says.
    var deforms = false;
    if (LIVE && P.motion.x > 0.5 && !is_proc(hit) && has(F_INST)) {
        deforms = has(F_DEFORM) && (bitcast<u32>(instance_at(hit.inst).n1.w) & INST_DEFORMS) != 0u;
    }
    if (LIVE && P.motion.x > 0.5 && is_proc(hit)) {
        // Procedural geometry: its object-space hit point through the previous frame's rows.
        let r = instance_at(hit.inst);
        if (any(r.p0 != r.m0) || any(r.p1 != r.m1) || any(r.p2 != r.m2)) {
            let lp = vec4<f32>(proc_point(r, p), 1.0);
            mv = vec4<f32>(vec3<f32>(dot(r.p0, lp), dot(r.p1, lp), dot(r.p2, lp)) - p, 1.0);
        }
    } else if (LIVE && P.motion.x > 0.5 && has(F_INST)) {
        // A movable instance: its model-space hit point (the previous pose's for a deforming mesh) through the
        // previous frame's transform (p rows; the same as m when it did not move).
        let r = instance_at(hit.inst);
        if (deforms || any(r.p0 != r.m0) || any(r.p1 != r.m1) || any(r.p2 != r.m2)) {
            let ix = tri_indices(hit.tri);
            let now = (ix + vec3<u32>(r.info.z)) * VERTEX_VEC4;
            var q0 = vertices[now.x].xyz;
            var q1 = vertices[now.y].xyz;
            var q2 = vertices[now.z].xyz;
            // (A deforming mesh's previous positions are where its record says, n2.w, its vertices as the
            // mesh has them. F_DEFORM: a scene with such a mesh.)
            if (has(F_DEFORM) && deforms) {
                let before = (ix + vec3<u32>(bitcast<u32>(r.n2.w))) * VERTEX_VEC4;
                q0 = prev_verts[before.x].xyz;
                q1 = prev_verts[before.y].xyz;
                q2 = prev_verts[before.z].xyz;
            }
            let lp = vec4<f32>(q0 + (q1 - q0) * hit.u + (q2 - q0) * hit.v, 1.0);
            mv = vec4<f32>(vec3<f32>(dot(r.p0, lp), dot(r.p1, lp), dot(r.p2, lp)) - p, 1.0);
        }
    }
    return mv;
}

// A pixel's camera ray. `cam`: its random numbers (the jitter offline, the lens).
struct CamRay { o: vec3<f32>, d: vec3<f32> };
// 近面在相机空间为平面，不是以针孔为中心的球。保持命中距离以镜头为原点。
fn camera_tmin(d: vec3<f32>) -> f32 {
    return P.camera_clip.x / max(dot(d, P.cam_fwd.xyz), 1e-8);
}
fn trace_segment(o: vec3<f32>, d: vec3<f32>, primary: bool) -> Hit {
    let start = select(0.0, camera_tmin(d), primary);
    @if(hwrt) { return trace_interval(o, d, start, INF, TRACE_CLOSEST, primary); }
    @if(!hwrt) {
        var h = trace(o + start * d, d, INF, TRACE_CLOSEST);
        if (h.tri != 0xffffffffu) { h.t += start; }
        return h;
    }
}
fn camera_ray(gid: vec2<u32>, cam: vec4<f32>) -> CamRay {
    let w = P.size.x;
    let h = P.size.y;
    // Live: one sub-pixel jitter a frame for the whole image (live/frame.rs: Halton 2, 3), which the temporal upscaler
    // resolves (live.wgsl `upscale`). Offline, every sample draws its own.
    var jx = cam.x;
    var jy = cam.y;
    if (LIVE) {
        jx = P.jitter.x;
        jy = P.jitter.y;
    }
    let ndc = film_ndc(vec2<f32>(gid), vec2<f32>(jx,jy), vec2<u32>(w,h));
    var d = normalize(P.cam_fwd.xyz + P.cam_right.xyz * (ndc.x * P.cam_pos.w * P.cam_fwd.w) + P.cam_up.xyz * (ndc.y * P.cam_pos.w));
    var o = P.cam_pos.xyz;
    if (P.cam_right.w > 0.0) {
        let focus = o + d * (P.cam_up.w / dot(d, P.cam_fwd.xyz));
        let r = sqrt(cam.z) * P.cam_right.w;
        let phi = 2.0 * PI * cam.w;
        o += P.cam_right.xyz * (r * cos(phi)) + P.cam_up.xyz * (r * sin(phi));
        d = normalize(focus - o);
    }
    return CamRay(o, d);
}

// A live frame's first pass: every pixel's camera ray, which is the frame's (one jitter, no lens: its samples share
// it). It leaves the hit for `main`'s paths (`first_hits`) and the hit's motion vector, which needs no material: what
// runs between the two passes has this frame's depth (the hit's t) and motion.
// Through mirrors from a camera hit to the surface the pixel shows (`Chain`: what `main` starts its path from, and
// the guides' pass its surface), at most `longest` of them: the surface shown, where its ray starts and which way it
// goes, the mirrors passed, the way to the last one, the turn of a direction there, what the chain left of the light
// and what it added. The material is read only where its record says it can be a mirror. Not procedural geometry.
// Minimal-arc rotation taking unit vector `a` to unit vector `b` (identity when `a == b`), used to project a moving
// interior object's displacement from a bent refracted ray frame `sd` back onto the camera ray frame `cr.d`.
fn rot_ray_frame(v: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let c = dot(a, b);
    if (c > 0.99995 || c < -0.999) { return v; }
    let ab = a + b;
    return v - ab * (dot(ab, v) / (1.0 + c)) + 2.0 * b * dot(a, v);
}

struct Followed { c: Chain, n: u32, d: vec3<f32> };
fn follow_mirrors(o: vec3<f32>, d: vec3<f32>, hit: Hit, longest: u32) -> Followed {
    var seen = hit;
    var so = o;
    var sd = d;
    var chain = 0u;
    var way = 0.0;
    var weight = vec3<f32>(1.0);
    var light = vec3<f32>(0.0);
    var cone_w = 0.0;
    var cone_a = 2.0 * P.cam_pos.w / lod_height();
    let id_xf = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    var xf = id_xf;
    var glass_chain = false;
    var glass_refl = vec3<f32>(0.0);
    var glass_moving = false;
    var glass_abort = false;
    var in_slab = false;
    var slab_r1 = 0.0;
    var slab_c1 = vec3<f32>(1.0);
    var slab_w0 = vec3<f32>(1.0);
    var slab_n = vec3<f32>(0.0, 0.0, 1.0);
    let max_steps = select(longest, max(longest, GLASS_CHAIN_MAX), longest > 0u && has(F_GLASS) && approx(A_PATH_REG));
    for (var b = 0u; b < max_steps; b++) {
        if (seen.tri == 0xffffffffu || is_proc(seen) || !has(F_INST) || seen.inst == NO_INST) { break; }
        let r_inst = instance_at(seen.inst);
        let m = material_at(row_word(r_inst.info.w, seen.part, 0u) & ROW_MATERIAL);
        let may_mirror = b < longest && has(F_MIRROR) && !glass_chain && mirror_possible(m);
        let may_glass = b < GLASS_CHAIN_MAX && (chain == 0u || glass_chain) && glass_chain_possible(m);
        if (!may_mirror && !may_glass) { break; }
        let width = cone_w + cone_a * seen.t;
        var s: Surface;
        var is_mir = false;
        var is_gls = false;
        if (has(F_MIRROR) && may_mirror) {
            s = surface(so, sd, seen, width);
            is_mir = mirror_alone(s);
        } else if (may_glass) {
            s = glass_pane_surface(so, sd, seen, m, width);
            is_gls = glass_chain_alone(s);
        }
        if (!is_mir && !is_gls) { break; }
        let nov = max(dot(s.n, -sd), 1e-4);
        var next_d = reflect(sd, s.n);
        var f_diel = 0.0;
        if (is_gls) {
            if (s.thin) {
                f_diel = fresnel_dielectric_thin(nov, s.ior);
                next_d = clear_transmission(sd, s.n, transmission_eta(s.thin, s.ior));
                if (f_diel >= 0.98) {
                    glass_abort = glass_chain || in_slab;
                    break;
                }
            } else {
                let eta = select(1.0 / s.ior, s.ior, s.front);
                f_diel = fresnel_dielectric(nov, eta);
                next_d = clear_transmission(sd, s.n, eta);
                // Entering a slab (`s.front`) may refract up to grazing (`dot >= 0.72`, up to ~85 deg incidence in ior 1.5)
                // because a parallel exit face un-bends the ray back to `d`. Exiting a strongly curved solid (`dot(s.n, slab_n) < 0.92`
                // or `dot(next_d, d) < 0.90`) or hitting total internal reflection rolls back the whole glass chain so `main`
                // runs multi-bounce BSDF refraction from the front surface.
                let bad_exit = !s.front && in_slab && (dot(s.n, slab_n) < 0.92 || dot(next_d, d) < 0.90);
                let bad_enter = s.front && dot(next_d, d) < 0.72;
                if (all(next_d == vec3<f32>(0.0)) || f_diel >= 0.98 || bad_exit || bad_enter) {
                    glass_abort = glass_chain || in_slab;
                    break;
                }
            }
        }
        // Atmospheric fog and sky haze apply across air segments (`!in_slab`), never inside solid glass thickness.
        if (!in_slab) {
            if (has(F_FOG) && P.fog.x > 0.0) {
                let t0 = max(P.fog.w - way, 0.0);
                var od = fog_depth(so, sd, t0, seen.t);
                if (has(F_VOLUME) && P.vol.x > 0.0) {
                    let tv = select(seen.t, min(seen.t, max(P.vol2.w - way, 0.0)), P.vol2.w > 0.0);
                    od += fog_depth(so, sd, t0, max(tv, t0)) * (P.vol.z - 1.0);
                }
                let tr = max(exp(-od), 1.0 - P.fog_color.w);
                light += weight * (1.0 - tr) * P.fog_color.rgb;
                weight *= tr;
            }
            if (has(F_AERIAL)) {
                let ta = aerial_tr(so, sd, seen.t);
                light += weight * (1.0 - ta) * aerial_light(sd);
                weight *= ta;
            }
            if (has(F_HMEDIA) && chain > 0u) { weight *= media_homogeneous(so, sd, seen.t, false, 0u).tr; }
        }
        way += seen.t;
        chain += 1u;
        cone_w = width;
        cone_a += 2.0 * s.roughness * s.roughness;
        light += weight * s.emissive;
        if (is_gls) {
            glass_chain = true;
            if (LIVE && P.motion.x > 0.5) {
                let inst_mv = (has(F_DEFORM) && (bitcast<u32>(r_inst.n1.w) & INST_DEFORMS) != 0u)
                    || any(r_inst.p0 != r_inst.m0) || any(r_inst.p1 != r_inst.m1) || any(r_inst.p2 != r_inst.m2);
                glass_moving = glass_moving || inst_mv;
            }
            let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
            let t_share = s.transmission * (1.0 - s.metallic);
            let f_base = 0.08 * s.specular;
            let r_face = t_share * f_diel + (1.0 - t_share) * (f_base + (1.0 - f_base) * pow(1.0 - nov, 5.0));
            let t_face = s.base * (t_share * (1.0 - f_diel));
            if (!s.thin && !s.front && in_slab) {
                // Exiting a solid slab: fold the exact geometric series `1 / (1 - R1 * R2)` of internal inter-reflections
                // into both the transmitted throughput and the front-escaping reflection when faces are parallel.
                let par_slab = dot(s.n, slab_n) > 0.98;
                let r2 = t_share * f_diel;
                let interrefl = select(1.0, 1.0 / max(1.0 - slab_r1 * r2, 1e-3), par_slab);
                let w_back = slab_w0 * slab_c1;
                let r_esc = dot(w_back * w_back, luma) * r_face * interrefl;
                let r_dir = reflect(sd, s.n);
                let g_len = length(glass_refl);
                if (g_len > 0.0 && dot(glass_refl, r_dir) > 0.0) {
                    glass_refl = (glass_refl / g_len) * min(g_len + r_esc, 1.0);
                }
                weight *= t_face * interrefl;
                in_slab = false;
            } else {
                // Entering a pane (thin-walled sheet or front face of a solid slab, possibly behind an earlier pane).
                let r_esc = dot(weight * weight, luma) * r_face;
                let r_dir = reflect(sd, s.n);
                let g_len = length(glass_refl);
                if (g_len == 0.0) {
                    glass_refl = r_dir * max(r_esc, 1e-5);
                } else if (dot(glass_refl, r_dir) > 0.0) {
                    glass_refl = (glass_refl / g_len) * min(g_len + r_esc, 1.0);
                }
                if (!s.thin) {
                    slab_w0 = weight;
                    slab_r1 = t_share * f_diel;
                    slab_c1 = t_face;
                    slab_n = s.n;
                    in_slab = s.front;
                }
                weight *= t_face;
            }
            so = offset_origin(s.p, select(-s.ng, s.ng, dot(next_d, s.ng) > 0.0));
        } else {
            // The mirror: its own light, then its Fresnel reflectance (a metal's: its colour at F0); I - 2 n n^T.
            weight *= f_schlick(s.base, vec3<f32>(1.0), nov);
            xf = xf * mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0) - 2.0 * s.n * s.n.x, vec3<f32>(0.0, 1.0, 0.0) - 2.0 * s.n * s.n.y, vec3<f32>(0.0, 0.0, 1.0) - 2.0 * s.n * s.n.z);
            so = offset_origin(s.p, select(s.ng, -s.ng, dot(next_d, s.ng) < 0.0));
        }
        sd = next_d;
        seen = trace(so, sd, INF, TRACE_CLOSEST);
    }
    // Roll back curved lenses, prisms, TIR, or single-sheet panes whose net exiting deflection exceeds ~25.8 deg (`dot < 0.90`).
    if (glass_chain && (glass_abort || dot(sd, d) < 0.90)) {
        return Followed(Chain(hit, o, 0.0, id_xf, vec3<f32>(1.0), vec3<f32>(0.0), 0u), 0u, d);
    }
    var flags = 0u;
    if (chain > 0u && glass_chain) {
        xf = mat3x3<f32>(sd, glass_refl, vec3<f32>(0.0));
        flags = CHAIN_GLASS | select(0u, CHAIN_BENT_GLASS, dot(sd, d) < 0.992) | select(0u, CHAIN_MOVING_GLASS, glass_moving);
    }
    return Followed(Chain(seen, so, way, xf, weight, light, flags), chain, sd);
}

@compute @workgroup_size(8, 8, 1)
fn first_hit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (gid.x >= w || gid.y >= h || first_len() < 2u * w * h) { return; }
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w, 0u);
    cur_depth = 0u;
    mirror_path = false;
    let pix = gid.y * w + gid.x;
    let cr = camera_ray(gid.xy, rng4(rng_dim(D_CAMERA)));
    let hit = trace_segment(cr.o, cr.d, true);
    // Through mirrors to the surface the pixel shows (`follow_mirrors`). Not with ray tracing off.
    let can_chain = has(F_MIRROR) || (has(F_GLASS) && approx(A_PATH_REG));
    let longest = select(min(MIRROR_CHAIN, max(P.counts.z, 1u) - 1u), 0u, !can_chain || P.jitter.z > 0.5 || first_len() < (2u + CHAIN_VECS) * w * h);
    let f = follow_mirrors(cr.o, cr.d, hit, longest);
    let seen = f.c.seen;
    let so = f.c.o;
    let sd = f.d;
    let chain = f.n;
    let xf = f.c.xf;
    first_store(pix, hit, chain);
    // The motion of the surface shown, as the pixel sees it: through the chain.
    var mv = vec4<f32>(0.0);
    // (The hit point as `surface` has it.)
    if (seen.tri != 0xffffffffu) { mv = first_motion(seen, so + sd * seen.t); }
    if (chain > 0u) {
        if ((f.c.flags & CHAIN_GLASS) != 0u) {
            if (mv.w > 0.5) { mv = vec4<f32>(rot_ray_frame(mv.xyz, sd, cr.d), mv.w); }
        } else {
            mv = vec4<f32>(xf * mv.xyz, mv.w);
        }
        chain_store(pix, f.c);
    }
    if (motion_len() >= w * h) { motion_store(pix, select(vec4<f32>(0.0), mv, !non_finite(mv.xyz))); }
}

// The guides of the output grid, where a frame's output is composed from them (live/frame.rs `decoupled`, live.wgsl
// `gcompose`): for every OUTPUT pixel, at the frame's place in it (P.jitter.xy: a jitter of its own), what the camera
// sees there as `main` has it at a path's camera hit: the surface shown (through mirrors, `follow_mirrors`), its
// distance, albedo, normal and roughness; the light seen directly (emission, the sky, the fog's and the haze's own
// light on the way), under what the way lets through; and the directional lights' direct light on the surface
// (`direct_light`'s first part, DL_SUN: deterministic but for the disk's reach, and this pixel's own shadow ray, so
// a shadow's edge has the output's resolution). No light is gathered beyond that: the lighting is the traced
// grid's. Two vec4s a pixel after the traced pixels' direct light in `direct_out` (`guide_at`): the light that is the
// pixel's own (what it sees directly and that sun light) and the distance; the albedo and the normal (`dir_pack`).
// P.size is the output's here.
fn camera_ray_wh(gid: vec2<u32>, w: u32, h: u32, jx: f32, jy: f32, cam: vec4<f32>) -> CamRay {
    let ndc = film_ndc(vec2<f32>(gid), vec2<f32>(jx,jy), vec2<u32>(w,h));
    var d = normalize(P.cam_fwd.xyz + P.cam_right.xyz * (ndc.x * P.cam_pos.w * P.cam_fwd.w) + P.cam_up.xyz * (ndc.y * P.cam_pos.w));
    var o = P.cam_pos.xyz;
    if (P.cam_right.w > 0.0) {
        let focus = o + d * (P.cam_up.w / dot(d, P.cam_fwd.xyz));
        let r = sqrt(cam.z) * P.cam_right.w;
        let phi = 2.0 * PI * cam.w;
        o += P.cam_right.xyz * (r * cos(phi)) + P.cam_up.xyz * (r * sin(phi));
        d = normalize(focus - o);
    }
    return CamRay(o, d);
}

fn ray_tri_hit(o: vec3<f32>, d: vec3<f32>, ti: u32, inst: u32, part: u32) -> Hit {
    var v0 = vec3<f32>(0.0);
    var e1 = vec3<f32>(0.0);
    var e2 = vec3<f32>(0.0);
    if (has(F_INST) && inst != NO_INST) {
        let r = instance_at(inst);
        let ix = (tri_indices(ti) + vec3<u32>(r.info.z)) * VERTEX_VEC4;
        let p0 = vertices[ix.x].xyz;
        v0 = inst_vec(r, p0) + vec3<f32>(r.m0.w, r.m1.w, r.m2.w);
        e1 = inst_vec(r, vertices[ix.y].xyz - p0);
        e2 = inst_vec(r, vertices[ix.z].xyz - p0);
    } else {
        let ix = tri_indices(ti) * VERTEX_VEC4;
        v0 = vertices[ix.x].xyz;
        e1 = vertices[ix.y].xyz - v0;
        e2 = vertices[ix.z].xyz - v0;
    }
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if (abs(det) < 1e-12) { return Hit(INF, 0xffffffffu, 0.0, 0.0, NO_INST, 0u); }
    let inv = 1.0 / det;
    let tv = o - v0;
    let u = dot(tv, pv) * inv;
    let qv = cross(tv, e1);
    let v = dot(d, qv) * inv;
    let t = dot(e2, qv) * inv;
    if (t <= 0.0 || u < -1e-4 || v < -1e-4 || u + v > 1.0001) {
        return Hit(INF, 0xffffffffu, 0.0, 0.0, NO_INST, 0u);
    }
    let uc = clamp(u, 0.0, 1.0);
    let vc = clamp(v, 0.0, max(1.0 - uc, 0.0));
    return Hit(t, ti, uc, vc, inst, part);
}

@compute @workgroup_size(8, 8, 1)
fn guides(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let adapt = P.procs.w != 0u && P.counts2.z > 0u;
    let iw = P.size.x;
    let ih = P.size.y;
    let h = select(ih, P.counts2.z, adapt);
    let w = select(iw, P.ltile2.z / max(h, 1u), adapt);
    if (gid.x >= w || gid.y >= h || direct_len() < 3u * P.ltile2.z) { return; }
    let jx = select(P.jitter.x, f32((P.procs.w >> 8u) & 0xfffu) / 4095.0, adapt);
    let jy = select(P.jitter.y, f32((P.procs.w >> 20u) & 0xfffu) / 4095.0, adapt);
    let scale_xy = vec2<f32>(f32(iw), f32(ih)) / vec2<f32>(f32(max(w, 1u)), f32(max(h, 1u)));
    let pix = gid.y * w + gid.x;
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w, 0u);
    cur_depth = 0u;
    mirror_path = false;
    rays_off = false;
    let cam_u = rng4(rng_dim(D_CAMERA));
    var cr = camera_ray(gid.xy, cam_u);
    if (adapt) {
        cr = camera_ray_wh(gid.xy, w, h, jx, jy, cam_u);
    }
    // Workgroup-uniform rotating sentinel (`gcd(8, 11) = 1` across the 8 Halton jitter phases) keeps SIMD waves 100%
    // coherent while visiting sub-pixel wires that slip between the 4 enclosing unjittered traced centers.
    let sentinel_wg = (((wg.x * 3u + wg.y * 5u + (P.size.z >> 4u)) % 11u) == 0u);
    // 同一三角形内可能跨过裁剪面，四个邻点均为天空也不能排除细小的保留区。
    let adapt_coh = adapt && P.camera_clip.y == 0.0 && P.cam_right.w <= 0.0 && iw > 0u && ih > 0u && first_len() >= 2u * iw * ih && !(sentinel_wg && P.counts2.x == 0u);
    let tc = (vec2<f32>(gid.xy) + vec2<f32>(jx, jy)) * scale_xy;
    let f0 = vec2<i32>(floor(tc - 0.5));
    let c_px = vec2<i32>(floor(tc));
    var coh_sky = false;
    var coh_tri1 = false;
    var all4_chain0 = false;
    var all_surf = false;
    var coh_umbra = false;
    var coh_clear = false;
    var d_min = INF;
    var d_max = 0.0;
    var tri0 = 0xffffffffu;
    var inst0 = NO_INST;
    var part0 = 0u;
    var chain0 = 0u;
    if (adapt_coh) {
        let has_ch_buf = has_chain_room() && first_len() >= (2u + CHAIN_VECS) * iw * ih;
        let has_sun_buf = P.counts2.x > 0u && direct_len() >= iw * ih;
        coh_sky = !sentinel_wg;
        coh_tri1 = !sentinel_wg;
        all4_chain0 = true;
        all_surf = true;
        coh_umbra = P.counts2.x > 0u;
        coh_clear = P.counts2.x > 0u;
        for (var qk = 0u; qk < 4u; qk++) {
            let qx = u32(clamp(f0.x + i32(qk & 1u), 0, i32(iw) - 1));
            let qy = u32(clamp(f0.y + i32(qk >> 1u), 0, i32(ih) - 1));
            let qp = qy * iw + qx;
            let fh = first_load(qp);
            if (qk == 0u) {
                tri0 = fh.hit.tri;
                inst0 = fh.hit.inst;
                part0 = fh.hit.part;
                chain0 = fh.chain;
                if (tri0 == 0xffffffffu || is_proc(fh.hit)) {
                    coh_tri1 = false;
                }
            } else {
                coh_tri1 = coh_tri1 && fh.hit.tri == tri0 && fh.hit.inst == inst0 && fh.hit.part == part0 && fh.chain == chain0;
            }
            coh_sky = coh_sky && fh.hit.tri == 0xffffffffu;
            all4_chain0 = all4_chain0 && fh.chain == 0u;
            var eff_t = select(fh.hit.t, 0.0, fh.hit.tri == 0xffffffffu);
            if (fh.chain > 0u && has_ch_buf) {
                let cat = chain_at(qp);
                let ch_s = hit_load(cat);
                let ch_w = first_vec_load(cat + 2u).w;
                eff_t = select(ch_w + ch_s.hit.t, 0.0, ch_s.hit.tri == 0xffffffffu);
            }
            if (eff_t > 0.0) {
                d_min = min(d_min, eff_t);
                d_max = max(d_max, eff_t);
            } else {
                all_surf = false;
            }
            if (has_sun_buf) {
                let dw = direct_load(qp).w;
                let st = select(dw, max(dw - f32(LT_NONE), 0.0), has(F_LISTS));
                coh_umbra = coh_umbra && abs(st - 4.0) < 0.5;
                coh_clear = coh_clear && abs(st - 8.0) < 0.5;
            } else {
                coh_umbra = false;
                coh_clear = false;
            }
            if (!coh_sky && !coh_tri1 && !coh_umbra && !coh_clear) {
                all4_chain0 = false;
                break;
            }
        }
    }
    var hit = Hit(INF, 0xffffffffu, 0.0, 0.0, NO_INST, 0u);
    var need_trace = !(coh_sky && !sentinel_wg);
    if (need_trace && coh_tri1 && !sentinel_wg) {
        let th = ray_tri_hit(cr.o, cr.d, tri0, inst0, part0);
        var tri_ok = th.tri != 0xffffffffu && th.t >= camera_tmin(cr.d);
        if (tri_ok && has(F_MASKED) && has(F_INST) && inst0 != NO_INST) {
            if ((row_word(instance_at(inst0).info.w, part0, 0u) & ROW_CUTOUT) != 0u) {
                tri_ok = alpha_pass(tri0, inst0, part0, th.u, th.v, th.t);
            }
        }
        if (tri_ok) {
            hit = th;
            need_trace = false;
        }
    }
    // Single primary `trace` call site: avoids duplicating inlined `ray_query` state registers across branches on Metal.
    if (need_trace) {
        hit = trace_segment(cr.o, cr.d, true);
    }
    let same_prim1 = coh_tri1 && hit.tri == tri0 && hit.inst == inst0 && hit.part == part0;
    var o = cr.o;
    var d = cr.d;
    var thr = vec3<f32>(1.0);
    var e0 = vec3<f32>(0.0);
    var way = 0.0;
    var chain = 0u;
    var glass_chain = false;
    var glass_rvec = vec3<f32>(0.0);
    var weight = vec3<f32>(1.0);
    var xf = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    let cone_a = 2.0 * P.cam_pos.w / lod_height();
    var cone_w = 0.0;
    let pane_t = hit.t;
    let can_chain = has(F_MIRROR) || (has(F_GLASS) && approx(A_PATH_REG));
    if (can_chain && P.jitter.z < 0.5 && hit.tri != 0xffffffffu) {
        var fast_glass = false;
        if (same_prim1 && chain0 > 0u && has(F_GLASS) && approx(A_PATH_REG) && has_chain_room() && first_len() >= (2u + CHAIN_VECS) * iw * ih) {
            let cx = u32(clamp(c_px.x, 0, i32(iw) - 1));
            let cy = u32(clamp(c_px.y, 0, i32(ih) - 1));
            let c_pix = cy * iw + cx;
            let ch0 = chain_load(c_pix, chain0);
            if ((ch0.flags & CHAIN_GLASS) != 0u && (ch0.flags & CHAIN_BENT_GLASS) == 0u && !is_proc(ch0.seen)) {
                var quad_same = true;
                for (var qk = 0u; qk < 4u; qk++) {
                    let qx = u32(clamp(f0.x + i32(qk & 1u), 0, i32(iw) - 1));
                    let qy = u32(clamp(f0.y + i32(qk >> 1u), 0, i32(ih) - 1));
                    let qp = qy * iw + qx;
                    let qs = hit_load(chain_at(qp));
                    if (qs.chain != ch0.flags || qs.hit.tri != ch0.seen.tri || qs.hit.inst != ch0.seen.inst || qs.hit.part != ch0.seen.part) {
                        quad_same = false;
                        break;
                    }
                }
                if (quad_same) {
                    let cr_c = camera_ray_wh(vec2<u32>(cx, cy), iw, ih, 0.5, 0.5, vec4<f32>(0.0));
                    let t_pane_c = first_vec_load(c_pix * 2u).x;
                    let p_pane = cr.o + cr.d * pane_t;
                    let o_exit = p_pane + (ch0.o - (cr_c.o + cr_c.d * t_pane_c));
                    let d_exit = normalize(cr.d + (ch0.xf[0] - cr_c.d));
                    var seen_hit = Hit(INF, 0xffffffffu, 0.0, 0.0, NO_INST, 0u);
                    var seen_ok = ch0.seen.tri == 0xffffffffu;
                    if (!seen_ok) {
                        let sh = ray_tri_hit(o_exit, d_exit, ch0.seen.tri, ch0.seen.inst, ch0.seen.part);
                        seen_ok = sh.tri != 0xffffffffu;
                        if (seen_ok && has(F_MASKED) && has(F_INST) && ch0.seen.inst != NO_INST) {
                            if ((row_word(instance_at(ch0.seen.inst).info.w, ch0.seen.part, 0u) & ROW_CUTOUT) != 0u) {
                                seen_ok = alpha_pass(ch0.seen.tri, ch0.seen.inst, ch0.seen.part, sh.u, sh.v, sh.t);
                            }
                        }
                        seen_hit = sh;
                    }
                    if (seen_ok) {
                        fast_glass = true;
                        chain = chain0;
                        glass_chain = true;
                        way = max(pane_t + (ch0.way - t_pane_c), pane_t);
                        e0 += ch0.light;
                        weight = ch0.weight;
                        thr *= weight;
                        cone_w = cone_a * way;
                        o = o_exit;
                        d = d_exit;
                        let r_len = length(ch0.xf[1]);
                        if (r_len > 1e-3) {
                            let td_p = tri_data(hit.tri, hit.inst, hit.part);
                            var a_p = td_p.a;
                            var e1_p = td_p.e1;
                            var e2_p = td_p.e2;
                            var side_p = 1.0;
                            if (has(F_INST) && hit.inst != NO_INST) {
                                let r_p = instance_at(hit.inst);
                                e1_p = inst_vec(r_p, e1_p);
                                e2_p = inst_vec(r_p, e2_p);
                                a_p = inst_attr(r_p, a_p);
                                side_p = inst_sign(r_p);
                            }
                            let w_p = 1.0 - hit.u - hit.v;
                            var ng_p = normalize(cross(e1_p, e2_p)) * side_p;
                            var n_p = normalize(a_p.n0.xyz * w_p + a_p.n1.xyz * hit.u + a_p.n2.xyz * hit.v);
                            if (dot(ng_p, cr.d) >= 0.0) { ng_p = -ng_p; }
                            if (dot(n_p, ng_p) < 0.0) { n_p = -n_p; }
                            glass_rvec = reflect(cr.d, n_p) * r_len;
                        }
                        hit = seen_hit;
                    }
                }
            }
        }
        var skip_chain = all4_chain0 && hit.inst == inst0 && hit.part == part0;
        if (skip_chain && has(F_GLASS) && has(F_INST) && hit.inst != NO_INST) {
            if ((row_word(instance_at(hit.inst).info.w, hit.part, 0u) & ROW_GLASS) != 0u) {
                skip_chain = false;
            }
        }
        if (!fast_glass && !skip_chain) {
            // (As `main` takes a chain from the first pass: the surface it shows, the light it added, what it left.)
            let f = follow_mirrors(cr.o, cr.d, hit, min(MIRROR_CHAIN, max(P.counts.z, 1u) - 1u));
            if (f.n > 0u) {
                chain = f.n;
                glass_chain = (f.c.flags & CHAIN_GLASS) != 0u;
                way = f.c.way;
                e0 += f.c.light;
                weight = f.c.weight;
                thr *= weight;
                cone_w = cone_a * way;
                o = f.c.o;
                if (glass_chain) {
                    d = f.c.xf[0];
                    glass_rvec = f.c.xf[1];
                } else {
                    xf = f.c.xf;
                    d = transpose(xf) * d;
                }
                hit = f.c.seen;
            }
        }
        if (glass_chain) {
            e0 += glass_fresnel_refl(cr.o + cr.d * pane_t, glass_rvec, pane_t, cone_a);
        }
    }
    let miss = hit.tri == 0xffffffffu;
    // The way to the surface, as `main`'s camera segment: fog (its own light is seen directly), the sky's haze, water
    // behind a mirror. (The fog's sampled scattering is lighting: the traced grid's.)
    if (has(F_FOG) && P.fog.x > 0.0) {
        let t0 = max(P.fog.w - way, 0.0);
        let t1 = select(hit.t, 2.0e4, miss);
        var od = fog_depth(o, d, t0, t1);
        if (has(F_VOLUME) && P.vol.x > 0.0) {
            let tv = select(t1, min(t1, max(P.vol2.w - way, 0.0)), P.vol2.w > 0.0);
            od += fog_depth(o, d, t0, max(tv, t0)) * (P.vol.z - 1.0);
        }
        let tr = max(exp(-od), 1.0 - P.fog_color.w);
        e0 += thr * (1.0 - tr) * P.fog_color.rgb;
        thr *= tr;
    }
    if (has(F_AERIAL) && !miss) {
        let ta = aerial_tr(o, d, hit.t);
        e0 += thr * (1.0 - ta) * aerial_light(d);
        thr *= ta;
    }
    if (has(F_HMEDIA) && chain > 0u) { thr *= media_homogeneous(o, d, select(hit.t, 1.0e30, miss), true, rng_sub(rng_dim(D_MEDIA), 1u)).tr; }
    var first_t = 0.0;
    var albedo = vec3<f32>(0.0);
    var normal = vec3<f32>(0.0);
    var sun = vec3<f32>(0.0);
    if (miss) {
        e0 += thr * camera_sky(d);
    } else {
        let s = surface(o, d, hit, cone_w + cone_a * hit.t);
        first_t = way + hit.t;
        albedo = select(s.base, s.emissive / max(max(s.emissive.r, max(s.emissive.g, s.emissive.b)), 1e-6), s.card);
        normal = s.n;
        if (any(s.emissive > vec3<f32>(0.0)) && (s.front || !s.card)) { e0 += thr * s.emissive; }
        if (P.counts2.x > 0u && !s.card) {
            let v = -d;
            let lb_g = lobes(s, max(dot(s.n, v), 1e-4));
            let d_band = 0.06 * max(d_max, 1e-3);
            let depth_coh = adapt_coh && all_surf && (d_max - d_min) <= d_band
                && first_t >= d_min - 0.5 * d_band && first_t <= d_max + 0.5 * d_band;
            if (depth_coh && coh_umbra) {
                sun = vec3<f32>(0.0);
            } else if (depth_coh && coh_clear) {
                sun = thr * directional_only_unoccluded(s, lb_g, v);
            } else {
                sun = thr * directional_only_light(s, lb_g, v);
            }
        }
        if (chain > 0u) {
            // (Behind a mirror or glass chain, as the pixel sees it: the albedo under the chain's weight, the normal turned by mirrors.)
            albedo *= weight;
            if (!glass_chain) { normal = xf * normal; }
        }
    }
    if (non_finite(e0)) { e0 = vec3<f32>(0.0); }
    if (non_finite(sun)) { sun = vec3<f32>(0.0); }
    if (non_finite(albedo)) { albedo = vec3<f32>(0.0); }
    if (non_finite(normal) || dot(normal, normal) < 1e-12) { normal = vec3<f32>(0.0, 1.0, 0.0); }
    if (non_finite(vec3<f32>(first_t))) { first_t = 0.0; }
    direct_store(guide_at(pix), vec4<f32>(e0 + sun, first_t));
    direct_store(guide_at(pix) + 1u, vec4<f32>(albedo, dir_pack(normal)));
}

// 仅求直连首交点所在平面的一条驻光程。两端反查同一折射点，既检查有限面，
// 也排除两段遮挡。不是曲面多解或多层折射的求解器。
@if(hwrt && solid_interior) fn delta_plane(x: vec3<f32>, lamp: vec3<f32>, face: OpticalCandidate, a: f32, nr: f32, nl: f32, rate: vec3<f32>, outside: InteriorSet, d: vec3<f32>, g: f32) -> vec3<f32> {
    let n = -face.ng;
    let b = dot(lamp-x,n) - a;
    if (min(a,b) <= 0.0) { return vec3<f32>(0.0); }
    let lateral = (lamp-x) - (a+b)*n;
    let rho2 = dot(lateral,lateral);
    // 切向位移按比例表示，轴上无需归一化零向量。
    var lo = 0.0; var hi = 1.0;
    for (var k=0u; k<24u; k++) {
        let f = (hi+lo)*0.5;
        let t = 1.0-f;
        if (nr*f*inverseSqrt(a*a+rho2*f*f) < nl*t*inverseSqrt(b*b+rho2*t*t)) { lo=f; } else { hi=f; }
    }
    let q = a*n + (lo+hi)*0.5*lateral;
    let back = q-(lamp-x);
    let dr = length(q); let dl = length(back);
    let lr = q/dr; let ll = back/dl;
    // 容差只用于核对端点，不缩短遮挡距离。
    let tol = 4e-6 * max(dr,dl);
    for (var i=0u; i<2u; i++) {
        let ray = select(lr,ll,i==1u);
        let dist = select(dr,dl,i==1u);
        let h = trace(select(x,lamp,i==1u),ray,dist+tol,TRACE_CLOSEST);
        if (h.tri == 0xffffffffu || is_proc(h) || abs(h.t-dist)>tol) { return vec3<f32>(0.0); }
        let f = optical_candidate(h,ray);
        if (f.optical_object != face.optical_object || f.optical_id != face.optical_id ||
            f.front != (face.front != (i==1u)) || length(f.ng-select(-n,n,i==1u))>1e-5) { return vec3<f32>(0.0); }
    }
    let cr = a/dr; let cl = b/dl;
    let spread = dr/nr + dl/nl;
    let slope = dr/(nr*cr*cr) + dl/(nl*cl*cl);
    let jac = 1.0/(nl*nl*cl*cr*spread*slope);
    let rs = (nl*cl-nr*cr)/(nl*cl+nr*cr);
    let rp = (nr*cl-nl*cr)/(nr*cl+nl*cr);
    var tau = dr*rate;
    let layer = interior_top(outside);
    if (layer.medium != 0u) {
        let m = material_at(layer.medium-1u);
        tau += dl*(m.mp[5].xyz+m.mp[6].xyz);
    }
    // local_light 已有原直线距离平方的倒数，替换而非叠加；J 已含折射率变化。
    let correction = max(dot(lamp-x,lamp-x),1e-8)*jac*(1.0-0.5*(rs*rs+rp*rp));
    return exp(-tau)*(correction*hg_phase(g,dot(d,lr)));
}

// 等折射率段沿原直线积分；异折射率仅支持单界面、无范围裁剪的各向同性点灯。
// t 始终相对散射点，查询下界前进一个浮点数，积分仍从真实交点开始。
@if(hwrt && solid_interior) fn interior_delta_factor(x: vec3<f32>, l: vec3<f32>, distance_m: f32, initial: InteriorSet, rate: vec3<f32>, lamp: Light, d: vec3<f32>, g: f32) -> vec3<f32> {
    var state = initial;
    var extinction = rate;
    var tau = vec3<f32>(0.0);
    var start = 0.0;
    var lower = 0.0;
    var blocked = false;
    while (lower < distance_m) {
        let h = trace_interval(x, l, lower, distance_m, TRACE_CLOSEST, false);
        if (h.tri == 0xffffffffu) { break; }
        if (is_proc(h) || h.t < lower) { return vec3<f32>(0.0); }
        let face = optical_candidate(h, l);
        // 直线是发现界面的探针，不是折射后的实际光路。穿过遮挡只为查找
        // 首个光学面；只有 delta_plane 的双段首命中检查能放行弯折路径。
        if (face.optical_id == 0u) {
            if (start > 0.0 || u32(lamp.pos.w) != 1u || lamp.color.w > 0.0) { return vec3<f32>(0.0); }
            blocked = true;
            lower = bitcast<f32>(bitcast<u32>(abs(h.t)) + 1u);
            continue;
        }
        let mat = material_at(face.optical_id - 1u);
        let layer = InteriorLayer(face.optical_object, face.optical_id, u32(mat.mp[5].w), mat.layer.y);
        let edge = interior_cross(state, layer, face.front);
        if (edge.status != 0u) { return vec3<f32>(0.0); }
        if (edge.eta_i_over_t != 1.0) {
            if (start > 0.0 || u32(lamp.pos.w) != 1u || lamp.color.w > 0.0) { return vec3<f32>(0.0); }
            return delta_plane(x,lamp.pos.xyz,face,-h.t*dot(l,face.ng),interior_top(state).ior,
                interior_top(edge.after).ior,rate,edge.after,d,g);
        }
        if (blocked) { return vec3<f32>(0.0); }
        tau += extinction * (h.t - start);
        state = edge.after;
        let current = interior_top(state);
        extinction = vec3<f32>(0.0);
        if (current.medium != 0u) {
            let m = material_at(current.medium - 1u);
            extinction = m.mp[5].xyz + m.mp[6].xyz;
        }
        start = h.t;
        lower = bitcast<f32>(bitcast<u32>(abs(start)) + 1u);
    }
    if (blocked) { return vec3<f32>(0.0); }
    return exp(-(tau + extinction * (distance_m - start))) * hg_phase(g, dot(d,l));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let pix = gid.y * w + gid.x;
    // Every pixel's deterministic direct light is written each frame (0 unless the camera hits a surface): a pixel that
    // turned to sky must not keep what a surface left there.
    if (LIVE && P.misc.w < 0.5 && direct_len() >= w * h) { direct_store(pix, vec4<f32>(0.0, 0.0, 0.0, select(0.0, f32(LT_NONE), has(F_LISTS)))); }
    if (has(F_LISTS)) { lt_fb = LT_NONE; }
    // A live frame's camera hit has the lights it resamples in a pass of their own (`direct`), which lights the
    // surface left for it below (`surf_store`): none, unless the path reaches the hit's lighting.
    let apart = surf_room();
    if (apart && P.misc.w < 0.5) { surf_none(pix); }
    if (jspec_on()) { jspec_none(pix); }
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w, 0u);
    cur_depth = 0u;
    let cr = camera_ray(gid.xy, rng4(rng_dim(D_CAMERA)));
    var d = cr.d;
    var o = cr.o;

    var radiance = vec3<f32>(0.0);
    var first_t = 0.0;
    var thr = vec3<f32>(1.0);
    var albedo = vec3<f32>(0.0);
    var normal = vec3<f32>(0.0);
    var anim = false;
    var e0 = vec3<f32>(0.0); // emission / sky seen directly (camera ray): the live denoiser leaves it unfiltered
    // Diffuse / specular split at the first hit: specular direct light, the specular share of the first BSDF sample
    // (everything gathered after it scales the same way), radiance before it, roughness, reflection hit distance.
    var spec0 = vec3<f32>(0.0);
    var k_spec = vec3<f32>(0.0);
    var rad0 = vec3<f32>(0.0);
    var split = false;
    var rough0 = 1.0;
    var spec_lobe = false;
    var spec_t = 0.0;
    var last_pdf = 0.0;
    var last_surface = vec4<f32>(0.0);
    // The camera hit's specular-lobe sample for the reflection resolve: direction, lobe pdf, path weight, albedo E;
    // and whether the camera hit's sample went through glass.
    var refl_l = vec3<f32>(0.0);
    var refl_pdf = 0.0;
    var refl_w = vec3<f32>(0.0);
    var refl_e = vec3<f32>(0.0);
    var guide_diffuse = vec3<f32>(0.0);
    var guide_glass = vec2<f32>(0.0); // transmitted share and incident/transmitted index ratio
    var through0 = false;
    var coat0 = false;
    // The camera hit is transmissive (glass, water): its reflections stay in the specular signal too (the resolve's
    // neighbours there mostly went through, so it had no rays to rebuild them from: live glass lost its reflection).
    var glass0 = false;
    dl_det = vec3<f32>(0.0);
    dl_det_spec = vec3<f32>(0.0);
    dl_sun_tag = 0.0;
    var specular_bounce = true;
    // Every bounce so far a delta sample off a smooth mirror or clear glass: an emitter the path then hits is seen
    // sharply (MetalFX denoised takes it as emission: upscaled, not denoised).
    var delta_path = true;
    // Glass passed since the last scattering vertex: any (behind_glass), and whether an odd number of surfaces (bent).
    // The vertex's shadow rays toward emitters stopped at the glass and those toward the sky at bending glass, so
    // what the path finds there counts in full; behind glass that does not bend (a pane) the sky and the directional
    // lights' disks are weighed against the vertex's samples, which passed it (counted in full, they were counted
    // twice: a white furnace through water read 1.53).
    var behind_glass = false;
    var bent = false;
    // Only glass passed so far (straight through): what lies behind is seen directly, not clamped as indirect.
    var straight = true;
    var clamp_v = P.misc.x;
    // Ray cone (Akenine-Moller et al. 2019) for texture LOD: footprint width at the origin + spread angle.
    var cone_w = 0.0;
    var cone_a = 2.0 * P.cam_pos.w / lod_height();

    mirror_path = false;
    // A live frame's mirror chain (`first_hit` followed it, `Chain`): `chain`, its mirrors, each taking one of the
    // path's bounces; `way`, the distance to its last one.
    var chain = 0u;
    var chain_flags = 0u;
    var way = 0.0;
    var last = P.counts.z;
    var transmission_left = select(0u, (P.procs.x >> 8u) & 255u, LIVE);
    let ir_active = ireuse_on();
    var ir_eligible = false;
    var ir_has_hit = false;
    var ir_c_self = 0.0;
    var ir_dist1 = 0.0;
    var ir_n1 = vec3<f32>(0.0);
    var ir_ng1 = vec3<f32>(0.0);
    var ir_fdiff = vec3<f32>(0.0);
    var ir_fdiff_lum = 0.0;
    var ir_w0 = 0.0;
    var ir_thr_after0 = vec3<f32>(0.0);
    var ir_x2 = vec3<f32>(0.0);
    var ir_n2 = vec3<f32>(0.0);
    var ir_l2 = vec3<f32>(0.0);
    var ir_withheld = vec3<f32>(0.0);
    var interiors: InteriorSet;
    var interior_steps = 0u;
    var pending_phase_pdf = 0.0;
    var null_interface = false;
    var interface_min = 0.0;
    var source_face = vec2<u32>(0xffffffffu);
    for (var depth = 0u; depth <= last; depth++) {
        var contact_key = vec2<u32>(0u);
        // 只允许相邻顶点竞争。穿界、反射或再次散射均不能继承上一段的光源密度。
        let incoming_phase_pdf = pending_phase_pdf;
        pending_phase_pdf = 0.0;
        cur_depth = depth;
        // 只在离开界面的首段排除零距自交，散射后的下一段必须重新从零开始。
        let segment_min = interface_min;
        interface_min = 0.0;
        let straight_crossing = null_interface;
        null_interface = false;
        var hit = Hit(INF, 0xffffffffu, 0.0, 0.0, NO_INST, 0u);
        // 先生成介质事件候选。落在自由程以外的交点不可能改变本段结果。
        var flight_limit = INF;
        var absorption = vec3<f32>(0.0);
        var sc = vec4<f32>(0.0);
        @if(solid_interior) if (interiors.count > 0u) {
            let layer = interior_top(interiors);
            // 内部段（包括全反射）用补偿轮盘终止，不能耗尽普通表面的反弹额度。
            // 逆向辐亮度在入射时乘了 1/n²；用还原后的权重判定生存率，不把折射当吸收。
            // 等折射率直穿只把同一条直线分段积分，没有新增随机游走方向。
            // 不因边界分段额外抽轮盘；后续散射、折射及全反射仍正常计数。
            if (!straight_crossing) { interior_steps++; }
            if (!straight_crossing && interior_steps > P.counts.w) {
                let importance = max(thr.x,max(thr.y,thr.z)) * layer.ior * layer.ior;
                let q_inside = min(importance,0.99);
                if (q_inside <= 0.0 || rng1(rng_sub(rng_dim(D_RR),interior_steps)) >= q_inside) { break; }
                thr /= q_inside;
            }
            // 不能把轮盘稀有长路径的补偿权重再次裁掉。
            clamp_v = INF;
            let medium = material_at(layer.medium-1u);
            absorption = medium.mp[5].xyz;
            sc = medium.mp[6];
            if (any(sc.xyz > vec3<f32>(0.0))) {
                let u = rng2(rng_sub(rng_dim(D_MEDIA), 19u));
                flight_limit = interior_distance(absorption+sc.xyz, u, INF);
            }
        }
        if (LIVE && depth == 0u) {
            // A live frame's camera hit is its first pass's (`first_hit`). Where a mirror chain follows it, the path
            // starts at the surface the chain shows, with what the chain left of the light and added to it: that
            // surface has what a camera hit has below (the guides, the light seen directly, the signals' split).
            let f = first_load(pix);
            hit = f.hit;
            if (has_chain_room() && f.chain > 0u) {
                let c = chain_load(pix, f.chain);
                chain = f.chain;
                chain_flags = c.flags;
                way = c.way;
                let is_glass_ch = (c.flags & CHAIN_GLASS) != 0u;
                // 预追踪玻璃链已经由 GLASS_CHAIN_MAX 限长并将界面传输写入 c.weight。
                // 它改变的是相机到首个散射面的路径，不能再扣掉该面后方的 GI 预算。
                // 镜面链仍按原预算计数；回退到随机 BSDF 的路径也保持原深度限制。
                if (!is_glass_ch) { last -= min(chain, last); }
                radiance += c.light;
                e0 += c.light;
                thr *= c.weight;
                cone_w = cone_a * way;
                o = c.o;
                if (is_glass_ch) {
                    d = c.xf[0];
                    // Deterministic outer-pane Fresnel reflection split: trace one reflection ray off the front pane
                    // using sky, emission, and the world-space radiance cache, eliminating 1-spp coin-flip flicker.
                    let r_c = glass_fresnel_refl(cr.o + cr.d * f.hit.t, c.xf[1], f.hit.t, cone_a);
                    radiance += r_c;
                    e0 += r_c;
                } else {
                    d = transpose(c.xf) * d;
                }
                hit = c.seen;
            }
        } else {
        @if(!solid_interior) { hit = trace_segment(o, d, depth == 0u); }
        @if(solid_interior) if (interiors.count > 0u || segment_min > 0.0) {
            // 比自交区间还短的自由程仍是真实碰撞，不能提交反向区间。
            @if(hwrt) {
                if (segment_min == 0.0 || has(F_MASKED) || has(F_IGLASS) || has(F_PROC) || rays_off) {
                    hit = trace_interval(o,d,segment_min,flight_limit,TRACE_CLOSEST,false);
                } else {
                    // 同距候选不能提前确认，否则硬件可能剔除另一个接触面。
                    var rq: ray_query;
                    hit_row = NO_ROW;
                    rayQueryInitialize(&rq,acc,RayDesc(RAY_FLAG_FORCE_NO_OPAQUE,RAY_TRANSPORT,0.0,flight_limit,o,d));
                    while (rayQueryProceed(&rq)) {
                        let cand = rayQueryGetCandidateIntersection(&rq);
                        if (cand.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { continue; }
                        let inst = cand.instance_custom_data;
                        let ti = hit_tri(inst,cand.geometry_index,cand.primitive_index);
                        if (inst == source_face.x && ti == source_face.y) { continue; }
                        // 只提交严格更远的候选作为硬件上界，最近距离的并列事件仍可遍历。
                        if (cand.t > hit.t) {
                            rayQueryConfirmIntersection(&rq);
                            continue;
                        }
                        let hnear = Hit(cand.t,ti,cand.barycentrics.x,cand.barycentrics.y,inst,cand.geometry_index);
                        if (cand.t <= segment_min) {
                            let face = optical_candidate(hnear,d);
                            if (face.optical_id != 0u) {
                                var inside = false;
                                for (var j=0u; j<interiors.count; j++) {
                                    let entry = interiors.layers[j];
                                    if (entry.boundary == face.optical_object && entry.medium == face.optical_id) { inside = true; break; }
                                }
                                if (face.front == inside) { continue; }
                            }
                        }
                        if (cand.t < hit.t) {
                            hit = hnear;
                            contact_key.y = 0u;
                            // 固定出图对照：只有排除了接触候选，才能提交当前最近面。
                            if (P.interior_contact.x == 2u) {
                                rayQueryConfirmIntersection(&rq);
                            } else if (P.interior_contact.x == 1u && inst < P.interior_contact.z) {
                                let origin = P.word_first[1].y + P.interior_contact.y;
                                let base = words[origin+inst];
                                let local_tri = ti - instance_at(inst).info.x;
                                if (base != 0u && (words[origin+base+(local_tri>>5u)] & (1u<<(local_tri&31u))) != 0u) {
                                    rayQueryConfirmIntersection(&rq);
                                }
                            }
                        } else if (inst != hit.inst || ti != hit.tri) {
                            // 合批后同一实例中也可有两个独立介质；共边同材质不能重复提交。
                            let a_face = optical_candidate(hit,d);
                            let b_face = optical_candidate(hnear,d);
                            if (a_face.optical_id == 0u || b_face.optical_id == 0u) { continue; }
                            if (inst == hit.inst && a_face.optical_id == b_face.optical_id) { continue; }
                            if (a_face.front == b_face.front || dot(a_face.ng,b_face.ng) < 0.999999) { continue; }
                            contact_key = vec2<u32>(inst,b_face.optical_id);
                            if (a_face.front) {
                                contact_key = vec2<u32>(hit.inst,a_face.optical_id);
                                hit = hnear;
                            }
                        }
                    }
                }
            }
            if (flight_limit > segment_min) {
                @if(!hwrt) {
                    hit = trace(o+d*segment_min,d,flight_limit-segment_min,TRACE_CLOSEST);
                    if (hit.tri != 0xffffffffu) { hit.t += segment_min; }
                }
            }
        } else {
            hit = trace_segment(o, d, depth == 0u);
        }
        }
        @if(solid_interior) if (interiors.count > 0u) {
            let collision = hit.tri == 0xffffffffu;
            if (collision && flight_limit == INF) { break; }
            let flight = interior_event(absorption,sc.xyz,select(hit.t,flight_limit,collision),collision);
            thr *= flight.weight;
            if (flight.scatter) {
                if (all(thr == vec3<f32>(0.0))) { break; }
                last++;
                o += d * flight.distance_m;
                // 同一均匀介质内的零半径局部灯是离散方向，HG 连续采样命中概率为零，
                // 因而光源策略权重为 1。跨界路径不能套用本段消光或直线穿过折射面。
                let first_local = P.counts2.x;
                let local_count = P.counts.x - first_local;
                if (local_count > 0u) {
                    let u_light = rng1(rng_sub(rng_dim(D_VOL_LIGHT), 0x410u));
                    let lamp = light_at(first_local + min(u32(u_light * f32(local_count)), local_count - 1u));
                    if (lamp.dir.w == 0.0 && u32(lamp.pos.w) != 3u) {
                        let ls = local_light(lamp, o, vec2<f32>(0.0));
                        if (any(ls.c > vec3<f32>(0.0)) && ls.dist > 1e-6) {
                            @if(hwrt) let tr_light = interior_delta_factor(o, ls.sl, ls.dist, interiors, absorption + sc.xyz, lamp, d, sc.w);
                            @if(!hwrt) var tr_light = vec3<f32>(0.0);
                            @if(!hwrt) if (trace(o, ls.sl, ls.dist, TRACE_ANY).tri == 0xffffffffu) {
                                tr_light = exp(-(absorption + sc.xyz) * ls.dist) * hg_phase(sc.w, dot(d, ls.sl));
                            }
                            radiance += thr * ls.c * tr_light * f32(local_count);
                        }
                    }
                }
                let nd = sample_hg(d, sc.w);
                if (has(F_INST) && emitters_on()) {
                    mis_x = o;
                    mis_n = vec3<f32>(0.0);
                    let rd = rng_sub(rng_dim(D_VOL_LIGHT), 0x411u);
                    let pick = emitter_draw(o, mis_n, rd);
                    let es = sample_emitter_point(o, pick, rd);
                    if (es.pdf_w > 0.0) {
                        // 必须首先命中抽取的那一片，不能缩短阴影线段而漏掉贴近光源的界面。
                        let endpoint = trace(o, es.l, INF, TRACE_CLOSEST);
                        if (hit_emitter_index(endpoint) == bitcast<u32>(pick.e.x)) {
                            let tr_rgb = exp(-(absorption + sc.xyz) * es.dist);
                            let ph = hg_phase(sc.w, dot(d, es.l));
                            // RGB 等概率自由程的未碰撞质量乘方向密度；轮盘是独立补偿。
                            let alt = ph * dot(tr_rgb, vec3<f32>(1.0 / 3.0));
                            radiance += thr * es.le * tr_rgb * (ph * es.w * power_heuristic(es.pdf_w, alt));
                        }
                    }
                    pending_phase_pdf = hg_phase(sc.w, dot(d, nd));
                }
                d = nd;
                // 保持环境采样独立，只有下一段的发射面使用上述竞争密度。
                last_pdf = 0.0; last_surface = vec4<f32>(0.0);
                specular_bounce = true; straight = false; mirror_path = false; delta_path = false;
                cone_w += cone_a * flight.distance_m; cone_a += 2.0;
                continue;
            }
        }
        // Ray tracing off: the camera ray above was the last one traced for this pixel.
        if (depth == 0u) { rays_off = LIVE && P.jitter.z > 0.5; }
        if (has(F_FOG) && P.fog.x > 0.0) {
            // Height fog on every segment (attenuation + ambient inscattering); lit volumetric scattering on camera rays.
            // (The fog's start distance and its volumetric range are the camera's: behind a mirror chain, what is
            // left of them after the way to its last mirror.)
            let t0 = select(0.0, max(P.fog.w - way, 0.0), depth == 0u);
            let t1 = select(hit.t, 2.0e4, hit.tri == 0xffffffffu);
            // Inside the volumetric range (camera rays) the medium is denser by the extinction scale (UE).
            var od = fog_depth(o, d, t0, t1);
            var tv = t1;
            var trv = 1.0;
            if (has(F_VOLUME) && depth == 0u && P.vol.x > 0.0) {
                tv = select(t1, min(t1, max(P.vol2.w - way, 0.0)), P.vol2.w > 0.0);
                let odv = fog_depth(o, d, t0, max(tv, t0));
                od += odv * (P.vol.z - 1.0);
                trv = exp(-odv * P.vol.z);
            }
            let tr = max(exp(-od), 1.0 - P.fog_color.w);
            // Interleaved over 8x4 tiles (one SIMD group each, so skipped tiles really idle), rotating per sample:
            // a quarter of the pixels at 4x weight; the low-frequency fog converges in the accumulation.
            if (has(F_VOLUME) && depth == 0u && P.vol.x > 0.0 && (((gid.x >> 3u) + 2u * (gid.y >> 2u) + pcg(P.size.z)) & VOL_RATE_MASK) == 0u) {
                // Firefly clamp: a fog point next to a bright sign is rare and huge; haze is a few nits.
                var fs = f32(VOL_RATE_MASK + 1u) * fog_scatter(o, d, t0, max(tv, t0), trv, rng_dim(D_FOG));
                let fl = luminance(fs);
                let fmax = 0.02 * clamp_v;
                if (fl > fmax) { fs *= fmax / fl; }
                radiance += thr * fs;
            }
            let ambient = thr * (1.0 - tr) * P.fog_color.rgb;
            radiance += ambient;
            // Live: the camera ray's fog light is light the camera sees directly, not the surface's (as its haze
            // below): it joins the emission signal, unfiltered, and is not divided by the surface's albedo.
            if (depth == 0u) { e0 += ambient; }
            thr *= tr;
        }
        if (has(F_AERIAL) && hit.tri != 0xffffffffu) {
            let ta = aerial_tr(o, d, hit.t);
            let haze = thr * (1.0 - ta) * aerial_light(d);
            radiance += haze;
            // Live: the camera ray's haze is light the camera sees directly, not the surface's: it joins the emission
            // signal (left out of the diffuse one, which the denoiser divides by the albedo).
            if (depth == 0u) { e0 += haze; }
            thr *= ta;
        }
        // Live media are composited after the trace (media_composite); past the camera ray, homogeneous ones (water)
        // attenuate and light the path here. Offline paths track every medium.
        // (The segment a mirror chain's last mirror shows is one of those.)
        if (LIVE && has(F_HMEDIA) && (depth > 0u || (has_chain_room() && chain > 0u))) {
            let mh = media_homogeneous(o, d, select(hit.t, 1.0e30, hit.tri == 0xffffffffu), true, rng_sub(rng_dim(D_MEDIA), 1u));
            radiance += thr * mh.light;
            thr *= mh.tr;
        }
        if (!LIVE && has(F_MEDIA) && P.time.w > 0.5) {
            // Media on this segment: emission on the way; a real collision scatters the path there.
            let tk = media_track(o, d, select(hit.t, 1.0e30, hit.tri == 0xffffffffu), rng_dim(D_MEDIA));
            radiance += thr * tk.emission;
            if (tk.t >= 0.0) {
                let x = o + d * tk.t;
                thr *= tk.albedo;
                if (depth == 0u) {
                    first_t = tk.t;
                    albedo = tk.albedo;
                    normal = -d;
                }
                var c = thr * phase_direct(x, d, tk.g, rng_dim(D_VOL_LIGHT));
                if (depth > 0u && !straight) {
                    let lum = luminance(c);
                    if (lum > clamp_v) { c *= clamp_v / lum; }
                }
                radiance += c;
                if (depth == last) { break; }
                let nd = sample_hg(d, tk.g);
                last_pdf = hg_phase(tk.g, dot(nd, d));
                last_surface = vec4<f32>(0.0);
                specular_bounce = false;
                behind_glass = false;
                bent = false;
                straight = false;
                mirror_path = false;
                delta_path = false;
                cone_w += cone_a * tk.t;
                cone_a += 2.0;
                if (depth >= P.counts.w) {
                    let q = min(max(thr.x, max(thr.y, thr.z)), 0.95);
                    if (rng1(rng_dim(D_RR)) > q) { break; }
                    thr /= q;
                }
                o = x;
                d = nd;
                continue;
            }
        }
        if (hit.tri == 0xffffffffu) {
            var c: vec3<f32>;
            if (depth == 0u || bent) { c = thr * camera_sky(d); }
            else { c = thr * sky_mis_from(d, last_pdf, last_surface); }
            if (depth > 1u && !straight) {
                let lum = luminance(c);
                if (lum > clamp_v) { c *= clamp_v / lum; }
            }
            if (depth == 0u) { e0 += c; }
            if (depth == 1u && spec_lobe) { spec_t = 1.0e4; }
            radiance += c;
            break;
        }
        let width = cone_w + cone_a * hit.t;
        let s = surface(o, d, hit, width);
        if (depth == 0u) {
            // (Behind mirrors: where the pixel sees it, the whole way along the camera ray, its normal turned.)
            first_t = way + hit.t;
            if (has(F_LISTS)) {
                // (Where the hit was the previous frame: the first pass's motion vector.)
                var before = s.p;
                if (has_chain_room() && chain > 0u) {
                    if ((chain_flags & CHAIN_GLASS) == 0u || (chain_flags & CHAIN_BENT_GLASS) != 0u) { before = cr.o + cr.d * first_t; }
                }
                if (LIVE && motion_len() >= w * h) { before += motion_load(pix).xyz; }
                lt_list_start(before);
            }
            albedo = select(s.base, s.emissive / max(max(s.emissive.r, max(s.emissive.g, s.emissive.b)), 1e-6), s.card);
            normal = s.n;
            anim = s.anim || ((chain_flags & (CHAIN_BENT_GLASS | CHAIN_MOVING_GLASS)) == (CHAIN_BENT_GLASS | CHAIN_MOVING_GLASS));
            rough0 = s.roughness;
        }
        if (depth == 1u && spec_lobe) { spec_t = hit.t; }
        @if(solid_interior) if (s.optical_id != 0u) {
            let m = material_at(s.optical_id-1u);
            let layer = InteriorLayer(s.optical_object,s.optical_id,u32(m.mp[5].w),m.layer.y);
            var edge = interior_cross(interiors,layer,s.front);
            if (edge.status != 0u) { break; }
            if (contact_key.y != 0u) {
                // 同距反向共面界面：同时离开 A、进入 B，只在最终两侧做一次光学采样。
                let m2 = material_at(contact_key.y-1u);
                let into = InteriorLayer(contact_key.x,contact_key.y,u32(m2.mp[5].w),m2.layer.y);
                let joined = interior_cross(edge.after,into,true);
                if (joined.status != 0u) { break; }
                edge.after = joined.after;
                edge.eta_i_over_t = interior_top(interiors).ior / interior_top(joined.after).ior;
            }
            let eta = edge.eta_i_over_t;
            let ct = clamp(-dot(d,s.n),0.0,1.0);
            let ft = refract(d,s.n,eta);
            var transmit = true;
            if (eta != 1.0) {
                transmit = any(ft != vec3<f32>(0.0)) && rng1(rng_dim(D_BSDF)) >= fresnel_dielectric(ct,1.0/eta);
            }
            // 内部反射与出界都是同一介质游走的一部分；只有从外部进入才扣透射额度。
            if (interiors.count > 0u) { last++; }
            else if (transmit && transmission_left > 0u) { transmission_left--; last++; }
            if (transmit) {
                interiors = edge.after;
                null_interface = eta == 1.0;
                if (eta != 1.0) { d = normalize(ft); thr *= eta * eta; }
            } else { d = reflect(d,s.n); }
            if ((dot(d,s.ng) < 0.0) != transmit) { break; }
            o = s.p;
            source_face = vec2<u32>(hit.inst,hit.tri);
            interface_min = s.optical_error / max(abs(dot(d,s.ng)),1e-4);
            if (depth == 0u) {
                glass0 = true; through0 = transmit; spec_lobe = true;
                split = true; k_spec = vec3<f32>(1.0); rad0 = radiance;
            }
            last_pdf = 0.0; last_surface = vec4<f32>(0.0); specular_bounce = true;
            behind_glass = transmit; bent = interiors.count > 0u;
            continue;
        }
        // Emission (one-sided for rect light cards)
        if (any(s.emissive > vec3<f32>(0.0)) && (s.front || !s.card)) {
            var wgt = 1.0;
            // Behind glass an emitter counts in full: shadow rays toward emitters stop at glass (emitter_tr).
            if (incoming_phase_pdf > 0.0) {
                let tr_rgb = exp(-(absorption + sc.xyz) * hit.t);
                wgt = emit_mis(hit, d, incoming_phase_pdf * dot(tr_rgb, vec3<f32>(1.0 / 3.0)));
            } else if (depth > 0u && !specular_bounce && !behind_glass) {
                wgt = emit_mis(hit, d, last_pdf);
            }
            var c = thr * s.emissive * wgt;
            if (depth > 1u && !straight) {
                let lum = luminance(c);
                if (lum > clamp_v) { c *= clamp_v / lum; }
            }
            if (depth == 0u || (LIVE && P.motion.y > 0.5 && delta_path)) { e0 += c; }
            radiance += c;
        }
        if (s.card) { break; }
        @if(!last_direct && !last_sun) if (depth == last) { break; }
        @if(last_sun && !last_direct) if (depth == last) {
            // gpu.rs `KernelSwitches::last_sun`: the last vertex's light from the directional lights alone.
            // (Or what a mirror chain shows, the chain having taken the path's bounces.)
            if (depth > 0u || chain > 0u) {
                var dz = thr * sun_light(s, lobes(s, max(dot(s.n, -d), 1e-4)), -d);
                let lum = luminance(dz);
                if (lum > clamp_v && !straight) { dz *= clamp_v / lum; }
                radiance += dz;
            }
            break;
        }
        @if(last_direct) if (depth == last) {
            // gpu.rs `KernelSwitches::last_direct`: the last vertex's direct light.
            // (Or what a mirror chain shows, the chain having taken the path's bounces.)
            if (depth > 0u || chain > 0u) {
                var dz = thr * direct_light(s, lobes(s, max(dot(s.n, -d), 1e-4)), -d);
                let lum = luminance(dz);
                if (lum > clamp_v && !straight) { dz *= clamp_v / lum; }
                radiance += dz;
            }
            break;
        }
        // Live: the path ends in the radiance cache at its first bounce (`cache_end`).
        // 纯透射前缀仍是相机路径；散射后才能以辐照度缓存近似后续光照。
        if (cache_on() && depth >= 1u && !straight && !(has(F_GLASS) && s.transmission > 0.0)) {
            let adapt_fin = adaptive_finish_on();
            var hit_light = spec_lobe && rough0 < 0.4 && depth == 1u;
            var e_pre = vec4<f32>(0.0);
            var have_e = false;
            if (adapt_fin && hit_light && rough0 >= 0.24 && !through0) {
                let a0 = rough0 * rough0;
                let spec_fp = width + 2.0 * hit.t * a0 * inverseSqrt(max(2.0 - a0 * a0, 1.0));
                let cell0 = exp2(floor(cache_raw_lvl(s.p)));
                if (spec_fp >= 0.90 * cell0) {
                    let e_tot = cache_get_cone(s, false, spec_fp);
                    if (e_tot.w >= CACHE_WARM) {
                        hit_light = false;
                        e_pre = e_tot;
                        have_e = true;
                    }
                }
            }
            let train_seq = select(pcg(P.size.z), ((P.size.z >> 4u) + (P.size.z & 15u)) * 3u, cache_adaptive());
            let train_pixel = gid.xy + P.film_window.xy;
            let train = P.cache.z >= 0.0 && (((train_pixel.x >> 3u) + 3u * (train_pixel.y >> 2u) + train_seq) & CACHE_TRAIN_MASK) == 0u;
            @if(merged) { radiance += cache_end(s, d, vec2<f32>(width, cone_a), thr, depth, train, hit_light, straight, e_pre, have_e); }
            @if(!merged) {
                // Here only what a warm voxel holds; a pixel with more to trace is left for `finish`.
                let fast_b = fast_bounce_on();
                var e = e_pre;
                if (!have_e) {
                    e = cache_lookup(s, hit_light, width, fast_b && (!spec_lobe || rough0 >= 0.4), 0x40000001u);
                }
                let later = hit_light || e.w < CACHE_WARM;
                if (ir_eligible && depth == 1u && !spec_lobe && later) {
                    // Cold voxels (`e.w < CACHE_WARM`) stay on `finish`'s direct path so noisy 1-sample cache estimates
                    // never enter reservoir target weights.
                    ir_eligible = false;
                }
                if (later || train) {
                    let def_idx = atomicAdd(&deferred.n, 1u);
                    let at = def_idx * DEFERRED_VECS;
                    if (at + DEFERRED_VECS <= arrayLength(&deferred.recs)) {
                        let warm_surf = adapt_fin && later && e.w >= CACHE_WARM;
                        let part_or_front = select(hit.part, select(0u, 1u, s.front), warm_surf);
                        let fl = (min(depth, 63u) << 8u) | (part_or_front << 16u) | select(0u, DF_WARM_SURF, warm_surf)
                            | select(0u, DF_GLTF_SPECULAR, s.sg_f0.w >= 2.0 && (!later || warm_surf))
                            | select(0u, DF_TRAIN, train) | select(0u, DF_OUT, later) | select(0u, DF_HIT_LIGHT, hit_light) | select(0u, DF_STRAIGHT, straight)
                            | select(0u, DF_MIRROR, mirror_path) | select(0u, DF_RESOLVE, resolve_on() && !through0 && !glass0) | select(0u, DF_REFL_RAY, refl_pdf > 0.0)
                            | select(0u, DF_JRESOLVE, jspec_on() && !through0 && !glass0 && !coat0 && rough0 < 0.55);
                        var lt = 0u;
                        if (has(F_LISTS) && lt_list_n > 0u) { lt = lt_list + lt_list_n; }
                        deferred.recs[at + 2u] = bitcast<vec4<u32>>(vec4<f32>(s.p, width));
                        deferred.recs[at + 3u] = bitcast<vec4<u32>>(vec4<f32>(d, cone_a));
                        if (warm_surf) {
                            let ec_cl = min(e.rgb, vec3<f32>(6.0e4));
                            let th_cl = min(thr, vec3<f32>(6.0e4));
                            let rw_cl = min(refl_w, vec3<f32>(6.0e4));
                            let bs_cl = min(s.base, vec3<f32>(6.0e4));
                            deferred.recs[at] = vec4<u32>(pix, fl, lt, bitcast<u32>(dir_pack(s.n)));
                            deferred.recs[at + 1u] = vec4<u32>(
                                bitcast<u32>(dir_pack(s.ng)),
                                pack2x16float(vec2<f32>(s.roughness, s.metallic)),
                                pack2x16float(bs_cl.xy),
                                pack2x16float(vec2<f32>(bs_cl.z, select(s.specular, s.sg_f0.w - 2.0, (fl & DF_GLTF_SPECULAR) != 0u)))
                            );
                            deferred.recs[at + 4u] = vec4<u32>(
                                pack2x16float(vec2<f32>(s.coat, max(s.coat_rough, 0.02))),
                                pack2x16float(ec_cl.xy),
                                pack2x16float(vec2<f32>(ec_cl.z, min(k_spec.x, 6.0e4))),
                                pack2x16float(min(k_spec.yz, vec2<f32>(6.0e4)))
                            );
                            deferred.recs[at + 5u] = vec4<u32>(
                                pack2x16float(th_cl.xy),
                                pack2x16float(vec2<f32>(th_cl.z, rw_cl.x)),
                                pack2x16float(rw_cl.yz),
                                select(0u, pack_gltf_f0(s.sg_f0.rgb), (fl & DF_GLTF_SPECULAR) != 0u)
                            );
                        } else {
                            // 仅训练记录不需要三角形编号：把正反面保留在最低位，其余位存镜面 RGB。
                            var front_rgb = select(0u, 1u, s.front);
                            if ((fl & DF_GLTF_SPECULAR) != 0u) { front_rgb |= pack_gltf_f0(s.sg_f0.rgb) << 1u; }
                            deferred.recs[at] = vec4<u32>(pix, fl, lt, select(front_rgb, hit.tri, later));
                            deferred.recs[at + 1u] = select(
                                bitcast<vec4<u32>>(vec4<f32>(s.n, s.roughness)),
                                vec4<u32>(hit.inst, bitcast<u32>(hit.u), bitcast<u32>(hit.v), bitcast<u32>(k_spec.x)),
                                vec4<bool>(later)
                            );
                            deferred.recs[at + 4u] = bitcast<vec4<u32>>(select(vec4<f32>(s.ng, s.metallic), vec4<f32>(thr, k_spec.y), vec4<bool>(later)));
                            let spec_or_weight = select(s.specular, s.sg_f0.w - 2.0, (fl & DF_GLTF_SPECULAR) != 0u);
                            deferred.recs[at + 5u] = bitcast<vec4<u32>>(select(vec4<f32>(s.base, spec_or_weight), vec4<f32>(refl_w, k_spec.z), vec4<bool>(later)));
                        }
                    }
                }
                if (!later) {
                    let nov1 = max(dot(s.n, -d), 1e-4);
                    var refl1: vec3<f32>;
                    if (fast_b) {
                        refl1 = fast_cache_reflectance(s, nov1);
                    } else {
                        refl1 = cache_reflectance(lobes(s, nov1));
                    }
                    let l2_base = refl1 * e.rgb;
                    var c = thr * l2_base;
                    var c_scale = 1.0;
                    let lum = luminance(c);
                    if (lum > clamp_v && !straight) { c_scale = clamp_v / lum; c *= c_scale; }
                    radiance += c;
                    if (ir_eligible && depth == 1u) {
                        if (ir_c_self > 0.0 && ir_w0 > 0.0) {
                            let tr_seg1 = select(vec3<f32>(1.0), thr / max(ir_thr_after0, vec3<f32>(1e-12)), ir_thr_after0 > vec3<f32>(1e-12));
                            let l2_cand = tr_seg1 * l2_base * c_scale;
                            if (!non_finite(l2_cand) && any(l2_cand > vec3<f32>(0.0))) {
                                ir_has_hit = true;
                                ir_x2 = s.p;
                                ir_n2 = s.ng;
                                ir_l2 = l2_cand;
                            }
                        }
                        ir_withheld = c * (vec3<f32>(1.0) - k_spec);
                    }
                }
            }
            break;
        }

        let v = -d;
        let nov = max(dot(s.n, v), 1e-4);
        let lb = lobes(s, nov);
        if (apart && depth == 0u) {
            dl_part = DL_REST;
            if (P.misc.w < 0.5) { surf_store(pix, s, thr, chain); }
        }
        var dl = thr * direct_light(s, lb, v);
        dl_part = DL_ALL;
        if (depth > 0u && !straight) {
            let lum = luminance(dl);
            if (lum > clamp_v) { dl *= clamp_v / lum; }
        }
        radiance += dl;
        // Live: the deterministic direct light leaves the radiance (and its specular part the specular) for a signal of
        // its own, written here so nothing more stays live through the path. It carries the transmittance to the camera
        // (fog, media) as the radiance did: left out, the diffuse signal's clamp at 0 dropped the attenuation.
        if (LIVE && depth == 0u && direct_len() >= P.size.x * P.size.y && !non_finite(dl_det) && !non_finite(dl_det_spec)) {
            radiance -= thr * dl_det;
            dl_spec = max(dl_spec - dl_det_spec, vec3<f32>(0.0));
            let w_tag = select(dl_sun_tag, select(f32(lt_fb), f32(LT_NONE) + dl_sun_tag, lt_fb == LT_NONE), has(F_LISTS));
            if (P.misc.w < 0.5) { direct_store(gid.y * P.size.x + gid.x, vec4<f32>(thr * dl_det, w_tag)); }
        }

        let l = sample_bsdf(s, lb, v);
        // Through smooth glass: a delta lobe (weight tint / its sampling share, no MIS: what lies behind counts in full).
        // Rough glass's transmission has a density like any lobe. Either way the live viewport files the light with
        // the specular, like a reflection.
        let through = has(F_GLASS) && sampled_trans && !lb.rough_t;
        var pdf = 0.0;
        var wgt = lb.tint / max(lb.p_trans, 1e-6);
        if (through) {
            split_frac = vec3<f32>(1.0);
        } else {
            pdf = pdf_bsdf(s, lb, v, l);
            wgt = eval_bsdf(s, lb, v, l) / max(pdf, 1e-20);
        }
        if (depth == 0u) {
            spec0 = thr * dl_spec;
            k_spec = split_frac;
            rad0 = radiance;
            split = true;
            spec_lobe = sampled_spec || sampled_trans;
            through0 = through;
            coat0 = has(F_COAT) && lb.coat > 0.0;
            glass0 = has(F_GLASS) && s.transmission > 0.0;
            refl_e = lb.e_spec;
            if (LIVE && P.motion.y > 0.5) {
                // MetalFX takes the directional reflectances of the layered BSDF, including glass and coat.
                guide_diffuse = lb.diffuse * lb.kd * (1.0 - lb.e_coat);
                refl_e = cache_reflectance(lb) - guide_diffuse;
                if (has(F_GLASS)) { guide_glass = vec2<f32>(s.transmission * (1.0 - s.metallic), transmission_eta(s.thin, lb.eta)); }
            }
            if (sampled_spec && !through && lb.coat <= 0.0) {
                refl_l = l;
                refl_pdf = pdf_spec(s, lb, v, l);
                refl_w = wgt;
            }
            if (ir_active && !rays_off && chain == 0u && P.cam_right.w <= 0.0 && !s.card && !glass0 && hit.t > 1e-4) {
                let p_diff = (1.0 - lb.p_coat - lb.p_trans) * (1.0 - lb.p_spec);
                var kd0 = lb.diffuse * lb.kd;
                if (has(F_COAT) && lb.coat > 0.0) { kd0 *= 1.0 - lb.e_coat; }
                let fd0 = thr * kd0;
                let fdl0 = luminance(fd0);
                if (p_diff > 0.15 && fdl0 > 1e-4 && !non_finite(fd0)) {
                    ir_eligible = true;
                    ir_dist1 = hit.t;
                    ir_n1 = s.n;
                    ir_ng1 = s.ng;
                    ir_fdiff = fd0;
                    ir_fdiff_lum = fdl0;
                    if (!spec_lobe && !through) {
                        ir_c_self = 1.0;
                        let nol0 = dot(s.n, l);
                        if (nol0 > 1e-4 && dot(s.ng, l) > 1e-4 && any(wgt > vec3<f32>(0.0))) {
                            ir_w0 = PI / nol0;
                        }
                    }
                }
            }
        }
        if ((!through && pdf <= 0.0) || all(wgt <= vec3<f32>(0.0))) { break; }
        thr *= wgt;
        if (through && dot(l, s.ng) < 0.0) {
            behind_glass = true;
            if (!s.thin) { bent = !bent; }
        } else if (through) {
            // (A refracted direction the geometric normal keeps on this side: a specular vertex.)
            last_pdf = 0.0;
            specular_bounce = true;
            behind_glass = false;
            bent = false;
        } else {
            last_pdf = pdf;
            last_surface = vec4<f32>(s.p, 1.0);
            specular_bounce = false;
            behind_glass = false;
            bent = false;
        }
        // 只有实际抽到的离散透射事件才从独立额度扣除。保持真实顶点序号、
        // BSDF 权重和俄罗斯轮盘不变，避免对漫反射、粗糙透射和反射重复补偿。
        if (through && transmission_left > 0u) {
            transmission_left -= 1u;
            last += 1u;
        }
        straight = straight && through;
        cone_w = width;
        cone_a += 2.0 * s.roughness * s.roughness;
        mirror_path = (depth == 0u || mirror_path) && s.roughness < MIRROR_ROUGHNESS && (sampled_spec || sampled_trans);
        delta_path = delta_path && s.roughness < DELTA_ROUGHNESS && (sampled_spec || sampled_trans);
        if (fast_bounce_on() && depth == 0u && !spec_lobe && !through && !mirror_path) {
            let thr_m = max(thr.x, max(thr.y, thr.z));
            if (thr_m < 0.10) {
                let train_seq0 = select(pcg(P.size.z), ((P.size.z >> 4u) + (P.size.z & 15u)) * 3u, cache_adaptive());
                let train_pixel = gid.xy + P.film_window.xy;
                let on_train = cache_on() && P.cache.z >= 0.0 && (((train_pixel.x >> 3u) + 3u * (train_pixel.y >> 2u) + train_seq0) & CACHE_TRAIN_MASK) == 0u;
                if (!on_train) {
                    let q_b = max(thr_m * 10.0, 0.25);
                    if (rng1(rng_sub(rng_dim(D_RR), 0x31u)) > q_b) {
                        ir_w0 = 0.0;
                        break;
                    }
                    thr /= q_b;
                    ir_w0 /= q_b;
                }
            }
        }
        if (depth >= P.counts.w) {
            let q = min(max(thr.x, max(thr.y, thr.z)), 0.95);
            if (rng1(rng_dim(D_RR)) > q) {
                if (depth == 0u) { ir_w0 = 0.0; }
                break;
            }
            thr /= q;
            if (depth == 0u) { ir_w0 /= q; }
        }
        if (depth == 0u && ir_w0 > 0.0) { ir_thr_after0 = thr; }
        o = offset_origin(s.p, select(s.ng, -s.ng, dot(l, s.ng) < 0.0));
        d = l;
    }

    if (has_chain_room() && chain > 0u) {
        // Behind a mirror or glass chain, what the surface shown left for the passes after is as the pixel sees it: its
        // normal and its specular ray turned by a mirror chain, its albedo under the chain's weight. (Read again here:
        // nothing of the chain is kept through the loop but its length and its way.)
        let c = chain_load(pix, chain);
        albedo *= c.weight;
        if ((c.flags & CHAIN_GLASS) == 0u) {
            normal = c.xf * normal;
            refl_l = c.xf * refl_l;
        }
        if (P.motion.y > 0.5) {
            guide_diffuse *= c.weight;
            refl_e *= c.weight;
        }
    }
    // Integer tests: Metal's fast-math folds `x != x` away, so float NaN checks are unreliable.
    if (non_finite(radiance)) { radiance = vec3<f32>(0.0); }
    if (non_finite(albedo)) { albedo = vec3<f32>(0.0); }
    if (non_finite(normal)) { normal = vec3<f32>(0.0, 1.0, 0.0); }
    if (non_finite(vec3<f32>(first_t))) { first_t = 0.0; }
    if (LIVE) {
        if (non_finite(e0)) { e0 = vec3<f32>(0.0); }
        var spec = spec0;
        // With the reflection resolve, the sampled ray's specular share is left out of both signals: the resolve
        // estimates the whole specular integral from the neighbourhood's specular-lobe rays. Its diffuse share stays.
        let resolve = resolve_on() && split && !through0 && !glass0;
        let j_resolve = jspec_on() && split && !through0 && !glass0 && !coat0 && rough0 < 0.55;
        var dropped = vec3<f32>(0.0);
        if (split) {
            if (resolve || j_resolve) { dropped = (radiance - rad0) * k_spec; } else { spec += (radiance - rad0) * k_spec; }
        }
        if (non_finite(spec)) { spec = vec3<f32>(0.0); }
        if (non_finite(dropped)) { dropped = vec3<f32>(0.0); }
        if (non_finite(ir_withheld)) { ir_withheld = vec3<f32>(0.0); }
        spec = clamp(spec, vec3<f32>(0.0), max(radiance - e0, vec3<f32>(0.0)));
        let diff = max(radiance - e0 - spec - dropped - ir_withheld, vec3<f32>(0.0));
        if (ir_active) {
            let cs_at = ireuse_cand_slot(pix);
            if (ir_eligible) {
                res_store(cs_at + 2u, vec4<f32>(ir_dist1, dir_pack(ir_n1), select(ir_fdiff_lum, -ir_fdiff_lum, anim), ir_c_self));
                res_store(cs_at + 3u, vec4<f32>(ir_fdiff, dir_pack(ir_ng1)));
                if (ir_has_hit && ir_w0 > 0.0) {
                    res_store(cs_at, vec4<f32>(ir_x2, -(dir_pack(ir_n2) + 1.0)));
                    res_store(cs_at + 1u, vec4<f32>(ir_l2, ir_w0));
                } else {
                    res_store(cs_at, vec4<f32>(0.0));
                    res_store(cs_at + 1u, vec4<f32>(0.0));
                }
            } else {
                res_store(cs_at + 2u, vec4<f32>(0.0));
                res_store(ireuse_hist_slot((P.ltile2.w >> 1u) & 1u, pix) + 2u, vec4<f32>(0.0));
            }
        }
        if (P.motion.y > 0.5 && P.misc.w < 0.5 && resolve_bound()) {
            // The reconstruction consumes the noisy path itself. Its material guides reuse the idle ray slots.
            refl_store(pix * 2u, vec4<f32>(guide_diffuse, guide_glass.x));
            refl_store(pix * 2u + 1u, vec4<f32>(refl_e, guide_glass.y));
            if (j_resolve) {
                var li = vec3<f32>(0.0);
                if (refl_pdf > 0.0) {
                    li = select((radiance - rad0) / refl_w, vec3<f32>(0.0), refl_w < vec3<f32>(1e-6));
                } else {
                    li = dropped;
                }
                if (non_finite(li)) { li = vec3<f32>(0.0); }
                let ja = jspec_at(pix);
                res_store(ja, vec4<f32>(li, select(-1.0, min(refl_pdf, 1e6), refl_pdf > 0.0)));
                res_store(ja + 1u, vec4<f32>(first_t, dir_pack(normal), dir_pack(select(vec3<f32>(0.0, 0.0, 1.0), refl_l, refl_pdf > 0.0)), spec_t));
            }
        } else if (resolve_bound() && P.misc.w < 0.5) {
            // Radiance along the specular ray: what the path gathered after it, over the ray's weight.
            var li = vec3<f32>(0.0);
            if (resolve && refl_pdf > 0.0) {
                li = select((radiance - rad0) / refl_w, vec3<f32>(0.0), refl_w < vec3<f32>(1e-6));
            }
            if (non_finite(li)) { li = vec3<f32>(0.0); }
            // A sample that took the diffuse lobe leaves its specular share (dropped) for the resolve to return when no
            // specular-lobe ray around it can stand in (w = -1 marks it).
            if (resolve && !(refl_pdf > 0.0)) { li = dropped; }
            refl_store(pix * 2u, vec4<f32>(li, select(select(0.0, -1.0, resolve), min(refl_pdf, 1e6), resolve && refl_pdf > 0.0)));
            refl_store(pix * 2u + 1u, vec4<f32>(select(vec3<f32>(0.0), refl_e, resolve), bitcast<f32>(oct_enc(select(vec3<f32>(0.0, 0.0, 1.0), refl_l, refl_pdf > 0.0)))));
        }
        // misc.w = index of this sample within the frame: the first one also writes the g-buffer.
        if (P.misc.w < 0.5) {
            // normal.w: no medium before the hit (`media_composite` writes it where there is one).
            // albedo.w: 1.0 static, 1.25 stationary bent-glass refraction (clamped only during camera motion), 2.0 animated.
            let jit = 0.5;
            let bent_glass = (chain_flags & CHAIN_BENT_GLASS) != 0u;
            let anim_tag = select(select(1.0, 1.25, bent_glass), 2.0, anim);
            accum[pix] = Pixel(vec4<f32>(diff, first_t), vec4<f32>(albedo, anim_tag), vec4<f32>(normal, jit), vec4<f32>(e0, rough0), vec4<f32>(spec, spec_t));
        } else {
            var px = accum[pix];
            px.color = vec4<f32>(px.color.rgb + diff, px.color.w);
            px.emit = vec4<f32>(px.emit.rgb + e0, px.emit.w);
            px.spec = vec4<f32>(px.spec.rgb + spec, px.spec.w);
            accum[pix] = px;
        }
        return;
    }
    var px = accum[pix];
    px.color += vec4<f32>(radiance, 1.0);
    let lum = luminance(radiance);
    px.albedo += vec4<f32>(albedo, lum);
    px.normal += vec4<f32>(normal, lum * lum);
    // `render --signals` (P.motion.y, a live-only lane otherwise): what the camera ray saw directly and the specular
    // share at the camera hit, split as the live denoiser splits them (no reflection resolve), in the slots only live
    // renders use. The diffuse signal is the rest.
    if (P.motion.y > 0.5) {
        var sp = spec0;
        if (split) { sp += (radiance - rad0) * k_spec; }
        let em = select(e0, vec3<f32>(0.0), non_finite(e0));
        sp = select(clamp(sp, vec3<f32>(0.0), max(radiance - em, vec3<f32>(0.0))), vec3<f32>(0.0), non_finite(sp));
        px.emit += vec4<f32>(em, 0.0);
        px.spec += vec4<f32>(sp, 0.0);
    }
    accum[pix] = px;
}
