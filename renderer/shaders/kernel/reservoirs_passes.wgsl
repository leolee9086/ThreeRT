fn adaptive_direct_on() -> bool { return (P.procs.x & 1u) != 0u; }

fn local_target_ph_li(li: Light, p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, base_lum: f32, rough: f32, metal: f32, spec: f32, uv: vec2<f32>) -> f32 {
    if (all(li.color.rgb <= vec3<f32>(0.0))) { return 0.0; }
    let ls = local_light(li, p, uv);
    let lum = luminance(ls.c);
    if (lum <= 0.0) { return 0.0; }
    return lum * fast_bsdf_lum(n, ng, v, ls.l, base_lum, rough, metal, spec, li.x.y, false);
}

struct EmitTarget {
    v0: vec3<f32>,
    e1: vec3<f32>,
    e2: vec3<f32>,
    ln: vec3<f32>,
    le: f32,
    card: bool,
    ok: bool,
};

fn load_emit_target(idx: u32) -> EmitTarget {
    var z: EmitTarget;
    z.ok = false;
    if (idx >= P.counts.y) { return z; }
    let em = emitter_tri_at(idx);
    if ((em.flags & EMITTER_GONE) != 0u) { return z; }
    let cr = cross(em.e1, em.e2);
    let a2 = length(cr);
    if (!(a2 > 0.0)) { return z; }
    let a = emitter_attrs(em);
    let m = material_at(material_of(a, em.inst));
    let pw = obj_power(a);
    if (pw <= 0.0) { return z; }
    var le = luminance(m.emissive.rgb) * pw;
    if (le <= 0.0) {
        if (has(F_FUNC) && m.tex1.w > 0) { le = max(pw, 1e-3); } else { return z; }
    }
    z.v0 = em.v0;
    z.e1 = em.e1;
    z.e2 = em.e2;
    z.ln = cr / a2;
    z.le = le;
    z.card = emitter_is_card(em);
    z.ok = true;
    return z;
}

fn eval_emit_target(et: EmitTarget, p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, base_lum: f32, rough: f32, metal: f32, spec: f32, bb: vec2<f32>) -> f32 {
    if (!et.ok) { return 0.0; }
    let ox = offset_origin(p, ng);
    let lp = et.v0 + et.e1 * bb.x + et.e2 * bb.y;
    let dl = lp - ox;
    let d2 = max(dot(dl, dl), 1e-8);
    let l = dl * inverseSqrt(d2);
    var cos_l = dot(et.ln, -l);
    if (!et.card) { cos_l = abs(cos_l); }
    if (cos_l <= 0.0) { return 0.0; }
    return et.le * fast_bsdf_lum(n, ng, v, l, base_lum, rough, metal, spec, 1.0, false) * cos_l / d2;
}

// Pass 1 of native two-pass reservoir resampling (ray-query free): draws each traced pixel's canonical local-light and
// emitter RIS candidates once, reprojects into the previous frame's reservoir bank (`0` or `1`), merges via pairwise
// MIS weights when surface geometry agrees, and writes the current-frame intermediate reservoir bank (`2`) for `direct`.
@compute @workgroup_size(8, 8, 1)
fn direct_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (gid.x >= w || gid.y >= h || !surf_room() || !lreuse_on()) { return; }
    let pix = gid.y * w + gid.x;
    let curr_bank = (P.ltile2.w >> 1u) & 1u;
    let at = surf_load(pix);
    if (!at.lit) {
        res_store(lreuse_slot(2u, pix) + 2u, vec4<f32>(0.0));
        res_store(lreuse_slot(curr_bank, pix) + 2u, vec4<f32>(0.0));
        return;
    }
    let dv = direct_view(at, pix, gid.xy);
    let v = dv.xyz;
    let is_rough_glass = has(F_GLASS) && at.s.transmission > 0.0 && at.s.roughness > GLASS_DELTA && abs(at.s.ior - 1.0) > 1e-3;
    let cam_d = camera_ray(gid.xy, vec4<f32>(0.0)).d;
    let dist = max(distance(at.s.p, P.cam_pos.xyz), 1e-4);
    let cam_off = (at.s.p - P.cam_pos.xyz) - cam_d * dist;
    if (dv.w > 0.5 || is_rough_glass || dot(cam_off, cam_off) >= 0.0025) {
        res_store(lreuse_slot(2u, pix) + 2u, vec4<f32>(0.0));
        res_store(lreuse_slot(curr_bank, pix) + 2u, vec4<f32>(0.0));
        return;
    }
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w, 0u);
    cur_depth = 0u;
    mirror_path = false;
    rays_off = false;
    lt_list = at.list;
    lt_list_n = at.list_n;
    let s = at.s;
    let o = offset_origin(s.p, s.ng);
    let s_blum = max(luminance(s.base), 0.02);
    let rd_l = rng_dim(D_LOCAL);
    let rd_e = rng_dim(D_EMIT);
    let nd = P.counts2.x;
    let nl = P.counts.x - nd;
    let ns = P.counts2.w;
    let n_sh = P.counts.x - ns;
    let has_res_local = nl > RIS_EXACT && n_sh > RIS_EXACT;
    let has_emit = emitters_on();
    let adapt_dir = adaptive_direct_on();
    let live_lit = (P.ltile2.w & 8u) != 0u || s.anim;
    let t_cap = select(12.0, 6.0, live_lit);
    let cap = P.ltile2.w >> 7u;
    var has_prev = false;
    var mv_moving = false;
    var pp = vec3<f32>(0.0);
    var pn = vec3<f32>(0.0, 1.0, 0.0);
    var pv = vec3<f32>(0.0, 0.0, 1.0);
    var p_blum = 0.02;
    var p_rough = 1.0;
    var p_metal = 0.0;
    var p_spec = 0.5;
    var pv0 = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    var pv1 = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    var cp_l = 0.0;
    var cp_e = 0.0;
    if ((P.ltile2.w & 4u) != 0u && P.ltile2.x > 0u && P.ltile2.y > 0u) {
        var mv = vec3<f32>(0.0);
        if (motion_len() >= w * h) {
            let m = motion_load(pix);
            if (m.w > 0.5) {
                mv = m.xyz;
                mv_moving = true;
            }
        }
        var p_reproj = s.p;
        if (at.chain) {
            let ch = hit_load(chain_at(pix));
            if ((ch.chain & CHAIN_GLASS) == 0u || (ch.chain & CHAIN_BENT_GLASS) != 0u) {
                let cr0 = camera_ray(gid.xy, vec4<f32>(0.0));
                p_reproj = cr0.o + cr0.d * (first_vec_load(chain_at(pix) + 2u).w + ch.hit.t);
            }
        }
        let p_prev = p_reproj + mv;
        let d_cam = p_prev - P.lt_cam[0].xyz;
        let z_cam = dot(d_cam, P.lt_cam[1].xyz);
        if (z_cam > 1e-4) {
            let ndc = vec2<f32>(
                dot(d_cam, P.lt_cam[2].xyz) / (z_cam * P.lt_cam[0].w * P.lt_cam[1].w),
                dot(d_cam, P.lt_cam[3].xyz) / (z_cam * P.lt_cam[0].w)
            );
            let uv = film_history_uv(ndc);
            if (all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
                let fcoord = uv * vec2<f32>(P.ltile2.xy) - 0.5;
                let base_c = vec2<i32>(floor(fcoord));
                let frac_c = fcoord - vec2<f32>(base_c);
                let sx = select(0, 1, frac_c.x >= 0.5);
                let sy = select(0, 1, frac_c.y >= 0.5);
                let ref_dist = distance(p_prev, P.lt_cam[0].xyz);
                let prev_bank = 1u - curr_bank;
                for (var q = 0u; q < 4u; q++) {
                    let ox = select(1 - sx, sx, (q & 1u) == 0u);
                    let oy = select(1 - sy, sy, (q & 2u) == 0u);
                    let tc = base_c + vec2<i32>(ox, oy);
                    if (tc.x < 0 || tc.y < 0 || u32(tc.x) >= P.ltile2.x || u32(tc.y) >= P.ltile2.y) { continue; }
                    let p_pix = u32(tc.y) * P.ltile2.x + u32(tc.x);
                    if (p_pix >= cap) { continue; }
                    let p_slot = lreuse_slot(prev_bank, p_pix);
                    let pv2 = res_load(p_slot + 2u);
                    if (!(pv2.x > 0.0)) { continue; }
                    let cand_n = dir_unpack(pv2.y);
                    if (dot(cand_n, s.n) < 0.92) { continue; }
                    let prm = pair_unpack(pv2.z, 12u);
                    if (abs(prm.x - s.roughness) > 0.12) { continue; }
                    let pndc = film_ndc(vec2<f32>(tc), vec2<f32>(P.lt_cam[2].w, P.lt_cam[3].w), P.ltile2.xy);
                    let pdir = normalize(P.lt_cam[1].xyz + P.lt_cam[2].xyz * (pndc.x * P.lt_cam[0].w * P.lt_cam[1].w) + P.lt_cam[3].xyz * (pndc.y * P.lt_cam[0].w));
                    let cand_p = P.lt_cam[0].xyz + pdir * pv2.x;
                    if (abs(dot(s.n, cand_p - p_prev)) > 0.04 * ref_dist + 0.02 || abs(pv2.x - ref_dist) > 0.08 * ref_dist + 0.04) { continue; }
                    let pbs = pair_unpack(pv2.w, 12u);
                    has_prev = true;
                    pp = cand_p;
                    pn = cand_n;
                    pv = -pdir;
                    p_blum = max(pbs.x, 0.02);
                    p_rough = clamp(prm.x, 0.02, 1.0);
                    p_metal = clamp(prm.y, 0.0, 1.0);
                    p_spec = pbs.y;
                    pv0 = res_load(p_slot);
                    pv1 = res_load(p_slot + 1u);
                    cp_l = min(max(pv0.w, 0.0), t_cap);
                    cp_e = min(max(pv1.w, 0.0), t_cap);
                    break;
                }
            }
        }
    }
    // Prior-history-driven canonical candidate budget: depends solely on prior-frame reservoir confidence and surface
    // state (strictly unbiased RIS weights), keeping full candidate counts on disocclusions, moving instances, animated
    // materials, and sharp glossy lobes while scaling down redundant tree/list draws on converged static surfaces.
    let base_m_e = select(EMIT_RIS_M, u32(P.ltree.w), lt_on());
    var m_l = RIS_M;
    var m_e = base_m_e;
    if (adapt_dir && !mv_moving && !s.anim) {
        let warm_hi = min(5.0, t_cap - 1.0);
        if (has_prev && cp_l >= warm_hi) {
            m_l = select(2u, 1u, s.roughness >= 0.30);
        } else if (has_prev && cp_l >= 2.0) {
            m_l = 3u;
        }
        if (has_prev && cp_e >= warm_hi && pv1.x >= 0.0 && pv1.z > 0.0) {
            if (lt_on()) {
                if (s.roughness >= 0.45) {
                    m_e = 2u;
                } else if (s.roughness >= 0.18) {
                    m_e = 3u;
                } else {
                    m_e = max(base_m_e >> 1u, 4u);
                }
            } else {
                m_e = select(2u, 1u, s.roughness >= 0.35);
            }
        } else if (has_prev && cp_e >= 2.0) {
            m_e = select(max(base_m_e >> 1u, 3u), max(base_m_e >> 1u, 4u), lt_on());
        }
    }
    var lc = LocalCand(0u, vec2<f32>(0.0), 0.0, 0.0, LS(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0));
    if (has_res_local) {
        lc = draw_local_ris(s, v, s.p, false, ns, n_sh, m_l, true, false, rd_l);
    }
    var ec = EmitCand(0u, vec2<f32>(0.0), 0.0, 0.0, 0.0);
    if (has_emit) {
        var dummy_lb: Lobes;
        ec = draw_emitter_ris(o, s.n, m_e, s, dummy_lb, v, true, rd_e);
    }
    var c_mid_l = select(0.0, 1.0, has_res_local);
    var c_mid_e = select(0.0, 1.0, has_emit);
    if (has_prev) {
        if (has_res_local && cp_l > 0.0) {
            let lc_uv_pk = pair_pack(lc.uv.x, lc.uv.y, 12u);
            if (adapt_dir && lc.ph > 0.0 && lc.w > 0.0 && pv0.x >= 0.0 && pv0.z > 0.0 && u32(pv0.x) == lc.idx && pv0.y == lc_uv_pk) {
                let ph0_p = local_target_ph(pp, pn, pn, pv, p_blum, p_rough, p_metal, p_spec, lc.idx, lc.uv);
                let denom = cp_l * ph0_p + lc.ph;
                let m0 = lc.ph / denom;
                let mp = select(0.0, (cp_l * ph0_p) / denom, ph0_p > 0.0);
                lc.w = m0 * lc.w + mp * pv0.z;
            } else {
                var rw = 0.0;
                var r_idx = lc.idx;
                var r_uv = lc.uv;
                var r_ph = 0.0;
                if (lc.ph > 0.0 && lc.w > 0.0) {
                    let ph0_p = local_target_ph(pp, pn, pn, pv, p_blum, p_rough, p_metal, p_spec, lc.idx, lc.uv);
                    let m0 = lc.ph / (cp_l * ph0_p + lc.ph);
                    let w0 = m0 * lc.ph * lc.w;
                    rw += w0;
                    r_ph = lc.ph;
                }
                if (pv0.x >= 0.0 && pv0.z > 0.0) {
                    let j_idx = u32(pv0.x);
                    if (j_idx >= ns && j_idx < P.counts.x) {
                        let j_uv = pair_unpack(pv0.y, 12u);
                        let j_li = light_at(j_idx);
                        let ph_0 = local_target_ph_li(j_li, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, j_uv);
                        let ph_p = local_target_ph_li(j_li, pp, pn, pn, pv, p_blum, p_rough, p_metal, p_spec, j_uv);
                        if (ph_0 > 0.0 && ph_p > 0.0) {
                            let mp = (cp_l * ph_p) / (cp_l * ph_p + ph_0);
                            let wp = mp * ph_0 * pv0.z;
                            rw += wp;
                            if (rng1(rng_sub(rd_l, 0x3120u)) * rw < wp) {
                                r_idx = j_idx;
                                r_uv = j_uv;
                                r_ph = ph_0;
                            }
                        }
                    }
                }
                lc.idx = r_idx;
                lc.uv = r_uv;
                lc.ph = r_ph;
                lc.w = select(0.0, rw / r_ph, r_ph > 0.0);
            }
            c_mid_l = 1.0 + cp_l;
        }
        if (has_emit && cp_e > 0.0) {
            let ec_b_pk = pair_pack(ec.b.x, ec.b.y, 12u);
            if (adapt_dir && ec.ph > 0.0 && ec.w_area > 0.0 && pv1.x >= 0.0 && pv1.z > 0.0 && u32(pv1.x) == ec.idx && pv1.y == ec_b_pk) {
                let ph0_p = emit_target_ph(pp, pn, pn, pv, p_blum, p_rough, p_metal, p_spec, false, ec.idx, ec.b);
                let denom = cp_e * ph0_p + ec.ph;
                let m0 = ec.ph / denom;
                let mp = select(0.0, (cp_e * ph0_p) / denom, ph0_p > 0.0);
                ec.w_area = m0 * ec.w_area + mp * pv1.z;
            } else {
                var rw = 0.0;
                var r_idx = ec.idx;
                var r_b = ec.b;
                var r_ph = 0.0;
                if (ec.ph > 0.0 && ec.w_area > 0.0) {
                    let ph0_p = emit_target_ph(pp, pn, pn, pv, p_blum, p_rough, p_metal, p_spec, false, ec.idx, ec.b);
                    let m0 = ec.ph / (cp_e * ph0_p + ec.ph);
                    let w0 = m0 * ec.ph * ec.w_area;
                    rw += w0;
                    r_ph = ec.ph;
                }
                if (pv1.x >= 0.0 && pv1.z > 0.0) {
                    let j_idx = u32(pv1.x);
                    if (j_idx < P.counts.y) {
                        let j_b = pair_unpack(pv1.y, 12u);
                        let j_et = load_emit_target(j_idx);
                        if (j_et.ok) {
                            let ph_0 = eval_emit_target(j_et, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, j_b);
                            let ph_p = eval_emit_target(j_et, pp, pn, pn, pv, p_blum, p_rough, p_metal, p_spec, j_b);
                            if (ph_0 > 0.0 && ph_p > 0.0) {
                                let mp = (cp_e * ph_p) / (cp_e * ph_p + ph_0);
                                let wp = mp * ph_0 * pv1.z;
                                rw += wp;
                                if (rng1(rng_sub(rd_e, 0x3120u)) * rw < wp) {
                                    r_idx = j_idx;
                                    r_b = j_b;
                                    r_ph = ph_0;
                                }
                            }
                        }
                    }
                }
                ec.idx = r_idx;
                ec.b = r_b;
                ec.ph = r_ph;
                ec.w_area = select(0.0, rw / r_ph, r_ph > 0.0);
            }
            c_mid_e = 1.0 + cp_e;
        }
    }
    let mid = lreuse_slot(2u, pix);
    var mid_v0 = vec4<f32>(-1.0, 0.0, 0.0, c_mid_l);
    if (!non_finite(vec3<f32>(lc.w)) && lc.ph > 0.0 && lc.w > 0.0) {
        mid_v0 = vec4<f32>(f32(lc.idx), pair_pack(lc.uv.x, lc.uv.y, 12u), lc.w, c_mid_l);
    }
    var mid_v1 = vec4<f32>(-1.0, 0.0, 0.0, c_mid_e);
    if (!non_finite(vec3<f32>(ec.w_area)) && ec.ph > 0.0 && ec.w_area > 0.0) {
        mid_v1 = vec4<f32>(f32(ec.idx), pair_pack(ec.b.x, ec.b.y, 12u), ec.w_area, c_mid_e);
    }
    res_store(mid, mid_v0);
    res_store(mid + 1u, mid_v1);
    res_store(mid + 2u, vec4<f32>(
        dist,
        dir_pack(s.n),
        pair_pack(s.roughness, s.metallic, 12u),
        pair_pack(clamp(luminance(s.base), 0.0, 1.0), clamp(s.specular, 0.0, 1.0), 12u)
    ));
}

struct SpatialNb {
    ok: bool,
    p: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    mat: vec4<f32>,
    v0: vec4<f32>,
    v1: vec4<f32>,
    cl: f32,
    ce: f32,
};

fn load_spatial_nb(gid_xy: vec2<u32>, j: u32, rot: f32, radius: f32, nb_cap: f32, ref_dist: f32, s: Surface, rd_l: u32) -> SpatialNb {
    var z: SpatialNb;
    z.ok = false;
    let w = P.size.x;
    let h = P.size.y;
    let rk = radius * (0.45 + 0.55 * rng1(rng_sub(rd_l, 0x3301u + j)));
    let ak = rot + f32(j) * 2.3999632;
    let off = vec2<i32>(round(vec2<f32>(cos(ak), sin(ak)) * rk));
    let tc = vec2<i32>(gid_xy) + off;
    if (all(off == vec2<i32>(0)) || tc.x < 0 || tc.y < 0 || u32(tc.x) >= w || u32(tc.y) >= h) { return z; }
    if (P.film_window.w > 0u && any(vec2<u32>(tc) + P.film_window.xy >= P.film_window.zw)) { return z; }
    let nb_pix = u32(tc.y) * w + u32(tc.x);
    let nb_slot = lreuse_slot(2u, nb_pix);
    let nv2 = res_load(nb_slot + 2u);
    if (!(nv2.x > 0.0)) { return z; }
    let nn = dir_unpack(nv2.y);
    if (dot(nn, s.n) < 0.90) { return z; }
    let nrm = pair_unpack(nv2.z, 12u);
    if (abs(nrm.x - s.roughness) > 0.15) { return z; }
    let nndc = film_ndc(vec2<f32>(tc), P.jitter.xy, P.size.xy);
    let ndir = normalize(P.cam_fwd.xyz + P.cam_right.xyz * (nndc.x * P.cam_pos.w * P.cam_fwd.w) + P.cam_up.xyz * (nndc.y * P.cam_pos.w));
    let np = P.cam_pos.xyz + ndir * nv2.x;
    if (abs(dot(s.n, np - s.p)) > 0.05 * ref_dist + 0.02 || abs(nv2.x - ref_dist) > 0.10 * ref_dist + 0.03) { return z; }
    let nbs = pair_unpack(nv2.w, 12u);
    let nv0 = res_load(nb_slot);
    let nv1 = res_load(nb_slot + 1u);
    z.ok = true;
    z.p = np;
    z.n = nn;
    z.v = -ndir;
    z.mat = vec4<f32>(max(nbs.x, 0.02), clamp(nrm.x, 0.02, 1.0), clamp(nrm.y, 0.0, 1.0), nbs.y);
    z.v0 = nv0;
    z.v1 = nv1;
    z.cl = min(max(nv0.w, 0.0), nb_cap);
    z.ce = min(max(nv1.w, 0.0), nb_cap);
    return z;
}

// Pass 2 spatial reservoir merge & visibility resolve (`direct`): merges `pix`'s canonical temporal reservoir from bank
// `2` with up to two current-frame spatial neighbours on matching surfaces in bank `2` via generalized pairwise MIS
// weights, traces one shadow ray per winning local-light and emitter reservoir, and writes `curr_bank` (`0` or `1`).
fn direct_spatial_resolve(gid_xy: vec2<u32>, pix: u32, s: Surface, lb: Lobes, v: vec3<f32>, self_v2: vec4<f32>) -> vec3<f32> {
    let mid = lreuse_slot(2u, pix);
    let self_v0 = res_load(mid);
    let self_v1 = res_load(mid + 1u);
    let o = offset_origin(s.p, s.ng);
    let s_blum = max(luminance(s.base), 0.02);
    let rd_l = rng_dim(D_LOCAL);
    let rd_e = rng_dim(D_EMIT);
    let nd = P.counts2.x;
    let nl = P.counts.x - nd;
    let ns = P.counts2.w;
    let n_sh = P.counts.x - ns;
    let has_res_local = nl > RIS_EXACT && n_sh > RIS_EXACT;
    let has_emit = emitters_on();
    var ne = s.n;
    if (two_sided(lb)) { ne = vec3<f32>(0.0); }
    mis_x = o;
    mis_n = ne;
    let c0_l = max(self_v0.w, 0.0);
    let c0_e = max(self_v1.w, 0.0);
    var pick_l = 0u;
    var pick_uv = vec2<f32>(0.0);
    var w_local = 0.0;
    var ph0_l = 0.0;
    var self_li: Light;
    var has_self_li = false;
    if (has_res_local && self_v0.x >= 0.0 && self_v0.z > 0.0) {
        pick_l = u32(self_v0.x);
        if (pick_l >= ns && pick_l < P.counts.x) {
            pick_uv = pair_unpack(self_v0.y, 12u);
            w_local = self_v0.z;
            self_li = light_at(pick_l);
            has_self_li = true;
            ph0_l = local_target_ph_li(self_li, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, pick_uv);
            if (!(ph0_l > 0.0)) { w_local = 0.0; }
        }
    }
    var pick_e = 0u;
    var pick_b = vec2<f32>(0.0);
    var w_emit = 0.0;
    var ph0_e = 0.0;
    var self_et: EmitTarget;
    self_et.ok = false;
    if (has_emit && self_v1.x >= 0.0 && self_v1.z > 0.0) {
        pick_e = u32(self_v1.x);
        pick_b = pair_unpack(self_v1.y, 12u);
        w_emit = self_v1.z;
        self_et = load_emit_target(pick_e);
        ph0_e = eval_emit_target(self_et, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, pick_b);
        if (!(ph0_e > 0.0)) { w_emit = 0.0; }
    }
    let ref_dist = self_v2.x;
    let adapt_dir = adaptive_direct_on();
    let live_lit = (P.ltile2.w & 8u) != 0u || s.anim;
    let t_cap = select(12.0, 6.0, live_lit);
    let disocc = adapt_dir && ((!has_res_local || c0_l <= 1.5) && (!has_emit || c0_e <= 1.5));
    let nb_cap = select(select(3.0, 4.0, disocc), select(2.0, 3.0, disocc), live_lit);
    let radius = select(5.0, 2.0, s.roughness < 0.15);
    let rot = rng1(rng_sub(rd_l, 0x3300u)) * (2.0 * PI);
    let warm_s = min(6.0, t_cap);
    let warm_1tap = adapt_dir && !s.anim && s.roughness >= 0.30
        && (!has_res_local || c0_l >= warm_s)
        && (!has_emit || (c0_e >= warm_s && w_emit > 0.0));
    let nb0 = load_spatial_nb(gid_xy, 0u, rot, radius, nb_cap, ref_dist, s, rd_l);
    var nb1: SpatialNb;
    nb1.ok = false;
    if (!warm_1tap) {
        nb1 = load_spatial_nb(gid_xy, 1u, rot, radius, nb_cap, ref_dist, s, rd_l);
    }
    var c_sum_l = c0_l;
    if (has_res_local && c0_l > 0.0) {
        let ok0 = nb0.ok && nb0.cl > 0.0;
        let ok1 = nb1.ok && nb1.cl > 0.0;
        let k_nb = select(0u, 1u, ok0) + select(0u, 1u, ok1);
        c_sum_l += select(0.0, nb0.cl, ok0) + select(0.0, nb1.cl, ok1);
        if (k_nb > 0u) {
            var rw = 0.0;
            var r_idx = pick_l;
            var r_uv = pick_uv;
            var r_ph = 0.0;
            var m0_sum = 0.0;
            for (var j = 0u; j < 2u; j++) {
                var nb = nb1;
                if (j == 0u) { nb = nb0; }
                if (!nb.ok || !(nb.cl > 0.0)) { continue; }
                let cj = nb.cl;
                let nm = nb.mat;
                var ph0_j_saved = 0.0;
                if (has_self_li && ph0_l > 0.0 && w_local > 0.0) {
                    ph0_j_saved = local_target_ph_li(self_li, nb.p, nb.n, nb.n, nb.v, nm.x, nm.y, nm.z, nm.w, pick_uv);
                    m0_sum += (c0_l * ph0_l) / (f32(k_nb) * cj * ph0_j_saved + c0_l * ph0_l);
                }
                let nv0 = nb.v0;
                if (nv0.x >= 0.0 && nv0.z > 0.0) {
                    let j_idx = u32(nv0.x);
                    if (j_idx >= ns && j_idx < P.counts.x) {
                        let j_uv = pair_unpack(nv0.y, 12u);
                        var ph_0 = 0.0;
                        var ph_j = 0.0;
                        if (adapt_dir && has_self_li && j_idx == pick_l) {
                            if (nv0.y == self_v0.y && ph0_l > 0.0 && w_local > 0.0) {
                                ph_0 = ph0_l;
                                ph_j = ph0_j_saved;
                            } else {
                                ph_0 = local_target_ph_li(self_li, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, j_uv);
                                ph_j = local_target_ph_li(self_li, nb.p, nb.n, nb.n, nb.v, nm.x, nm.y, nm.z, nm.w, j_uv);
                            }
                        } else {
                            let j_li = light_at(j_idx);
                            ph_0 = local_target_ph_li(j_li, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, j_uv);
                            ph_j = local_target_ph_li(j_li, nb.p, nb.n, nb.n, nb.v, nm.x, nm.y, nm.z, nm.w, j_uv);
                        }
                        if (ph_0 > 0.0 && ph_j > 0.0) {
                            let mj = (cj * ph_j) / (f32(k_nb) * cj * ph_j + c0_l * ph_0);
                            let wj = mj * ph_0 * nv0.z;
                            rw += wj;
                            if (rng1(rng_sub(rd_l, 0x3310u + j)) * rw < wj) {
                                r_idx = j_idx;
                                r_uv = j_uv;
                                r_ph = ph_0;
                            }
                        }
                    }
                }
            }
            if (ph0_l > 0.0 && w_local > 0.0) {
                let w0 = (m0_sum / f32(k_nb)) * ph0_l * w_local;
                rw += w0;
                if (rng1(rng_sub(rd_l, 0x3320u)) * rw < w0) {
                    r_idx = pick_l;
                    r_uv = pick_uv;
                    r_ph = ph0_l;
                }
            }
            if (r_idx != pick_l) { has_self_li = false; }
            pick_l = r_idx;
            pick_uv = r_uv;
            ph0_l = r_ph;
            w_local = select(0.0, rw / r_ph, r_ph > 0.0);
        }
    }
    var c_sum_e = c0_e;
    if (has_emit && c0_e > 0.0) {
        let ok0 = nb0.ok && nb0.ce > 0.0;
        let ok1 = nb1.ok && nb1.ce > 0.0;
        let k_nb = select(0u, 1u, ok0) + select(0u, 1u, ok1);
        c_sum_e += select(0.0, nb0.ce, ok0) + select(0.0, nb1.ce, ok1);
        if (k_nb > 0u) {
            var rw = 0.0;
            var r_idx = pick_e;
            var r_b = pick_b;
            var r_ph = 0.0;
            var m0_sum = 0.0;
            for (var j = 0u; j < 2u; j++) {
                var nb = nb1;
                if (j == 0u) { nb = nb0; }
                if (!nb.ok || !(nb.ce > 0.0)) { continue; }
                let cj = nb.ce;
                let nm = nb.mat;
                var ph0_j_saved = 0.0;
                if (ph0_e > 0.0 && w_emit > 0.0 && self_et.ok) {
                    ph0_j_saved = eval_emit_target(self_et, nb.p, nb.n, nb.n, nb.v, nm.x, nm.y, nm.z, nm.w, pick_b);
                    m0_sum += (c0_e * ph0_e) / (f32(k_nb) * cj * ph0_j_saved + c0_e * ph0_e);
                }
                let nv1 = nb.v1;
                if (nv1.x >= 0.0 && nv1.z > 0.0) {
                    let j_idx = u32(nv1.x);
                    if (j_idx < P.counts.y) {
                        let j_b = pair_unpack(nv1.y, 12u);
                        var ph_0 = 0.0;
                        var ph_j = 0.0;
                        if (adapt_dir && j_idx == pick_e && self_et.ok) {
                            if (nv1.y == self_v1.y && ph0_e > 0.0 && w_emit > 0.0) {
                                ph_0 = ph0_e;
                                ph_j = ph0_j_saved;
                            } else {
                                ph_0 = eval_emit_target(self_et, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, j_b);
                                ph_j = eval_emit_target(self_et, nb.p, nb.n, nb.n, nb.v, nm.x, nm.y, nm.z, nm.w, j_b);
                            }
                        } else {
                            let j_et = load_emit_target(j_idx);
                            if (j_et.ok) {
                                ph_0 = eval_emit_target(j_et, s.p, s.n, s.ng, v, s_blum, s.roughness, s.metallic, s.specular, j_b);
                                ph_j = eval_emit_target(j_et, nb.p, nb.n, nb.n, nb.v, nm.x, nm.y, nm.z, nm.w, j_b);
                            }
                        }
                        if (ph_0 > 0.0 && ph_j > 0.0) {
                            let mj = (cj * ph_j) / (f32(k_nb) * cj * ph_j + c0_e * ph_0);
                            let wj = mj * ph_0 * nv1.z;
                            rw += wj;
                            if (rng1(rng_sub(rd_e, 0x3310u + j)) * rw < wj) {
                                r_idx = j_idx;
                                r_b = j_b;
                                r_ph = ph_0;
                            }
                        }
                    }
                }
            }
            if (ph0_e > 0.0 && w_emit > 0.0) {
                let w0 = (m0_sum / f32(k_nb)) * ph0_e * w_emit;
                rw += w0;
                if (rng1(rng_sub(rd_e, 0x3320u)) * rw < w0) {
                    r_idx = pick_e;
                    r_b = pick_b;
                    r_ph = ph0_e;
                }
            }
            pick_e = r_idx;
            pick_b = r_b;
            ph0_e = r_ph;
            w_emit = select(0.0, rw / r_ph, r_ph > 0.0);
        }
    }
    let c_out_l = min(c_sum_l, LREUSE_M_MAX);
    let c_out_e = min(c_sum_e, LREUSE_M_MAX);
    var sum = vec3<f32>(0.0);
    var out_v0 = vec4<f32>(-1.0, 0.0, 0.0, c_out_l);
    if (has_res_local && !non_finite(vec3<f32>(w_local)) && ph0_l > 0.0 && w_local > 0.0) {
        var li_fin = self_li;
        if (!has_self_li) { li_fin = light_at(pick_l); }
        let ls = local_light(li_fin, s.p, pick_uv);
        let sh = shade_local_sample(s, lb, v, o, false, vec3<f32>(0.0), pick_l, ls, w_local, rd_l);
        sum += sh.rgb;
        if (sh.ok) {
            out_v0 = vec4<f32>(f32(pick_l), pair_pack(pick_uv.x, pick_uv.y, 12u), w_local, c_out_l);
        }
    }
    var out_v1 = vec4<f32>(-1.0, 0.0, 0.0, c_out_e);
    if (has_emit && !non_finite(vec3<f32>(w_emit)) && ph0_e > 0.0 && w_emit > 0.0 && pick_e < P.counts.y) {
        let em = emitter_tri_at(pick_e);
        let cr = cross(em.e1, em.e2);
        let a2_sel = length(cr);
        if (a2_sel > 0.0) {
            let lp = em.v0 + em.e1 * pick_b.x + em.e2 * pick_b.y;
            let ln = cr / a2_sel;
            let dl = lp - o;
            let d2 = dot(dl, dl);
            let dist = sqrt(d2);
            let l = dl / dist;
            var cos_l = dot(ln, -l);
            if (!emitter_is_card(em)) { cos_l = abs(cos_l); }
            if (cos_l > 0.0) {
                var pre_ok = true;
                var pick_pdf = 0.0;
                var le = vec3<f32>(0.0);
                if (!adapt_dir) {
                    pick_pdf = emitter_pmf(pick_e, em, o, ne) / (0.5 * a2_sel);
                    pre_ok = pick_pdf > 0.0;
                    if (pre_ok) { le = emitter_radiance(em, pick_b.x, pick_b.y, l); }
                }
                if (pre_ok) {
                    let f = eval_bsdf(s, lb, v, l);
                    if (any(f > vec3<f32>(0.0))) {
                        let frac = split_frac;
                        let vis = emitter_tr(light_origin(s, o, l), l, dist * 0.999, rng_dim(D_EMIT_VIS));
                        if (vis > 0.0) {
                            if (adapt_dir) {
                                pick_pdf = emitter_pmf(pick_e, em, o, ne) / (0.5 * a2_sel);
                            }
                            if (pick_pdf > 0.0) {
                                if (adapt_dir) {
                                    le = emitter_radiance(em, pick_b.x, pick_b.y, l);
                                }
                                let pdf_w = pick_pdf * d2 / cos_l;
                                let wgt = light_mis(pdf_w, s, lb, v, l) * tr1(vis);
                                let r = le * f * wgt * (w_emit * cos_l / d2);
                                sum += r;
                                dl_spec += r * frac;
                                out_v1 = vec4<f32>(f32(pick_e), pair_pack(pick_b.x, pick_b.y, 12u), w_emit, c_out_e);
                            }
                        }
                    }
                }
            }
        }
    }
    let curr_slot = lreuse_slot((P.ltile2.w >> 1u) & 1u, pix);
    res_store(curr_slot, out_v0);
    res_store(curr_slot + 1u, out_v1);
    res_store(curr_slot + 2u, self_v2);
    return sum;
}

fn ireuse_cam_dir(tc: vec2<i32>, jx: f32, jy: f32, sz: vec2<u32>, tan_fov: f32, aspect: f32, fwd: vec3<f32>, right: vec3<f32>, up: vec3<f32>) -> vec3<f32> {
    let ndc = film_ndc(vec2<f32>(tc), vec2<f32>(jx,jy), sz);
    return normalize(fwd + right * (ndc.x * tan_fov * aspect) + up * (ndc.y * tan_fov));
}

fn ireuse_unpack_n2(packed: f32) -> vec4<f32> {
    if (packed < 0.0) {
        return vec4<f32>(dir_unpack(-packed - 1.0), 1.0);
    }
    return vec4<f32>(dir_unpack(packed), 0.0);
}

fn ireuse_target_ph(x1: vec3<f32>, n1: vec3<f32>, ng1: vec3<f32>, fdiff_lum: f32, x2: vec3<f32>, n2: vec3<f32>, l2_lum: f32) -> f32 {
    if (!(fdiff_lum > 0.0) || !(l2_lum > 0.0)) { return 0.0; }
    let d = x2 - x1;
    let d2 = dot(d, d);
    if (!(d2 > 1e-8)) { return 0.0; }
    let w = d * inverseSqrt(d2);
    let cos1 = dot(n1, w);
    if (cos1 <= 1e-4 || dot(ng1, w) <= 1e-4 || dot(n2, -w) <= 1e-4) { return 0.0; }
    return (fdiff_lum * (1.0 / PI)) * l2_lum * cos1;
}

fn ireuse_shift_jacobian(x1_src: vec3<f32>, x1_dst: vec3<f32>, x2: vec3<f32>, n2: vec3<f32>, min_sep_scale: f32) -> f32 {
    let sep2 = dot(x1_dst - x1_src, x1_dst - x1_src);
    let d_src = x2 - x1_src;
    let d_dst = x2 - x1_dst;
    let r2_src = dot(d_src, d_src);
    let r2_dst = dot(d_dst, d_dst);
    let min_r2 = max(1e-8, min_sep_scale * min_sep_scale * sep2);
    if (min(r2_src, r2_dst) < min_r2) { return 0.0; }
    let cos2_src = dot(n2, -d_src * inverseSqrt(r2_src));
    let cos2_dst = dot(n2, -d_dst * inverseSqrt(r2_dst));
    if (cos2_src <= 1e-4 || cos2_dst <= 1e-4) { return 0.0; }
    let j = (cos2_dst * r2_src) / max(cos2_src * r2_dst, 1e-12);
    if (j < (1.0 / IREUSE_J_MAX) || j > IREUSE_J_MAX) { return 0.0; }
    return j;
}

// Pass 1 of first-bounce diffuse indirect reservoir resampling (ray-query free): reprojects each eligible primary
// pixel into the previous frame's indirect reservoir bank (`0` or `1`), merges via solid-angle Jacobian pairwise MIS,
// and updates the current-frame intermediate candidate slot (`ireuse_cand_slot`) for `indirect_spatial`.
@compute @workgroup_size(8, 8, 1)
fn indirect_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (gid.x >= w || gid.y >= h || !ireuse_on()) { return; }
    let pix = gid.y * w + gid.x;
    let curr_bank = (P.ltile2.w >> 1u) & 1u;
    let cs = ireuse_cand_slot(pix);
    let cv2 = res_load(cs + 2u);
    if (!(cv2.x > 0.0)) {
        res_store(ireuse_hist_slot(curr_bank, pix) + 2u, vec4<f32>(0.0));
        return;
    }
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w, 0u);
    cur_depth = 0u;
    let rd = rng_dim(D_BSDF);
    let dist1 = cv2.x;
    let n1 = dir_unpack(cv2.y);
    let anim_surf = cv2.z < 0.0;
    let fdiff_lum = abs(cv2.z);
    let cv3 = res_load(cs + 3u);
    let ng1 = dir_unpack(cv3.w);
    let cam_d = ireuse_cam_dir(vec2<i32>(gid.xy), P.jitter.x, P.jitter.y, vec2<u32>(w, h), P.cam_pos.w, P.cam_fwd.w, P.cam_fwd.xyz, P.cam_right.xyz, P.cam_up.xyz);
    let x1 = P.cam_pos.xyz + cam_d * dist1;

    let cv0 = res_load(cs);
    let cv1 = res_load(cs + 1u);
    var pick_x2 = cv0.xyz;
    let un2 = ireuse_unpack_n2(cv0.w);
    var pick_n2 = un2.xyz;
    var pick_own = un2.w > 0.5;
    var pick_l2 = cv1.rgb;
    var w_cur = max(cv1.w, 0.0);
    var c_self = max(cv2.w, 0.0);
    var ph_cur = 0.0;
    if (w_cur > 0.0 && c_self > 0.0) {
        ph_cur = ireuse_target_ph(x1, n1, ng1, fdiff_lum, pick_x2, pick_n2, luminance(pick_l2));
        if (!(ph_cur > 0.0)) {
            w_cur = 0.0;
            pick_own = false;
        }
    } else {
        w_cur = 0.0;
        pick_own = false;
    }
    var c_mid = c_self;
    let adapt_ind = adaptive_indirect_on();
    let cap = P.ltile2.w >> 7u;
    // size.z = frame * 16 + sample. The low four bits never advance at 1 spp.
    // M limits confidence, not lifetime. Stagger independent proposals across pixels
    // to break recursive temporal chains without a simultaneous history reset.
    let frame_index = P.size.z >> 4u;
    // 生产像素的时间序列不能随工作块的局部行跨度变化。
    let global_xy = gid.xy + P.film_window.xy;
    let logical_pix = select(pix, global_xy.y * P.film_window.z + global_xy.x, P.film_window.w > 0u);
    let phase = (logical_pix ^ (logical_pix >> 7u) ^ (logical_pix >> 13u)) + frame_index;
    let refresh = (phase & 15u) == 0u;
    if (!refresh && (P.ltile2.w & 64u) != 0u && P.ltile2.x > 0u && P.ltile2.y > 0u) {
        var mv = vec3<f32>(0.0);
        var mv_moving = false;
        if ((!adapt_ind || P.motion.x > 0.5) && motion_len() >= w * h) {
            let m = motion_load(pix);
            if (m.w > 0.5) {
                mv = m.xyz;
                mv_moving = dot(mv, mv) > 1e-8;
            }
        }
        let live_lit = (P.ltile2.w & 8u) != 0u || anim_surf;
        let t_cap = select(8.0, 3.0, live_lit);
        let prev_bank = 1u - curr_bank;
        let same_cam = adapt_ind && !mv_moving && P.ltile2.x == w && P.ltile2.y == h
            && abs(P.jitter.x - 0.5) < 1e-4 && abs(P.jitter.y - 0.5) < 1e-4
            && abs(P.lt_cam[2].w - 0.5) < 1e-4 && abs(P.lt_cam[3].w - 0.5) < 1e-4
            && dot(P.cam_pos.xyz - P.lt_cam[0].xyz, P.cam_pos.xyz - P.lt_cam[0].xyz) < 1e-8
            && dot(P.cam_fwd.xyz - P.lt_cam[1].xyz, P.cam_fwd.xyz - P.lt_cam[1].xyz) < 1e-8
            && abs(P.cam_pos.w - P.lt_cam[0].w) < 1e-6;
        if (same_cam && pix < cap) {
            let p_slot = ireuse_hist_slot(prev_bank, pix);
            let pv2 = res_load(p_slot + 2u);
            if (pv2.x > 0.0 && abs(pv2.x - dist1) <= 0.04 * dist1 + 0.02) {
                let pn = dir_unpack(pv2.y);
                if (dot(pn, n1) >= 0.92 && abs(pv2.z - fdiff_lum) <= 0.25 * max(pv2.z, fdiff_lum) + 0.05) {
                    let cp = min(max(pv2.w, 0.0), t_cap);
                    if (cp > 0.0) {
                        let pv0 = res_load(p_slot);
                        let pv1 = res_load(p_slot + 1u);
                        let exact_same = abs(pv2.x - dist1) < 1e-3 * max(dist1, 0.1) && dot(pn, n1) > 0.999;
                        let pp = P.cam_pos.xyz + cam_d * pv2.x;
                        let lum_ratio = pv2.z / max(fdiff_lum, 1e-8);
                        var rw = 0.0;
                        var r_x2 = pick_x2;
                        var r_n2 = pick_n2;
                        var r_l2 = pick_l2;
                        var r_ph = 0.0;
                        var r_own = false;
                        if (c_self > 0.0 && ph_cur > 0.0 && w_cur > 0.0) {
                            var ph_c_p = 0.0;
                            if (exact_same) {
                                ph_c_p = ph_cur * lum_ratio;
                            } else {
                                let j_c_to_p = ireuse_shift_jacobian(x1, pp, pick_x2, pick_n2, 1.5);
                                if (j_c_to_p > 0.0) {
                                    ph_c_p = ireuse_target_ph(pp, pn, pn, pv2.z, pick_x2, pick_n2, luminance(pick_l2)) * j_c_to_p;
                                }
                            }
                            let m0 = (c_self * ph_cur) / (cp * ph_c_p + c_self * ph_cur);
                            rw += m0 * ph_cur * w_cur;
                            r_ph = ph_cur;
                            r_own = pick_own;
                        }
                        if (pv1.w > 0.0) {
                            let px2 = pv0.xyz;
                            let pn2 = dir_unpack(pv0.w);
                            let pl2 = pv1.rgb;
                            let pl2_lum = luminance(pl2);
                            var j_p_to_c = 1.0;
                            if (!exact_same) {
                                j_p_to_c = ireuse_shift_jacobian(pp, x1, px2, pn2, 1.5);
                            }
                            if (j_p_to_c > 0.0) {
                                let ph_c = ireuse_target_ph(x1, n1, ng1, fdiff_lum, px2, pn2, pl2_lum);
                                let ph_p = select(ireuse_target_ph(pp, pn, pn, pv2.z, px2, pn2, pl2_lum), ph_c * lum_ratio, exact_same);
                                if (ph_c > 0.0 && ph_p > 0.0) {
                                    let mp = (cp * ph_p) / (cp * ph_p + c_self * ph_c * j_p_to_c);
                                    let wp = mp * ph_c * (pv1.w * j_p_to_c);
                                    rw += wp;
                                    if (rng1(rng_sub(rd, 0x4401u)) * rw < wp) {
                                        r_x2 = px2;
                                        r_n2 = pn2;
                                        r_l2 = pl2;
                                        r_ph = ph_c;
                                        let periodic_recheck = (phase & 3u) == 0u;
                                        r_own = (exact_same || dot(pp - x1, pp - x1) < 1e-4) && (!live_lit || (!anim_surf && !periodic_recheck));
                                    }
                                }
                            }
                        }
                        pick_x2 = r_x2;
                        pick_n2 = r_n2;
                        pick_l2 = r_l2;
                        ph_cur = r_ph;
                        pick_own = r_own;
                        w_cur = select(0.0, rw / r_ph, r_ph > 0.0);
                        c_mid += cp;
                    }
                }
            }
        } else {
            let p_prev = x1 + mv;
            let d_cam = p_prev - P.lt_cam[0].xyz;
            let z_cam = dot(d_cam, P.lt_cam[1].xyz);
            if (z_cam > 1e-4) {
                let ndc = vec2<f32>(
                    dot(d_cam, P.lt_cam[2].xyz) / (z_cam * P.lt_cam[0].w * P.lt_cam[1].w),
                    dot(d_cam, P.lt_cam[3].xyz) / (z_cam * P.lt_cam[0].w)
                );
                let uv = film_history_uv(ndc);
                if (all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
                    let fcoord = uv * vec2<f32>(P.ltile2.xy) - 0.5;
                    let base_c = vec2<i32>(floor(fcoord));
                    let frac_c = fcoord - vec2<f32>(base_c);
                    let sx = select(0, 1, frac_c.x >= 0.5);
                    let sy = select(0, 1, frac_c.y >= 0.5);
                    let ref_dist = distance(p_prev, P.lt_cam[0].xyz);
                    for (var q = 0u; q < 4u; q++) {
                        let ox = select(1 - sx, sx, (q & 1u) == 0u);
                        let oy = select(1 - sy, sy, (q & 2u) == 0u);
                        let tc = base_c + vec2<i32>(ox, oy);
                        if (tc.x < 0 || tc.y < 0 || u32(tc.x) >= P.ltile2.x || u32(tc.y) >= P.ltile2.y) { continue; }
                        let p_pix = u32(tc.y) * P.ltile2.x + u32(tc.x);
                        if (p_pix >= cap) { continue; }
                        let p_slot = ireuse_hist_slot(prev_bank, p_pix);
                        let pv2 = res_load(p_slot + 2u);
                        if (!(pv2.x > 0.0)) { continue; }
                        let pn = dir_unpack(pv2.y);
                        if (dot(pn, n1) < 0.92) { continue; }
                        if (abs(pv2.z - fdiff_lum) > 0.25 * max(pv2.z, fdiff_lum) + 0.05) { continue; }
                        // 复用的是上帧实际命中点，不能把抖动射线的距离套在像素中心射线上。
                        // 微小偏差也会在近距离多次重连的立体角雅可比中累乘。
                        let pdir = ireuse_cam_dir(tc, P.lt_cam[2].w, P.lt_cam[3].w, P.ltile2.xy, P.lt_cam[0].w, P.lt_cam[1].w, P.lt_cam[1].xyz, P.lt_cam[2].xyz, P.lt_cam[3].xyz);
                        let pp = P.lt_cam[0].xyz + pdir * pv2.x;
                        if (abs(dot(n1, pp - p_prev)) > 0.04 * ref_dist + 0.02 || abs(pv2.x - ref_dist) > 0.08 * ref_dist + 0.04) { continue; }
                        let cp = min(max(pv2.w, 0.0), t_cap);
                        if (!(cp > 0.0)) { break; }
                        let pv0 = res_load(p_slot);
                        let pv1 = res_load(p_slot + 1u);
                        var rw = 0.0;
                        var r_x2 = pick_x2;
                        var r_n2 = pick_n2;
                        var r_l2 = pick_l2;
                        var r_ph = 0.0;
                        var r_own = false;
                        if (c_self > 0.0 && ph_cur > 0.0 && w_cur > 0.0) {
                            var ph_c_p = 0.0;
                            let j_c_to_p = ireuse_shift_jacobian(x1, pp, pick_x2, pick_n2, 1.5);
                            if (j_c_to_p > 0.0) {
                                ph_c_p = ireuse_target_ph(pp, pn, pn, pv2.z, pick_x2, pick_n2, luminance(pick_l2)) * j_c_to_p;
                            }
                            let m0 = (c_self * ph_cur) / (cp * ph_c_p + c_self * ph_cur);
                            let w0 = m0 * ph_cur * w_cur;
                            rw += w0;
                            r_ph = ph_cur;
                            r_own = pick_own;
                        }
                        if (pv1.w > 0.0) {
                            let px2 = pv0.xyz;
                            let pn2 = dir_unpack(pv0.w);
                            let pl2 = pv1.rgb;
                            let pl2_lum = luminance(pl2);
                            let j_p_to_c = ireuse_shift_jacobian(pp, x1, px2, pn2, 1.5);
                            if (j_p_to_c > 0.0) {
                                let ph_c = ireuse_target_ph(x1, n1, ng1, fdiff_lum, px2, pn2, pl2_lum);
                                let ph_p = ireuse_target_ph(pp, pn, pn, pv2.z, px2, pn2, pl2_lum);
                                if (ph_c > 0.0 && ph_p > 0.0) {
                                    let mp = (cp * ph_p) / (cp * ph_p + c_self * ph_c * j_p_to_c);
                                    let wp = mp * ph_c * (pv1.w * j_p_to_c);
                                    rw += wp;
                                    if (rng1(rng_sub(rd, 0x4401u)) * rw < wp) {
                                        r_x2 = px2;
                                        r_n2 = pn2;
                                        r_l2 = pl2;
                                        r_ph = ph_c;
                                        let same_x1 = dot(pp - x1, pp - x1) < 1e-4;
                                        // 相机视锥覆盖的是整个画幅。瓦片尺寸不能决定是否跳过重连可见性复检。
                                        let film_h = select(h, P.film_window.w, P.film_window.w > 0u);
                                        let px_fp = 2.0 * dist1 * P.cam_pos.w / f32(max(film_h, 1u));
                                        let shift2 = dot(pp - x1, pp - x1);
                                        let coh_static = shift2 < 1.25 * px_fp * px_fp
                                            && dot(pn, n1) > 0.98
                                            && abs(dot(n1, pp - x1)) < 0.25 * px_fp + 1e-3
                                            && dot(px2 - x1, px2 - x1) > 64.0 * shift2;
                                        let periodic_recheck = (phase & 3u) == 0u;
                                        r_own = select(
                                            same_x1 && !live_lit,
                                            (same_x1 && !live_lit) || ((same_x1 || coh_static) && !mv_moving && !anim_surf && (!live_lit || !periodic_recheck)),
                                            adapt_ind
                                        );
                                    }
                                }
                            }
                        }
                        pick_x2 = r_x2;
                        pick_n2 = r_n2;
                        pick_l2 = r_l2;
                        ph_cur = r_ph;
                        pick_own = r_own;
                        w_cur = select(0.0, rw / r_ph, r_ph > 0.0);
                        c_mid += cp;
                        break;
                    }
                }
            }
        }
    }
    let c_hist = min(c_mid, IREUSE_M_MAX);
    let packed_n2 = select(dir_pack(pick_n2), -(dir_pack(pick_n2) + 1.0), pick_own && w_cur > 0.0);
    res_store(cs, vec4<f32>(pick_x2, packed_n2));
    res_store(cs + 1u, vec4<f32>(pick_l2, w_cur));
    res_store(cs + 2u, vec4<f32>(dist1, cv2.y, select(fdiff_lum, -fdiff_lum, anim_surf), c_hist));
    // Store the temporally-merged (spatially independent!) reservoir into `curr_bank` so spatial reuse never
    // recursively clones a single sample into multi-frame correlated blotches before spatial denoising.
    let hist_slot = ireuse_hist_slot(curr_bank, pix);
    res_store(hist_slot, vec4<f32>(pick_x2, dir_pack(pick_n2)));
    res_store(hist_slot + 1u, vec4<f32>(pick_l2, w_cur));
    res_store(hist_slot + 2u, vec4<f32>(dist1, cv2.y, fdiff_lum, c_hist));
}

fn ireuse_vis(x1: vec3<f32>, ng1: vec3<f32>, x2: vec3<f32>, n2: vec3<f32>) -> bool {
    if (rays_off) { return true; }
    let o1 = offset_origin(x1, ng1);
    let p2 = offset_origin(x2, n2);
    let seg = p2 - o1;
    let seg_len = length(seg);
    if (!(seg_len > 1e-4)) { return true; }
    let mode = select(TRACE_ANY, TRACE_ANY_OPAQUE, approx(A_CUTOUT_EMITTERS));
    return trace(o1, seg / seg_len, seg_len * 0.998, mode).tri == 0xffffffffu;
}

// Pass 2 of first-bounce diffuse indirect reservoir resampling: resolves one coplanar current-frame spatial neighbour via
// bilateral visibility-verified solid-angle Jacobian pairwise MIS, writes the next frame's reservoir bank (`0` or `1`),
// and adds the diffuse indirect contribution into `accum[pix].color`.
@compute @workgroup_size(8, 8, 1)
fn indirect_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (gid.x >= w || gid.y >= h || !ireuse_on()) { return; }
    let pix = gid.y * w + gid.x;
    let cs = ireuse_cand_slot(pix);
    let sv2 = res_load(cs + 2u);
    if (!(sv2.x > 0.0)) { return; }
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w, 0u);
    cur_depth = 0u;
    rays_off = LIVE && P.jitter.z > 0.5;
    let rd = rng_dim(D_BSDF);
    let adapt_ind = adaptive_indirect_on();

    let dist1 = sv2.x;
    let n1 = dir_unpack(sv2.y);
    let anim_surf = sv2.z < 0.0;
    let fdiff_lum = abs(sv2.z);
    let c0 = max(sv2.w, 0.0);
    let sv3 = res_load(cs + 3u);
    let f_diff = sv3.rgb;
    let ng1 = dir_unpack(sv3.w);
    let cam_d = ireuse_cam_dir(vec2<i32>(gid.xy), P.jitter.x, P.jitter.y, vec2<u32>(w, h), P.cam_pos.w, P.cam_fwd.w, P.cam_fwd.xyz, P.cam_right.xyz, P.cam_up.xyz);
    let x1 = P.cam_pos.xyz + cam_d * dist1;

    let sv0 = res_load(cs);
    let sv1 = res_load(cs + 1u);
    var pick_x2 = sv0.xyz;
    let un2 = ireuse_unpack_n2(sv0.w);
    var pick_n2 = un2.xyz;
    let pick_verified = un2.w > 0.5;
    var pick_l2 = sv1.rgb;
    var w_ind = max(sv1.w, 0.0);
    var ph0 = 0.0;
    if (w_ind > 0.0) {
        ph0 = ireuse_target_ph(x1, n1, ng1, fdiff_lum, pick_x2, pick_n2, luminance(pick_l2));
        if (!(ph0 > 0.0) || (!adapt_ind && !pick_verified && !ireuse_vis(x1, ng1, pick_x2, pick_n2))) {
            w_ind = 0.0;
            ph0 = 0.0;
        }
    }

    let live_lit = (P.ltile2.w & 8u) != 0u || anim_surf;
    let nb_cap = select(3.0, 2.0, live_lit);
    // 邻域半径属于相机，不应随 GPU 工作块尺寸改变。
    let logical = select(P.size.xy, P.film_window.zw, P.film_window.w > 0u);
    let radius = clamp(0.010 * f32(min(logical.x, logical.y)), 2.0, 4.0);
    let rot = rng1(rng_sub(rd, 0x4410u)) * (2.0 * PI);
    let max_nb = select(2u, select(2u, 1u, w_ind > 0.0 && c0 >= 3.0), adapt_ind);
    var nb_found = false;
    var nb_p = vec3<f32>(0.0);
    var nb_n = vec3<f32>(0.0);
    var nb_ng = vec3<f32>(0.0);
    var nb_flum = 0.0;
    var nb_c = 0.0;
    var nb_v0 = vec4<f32>(0.0);
    var nb_v1 = vec4<f32>(0.0);
    for (var j = 0u; j < max_nb; j++) {
        let rk = radius * (0.45 + 0.55 * rng1(rng_sub(rd, 0x4411u + j)));
        let ak = rot + f32(j) * 2.3999632;
        let off = vec2<i32>(round(vec2<f32>(cos(ak), sin(ak)) * rk));
        let tc = vec2<i32>(gid.xy) + off;
        if (all(off == vec2<i32>(0)) || tc.x < 0 || tc.y < 0 || u32(tc.x) >= w || u32(tc.y) >= h) { continue; }
        if (P.film_window.w > 0u && any(vec2<u32>(tc) + P.film_window.xy >= P.film_window.zw)) { continue; }
        let nb_pix = u32(tc.y) * w + u32(tc.x);
        let nb_cs = ireuse_cand_slot(nb_pix);
        let nv2 = res_load(nb_cs + 2u);
        if (!(nv2.x > 0.0)) { continue; }
        let nn = dir_unpack(nv2.y);
        if (dot(nn, n1) < 0.90) { continue; }
        let ndir = ireuse_cam_dir(tc, P.jitter.x, P.jitter.y, vec2<u32>(w, h), P.cam_pos.w, P.cam_fwd.w, P.cam_fwd.xyz, P.cam_right.xyz, P.cam_up.xyz);
        let np = P.cam_pos.xyz + ndir * nv2.x;
        if (abs(dot(n1, np - x1)) > 0.05 * dist1 + 0.02 || abs(nv2.x - dist1) > 0.10 * dist1 + 0.03) { continue; }
        let nc = min(max(nv2.w, 0.0), nb_cap);
        if (!(nc > 0.0)) { continue; }
        nb_found = true;
        nb_p = np;
        nb_n = nn;
        nb_ng = dir_unpack(res_load(nb_cs + 3u).w);
        nb_flum = abs(nv2.z);
        nb_c = nc;
        nb_v0 = res_load(nb_cs);
        nb_v1 = res_load(nb_cs + 1u);
        break;
    }

    var picked_nb = false;
    if ((c0 > 0.0 || nb_c > 0.0) && nb_found) {
        var rw = 0.0;
        var r_x2 = pick_x2;
        var r_n2 = pick_n2;
        var r_l2 = pick_l2;
        var r_ph = 0.0;
        let sep2 = dot(nb_p - x1, nb_p - x1);
        if (c0 > 0.0 && ph0 > 0.0 && w_ind > 0.0) {
            var ph0_j = 0.0;
            let j_0_to_j = ireuse_shift_jacobian(x1, nb_p, pick_x2, pick_n2, 2.0);
            if (j_0_to_j > 0.0) {
                let ph_raw_j = ireuse_target_ph(nb_p, nb_n, nb_ng, nb_flum, pick_x2, pick_n2, luminance(pick_l2));
                let near_occ = !adapt_ind && dot(pick_x2 - x1, pick_x2 - x1) < 64.0 * sep2;
                if (ph_raw_j > 0.0 && (!near_occ || ireuse_vis(nb_p, nb_ng, pick_x2, pick_n2))) {
                    ph0_j = ph_raw_j * j_0_to_j;
                }
            }
            let m0 = (c0 * ph0) / (nb_c * ph0_j + c0 * ph0);
            let w0 = m0 * ph0 * w_ind;
            rw += w0;
            r_ph = ph0;
        }
        if (nb_c > 0.0 && nb_v1.w > 0.0) {
            let j_x2 = nb_v0.xyz;
            let j_n2 = ireuse_unpack_n2(nb_v0.w).xyz;
            let j_l2 = nb_v1.rgb;
            let j_l2_lum = luminance(j_l2);
            let j_nb_to_0 = ireuse_shift_jacobian(nb_p, x1, j_x2, j_n2, 2.0);
            if (j_nb_to_0 > 0.0) {
                let ph_0 = ireuse_target_ph(x1, n1, ng1, fdiff_lum, j_x2, j_n2, j_l2_lum);
                let ph_j = ireuse_target_ph(nb_p, nb_n, nb_ng, nb_flum, j_x2, j_n2, j_l2_lum);
                if (ph_0 > 0.0 && ph_j > 0.0) {
                    let mj = (nb_c * ph_j) / (nb_c * ph_j + c0 * ph_0 * j_nb_to_0);
                    let wj = mj * ph_0 * (nb_v1.w * j_nb_to_0);
                    rw += wj;
                    if (rng1(rng_sub(rd, 0x4420u)) * rw < wj) {
                        r_x2 = j_x2;
                        r_n2 = j_n2;
                        r_l2 = j_l2;
                        r_ph = ph_0;
                        picked_nb = true;
                    }
                }
            }
        }
        pick_x2 = r_x2;
        pick_n2 = r_n2;
        pick_l2 = r_l2;
        ph0 = r_ph;
        w_ind = select(0.0, rw / r_ph, r_ph > 0.0);
    }

    let need_final_vis = select(picked_nb, picked_nb || !pick_verified, adapt_ind);
    if (need_final_vis && w_ind > 0.0 && ph0 > 0.0 && !ireuse_vis(x1, ng1, pick_x2, pick_n2)) {
        w_ind = 0.0;
    }
    if (!(ph0 > 0.0) || non_finite(vec3<f32>(w_ind))) {
        w_ind = 0.0;
    }

    if (w_ind > 0.0) {
        let d_fin = pick_x2 - x1;
        let d2_fin = dot(d_fin, d_fin);
        if (d2_fin > 1e-8) {
            let cos1 = max(dot(n1, d_fin * inverseSqrt(d2_fin)), 0.0);
            var ind_rgb = (f_diff * (1.0 / PI)) * pick_l2 * (cos1 * w_ind);
            let lum = luminance(ind_rgb);
            if (lum > P.misc.x) { ind_rgb *= P.misc.x / lum; }
            if (!non_finite(ind_rgb) && any(ind_rgb > vec3<f32>(0.0))) {
                let diff_cur = accum[pix].color;
                accum[pix].color = vec4<f32>(diff_cur.rgb + ind_rgb, diff_cur.w);
            }
        }
    }
}
}

// Live, after each sample's paths: the lights a camera hit resamples (the emitters, the local lights past those
// summed exactly; `DL_SAMPLED`), at the surface `main` left (`surf_store`), added to the pixel's signals as `main`'s
// epilogue splits them. On `native_tier`, resolves current-frame intermediate reservoirs written by `direct_temporal`;
// otherwise evaluates `direct_light` per pixel.
@compute @workgroup_size(8, 8, 1)
fn direct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (gid.x >= w || gid.y >= h || !surf_room()) { return; }
    let pix = gid.y * w + gid.x;
    let at = surf_load(pix);
    if (!at.lit) { return; }
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w, 0u);
    cur_depth = 0u;
    mirror_path = false;
    rays_off = LIVE && P.jitter.z > 0.5;
    lt_list = at.list;
    lt_list_n = at.list_n;
    if (has(F_LISTS)) { lt_fb = LT_NONE; }
    let v = direct_view(at, pix, gid.xy).xyz;
    let lb = lobes(at.s, max(dot(at.s.n, v), 1e-4));
    var c = vec3<f32>(0.0);
    dl_spec = vec3<f32>(0.0);
    var took_reservoirs = false;
    @if(native_tier) {
        if (lreuse_on() && !rays_off) {
            let self_v2 = res_load(lreuse_slot(2u, pix) + 2u);
            if (self_v2.x > 0.0) {
                took_reservoirs = true;
                c = at.thr * direct_spatial_resolve(gid.xy, pix, at.s, lb, v, self_v2);
            }
        }
    }
    if (!took_reservoirs) {
        c = at.thr * direct_light_sampled(at.s, lb, v);
    }
    let cs = at.thr * dl_spec;
    // The light tiles' report, beside the deterministic light `main` wrote there.
    if (has(F_LISTS) && P.misc.w < 0.5 && direct_len() >= w * h) { direct_store(pix, vec4<f32>(direct_load(pix).rgb, f32(lt_fb))); }
    // (The two signals alone are read and written, not the pixel's whole record, and neither where no light was found.)
    if (non_finite(c) || non_finite(cs) || all(c == vec3<f32>(0.0))) { return; }
    let diffuse = accum[pix].color;
    accum[pix].color = vec4<f32>(diffuse.rgb + max(c - cs, vec3<f32>(0.0)), diffuse.w);
    let specular = accum[pix].spec;
    accum[pix].spec = vec4<f32>(specular.rgb + cs, specular.w);
}

// Deterministic reconstruction guides at smooth reflectors. Using the random BSDF sample makes
// glass alternate between two different materials and leaves a hole wherever a diffuse lobe was drawn.
struct GuideHit { albedo: vec3<f32>, normal: vec3<f32>, rough: f32, distance: f32 };
fn guide_color(radiance: vec3<f32>) -> vec3<f32> {
    // Keep a dark background dark and preserve the hue of bright emitters in the albedo guide.
    return radiance / max(1.0, max(radiance.r, max(radiance.g, radiance.b)));
}
fn guide_hit(origin: vec3<f32>, dir: vec3<f32>, footprint: f32, through_glass: bool) -> GuideHit {
    var o = offset_origin(origin, dir);
    var d = dir;
    var first = 0.0;
    for (var i = 0u; i < 2u; i++) {
        let h = trace(o, d, INF, TRACE_CLOSEST);
        if (h.tri == 0xffffffffu) {
            var sky = env_radiance(d);
            if (through_glass) { sky = camera_sky(d); }
            return GuideHit(guide_color(sky), -d, 1.0, select(first, 1e4, i == 0u));
        }
        if (i == 0u) { first = h.t; }
        let s = surface(o, d, h, footprint + h.t * 2.0 * P.cam_pos.w / lod_height());
        // Continue through the back face of a clear solid to the material visible behind it.
        if (i == 0u && through_glass && (s.thin || !s.front) && s.transmission > 0.0 && s.roughness <= GLASS_DELTA) {
            let exit_d = clear_transmission(d, s.n, transmission_eta(s.thin, 1.0 / s.ior));
            d = select(reflect(d, s.n), exit_d, dot(exit_d, exit_d) > 0.0);
            o = offset_origin(s.p, d);
            continue;
        }
        let m = lobes(s, max(dot(s.n, -d), 1e-4));
        let emission = guide_color(s.emissive);
        return GuideHit(clamp(max(cache_reflectance(m), emission), vec3<f32>(0.0), vec3<f32>(1.0)), s.n, s.roughness, first);
    }
    return GuideHit(vec3<f32>(1.0), -d, 1.0, first);
}

@compute @workgroup_size(8, 8) fn surface_guides(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= P.size.xy)) { return; }
    let q = gid.y * P.size.x + gid.x;
    let px = accum[q];
    let diffuse = refl_load(2u*q);
    let specular = refl_load(2u*q+1u);
    var alb = diffuse.rgb;
    var normal = px.normal.xyz;
    var rough = px.emit.w;
    var spec_rgb = px.spec.rgb;
    // Preserve the traced GGX specular hit distance (`px.spec.w`) up to semi-rough glossy surfaces (`rough < 0.65`)
    // so joint denoisers keep reflection parallax on damp asphalt and semi-gloss paint; only matte surfaces (`rough >= 0.65`)
    // have no coherent reflection parallax.
    var hit_d = select(0.0, px.spec.w, px.color.w > 0.0 && rough < 0.65 && px.spec.w > 0.0);
    // Spatial 9-tap spiral specular-ray resolve for joint denoisers (`jspec`), filling pixels whose 1-spp path
    // drew the diffuse lobe and supplying their contact-hardened reflection hit distance.
    if (jspec_on() && px.color.w > 0.0 && rough < 0.55 && any(specular.rgb > vec3<f32>(1e-4))) {
        let iw = P.size.x;
        let ih = P.size.y;
        let n0 = normalize(normal + vec3<f32>(1e-6));
        let r_clamp = max(rough, 0.02);
        let a2 = r_clamp * r_clamp * r_clamp * r_clamp;
        let ndc0 = film_ndc(vec2<f32>(gid.xy), P.jitter.xy, P.size.xy);
        let d0 = normalize(P.cam_fwd.xyz + P.cam_right.xyz * ndc0.x * P.cam_pos.w * P.cam_fwd.w + P.cam_up.xyz * ndc0.y * P.cam_pos.w);
        let x0 = P.cam_pos.xyz + d0 * px.color.w;
        let v0 = -d0;
        let nov0 = max(dot(n0, v0), 1e-4);
        let rad = clamp(r_clamp * 24.0, 1.0, 10.0);
        let rot = f32((q * 2654435761u + P.size.z * 40503u) >> 8u) / 16777216.0 * (2.0 * PI);
        var sum_s = vec3<f32>(0.0);
        var wsum_s = 0.0;
        var tsum_s = 0.0;
        var twsum_s = 0.0;
        var own_s = vec3<f32>(0.0);
        for (var k = 0u; k <= 8u; k++) {
            var tc = vec2<i32>(gid.xy);
            if (k > 0u) {
                let rk = rad * sqrt((f32(k) - 0.5) / 8.0);
                let ak = f32(k) * 2.3999632 + rot;
                tc += vec2<i32>(round(vec2<f32>(cos(ak), sin(ak)) * rk));
            }
            if (tc.x < 0 || tc.y < 0 || tc.x >= i32(iw) || tc.y >= i32(ih)) { continue; }
            let j = u32(tc.y) * iw + u32(tc.x);
            let ja = jspec_at(j);
            let rj = res_load(ja);
            if (k == 0u && rj.w < 0.0) { own_s = rj.rgb; }
            if (rj.w <= 0.0) { continue; }
            let gj = res_load(ja + 1u);
            let tj = gj.x;
            if (k > 0u && (tj <= 0.0 || abs(tj - px.color.w) > 0.05 * px.color.w + 0.02 || dot(dir_unpack(gj.y), n0) < 0.9)) { continue; }
            var l = dir_unpack(gj.z);
            let st = gj.w;
            if (k > 0u && st > 0.0 && st < 1.0e3) {
                let ndcj = film_ndc(vec2<f32>(tc), P.jitter.xy, P.size.xy);
                let dj = normalize(P.cam_fwd.xyz + P.cam_right.xyz * ndcj.x * P.cam_pos.w * P.cam_fwd.w + P.cam_up.xyz * ndcj.y * P.cam_pos.w);
                let xj = P.cam_pos.xyz + dj * tj;
                l = normalize(xj + l * st - x0);
            }
            let nol = dot(n0, l);
            if (nol <= 0.0) { continue; }
            let h = normalize(v0 + l);
            let a2_k = select(a2, max(a2, 2.5e-5), k > 0u);
            let wt = d_ggx(a2_k, max(dot(n0, h), 0.0)) * vis_smith_joint_approx(a2_k, nov0, nol) * nol / rj.w;
            if (!(wt > 0.0) || non_finite(rj.rgb)) { continue; }
            sum_s += rj.rgb * wt;
            wsum_s += wt;
            if (st > 0.0 && st < 1.0e3) {
                tsum_s += st * wt;
                twsum_s += wt;
            }
        }
        let blend_s = clamp(wsum_s * 4.0, 0.0, 1.0);
        let resolved_s = select(vec3<f32>(0.0), specular.rgb * (sum_s / max(wsum_s, 1e-3)), wsum_s > 1e-3);
        let add_s = mix(own_s, resolved_s, blend_s);
        if (!non_finite(add_s)) { spec_rgb += max(add_s, vec3<f32>(0.0)); }
        if (hit_d <= 0.0 && twsum_s > 1e-3) { hit_d = tsum_s / twsum_s; }
    }
    // (Not behind a mirror/glass chain: there the pixel's guides are already the surface shown.)
    if (px.color.w > 0.0 && rough < MIRROR_ROUGHNESS && P.jitter.z == 0.0 && (!has_chain_room() || first_load(q).chain == 0u) &&
        (any(specular.rgb > vec3<f32>(0.005)) || diffuse.w > 0.0)) {
        cur_depth = 1u;
        mirror_path = true;
        let ndc = film_ndc(vec2<f32>(gid.xy), P.jitter.xy, P.size.xy);
        let d = normalize(P.cam_fwd.xyz + P.cam_right.xyz * ndc.x * P.cam_pos.w * P.cam_fwd.w + P.cam_up.xyz * ndc.y * P.cam_pos.w);
        let x = P.cam_pos.xyz + d * px.color.w;
        let width = px.color.w * 2.0 * P.cam_pos.w / lod_height();
        let reflected = guide_hit(x, reflect(d, normal), width, false);
        hit_d = select(mix(reflected.distance, hit_d, smoothstep(GLASS_DELTA, 0.22, rough)), reflected.distance, hit_d <= 0.0);
        // At a mirror or clear pane the visible material is the secondary surface. Preserve primary
        // depth and motion for silhouettes, disocclusions and post; only the denoiser gets virtual guides.
        let sharp = 1.0 - smoothstep(GLASS_DELTA, 0.18, rough);
        let reflection = clamp(max(specular.r, max(specular.g, specular.b)), 0.0, 1.0);
        var virtual_n = reflect(reflected.normal, normal);
        var virtual_r = reflected.rough;
        var share = reflection;
        alb += sharp * specular.rgb * reflected.albedo;
        if (diffuse.w > 0.0 && specular.w > 0.0) {
            let refracted = clear_transmission(d, normal, specular.w);
            if (dot(refracted, refracted) > 0.0) {
                let transmitted = guide_hit(x, refracted, width, true);
                let weight = diffuse.w * (1.0 - reflection);
                alb += sharp * weight * px.albedo.rgb * transmitted.albedo;
                if (weight > reflection) { virtual_n = transmitted.normal; virtual_r = transmitted.rough; }
                share += weight;
            }
        }
        if (dot(virtual_n, normal) < 0.0) { virtual_n = -virtual_n; }
        normal = normalize(mix(normal, virtual_n, sharp * min(share, 1.0)));
        rough = mix(rough, virtual_r, sharp * min(share, 1.0));
    }
    accum[q].spec = vec4<f32>(spec_rgb, hit_d);
    refl_store(2u*q, vec4<f32>(alb, bitcast<f32>(oct_enc(select(vec3<f32>(0.0, 0.0, 1.0), normal, dot(normal, normal) > 0.0)))));
    refl_store(2u*q+1u, vec4<f32>(specular.rgb, rough));
}

// Live, after the trace: MEDIA_TRAIN_POINTS fresh estimates (point_radiance) into the volume voxels, each at a random
// point where a camera ray toward a random traced pixel crosses the media before its first hit.
@compute @workgroup_size(64, 1, 1)
fn media_train(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!has(F_MEDIA) || !cache_on() || P.time.w < 0.5 || gid.x >= MEDIA_TRAIN_POINTS) { return; }
    media_voxels = true; // the voxels' light is shadowed by the media
    rng_start(vec2<u32>(gid.x, 0u), P.size.z, P.size.w ^ 0x2545f491u, 2u);
    cur_depth = 0u;
    let r4 = rng4(rng_dim(D_CAMERA));
    mirror_path = false;
    let w = P.size.x;
    let h = P.size.y;
    let px = min(u32(r4.x * f32(w)), w - 1u);
    let py = min(u32(r4.y * f32(h)), h - 1u);
    let ndc = film_ndc(vec2<f32>(f32(px),f32(py)), r4.zw, P.size.xy);
    let d = normalize(P.cam_fwd.xyz + P.cam_right.xyz * (ndc.x * P.cam_pos.w * P.cam_fwd.w) + P.cam_up.xyz * (ndc.y * P.cam_pos.w));
    let o = P.cam_pos.xyz;
    let fd = first_depth(py * w + px);
    let tmax = select(1.0e30, fd, fd > 0.0);
    // Homogeneous media (water) lie behind the glass the camera sees them through: their points are taken along the
    // straight ray up to the first opaque surface (stopped at the glass, the voxels learned the water's top layer
    // alone, and its light lit the whole depth: 2.5x the offline single scattering).
    var tmax_h = tmax;
    if (has(F_HMEDIA)) {
        let hh = trace(o, d, INF, TRACE_SHADOW);
        tmax_h = select(1.0e30, hh.t, hh.tri != 0xffffffffu);
    }
    let n = min(u32(P.time.w), 32u);
    var total = 0.0;
    for (var k = 0u; k < n; k++) {
        let sp = medium_span(medium_at(k), o, d);
        total += max(min(sp.y, select(tmax, tmax_h, medium_at(k).a.z != 0u)) - max(sp.x, 0.0), 0.0);
    }
    if (total <= 0.0) { return; }
    var u = rng1(rng_dim(D_MEDIA)) * total;
    var x = o;
    for (var k = 0u; k < n; k++) {
        let sp = medium_span(medium_at(k), o, d);
        let a = max(sp.x, 0.0);
        let len = max(min(sp.y, select(tmax, tmax_h, medium_at(k).a.z != 0u)) - a, 0.0);
        if (u < len) {
            x = o + d * (a + u);
            break;
        }
        u -= len;
    }
    let e = point_radiance_train(x, P.misc.x);
    cache_add(cache_find(cache_key_point(x, VOLUME_FINE), true), e, e);
    cache_add(cache_find(cache_key_point(x, VOLUME_COARSE), true), e, e);
}

// Live participating media, a pass of its own after the frame's last trace sample. Per traced pixel the camera ray
// of its samples (the frame's jitter) is marched up to the pixel's first hit (media_march). The medium's light joins
// what the camera sees directly (the emission signal, once per sample), and the transmittance scales that signal and
// the deterministic direct light, which no history holds. The diffuse and specular lighting and the reflection
// resolve's rays are accumulated over frames (live.wgsl): they stay the surface's own, and the transmittance goes with
// the sample for `compose` to apply after the denoisers, as volumetrics are composed over a denoised surface
// elsewhere. Scaled before, a surface's history kept the shadow of the smoke of the frames before. With it goes how
// much of the pixel is a medium that changes with time (what it hides, or its light's share of the pixel): the
// upscaler's reactive mask there. normal.w = that share in 8 bits, plus half the transmittance. Past the camera ray a
// live path meets the homogeneous media alone (the path loop), its shadow rays too with A_MEDIA_SHADOWS; offline
// paths track every medium.
@compute @workgroup_size(8, 8, 1)
fn media_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.size.x;
    let h = P.size.y;
    if (!has(F_MEDIA) || P.time.w < 0.5 || gid.x >= w || gid.y >= h) { return; }
    let pix = gid.y * w + gid.x;
    rng_start(gid.xy + P.film_window.xy, P.size.z, P.size.w ^ 0x51ed27u, 3u);
    cur_depth = 0u;
    mirror_path = false;
    var px = accum[pix];
    let ndc = film_ndc(vec2<f32>(gid.xy), P.jitter.xy, P.size.xy);
    let d = normalize(P.cam_fwd.xyz + P.cam_right.xyz * (ndc.x * P.cam_pos.w * P.cam_fwd.w) + P.cam_up.xyz * (ndc.y * P.cam_pos.w));
    let ft = first_depth(pix);
    let mm = media_march(P.cam_pos.xyz, d, select(1.0e30, ft, ft > 0.0), true, rng_dim(D_MEDIA));
    // (Its light and transmittance by themselves too, for the output's own composition: live.wgsl `gcompose`.)
    let apart = P.cache.w > 0.5 && direct_len() > seen_medium_at(pix);
    if (mm.tr >= 1.0 && all(mm.light == vec3<f32>(0.0))) {
        if (apart) { direct_store(seen_medium_at(pix), vec4<f32>(0.0, 0.0, 0.0, 1.0)); }
        return;
    }
    let samples = P.misc.w + 1.0; // this dispatch runs with the frame's last sample's parameters
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let rest = dot(mm.light, lw) - mm.moving.y + dot(px.color.rgb + px.spec.rgb + px.emit.rgb, lw) / samples * mm.tr;
    let share = max(1.0 - mm.moving.x, mm.moving.y / max(mm.moving.y + max(rest, 0.0), 1e-9));
    px.normal = vec4<f32>(px.normal.xyz, floor(clamp(share, 0.0, 1.0) * 255.0) + 0.5 * clamp(mm.tr, 0.0, 1.0));
    px.emit = vec4<f32>(px.emit.rgb * mm.tr + mm.light * samples, px.emit.w);
    accum[pix] = px;
    if (apart) { direct_store(seen_medium_at(pix), vec4<f32>(mm.light, clamp(mm.tr, 0.0, 1.0))); }
    if (direct_len() >= w * h) { direct_store(pix, vec4<f32>(direct_load(pix).rgb * mm.tr, direct_load(pix).w)); }
}

// Once per frame after the trace: folds the frame's training sums into each entry (history capped at P.cache.y
// samples and P.cache.z frames, so lighting changes show within a few frames), ages entries, frees stale ones.
@compute @workgroup_size(256, 1, 1)
fn cache_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= CACHE_SIZE || cache_key_load(i) == 0u) { return; }
    let n = min(cache_acc_load(i * 8u + 6u), CACHE_FRAME_CAP);
    var ind = cache_val_load(i * 2u + 1u);
    if (!cache_adaptive()) {
        if (n == 0u) {
            let next_stale = floor(ind.w) + 1.0;
            if (next_stale > CACHE_EVICT) {
                cache_key_clear(i);
                cache_val_store(i * 2u, vec4<f32>(0.0));
                cache_val_store(i * 2u + 1u, vec4<f32>(0.0));
            } else {
                ind.w = next_stale;
                cache_val_store(i * 2u + 1u, ind);
            }
            return;
        }
        var v = cache_val_load(i * 2u);
        let k_fix = (P.misc.x / 2097152.0) / f32(n);
        let cur_tot = vec3<f32>(f32(cache_acc_load(i * 8u)), f32(cache_acc_load(i * 8u + 1u)), f32(cache_acc_load(i * 8u + 2u))) * k_fix;
        let cur_ind = vec3<f32>(f32(cache_acc_load(i * 8u + 3u)), f32(cache_acc_load(i * 8u + 4u)), f32(cache_acc_load(i * 8u + 5u))) * k_fix;
        let hist = min(floor(v.w) + f32(n), P.cache.y);
        let a = max(f32(n) / hist, min((floor(ind.w) + 1.0) / P.cache.z, 1.0));
        v = vec4<f32>(mix(v.rgb, cur_tot, a), hist);
        ind = vec4<f32>(mix(ind.rgb, cur_ind, a), 0.0);
        for (var c = 0u; c < 8u; c++) { cache_acc_clear(i * 8u + c); }
        cache_val_store(i * 2u, v);
        cache_val_store(i * 2u + 1u, ind);
        return;
    }
    if (non_finite(ind.rgb) || !(ind.w >= 0.0)) { ind = vec4<f32>(0.0); }
    let stale = floor(ind.w);
    let prev_prox = cache_decode_prox(ind.w);
    if (n == 0u) {
        let next_stale = stale + 1.0;
        if (next_stale > CACHE_EVICT) {
            cache_key_clear(i);
            cache_val_store(i * 2u, vec4<f32>(0.0));
            cache_val_store(i * 2u + 1u, vec4<f32>(0.0));
        } else {
            ind.w = next_stale + select(0.0, cache_encode_prox(prev_prox), fract(ind.w) >= 0.001);
            cache_val_store(i * 2u + 1u, ind);
        }
        return;
    }
    var v = cache_val_load(i * 2u);
    if (non_finite(v.rgb) || !(v.w >= 0.0)) { v = vec4<f32>(0.0); }
    let hist_prev = floor(v.w);
    let cz = max(P.cache.z, 1.0);
    let k_fix = (P.misc.x / 2097152.0) / f32(n);
    let cur_tot = vec3<f32>(f32(cache_acc_load(i * 8u)), f32(cache_acc_load(i * 8u + 1u)), f32(cache_acc_load(i * 8u + 2u))) * k_fix;
    let cur_ind = vec3<f32>(f32(cache_acc_load(i * 8u + 3u)), f32(cache_acc_load(i * 8u + 4u)), f32(cache_acc_load(i * 8u + 5u))) * k_fix;
    let mean_prox = f32(cache_acc_load(i * 8u + 7u)) / (4096.0 * f32(n));
    for (var c = 0u; c < 8u; c++) { cache_acc_clear(i * 8u + c); }
    let prox_ema = select(mix(prev_prox, mean_prox, clamp(f32(n) / (hist_prev + f32(n)), 0.08, 1.0)), mean_prox, hist_prev < 0.5);

    var hist = min(hist_prev + f32(n), P.cache.y);
    var a: f32;
    if (cz <= 8.0) {
        // Active lighting edit / spark burst (`live_lighting`): include `stale` frames so sparsely hit voxels flush immediately.
        hist = min(hist, cz * 6.0);
        a = clamp(max(f32(n) / max(hist, 1.0), (stale + 1.0) / cz), 0.0, 1.0);
    } else {
        // Stationary lighting: weight strictly by arrived sample count `f32(n)` (never empty `stale` frames!) so sparsely
        // hit reflection / off-axis voxels never pop by `(stale + 1) / P.cache.z` on single-ray updates.
        a = clamp(max(f32(n) / max(hist, 1.0), f32(n) / cz), 0.0, 1.0);
    }
    v = vec4<f32>(mix(v.rgb, cur_tot, a), floor(hist));
    ind = vec4<f32>(mix(ind.rgb, cur_ind, a), cache_encode_prox(prox_ema));
    cache_val_store(i * 2u, v);
    cache_val_store(i * 2u + 1u, ind);
}
