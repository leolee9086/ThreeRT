// ------------------------------------------------------------------------------------------------
// BSDF

// The specular lobe's directional albedo at a roughness and cos(view), as the two terms of the split sum (Karis,
// "Real Shading in Unreal Engine 4", SIGGRAPH 2013 course notes, "Environment BRDF"; with f90: Lagarde & de Rousiers
// 2014, eq. 58): with Schlick's Fresnel the lobe (`d_ggx` x `vis_smith_joint_approx`, single scattering) reflects
// f0 x .x + f90 x .y of a uniform surround, .x + .y at F = 1.
// From the table lib.rs `energy_lut` computes (`specular_albedo`): ENERGY_N x ENERGY_N nodes over sqrt(cos(view))
// (along a row) and the roughness, two nodes a vec4 (32 x 32 over sqrt(cos) and sqrt(alpha): the tables' shape of
// Kulla & Conty 2017 and Turquin 2019, section 3.1.1); between the nodes, bilinear.
const ENERGY_N: u32 = 32u;
fn energy_node(i: u32) -> vec2<f32> {
    let v = energy_at(i >> 1u);
    return select(v.xy, v.zw, (i & 1u) == 1u);
}
fn energy_lookup(roughness: f32, nov: f32) -> vec2<f32> {
    let x = sqrt(clamp(nov, 0.0, 1.0)) * f32(ENERGY_N - 1u);
    let y = clamp(roughness, 0.0, 1.0) * f32(ENERGY_N - 1u);
    let x0 = min(u32(x), ENERGY_N - 2u);
    let y0 = min(u32(y), ENERGY_N - 2u);
    let i = y0 * ENERGY_N + x0;
    let fx = x - f32(x0);
    return mix(mix(energy_node(i), energy_node(i + 1u), fx), mix(energy_node(i + ENERGY_N), energy_node(i + ENERGY_N + 1u), fx), y - f32(y0));
}

// Analytic split-sum directional albedo approximation for secondary cache reflectance (avoids four `energy_at` table loads).
fn env_brdf_approx(roughness: f32, nov: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = clamp(roughness, 0.0, 1.0) * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * clamp(nov, 0.0, 1.0))) * r.x + r.y;
    return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

// The specular lobe's Fresnel and energy terms for a reflectance at normal incidence `f0`, from the lobe's albedo terms
// `e` (`energy_lookup`).
// f90, the reflectance at grazing incidence: 1, fading to 0 as f0 falls below 2 %, less than any real material has, so
// that a material can switch its specular off: saturate(50 x the mean of f0) (Lagarde & de Rousiers, "Moving Frostbite
// to Physically Based Rendering", SIGGRAPH 2014 course notes, section 4.10.3, Listing 27, after Schuler, "An Efficient
// and Physically Plausible Real-Time Shading Model", ShaderX7; Filament's documentation, "Specular occlusion").
// w, the lobe's scale for the light that leaves the microsurface after more than one bounce, which the single-
// scattering lobe lacks: 1 + f0 (1 - E) / E, E = e.x + e.y the lobe's albedo at F = 1 (Turquin, "Practical multiple
// scattering compensation for microfacet models", 2019, eq. 16; the energy to return: Kulla & Conty, "Revisiting
// Physically Based Shading at Imageworks", SIGGRAPH 2017 course; Filament's documentation, "Energy loss in specular
// reflectance"). `comp` (P.misc.z) of it: at 0 the lobe is single scattering, at 1 a white (f0 = 1) lobe reflects all
// it receives (the white furnace test).
// e, the lobe's directional albedo with both: (f0 e.x + f90 e.y) w.
struct SpecTerms { f90: f32, w: vec3<f32>, e: vec3<f32> };
fn spec_terms(f0: vec3<f32>, e: vec2<f32>, comp: f32) -> SpecTerms {
    let f90 = clamp(dot(f0, vec3<f32>(50.0 / 3.0)), 0.0, 1.0);
    return spec_terms_f90(f0, f90, e, comp);
}
fn spec_terms_f90(f0: vec3<f32>, f90: f32, e: vec2<f32>, comp: f32) -> SpecTerms {
    let w = 1.0 + f0 * (comp * (1.0 / max(e.x + e.y, 1e-3) - 1.0));
    return SpecTerms(f90, w, (f0 * e.x + f90 * e.y) * w);
}

// 真正的 BSDF 与快速缓存共用反射率和能量划分；二者仅方向反照率表的来源不同。
struct BaseTerms { f0: vec3<f32>, spec: SpecTerms, kd: vec3<f32> };
fn base_terms(s: Surface, legacy_f0: f32, e: vec2<f32>) -> BaseTerms {
    if (s.sg_f0.w >= 2.0) {
        // KHR_materials_specular 的权重也控制 F90。零 F0 不等于零掠射反射。
        let weight = s.sg_f0.w - 2.0;
        let f0 = mix(s.sg_f0.rgb, s.base, s.metallic);
        let st = spec_terms_f90(f0, mix(weight, 1.0, s.metallic), e, P.misc.z);
        // 只给介质保留漫反射：按最大的介质通道扣除方向能量，避免金属底色重复衰减。
        let fd = max(s.sg_f0.x, max(s.sg_f0.y, s.sg_f0.z));
        let ed = spec_terms_f90(vec3<f32>(fd), weight, e, P.misc.z).e.x;
        return BaseTerms(f0, st, vec3<f32>(saturate(1.0 - ed)));
    }
    let f0 = select(mix(vec3<f32>(legacy_f0), s.base, s.metallic), s.sg_f0.rgb, s.sg_f0.w > 0.0);
    let st = spec_terms(f0, e, P.misc.z);
    return BaseTerms(f0, st, 1.0 - st.e);
}

// Base layer: diffuse + GGX specular (e_spec: the specular's directional albedo; kd: what it leaves the diffuse
// under it; p_spec: the specular share of the base's samples). Over it a clearcoat (GGX, F0 0.04; the base gets what
// the coat's directional albedo e_coat lets through). Glass: a share of the base is a dielectric interface (below,
// "The dielectric"), the rest keeps the diffuse and the specular. p_coat / p_trans: the coat's and the dielectric's
// shares of all samples.
struct Lobes {
    diffuse: vec3<f32>, f0: vec3<f32>, f90: vec3<f32>, w: vec3<f32>, e_spec: vec3<f32>, kd: vec3<f32>, a2: f32, p_spec: f32,
    coat: f32, coat_alpha: f32, e_coat: f32, p_coat: f32, tint: vec3<f32>, p_trans: f32,
    // The dielectric: its share of the base under the coat x its energy compensation (reflection's factor), `tint`
    // the same x the base colour (transmission's); n(far side) / n(view side); whether its transmission has a density;
    // its directional reflection albedo (before the coat).
    t: f32, eta: f32, rough_t: bool, e_glass: f32,
};

// ------------------------------------------------------------------------------------------------
// The dielectric (glass): a rough interface between two indices of refraction, Walter et al. 2007 (GGX): light
// reflects off a microfacet or refracts through it by the Fresnel reflectance there, exact (total internal
// reflection is reflection, untinted). Both have a value and a density, so lights are sampled through frosted glass
// and weighed against the BSDF's rays. Below GLASS_DELTA its transmission is a delta lobe (a clear pane: what lies
// behind is seen straight, `through` in the path loop); its reflection keeps the microfacet lobe. Single scattering
// loses energy as the roughness grows (leaving glass at 0.6: a quarter); the whole is scaled by 1 / (R + T) from a
// table (Turquin 2019, as Cycles), P.misc.z of it.
// Not here: the radiance scaling by the indices' ratio squared (as Cycles and glTF's formula: it cancels over a
// closed solid, and a single-sheet pane, which refracts as a solid here, would be scaled once); thin walls;
// absorption by distance.
// Smoother than this a reflection or refraction is sharp enough that an emitter seen through it needs no denoising
// (`delta_path`; a polished floor's 0.035 still spreads it over pixels).
const DELTA_ROUGHNESS: f32 = 0.025;
const GLASS_DELTA: f32 = 0.05; // roughness (RTXPT 0.04, Falcor 0.08)

// Unpolarised Fresnel reflectance: `c` the cosine on the incident side, `eta` = n(far) / n(incident); 1 at total
// internal reflection (Walter eq. 22).
fn fresnel_dielectric(c: f32, eta: f32) -> f32 {
    let g2 = eta * eta - 1.0 + c * c;
    if (g2 <= 0.0) { return 1.0; }
    let g = sqrt(g2);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// 平行薄片的两次折射抵消。仅对传播方向使用净折射率，反射率仍需真实 IOR。
fn transmission_eta(thin: bool, eta: f32) -> f32 {
    return select(eta, 1.0, thin);
}
fn clear_transmission(d: vec3<f32>, n: vec3<f32>, eta: f32) -> vec3<f32> {
    if (eta == 1.0) { return d; }
    return refract(d, n, 1.0 / eta);
}

// Thin-walled Air->Glass->Air slab reflectance with infinite internal inter-reflections: R = 2 F / (1 + F).
fn fresnel_dielectric_thin(c: f32, ior: f32) -> f32 {
    let f = fresnel_dielectric(c, ior);
    return (2.0 * f) / (1.0 + f);
}

// Smith's Lambda (GGX) at |cosine| c: g1 = 1 / (1 + Lambda).
fn lambda_ggx(a2: f32, c: f32) -> f32 {
    let c2 = c * c;
    return 0.5 * (sqrt(1.0 + a2 * (1.0 - c2) / max(c2, 1e-8)) - 1.0);
}

// The glass energy table (lib.rs `glass_energy_lut`, `GLASS_E`): R + T of the interface at GLASS_E_MU nodes over
// sqrt(cos), GLASS_E_ROUGH over the roughness, GLASS_E_IOR over sqrt((ior - 1) / (ior + 1)) up to GLASS_E_ZMAX
// (ior 3); entering, then leaving.
const GLASS_E_MU: u32 = 16u;
const GLASS_E_ROUGH: u32 = 16u;
const GLASS_E_IOR: u32 = 8u;
const GLASS_E_ZMAX: f32 = 0.70710678;
// (A select chain: the vec4 indexed by a variable cost the glass scene's trace 1.5 %.)
fn glass_e_at(i: u32) -> f32 {
    let v = glass_energy_at(i / 4u);
    let k = i & 3u;
    return select(select(v.x, v.y, k == 1u), select(v.z, v.w, k == 3u), k >= 2u);
}
// One (roughness, ior, side) row of it at x, between the nodes.
fn glass_e_row(row: u32, x: f32) -> f32 {
    let x0 = u32(x);
    return mix(glass_e_at(row * GLASS_E_MU + x0), glass_e_at(row * GLASS_E_MU + min(x0 + 1u, GLASS_E_MU - 1u)), x - f32(x0));
}
fn glass_energy(nov: f32, roughness: f32, ior: f32, leaving: bool) -> f32 {
    let x = clamp(sqrt(nov), 0.0, 1.0) * f32(GLASS_E_MU - 1u);
    let y = clamp(roughness, 0.0, 1.0) * f32(GLASS_E_ROUGH - 1u);
    let z = clamp(sqrt(max(ior - 1.0, 0.0) / (ior + 1.0)) / GLASS_E_ZMAX, 0.0, 1.0) * f32(GLASS_E_IOR - 1u);
    let y0 = u32(y);
    let y1 = min(y0 + 1u, GLASS_E_ROUGH - 1u);
    let z0 = select(0u, GLASS_E_IOR, leaving) + u32(z);
    let z1 = select(0u, GLASS_E_IOR, leaving) + min(u32(z) + 1u, GLASS_E_IOR - 1u);
    let e0 = mix(glass_e_row(z0 * GLASS_E_ROUGH + y0, x), glass_e_row(z0 * GLASS_E_ROUGH + y1, x), y - f32(y0));
    let e1 = mix(glass_e_row(z1 * GLASS_E_ROUGH + y0, x), glass_e_row(z1 * GLASS_E_ROUGH + y1, x), y - f32(y0));
    return mix(e0, e1, z - floor(z));
}

// Whether lights on both sides of the surface reach it: rough glass.
fn two_sided(lb: Lobes) -> bool { return has(F_GLASS) && lb.rough_t; }

// The dielectric's transmission toward l (the far side; nov, nol: |cosines|) x |n.l|: Walter eq. 21 from the view
// side. `h` = the microfacet normal that refracts v to l, on the shading normal's side.
fn dielectric_t(s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>, nov: f32, nol: f32) -> vec3<f32> {
    if (!lb.rough_t) { return vec3<f32>(0.0); }
    if (s.thin) {
        let lr = l - 2.0 * dot(l, s.n) * s.n;
        let h = normalize(v + lr);
        let noh = max(dot(s.n, h), 0.0);
        let voh = max(dot(v, h), 0.0);
        return lb.tint * ((1.0 - fresnel_dielectric_thin(voh, s.ior)) * d_ggx(lb.a2, noh) * vis_smith_joint_approx(lb.a2, nov, nol) * nol);
    }
    var h = normalize(v + lb.eta * l);
    if (dot(h, s.n) < 0.0) { h = -h; }
    let voh = dot(v, h);
    let loh = dot(l, h);
    if (voh <= 0.0 || loh >= 0.0) { return vec3<f32>(0.0); }
    let den = voh + lb.eta * loh;
    let g2 = 1.0 / (1.0 + lambda_ggx(lb.a2, nov) + lambda_ggx(lb.a2, nol));
    return lb.tint * ((1.0 - fresnel_dielectric(voh, lb.eta)) * d_ggx(lb.a2, max(dot(s.n, h), 0.0)) * g2 * voh * lb.eta * lb.eta * -loh / (nov * max(den * den, 1e-12)));
}

// Density of l under the dielectric's sampling (`sample_bsdf`: a visible microfacet normal, the ray reflected or
// refracted by the Fresnel reflectance there; at the shading normal's for smooth glass), x its share of the samples.
fn pdf_dielectric(s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>) -> f32 {
    let nov = max(dot(s.n, v), 1e-4);
    if (dot(s.n, l) > 0.0) {
        let h = normalize(v + l);
        let voh = max(dot(v, h), 1e-6);
        let c = select(nov, voh, lb.rough_t);
        let f = select(fresnel_dielectric(c, lb.eta), fresnel_dielectric_thin(c, s.ior), s.thin);
        return lb.p_trans * f * g1(lb.a2, nov) * d_ggx(lb.a2, max(dot(s.n, h), 0.0)) / (4.0 * nov);
    }
    if (!lb.rough_t) { return 0.0; }
    if (s.thin) {
        let lr = l - 2.0 * dot(l, s.n) * s.n;
        let h = normalize(v + lr);
        let voh = max(dot(v, h), 1e-6);
        return lb.p_trans * (1.0 - fresnel_dielectric_thin(voh, s.ior)) * g1(lb.a2, nov) * d_ggx(lb.a2, max(dot(s.n, h), 0.0)) / (4.0 * nov);
    }
    var h = normalize(v + lb.eta * l);
    if (dot(h, s.n) < 0.0) { h = -h; }
    let voh = dot(v, h);
    let loh = dot(l, h);
    if (voh <= 0.0 || loh >= 0.0) { return 0.0; }
    let den = voh + lb.eta * loh;
    return lb.p_trans * (1.0 - fresnel_dielectric(voh, lb.eta)) * g1(lb.a2, nov) * voh * d_ggx(lb.a2, max(dot(s.n, h), 0.0)) * lb.eta * lb.eta * -loh / (nov * max(den * den, 1e-12));
}

fn lobes(s: Surface, nov: f32) -> Lobes {
    var l: Lobes;
    let t = s.transmission * (1.0 - s.metallic);
    l.diffuse = s.base * (1.0 - s.metallic) * (1.0 - t);
    // The dielectric's reflectance at normal incidence: `specular` 0..1 is 0..8 % (Burley, "Physically-Based Shading at
    // Disney", SIGGRAPH 2012 course notes, section 5.4: 0.5 is the 4 % of common dielectrics, ior 1.5).
    var f0 = 0.08 * s.specular;
    if (t > 0.0) {
        // Glass: F0 from the index of refraction (dual-interface 2 F0 / (1 + F0) when thin-walled).
        let r = (s.ior - 1.0) / (s.ior + 1.0);
        f0 = r * r;
        if (s.thin) { f0 = (2.0 * f0) / (1.0 + f0); }
    }
    // The specular lobe's grazing reflectance, its multiple-scattering scale (P.misc.z of it) and its directional
    // albedo (`spec_terms`); the diffuse under it gets what the lobe does not reflect toward the view, 1 - E_spec
    // (the specular's missing energy modulates the diffuse: Kulla & Conty 2017, "Microfacet Dielectrics - Diffuse
    // Term"; here by the view's albedo alone, not theirs of both directions).
    let el = energy_lookup(s.roughness, nov);
    let bt = base_terms(s, f0, el);
    l.f0 = bt.f0;
    let st = bt.spec;
    l.f90 = vec3<f32>(st.f90);
    l.w = st.w;
    l.e_spec = st.e;
    l.kd = bt.kd;
    if (has(F_GLASS) && t > 0.0) {
        // The share that is not the dielectric keeps this specular lobe (the diffuse, 1 - t of it already, under it).
        l.w *= 1.0 - t;
        l.e_spec *= 1.0 - t;
    }
    let r = s.roughness;
    l.a2 = r * r * r * r;
    let ws = dot(l.e_spec, vec3<f32>(0.3, 0.6, 0.1));
    let wd = dot(l.diffuse * l.kd, vec3<f32>(0.3, 0.6, 0.1));
    l.p_spec = clamp(ws / max(ws + wd, 1e-6), 0.05, 1.0);
    if (wd <= 0.0) { l.p_spec = 1.0; }
    l.coat_alpha = 1.0;
    if (has(F_COAT) && s.coat > 0.0) {
        l.coat = s.coat;
        // The coat's directional albedo: a single-scattering lobe of F0 0.04 (ior 1.5), F90 1, at its own roughness.
        let ec = energy_lookup(s.coat_rough, nov);
        l.e_coat = s.coat * (0.04 * ec.x + ec.y);
        l.coat_alpha = s.coat_rough * s.coat_rough;
    }
    let under = 1.0 - l.e_coat;
    var wt = 0.0;
    if (has(F_GLASS) && t > 0.0) {
        l.eta = select(select(1.0 / s.ior, s.ior, s.front), s.ior, s.thin);
        l.rough_t = s.roughness > GLASS_DELTA && abs(s.ior - 1.0) > 1e-3;
        var comp = 1.0;
        if (l.rough_t) {
            let ge = select(glass_energy(nov, s.roughness, s.ior, !s.front), max(el.x + el.y, 1e-3), s.thin);
            comp = mix(1.0, 1.0 / ge, P.misc.z);
        }
        l.t = t * under * comp;
        l.tint = s.base * l.t;
        l.e_glass = t * select(fresnel_dielectric(nov, l.eta), fresnel_dielectric_thin(nov, s.ior), s.thin);
        wt = under * (l.e_glass + (t - l.e_glass) * dot(s.base, vec3<f32>(0.3, 0.6, 0.1)));
    }
    let total = (ws + wd) * under + l.e_coat + wt;
    l.p_coat = l.e_coat / max(total, 1e-6);
    l.p_trans = wt / max(total, 1e-6);
    return l;
}

// The microfacet terms of the specular lobes (a2 = alpha^2, alpha = roughness^2: Burley 2012).
// The GGX (Trowbridge-Reitz) distribution of microfacet normals: Walter et al., "Microfacet Models for Refraction
// through Rough Surfaces", EGSR 2007, eq. 33, written over cos(theta_h): a2 / (pi ((n.h)^2 (a2 - 1) + 1)^2), the
// denominator arranged as in Lagarde & de Rousiers 2014, Listing 2 (`D_GGX`). (In f32 a mirror's a2, 1.6e-7 at the
// roughness floor of 0.02, is a few steps of n.h below 1: light samples see such a lobe coarsely whatever the
// arrangement; BSDF samples divide by the same D.)
fn d_ggx(a2: f32, noh: f32) -> f32 {
    let d = (noh * a2 - noh) * noh + 1.0;
    return a2 / (PI * d * d);
}

// The visibility V = G2 / (4 n.v n.l) of the height-correlated Smith masking-shadowing for GGX (Heitz, "Understanding
// the Masking-Shadowing Function in Microfacet-Based BRDFs", JCGT 2014: G2 = 1 / (1 + Lambda(v) + Lambda(l)), which is
// V = 0.5 / (n.l sqrt(a2 + (1 - a2) (n.v)^2) + n.v sqrt(a2 + (1 - a2) (n.l)^2))), with each square root
// sqrt(a2 + (1 - a2) c^2) replaced by alpha + (1 - alpha) c, exact at c = 0, c = 1, alpha = 0 and alpha = 1: the
// denominator becomes a blend of 2 n.l n.v and n.l + n.v by alpha (Hammon, "PBR Diffuse Lighting for GGX+Smith
// Microsurfaces", GDC 2017; Filament, `V_SmithGGXCorrelated_Fast`, Apache-2.0,
// https://github.com/google/filament/blob/main/shaders/src/surface_brdf.fs). No square root over the directions; the
// one here turns the lobes' a2 back into alpha. (lib.rs `specular_albedo` and `glass_energy` integrate this form.)
fn vis_smith_joint_approx(a2: f32, nov: f32, nol: f32) -> f32 {
    return 0.5 / max(mix(2.0 * nol * nov, nol + nov, sqrt(a2)), 1e-7);
}

// Fresnel reflectance by Schlick's approximation ("An Inexpensive BRDF Model for Physically-based Rendering", 1994)
// with a reflectance at grazing incidence: f0 + (f90 - f0) (1 - v.h)^5.
fn f_schlick(f0: vec3<f32>, f90: vec3<f32>, voh: f32) -> vec3<f32> {
    let c = 1.0 - voh;
    let c2 = c * c;
    return f0 + (f90 - f0) * (c2 * c2 * c);
}

// BSDF * NoL with the specular lobe scaled (per-light specular scale)
fn eval_bsdf_k(s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>, k: f32) -> vec3<f32> {
    let nol = dot(s.n, l);
    let nov = max(dot(s.n, v), 1e-4);
    if (two_sided(lb) && nol < 0.0 && dot(s.ng, l) < 0.0) {
        split_frac = vec3<f32>(1.0);
        return dielectric_t(s, lb, v, l, nov, -nol);
    }
    if (nol <= 0.0 || dot(s.ng, l) <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(v + l);
    let noh = max(dot(s.n, h), 0.0);
    let voh = max(dot(v, h), 0.0);
    let dv = d_ggx(lb.a2, noh) * vis_smith_joint_approx(lb.a2, nov, nol);
    var spec = dv * f_schlick(lb.f0, lb.f90, voh) * lb.w * k;
    // (The dielectric's reflection: lb.t holds the coat's share already, so it joins after the coat's layering.)
    var glass = 0.0;
    if (has(F_GLASS) && lb.t > 0.0) {
        let fg = select(fresnel_dielectric(voh, lb.eta), fresnel_dielectric_thin(voh, s.ior), s.thin);
        glass = lb.t * fg * dv * k;
    }
    var diff = lb.diffuse * (1.0 / PI) * lb.kd;
    if (has(F_COAT) && lb.coat > 0.0) {
        let ca2 = lb.coat_alpha * lb.coat_alpha;
        let coat = d_ggx(ca2, noh) * vis_smith_joint_approx(ca2, nov, nol) * f_schlick(vec3<f32>(0.04), vec3<f32>(1.0), voh).x * lb.coat * k;
        diff *= 1.0 - lb.e_coat;
        spec = spec * (1.0 - lb.e_coat) + vec3<f32>(coat);
    }
    spec += vec3<f32>(glass);
    split_frac = spec / max(diff + spec, vec3<f32>(1e-12));
    return (diff + spec) * nol;
}

// BSDF * NoL
fn eval_bsdf(s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    return eval_bsdf_k(s, lb, v, l, 1.0);
}

fn g1(a2: f32, nov: f32) -> f32 {
    return 2.0 * nov / (nov + sqrt(a2 + (1.0 - a2) * nov * nov));
}

fn pdf_bsdf(s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>) -> f32 {
    let nol = dot(s.n, l);
    var pg = 0.0;
    if (has(F_GLASS) && lb.p_trans > 0.0) { pg = pdf_dielectric(s, lb, v, l); }
    if (nol <= 0.0) { return pg; }
    let nov = max(dot(s.n, v), 1e-4);
    let h = normalize(v + l);
    let noh = max(dot(s.n, h), 0.0);
    let voh = max(dot(v, h), 1e-6);
    let dv = g1(lb.a2, nov) * voh * d_ggx(lb.a2, noh) / nov;
    let ps = dv / (4.0 * voh);
    let pd = nol / PI;
    var pc = 0.0;
    if (has(F_COAT) && lb.coat > 0.0) {
        let ca2 = lb.coat_alpha * lb.coat_alpha;
        pc = g1(ca2, nov) * d_ggx(ca2, noh) / (4.0 * nov);
    }
    // (Smooth glass's transmission is a delta lobe, without a density: its samples only lower the others' share.)
    return pg + lb.p_coat * pc + (1.0 - lb.p_coat - lb.p_trans) * (lb.p_spec * ps + (1.0 - lb.p_spec) * pd);
}

// MIS weight of a light sample (solid-angle pdf `pdf_l`) against BSDF sampling. A_CUTOUT_PATHS: light that reached
// the sample through a cutout (`shadow_hole`) is light this vertex's BSDF ray cannot bring, a cutout being opaque to
// it, unless it is a specular or coat sample that keeps the path mirror-like (`mirror_path`). The sample takes the
// BSDF ray's weight for the rest: 1 - (the share of pdf_bsdf that still tests cutouts) x (the BSDF ray's weight).
// (Until 2026-11-15 the weight was the plain heuristic: under a card cut out everywhere a uniform sky lit a Lambert
// plane with 18 % of its light.)
fn light_mis(pdf_l: f32, s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>) -> f32 {
    if (nee_alone) { return 1.0; }
    let pb = pdf_bsdf(s, lb, v, l);
    let w = power_heuristic(pdf_l, pb);
    if (!approx(A_CUTOUT_PATHS) || !has(F_MASKED) || !shadow_hole) { return w; }
    var see = 0.0;
    if ((cur_depth == 0u || mirror_path) && s.roughness < MIRROR_ROUGHNESS && pb > 0.0) {
        // pdf_bsdf's specular and coat terms.
        let nov = max(dot(s.n, v), 1e-4);
        let h = normalize(v + l);
        let noh = max(dot(s.n, h), 0.0);
        var p = (1.0 - lb.p_coat - lb.p_trans) * lb.p_spec * g1(lb.a2, nov) * d_ggx(lb.a2, noh) / (4.0 * nov);
        if (has(F_COAT) && lb.coat > 0.0) {
            let ca2 = lb.coat_alpha * lb.coat_alpha;
            p += lb.p_coat * g1(ca2, nov) * d_ggx(ca2, noh) / (4.0 * nov);
        }
        if (has(F_GLASS) && lb.p_trans > 0.0) { p += pdf_dielectric(s, lb, v, l); }
        see = min(p / pb, 1.0);
    }
    return 1.0 - see * (1.0 - w);
}

fn basis(n: vec3<f32>) -> mat3x3<f32> {
    let sgn = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sgn + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
    let bt = vec3<f32>(b, sgn + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

// Heitz 2018 VNDF sampling (isotropic), returns world-space half vector.
fn sample_vndf(v: vec3<f32>, tbn: mat3x3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vl = transpose(tbn) * v;
    let vh = normalize(vec3<f32>(alpha * vl.x, alpha * vl.y, vl.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(lensq), lensq > 0.0);
    let t2 = cross(vh, t1);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(1.0 - p1 * p1) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    let hl = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
    return tbn * hl;
}

// A direction by the BSDF's lobes (`pdf_bsdf` its density; which lobe: sampled_spec, sampled_trans). The zero vector:
// no sample (every value and density of it is 0).
fn sample_bsdf(s: Surface, lb: Lobes, v: vec3<f32>) -> vec3<f32> {
    let tbn = basis(s.n);
    let r = rng4(rng_dim(D_BSDF));
    sampled_trans = false;
    if (has(F_COAT) || has(F_GLASS)) {
        let u = r.x;
        if (u < lb.p_coat) {
            sampled_spec = true;
            return reflect(-v, sample_vndf(v, tbn, lb.coat_alpha, r.z, r.w));
        }
        if (u < lb.p_coat + lb.p_trans) {
            // The dielectric: a visible microfacet normal; reflected off it, or refracted through it (smooth glass:
            // through the shading normal; thin-walled glass: straight through or mirrored across s.n without bending).
            let h = sample_vndf(v, tbn, s.roughness * s.roughness, r.z, r.w);
            var m = s.n;
            if (lb.rough_t) { m = h; }
            let cm = max(dot(v, m), 1e-4);
            let rl = reflect(-v, h);
            if (s.thin) {
                let fm = fresnel_dielectric_thin(cm, s.ior);
                sampled_spec = u - lb.p_coat < fm * lb.p_trans;
                if (sampled_spec) {
                    return select(rl, vec3<f32>(0.0), dot(rl, s.n) <= 0.0);
                }
                sampled_trans = true;
                let tl = select(-v, rl - 2.0 * dot(rl, s.n) * s.n, lb.rough_t);
                return select(tl, vec3<f32>(0.0), dot(tl, s.n) >= 0.0);
            }
            let t = refract(-v, m, 1.0 / lb.eta);
            sampled_spec = u - lb.p_coat < fresnel_dielectric(cm, lb.eta) * lb.p_trans || all(t == vec3<f32>(0.0));
            // A ray reflected under the surface, or refracted and still above it, is one the microfacets' masking
            // stops: no sample.
            if (sampled_spec) {
                return select(rl, vec3<f32>(0.0), dot(rl, s.n) <= 0.0);
            }
            sampled_trans = true;
            return select(t, vec3<f32>(0.0), dot(t, s.n) >= 0.0);
        }
    }
    sampled_spec = r.y < lb.p_spec;
    if (sampled_spec) {
        let h = sample_vndf(v, tbn, s.roughness * s.roughness, r.z, r.w);
        return reflect(-v, h);
    }
    let rr = sqrt(r.z);
    let phi = 2.0 * PI * r.w;
    return tbn * vec3<f32>(rr * cos(phi), rr * sin(phi), sqrt(max(0.0, 1.0 - rr * rr)));
}

// ------------------------------------------------------------------------------------------------
// Environment

fn env_uv(d: vec3<f32>) -> vec2<f32> {
    let u = atan2(d.x, -d.z) / (2.0 * PI) + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return vec2<f32>(u, v);
}

fn env_radiance(d: vec3<f32>) -> vec3<f32> {
    if (P.env.x < 0.5) { return P.sky_color.rgb; }
    return textureSampleLevel(env_tex, samp, env_uv(d), 0.0).rgb;
}

fn env_pdf(d: vec3<f32>) -> f32 {
    if (P.env.x < 0.5) { return 1.0 / (4.0 * PI); }
    let w = u32(P.env.y); let h = u32(P.env.z);
    let uv = env_uv(d);
    let x = min(u32(uv.x * f32(w)), w - 1u);
    let y = min(u32(uv.y * f32(h)), h - 1u);
    @if(!strict) let row_p = env_cdf_at(y) - select(0.0, env_cdf_at(y - 1u), y > 0u);
    @if(strict) let row_p = env_cdf_at(y) - select(0.0, env_cdf_at(max(y, 1u) - 1u), y > 0u);
    let base = h + y * w;
    @if(!strict) let col_p = env_cdf_at(base + x) - select(0.0, env_cdf_at(base + x - 1u), x > 0u);
    @if(strict) let col_p = env_cdf_at(base + x) - select(0.0, env_cdf_at(base + max(x, 1u) - 1u), x > 0u);
    let sin_t = sin((f32(y) + 0.5) / f32(h) * PI);
    return row_p * col_p * f32(w) * f32(h) / (2.0 * PI * PI * max(sin_t, 1e-4));
}

fn lower_bound(start: u32, count: u32, x: f32) -> u32 {
    var lo = 0u;
    var hi = count;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (env_cdf_at(start + mid) < x) { lo = mid + 1u; } else { hi = mid; }
    }
    return min(lo, count - 1u);
}

fn sample_env(rd: u32) -> vec3<f32> {
    let u4 = rng4(rd);
    if (P.env.x < 0.5) {
        let z = 1.0 - 2.0 * u4.x;
        let r = sqrt(max(0.0, 1.0 - z * z));
        let phi = 2.0 * PI * u4.y;
        return vec3<f32>(r * cos(phi), z, r * sin(phi));
    }
    let w = u32(P.env.y); let h = u32(P.env.z);
    let y = lower_bound(0u, h, u4.x);
    let x = lower_bound(h + y * w, w, u4.y);
    let u = (f32(x) + u4.z) / f32(w);
    let v = (f32(y) + u4.w) / f32(h);
    let theta = v * PI;
    let phi = (u - 0.5) * 2.0 * PI;
    return vec3<f32>(sin(theta) * sin(phi), cos(theta), -sin(theta) * cos(phi));
}

// 只改表面采样的提议分布。共面的点回退原分布，前后向使用同一着色点而非偏移的阴影原点。
fn aperture_mix(x: vec3<f32>) -> f32 {
    if (P.aperture[0].w <= 0.0) { return 0.0; }
    let n = normalize(cross(P.aperture[1].xyz, P.aperture[2].xyz));
    return select(0.0, P.aperture[0].w, abs(dot(P.aperture[0].xyz - x, n)) > 1e-4);
}
fn surface_env_pdf(x: vec3<f32>, d: vec3<f32>) -> f32 {
    let a = aperture_mix(x);
    let base = (1.0 - a) * env_pdf(d);
    if (a == 0.0) { return base; }
    let u = P.aperture[1]; let v = P.aperture[2];
    let n = cross(u.xyz, v.xyz);
    let denom = dot(n, d);
    if (denom == 0.0) { return base; }
    let delta = P.aperture[0].xyz - x;
    let t = dot(n, delta) / denom;
    if (t <= 0.0) { return base; }
    let local = d * t - delta;
    if (abs(dot(local, u.xyz)) * u.w > 1.0 || abs(dot(local, v.xyz)) * v.w > 1.0) { return base; }
    // dA 到 dω：r²/(A |cos|)，A = 4 |u × v|。
    return base + a * t * t / (4.0 * abs(denom));
}
fn sample_surface_env(x: vec3<f32>, rd: u32) -> vec3<f32> {
    let a = aperture_mix(x);
    if (a > 0.0 && rng1(rng_sub(rd, 0x6a01u)) < a) {
        let uv = rng2(rd) * 2.0 - 1.0;
        return normalize(P.aperture[0].xyz - x + uv.x * P.aperture[1].xyz + uv.y * P.aperture[2].xyz);
    }
    return sample_env(rd);
}

fn power_heuristic(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    return a2 / max(a2 + b * b, 1e-20);
}

fn non_finite(v: vec3<f32>) -> bool {
    let b = bitcast<vec3<u32>>(v) & vec3<u32>(0x7fffffffu);
    return any(b >= vec3<u32>(0x7f800000u));
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn offset_origin(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return p + n * (1e-4 * max(1.0, max(abs(p.x), max(abs(p.y), abs(p.z)))));
}

// What a BSDF-sampled ray (solid-angle pdf `pdf`; 0 = the camera ray, no MIS) that left the scene brings back: the
// environment and the directional lights' disks, MIS-weighted against their sampling in `direct_light`.
fn sky_mis(d: vec3<f32>, pdf: f32) -> vec3<f32> {
    return sky_mis_from(d, pdf, vec4<f32>(0.0));
}
fn sky_mis_from(d: vec3<f32>, pdf: f32, origin: vec4<f32>) -> vec3<f32> {
    // three.js scene.background: what camera rays (and paths bent straight through glass) see where nothing is.
    // 正值是纯色背景；零和负值分别代表原始天球与相机曝光补偿。
    if (P.background.w > 0.0 && pdf <= 0.0) { return P.background.rgb; }
    var wgt = 1.0;
    if (pdf > 0.0 && P.counts2.y != 0u) {
        var p_env = env_pdf(d);
        if (origin.w > 0.0 && P.aperture[0].w > 0.0) { p_env = surface_env_pdf(origin.xyz, d); }
        wgt = power_heuristic(pdf, p_env);
    }
    var c = env_radiance(d) * wgt;
    // (On a planet the camera sees the bake itself: space, the limb, black below the dipped horizon.)
    if (has(F_AERIAL) && pdf <= 0.0 && P.aerial.w <= 0.0) { c = aerial_light(d); }
    if (pdf > 0.0) { c += sun_disks(d, pdf); }
    return c;
}

// Only a primary miss (or seeing the backdrop through glass) applies the display gain.
fn camera_sky(d: vec3<f32>) -> vec3<f32> {
    return sky_mis(d, 0.0) * select(1.0, -P.background.w, P.background.w < 0.0);
}

// The directional lights' disks a BSDF ray (pdf `pdf`) falls in, MIS-weighted against their cones' sampling.
fn sun_disks(d: vec3<f32>, pdf: f32) -> vec3<f32> {
    var c = vec3<f32>(0.0);
    for (var i = 0u; i < P.counts2.x; i++) {
        let li = light_at(i);
        if (dot(d, -li.dir.xyz) >= li.dir.w) {
            let omega = 2.0 * PI * (1.0 - li.dir.w);
            c += (li.color.rgb / omega) * power_heuristic(pdf, 1.0 / omega);
        }
    }
    return c;
}

// What light sampling reads of an emitter's attributes (UVs, material, object), as shading has them at a hit of it:
// its triangle's, with its instance's object. (Not the normals and the tangent, which stay the mesh's:
// a light sample reads none, and placing them is work a sample. Its texel density is from the list's own edges.)
fn emitter_attrs(em: EmitterTri) -> TriAttr {
    var a = tri_data(em.tri, em.inst, em.part).a;
    if (has(F_INST) && em.inst != NO_INST) { a.x = inst_x(instance_at(em.inst).info, a.x); }
    return a;
}

// A mesh's triangle's index in its section. Hardware traversal: from the section's first triangle (the instance's
// row for it, the word a hit's triangle is found by: trace_hw.wgsl `hit_tri`). Software traversal's units: its
// leaf's id (a tree has a mesh's triangles in its own order).
@if(hwrt) fn hit_rank(h: Hit, rows: u32) -> u32 { return h.tri - row_word(rows, h.part, 1u); }
@if(!hwrt) fn hit_rank(h: Hit, rows: u32) -> u32 { return leaf_id(h.tri, 1u); }

// The MIS weight of a BSDF ray's (pdf `pdf`) hit on an emitter against light sampling in `direct_light`: by the
// density light sampling has for the point, the probability it picks the emitter (`emitter_pmf`, at the vertex the
// ray left) over the triangle's area. One it never picks (no entry, no weight: switched off, culled, a procedural
// surface) is the BSDF ray's alone.
fn hit_emitter_index(hit: Hit) -> u32 {
    if (hit.tri == 0xffffffffu || is_proc(hit) || !has(F_INST) || !emitters_on()) { return NO_EMITTER; }
    // The hit triangle's emitter: its index in its section, counted from the section's first entry (its instance's
    // row's; none: it is not light-sampled).
    let rows = instance_at(hit.inst).info.w;
    let first = row_word(rows, hit.part, 2u);
    if (first == NO_EMITTER) { return NO_EMITTER; }
    return first + hit_rank(hit, rows);
}
fn emit_mis(hit: Hit, d: vec3<f32>, pdf: f32) -> f32 {
    let entry = hit_emitter_index(hit);
    if (entry == NO_EMITTER) { return 1.0; }
    let em = emitter_tri_at(entry);
    let cr = cross(em.e1, em.e2);
    let area = 0.5 * length(cr);
    let cos_l = abs(dot(normalize(cr), d));
    let sel = emitter_pmf(entry, em, mis_x, mis_n);
    if (!(sel > 0.0)) { return 1.0; }
    return power_heuristic(pdf, sel / max(area, 1e-12) * hit.t * hit.t / max(cos_l, 1e-6));
}

// Light LOD factor of an emitter (lib.rs emitter_lod): the emitter CDF's weights carry it, so every pdf of an
// emitter point does too. Moving ones have none (lib.rs EmitterTri::moves).
fn emitter_lod(em: EmitterTri) -> f32 {
    if (P.light_lod.w <= 0.0 || (em.code & EMITTER_MOVES) != 0u) { return 1.0; }
    let c = em.v0 + (em.e1 + em.e2) / 3.0;
    let k = P.light_lod.w / max(distance(c, P.light_lod.xyz), P.light_lod.w);
    return k * k;
}

// ------------------------------------------------------------------------------------------------
// Direct lighting (NEE)

struct LS { c: vec3<f32>, l: vec3<f32>, sl: vec3<f32>, dist: f32 };

// Point / spot light seen from x: punctual intensity x attenuation (unshadowed), direction to the light centre `l`,
// and a shadow ray toward a point sampled on the light's sphere (soft shadows).
// 原始角表位于实际灯列表之后，以 Light 为对齐单位；两种绑定布局共用 light_at。
fn web_value(base: u32, i: u32) -> f32 {
    let t = light_at(base + i / 20u);
    let c = i % 4u;
    switch ((i % 20u) / 4u) {
        case 0u: { return t.pos[c]; }
        case 1u: { return t.dir[c]; }
        case 2u: { return t.color[c]; }
        case 3u: { return t.ext[c]; }
        default: { return t.x[c]; }
    }
}
fn web_interval(base: u32, start: u32, count: u32, a: f32) -> vec2<f32> {
    if (count == 1u) { return vec2<f32>(0.0); }
    var lo = 0u;
    var hi = count - 1u;
    while (hi > lo + 1u) {
        let mid = (hi + lo) / 2u;
        if (web_value(base, start + mid) <= a) { lo = mid; } else { hi = mid; }
    }
    let p = web_value(base, start + lo);
    let q = web_value(base, start + hi);
    return vec2<f32>(f32(lo), clamp((a-p)/(q-p), 0.0, 1.0));
}
fn web_atan(y: f32, x: f32) -> f32 {
    if (x == 0.0 && y == 0.0) { return 0.0; }
    return degrees(atan2(y,x));
}
fn web_intensity(li: Light, ray: vec3<f32>) -> f32 {
    let base = u32(li.x.w);
    let head = light_at(base).pos;
    let nv = u32(head.y);
    let nh = u32(head.z);
    let forward = li.dir.xyz;
    let right = li.ext.xyz;
    let up = cross(right,forward);
    let a = dot(ray,right);
    let b = dot(ray,up);
    let z = dot(ray,forward);
    let h0 = web_value(base,4u+nv);
    let h1 = web_value(base,3u+nv+nh);
    let v0 = web_value(base,4u);
    let v1 = web_value(base,3u+nv);
    var v = web_atan(length(vec2<f32>(a,b)),z);
    var h = web_atan(b,a);
    if (head.x == 1.0) {
        if (h < 0.0) { h += 360.0; }
        if (nh == 1u) { h = h0; }
        else if (h0 == 90.0) {
            if (h < 90.0) { h = 180.0-h; }
            if (h > 270.0) { h = 540.0-h; }
        } else if (h1 <= 180.0) {
            h = min(h,360.0-h);
            if (h1 == 90.0) { h = min(h,180.0-h); }
        }
    } else {
        if (z < 0.0) { return 0.0; }
        if (head.x == 2.0) {
            h = web_atan(a,length(vec2<f32>(b,z)));
            v = web_atan(b,z);
        } else {
            h = web_atan(a,z);
            v = web_atan(b,length(vec2<f32>(a,z)));
        }
        if (v0 == 0.0) { v = abs(v); }
        if (h0 == 0.0) { h = abs(h); }
    }
    if (v < v0 || v > v1 || h < h0 || h > h1) { return 0.0; }
    let vi = web_interval(base,4u,nv,v);
    let hi = web_interval(base,4u+nv,nh,h);
    let i = 4u+nv+nh+u32(hi.x)*nv+u32(vi.x);
    let j = i + select(nv,0u,nh == 1u);
    let intensity = mix(mix(web_value(base,i),web_value(base,i+1u),vi.y),mix(web_value(base,j),web_value(base,j+1u),vi.y),hi.y);
    if (head.w == 0.0) { return intensity; }
    let outer = web_value(base, u32(head.w));
    let inner = web_value(base, u32(head.w)+1u);
    if (outer == inner) { return select(0.0,intensity,z >= outer); }
    return intensity * smoothstep(outer,inner,z);
}
fn local_light(li: Light, x: vec3<f32>, u: vec2<f32>) -> LS {
    if (u32(li.pos.w) == 3u) {
        // Rect (UE RectLight): uniform point on the rectangle; luminance x area x cos_light / d^2 (Lambertian),
        // cut beyond the barn-door angle.
        let n = li.dir.xyz;
        let ux = li.ext.xyz;
        let uy = normalize(cross(n, ux)) * li.dir.w;
        let lp = li.pos.xyz + ux * (2.0 * u.x - 1.0) + uy * (2.0 * u.y - 1.0);
        let dl = lp - x;
        let d2 = max(dot(dl, dl), 1e-8);
        let dist = sqrt(d2);
        let l = dl / dist;
        let cos_l = dot(n, -l);
        var k = 0.0;
        if (cos_l > 0.0) {
            let area = 4.0 * length(ux) * li.dir.w;
            k = area * cos_l / d2 * smoothstep(li.x.z - 0.04, li.x.z + 0.04, cos_l);
            let range = li.color.w;
            if (range > 0.0) {
                let q = d2 / (range * range);
                let win = clamp(1.0 - q * q, 0.0, 1.0);
                k *= win * win;
            }
        }
        return LS(li.color.rgb * k, l, l, dist);
    }
    var lp = li.pos.xyz;
    let radius = li.dir.w;
    if (radius > 0.0) {
        let z = 1.0 - 2.0 * u.x;
        let r = sqrt(max(0.0, 1.0 - z * z));
        let phi = 2.0 * PI * u.y;
        lp += radius * vec3<f32>(r * cos(phi), r * sin(phi), z);
    }
    let dl = li.pos.xyz - x;
    let d2 = max(dot(dl, dl), 1e-8);
    let l = dl * inverseSqrt(d2);
    var atten = 1.0 / d2;
    let range = li.color.w;
    if (range > 0.0) {
        let q = d2 / (range * range);
        let win = clamp(1.0 - q * q, 0.0, 1.0);
        atten *= win * win;
    }
    if (u32(li.pos.w) == 4u) {
        atten *= web_intensity(li,-l);
    } else if (u32(li.pos.w) == 2u) {
        // The cone: nothing outside its half angle (ext.x its cosine), all of the light inside the inner cone, and
        // between them linear in the cosine of the angle from the axis (ext.y = 1 / the two cosines' difference),
        // squared: the angular attenuation of glTF 2.0 KHR_lights_punctual (its reference code, which is `getAngleAtt`
        // of Lagarde & de Rousiers, "Moving Frostbite to Physically Based Rendering", SIGGRAPH 2014 course notes,
        // Listing 4). The inner cone from `penumbra`: scene.rs `spot_cone`.
        let cone = clamp((dot(-l, li.dir.xyz) - li.ext.x) * li.ext.y, 0.0, 1.0);
        atten *= cone * cone;
    }
    let ls = lp - x;
    let dist = max(length(ls), 1e-6);
    return LS(li.color.rgb * atten, l, ls / dist, dist);
}

// Local lights (after the directional ones; unshadowed before shadowed, P.counts2.w = first shadowed). At camera-ray
// hits every unshadowed light is evaluated exactly, as UE's deferred lights are (no sampling noise), and the shadowed
// ones too when there are few (one shadow ray each). Otherwise: resampled importance sampling (Talbot 2005) of RIS_M
// uniform candidates by unshadowed contribution, then one shadow ray. `vol` = in-scattering in the fog (phase
// function) instead of the surface BSDF. Surface results add their specular part to `dl_spec`.
// Light tiles (live; what guides MegaLights' draws and RTXPT's): each camera pixel reports the local light its
// resampled shadow ray found (direct_out's w: `lt_fb`, a light-table index; LT_NONE: none), live.wgsl `light_tiles`
// makes each 8 x 8 tile's reports a list in `light_lists` (the lights found, each once: index, reports; ascending;
// the last vec4 their number), and the next frame's paths take resampling candidates
// from the list of the tile their camera hit was seen in then (`lt_list_start`: where the point was, through that
// frame's camera), spread over it without repeats (all of it when it is short). The candidates drawn uniformly, as
// before, then stand for the lights the list lacks (`lt_in_list`). A list is a guide: whatever it holds the estimate
// is the same sum, so one gone stale (the table reordered, a surface newly in view) costs noise, not light.
// Compiled in for scenes whose shadow-casting local lights are resampled (F_LISTS). (LT_TILE, LT_LIST, LT_NONE:
// records.wgsl.)
var<private> lt_list: u32;
var<private> lt_list_n: u32;
var<private> lt_fb: u32;

fn fast_bsdf_lum(n: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, l: vec3<f32>, base_lum: f32, rough: f32, metal: f32, spec: f32, spec_scale: f32, two_side: bool) -> f32 {
    let nol = select(dot(n, l), abs(dot(n, l)), two_side);
    if (nol <= 0.0 || (!two_side && dot(ng, l) <= 0.0)) { return 0.0; }
    let kd = base_lum * (1.0 - metal) * (1.0 / PI);
    var ks = 0.0;
    if (spec_scale > 0.0) {
        let h_raw = v + l;
        let h2 = dot(h_raw, h_raw);
        if (h2 > 1e-12) {
            let h = h_raw * inverseSqrt(h2);
            let r = max(rough, 0.04);
            let a2 = r * r * r * r;
            let f0 = mix(0.08 * spec, base_lum, metal);
            let u = 1.0 - clamp(dot(v, h), 0.0, 1.0);
            let u2 = u * u;
            let fr = f0 + (1.0 - f0) * (u2 * u2 * u);
            let nov = max(select(dot(n, v), abs(dot(n, v)), two_side), 1e-4);
            ks = spec_scale * fr * d_ggx(a2, max(select(dot(n, h), abs(dot(n, h)), two_side), 0.0)) * vis_smith_joint_approx(a2, nov, nol);
        }
    }
    return (kd + ks) * nol;
}

const JSPEC_VECS: u32 = 2u;
fn jspec_at(pix: u32) -> u32 {
    return 9u * (P.ltile2.w >> 7u) + pix * JSPEC_VECS;
}
fn jspec_on() -> bool {
    if (!LIVE || !approx(A_PATH_REG) || P.motion.y <= 0.5 || P.misc.w >= 0.5 || (P.ltile2.w & 16u) == 0u) { return false; }
    return res_len() >= 9u * (P.ltile2.w >> 7u) + JSPEC_VECS * P.size.x * P.size.y;
}
fn jspec_none(pix: u32) {
    let at = jspec_at(pix);
    res_store(at, vec4<f32>(0.0));
    res_store(at + 1u, vec4<f32>(0.0));
}

// The list of the tile that point `p` (the camera hit, where it was when the lists were built) was seen in then, and
// how many lights it holds: the nearest tile's when it was off screen, none when it was behind the camera.
fn lt_list_start(p: vec3<f32>) {
    lt_list_n = 0u;
    if (!LIVE || P.ltile.x == 0u) { return; }
    let d = p - P.lt_cam[0].xyz;
    let z = dot(d, P.lt_cam[1].xyz);
    if (z <= 1e-4) { return; }
    let ndc = vec2<f32>(dot(d, P.lt_cam[2].xyz) / (z * P.lt_cam[0].w * P.lt_cam[1].w), dot(d, P.lt_cam[3].xyz) / (z * P.lt_cam[0].w));
    let q = vec2<u32>(clamp(film_history_pixel(ndc), vec2<f32>(0.0), vec2<f32>(P.ltile2.xy - 1u)));
    let c = q + vec2<u32>(P.ltile.z & 0xffffu, P.ltile.z >> 16u);
    lt_list = ((c.y / LT_TILE) * P.ltile.y + c.x / LT_TILE) * LT_LIST;
    if (lt_list + LT_LIST > lists_len()) { return; }
    lt_list_n = min(u32(list_load(lt_list + LT_LIST - 1u).x), LT_LIST - 1u);
}

// Whether the pixel's list holds light `i`.
fn lt_in_list(i: u32) -> bool {
    var lo = 0u;
    var hi = lt_list_n;
    for (var k = 0u; k < 7u; k++) {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2u;
        let km = u32(list_load(lt_list + mid).x);
        if (km == i) { return true; }
        if (km < i) { lo = mid + 1u; } else { hi = mid; }
    }
    return false;
}

// A shadow ray's origin toward l at a surface: on the side l leaves it from (`o`: the near side's, as computed once).
// Only a surface that lets light through has a value for the far side, so only a kernel with glass has the code
// (in every kernel, at its five inlined sites, it cost Bistro's trace 4 %).
fn light_origin(s: Surface, o: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    if (has(F_GLASS) && dot(l, s.ng) < 0.0) { return offset_origin(s.p, -s.ng); }
    return o;
}

struct LocalCand {
    idx: u32,
    uv: vec2<f32>,
    ph: f32,
    w: f32,
    ls: LS,
};

struct ShadeOut {
    rgb: vec3<f32>,
    ok: bool,
};

fn draw_local_ris(s: Surface, v: vec3<f32>, x: vec3<f32>, vol: bool, first: u32, count: u32, m_cand: u32, use_bsdf: bool, s_two: bool, rd: u32) -> LocalCand {
    // With the pixel's list (light tiles), `nt` candidates more come from it, one in each `step` of its lights, and
    // the uniform ones keep the lights it lacks. A uniform candidate stands for count / m_cand lights (weight 1 here,
    // the factor applied at the end, as without a list), one of the list's for `step` (`listed`, relative to that).
    var nt = 0u;
    if (has(F_LISTS) && !vol && lt_list_n > 0u) {
        nt = min(select(P.ltile.w / 2u, P.ltile.w, seen_directly()), lt_list_n);
        if ((P.procs.x & 1u) != 0u && m_cand < RIS_M) { nt = min(nt, m_cand); }
    }
    let step = f32(lt_list_n) / f32(max(nt, 1u));
    let listed = step * f32(m_cand) / f32(count);
    var at = 0.0;
    if (nt > 0u) { at = rng1(rng_sub(rd ^ 0x80000000u, 0x2000u)); }
    var wsum = 0.0;
    var pick = 0u;
    var pick_ph = 0.0;
    var pick_ls: LS;
    var pick_uv = vec2<f32>(0.0);
    let s_blum = max(luminance(s.base), 0.02);
    for (var k = 0u; k < m_cand + nt; k++) {
        var r4: vec4<f32>;
        var idx: u32;
        var stands = 1.0;
        if (k < m_cand) {
            r4 = rng4(rng_sub(rd ^ 0x80000000u, k));
            idx = first + min(u32(r4.x * f32(count)), count - 1u);
        } else {
            r4 = rng4(rng_sub(rd ^ 0x80000000u, 0x1000u + k));
            idx = u32(list_load(lt_list + min(u32((f32(k - m_cand) + at) * step), lt_list_n - 1u)).x);
            if (idx < first || idx >= first + count) { continue; }
            stands = listed;
        }
        let uv_k = select(r4.yz, pair_unpack(pair_pack(r4.y, r4.z, 12u), 12u), use_bsdf);
        let li_k = light_at(idx);
        let ls = local_light(li_k, x, uv_k);
        var ph = luminance(ls.c);
        if (use_bsdf) {
            ph *= fast_bsdf_lum(s.n, s.ng, v, ls.l, s_blum, s.roughness, s.metallic, s.specular, li_k.x.y, s_two);
        } else if (vol) {
            ph *= li_k.x.x;
        } else if (s_two) {
            ph *= abs(dot(s.n, ls.l));
        } else {
            ph *= max(dot(s.n, ls.l), 0.0) + 0.05 * max(dot(s.ng, ls.l), 0.0);
        }
        if (ph <= 0.0) { continue; }
        if (nt > 0u && k < m_cand && lt_in_list(idx)) { continue; }
        let w = ph * stands;
        wsum += w;
        if (r4.w * wsum < w) {
            pick = idx;
            pick_ph = ph;
            pick_ls = ls;
            pick_uv = uv_k;
        }
    }
    let w_final = select(0.0, wsum * f32(count) / (f32(m_cand) * pick_ph), pick_ph > 0.0);
    return LocalCand(pick, pick_uv, pick_ph, w_final, pick_ls);
}

fn shade_local_sample(s: Surface, lb: Lobes, v: vec3<f32>, o: vec3<f32>, vol: bool, d: vec3<f32>, idx: u32, ls: LS, w_final: f32, rd: u32) -> ShadeOut {
    return shade_local(s, lb, v, o, vol, d, idx, ls, w_final, rng_sub(rd, 0xffffffffu), true);
}

fn shade_local(s: Surface, lb: Lobes, v: vec3<f32>, o: vec3<f32>, vol: bool, d: vec3<f32>, idx: u32, ls: LS, w_final: f32, vis_dim: u32, resampled: bool) -> ShadeOut {
    if (!(w_final > 0.0)) { return ShadeOut(vec3<f32>(0.0), false); }
    let li = light_at(idx);
    var f: vec3<f32>;
    var c: vec3<f32>;
    if (vol) { c = ls.c * hg_phase(P.vol.y, dot(ls.l, d)) * li.x.x; }
    else { f = eval_bsdf_k(s, lb, v, ls.l, li.x.y); c = ls.c * f; }
    // 精确逐灯按 BSDF 判定，重采样按实际贡献判定；只有后者写灯砖反馈。
    if (any(select(f, c, resampled) > vec3<f32>(0.0))) {
        let vis = light_vis(li.ext.w >= 0.5, light_origin(s, o, ls.l), ls.sl, ls.dist * 0.999, vis_dim);
        if (any(vis > vec3<f32>(0.0))) {
            let r = c * tr3(vis) * w_final;
            if (!vol) { dl_spec += r * split_frac; }
            // The light tiles' report: the light the camera hit's ray found.
            if (resampled && has(F_LISTS) && !vol && cur_depth == 0u) { lt_fb = idx; }
            return ShadeOut(r, true);
        }
    }
    return ShadeOut(vec3<f32>(0.0), false);
}

fn local_lights(s: Surface, lb: Lobes, v: vec3<f32>, o: vec3<f32>, x: vec3<f32>, vol: bool, d: vec3<f32>, rd: u32) -> vec3<f32> {
    let nd = P.counts2.x;
    let nl = P.counts.x - nd;
    if (nl == 0u) { return vec3<f32>(0.0); }
    var sum = vec3<f32>(0.0);
    // 精确灯在前，其余灯只在末尾抽取一次。两个阶段共用同一处阴影求交。
    var end = nd;
    if (!vol && (seen_directly() || nl <= RIS_EXACT)) {
        let ns = P.counts2.w;
        end = select(ns, P.counts.x, P.counts.x - ns <= RIS_EXACT || nl <= RIS_EXACT);
    }
    var i = select(nd, end, dl_part == DL_SAMPLED);
    var group_end = i;
    loop {
        let ris = i >= end;
        var idx = i;
        var ls: LS;
        var weight = 1.0;
        var dim: u32;
        if (ris) {
            if (end == P.counts.x || dl_part == DL_REST) { break; }
            let cand = draw_local_ris(s, v, x, vol, end, P.counts.x - end, select(3u, RIS_M, seen_directly()), false, two_sided(lb), rd);
            if (!(cand.ph > 0.0 && cand.w > 0.0)) { break; }
            idx = cand.idx;
            ls = cand.ls;
            weight = cand.w;
            dim = rng_sub(rd, 0xffffffffu);
        } else {
            if (i == group_end) {
                let gs = light_group_at((i - nd) / LIGHT_GROUP);
                group_end = min(i + LIGHT_GROUP, end);
                if (distance(x, gs.xyz) > gs.w) { i = group_end; continue; }
            }
            i++;
            let li = light_at(idx);
            if (all(li.color.rgb <= vec3<f32>(0.0))) { continue; }
            let dc = li.pos.xyz - x;
            let reach = li.color.w + select(li.dir.w, length(li.ext.xyz) + li.dir.w, u32(li.pos.w) == 3u);
            if (li.color.w > 0.0 && dot(dc, dc) > reach * reach) { continue; }
            if (u32(li.pos.w) != 3u && dot(dc, s.ng) < -li.dir.w && !two_sided(lb)) { continue; }
            ls = local_light(li, x, rng2(rng_sub(rd, idx)));
            if (all(ls.c <= vec3<f32>(0.0))) { continue; }
            dim = rng_sub(rd ^ 0x40000000u, idx);
        }
        sum += shade_local(s, lb, v, o, vol, d, idx, ls, weight, dim, ris).rgb;
        if (ris) { break; }
    }
    return sum;
}

// An emitter sample: radiance, direction, distance, its source pdf (solid angle; MIS weights) and its contribution
// weight `w` (1 / pdf, or the RIS weight).
struct ES { le: vec3<f32>, l: vec3<f32>, dist: f32, pdf_w: f32, w: f32, stratum: u32 };

// Emitted radiance of an emitter at (b1, b2) toward -l (emissive map, animation, material function, node power).
fn emitter_radiance(em: EmitterTri, b1: f32, b2: f32, l: vec3<f32>, dist: f32) -> vec3<f32> {
    let a = emitter_attrs(em);
    let m = material_at(material_of(a, em.inst));
    // The shadow ray stops before the selected triangle: test its own cutout.
    if (m.uv2.w != 0.0 && !alpha_pass(em.tri, em.inst, em.part, b1, b2, dist)) {
        return vec3<f32>(0.0);
    }
    let pw = obj_power(a);
    var le = emission_at_point(m, mesh_uv(a, m, b1, b2)) * pw;
    if (has(F_FUNC) && m.tex1.w > 0) {
        var mb = mat_base(m);
        mb.emissive *= pw;
        le = emissive_material_function(m.tex1.w - 1, mat_in_at(em.tri, em.inst, em.part, b1, b2, -l, log2(0.05)), m, mb).emissive;
    }
    return le;
}

// A cheap proposal score evaluated at the selected UV. Retain support for
// quantized reservoir coordinates, updates and very small luminous texels.
// The final estimate always uses emission_at_point, not this approximation.
fn emitter_score(m: Material, a: TriAttr, uv_b: vec2<f32>) -> f32 {
    let nominal = luminance(m.emissive.rgb);
    if (!has(F_TEX) || m.tex1.x < 0 || m.tex1.w != 0) { return nominal; }
    let uv = mesh_uv(a, m, uv_b.x, uv_b.y);
    let texel = srgb_to_linear(tex_level(m.tex1.x, uv, 0.0).rgb);
    return max(nominal * (1.0 / 128.0), luminance(m.emissive.rgb * texel));
}

// Camera-ray hits: RIS over `m` candidates from the emitter CDF, resampled by emitted luminance x geometry term at x
// (with m > 1 the receiving side's cosine is the surface's BSDF x cosine toward the candidate, `eval_bsdf`: a glossy
// surface then picks the lights in its specular lobe, not only the bright and near ones. The string lights on the
// crowd's moving van roofs were sparse sparkles; live specular in motion 0.88 -> 0.91 of our offline render, layer B
// Bistro 3.47 -> 3.34. The target is free to choose: the estimate stays unbiased, tools/unbiased-check.ts within 0.1 %)
// (the CDF knows emitted power, and with light LOD the distance to the camera; without it, it mostly proposes signs
// far down the street). The target leaves the light LOD out, so the light LOD only changes which candidates are
// proposed. A candidate's weight and the MIS against the BSDF rays (emit_mis) are by the density the point was drawn
// with: the probability of its emitter's pick over the triangle's own area, whatever the CDF weighed the emitter by
// (a triangle that changed size since, a particle's nominal area). With light LOD every surface vertex samples this
// way (deeper ones with 2 candidates): a single draw from the LOD'd CDF would make far emitters rare and heavy, which
// the radiance cache's clamps cut.
struct EmitCand {
    idx: u32,
    b: vec2<f32>,
    ph: f32,
    w_area: f32,
    pdf_a: f32,
    stratum: u32,
};

fn emit_target_ph_em(p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, base_lum: f32, rough: f32, metal: f32, spec: f32, two_side: bool, em: EmitterTri, cr: vec3<f32>, a2: f32, bb: vec2<f32>) -> f32 {
    if ((em.flags & EMITTER_GONE) != 0u) { return 0.0; }
    let ox = offset_origin(p, ng);
    let lp = em.v0 + em.e1 * bb.x + em.e2 * bb.y;
    let dl = lp - ox;
    let d2 = max(dot(dl, dl), 1e-8);
    let l = dl * inverseSqrt(d2);
    let ln = cr / a2;
    var cos_l = dot(ln, -l);
    if (!emitter_is_card(em)) { cos_l = abs(cos_l); }
    if (cos_l <= 0.0) { return 0.0; }
    let a = emitter_attrs(em);
    let m = material_at(material_of(a, em.inst));
    let pw = obj_power(a);
    if (pw <= 0.0) { return 0.0; }
    var le = emitter_score(m, a, bb) * pw;
    if (le <= 0.0) {
        if (has(F_FUNC) && m.tex1.w > 0) { le = max(pw, 1e-3); } else { return 0.0; }
    }
    return le * fast_bsdf_lum(n, ng, v, l, base_lum, rough, metal, spec, 1.0, two_side) * cos_l / d2;
}

fn emit_target_ph(p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, base_lum: f32, rough: f32, metal: f32, spec: f32, two_side: bool, idx: u32, bb: vec2<f32>) -> f32 {
    if (idx >= P.counts.y) { return 0.0; }
    let em = emitter_tri_at(idx);
    let cr = cross(em.e1, em.e2);
    let a2 = length(cr);
    if (!(a2 > 0.0)) { return 0.0; }
    return emit_target_ph_em(p, n, ng, v, base_lum, rough, metal, spec, two_side, em, cr, a2, bb);
}

// 只根据抽样前的材质确定预算。光滑表面的高光瓣更窄，需要更多候选。
fn surface_emitter_budget(roughness: f32, base: u32) -> u32 {
    if (roughness >= 0.45) { return 2u; }
    if (roughness >= 0.18) { return 3u; }
    return max(base >> 1u, 4u);
}

// 每层记录 (可见次数, 观测次数)。一次可见的先验让未访问区间保持原分数；
// 观测上限后滚动更新，不会让曾经全暗的区间丧失正概率。两项都是精确小整数。
fn observe_emitter(history: f32, visible: bool) -> f32 {
    let h = u32(history);
    var seen = h >> 8u;
    var total = h & 255u;
    if (total == 255u) { seen >>= 1u; total >>= 1u; }
    return f32(((seen + u32(visible)) << 8u) | (total + 1u));
}

fn draw_emitter_ris(x: vec3<f32>, n: vec3<f32>, m: u32, sf: Surface, lb: Lobes, v: vec3<f32>, fast_target: bool, stratify: bool, history: vec4<f32>, rd: u32) -> EmitCand {
    var wsum = 0.0;
    var stratum = 0u;
    var pick_b = vec2<f32>(0.0);
    var pick_ph = 0.0;
    var pick_i = 0u;
    var pick_pdf = 0.0;
    let sf_blum = max(luminance(sf.base), 0.02);
    for (var k = 0u; k < m; k++) {
        let dk = rng_sub(rd, k);
        var r = rng3(dk);
        if (stratify) {
            // 只等分选灯的一个维度；动静选择、叶内选择、灯面坐标和中奖随机数保持独立。
            // 各层等权混合仍是原分布，因此面积密度和 MIS 不变，零贡献层也计入 m。
            let u = select(r.x, r.y, lt_on());
            let q = min((f32(k) + u) / f32(m), 0.99999994);
            if (lt_on()) { r.y = q; } else { r.x = q; }
        }
        let pk = emitter_draw_u(x, n, r);
        let e = pk.e;
        let bb = rng3(rng_sub(dk, 1u));
        var b1 = bb.x;
        var b2 = bb.y;
        if (pk.p <= 0.0) { continue; }
        if (b1 + b2 > 1.0) { b1 = 1.0 - b1; b2 = 1.0 - b2; }
        let ei = bitcast<u32>(e.x);
        var qb = vec2<f32>(b1, b2);
        if (fast_target) { qb = pair_unpack(pair_pack(b1, b2, 12u), 12u); }
        let em = emitter_tri_at(ei);
        let cr = cross(em.e1, em.e2);
        // Twice the triangle's own area (none: a particle not shown).
        let a2 = length(cr);
        if (!(a2 > 0.0)) { continue; }
        var ph = 0.0;
        if (fast_target) {
            ph = emit_target_ph_em(sf.p, sf.n, sf.ng, v, sf_blum, sf.roughness, sf.metallic, sf.specular, false, em, cr, a2, qb);
        } else {
            let lp = em.v0 + em.e1 * qb.x + em.e2 * qb.y;
            let ln = cr / a2;
            let dl = lp - x;
            let d2 = max(dot(dl, dl), 1e-8);
            let l = dl * inverseSqrt(d2);
            var g = abs(dot(ln, l)) * select(max(dot(n, l), 0.0), 1.0, dot(n, n) == 0.0) / d2;
            if (m > 1u) { g = abs(dot(ln, l)) * luminance(eval_bsdf(sf, lb, v, l)) / d2; }
            // The target: emitted luminance x power (the entry's weight over the area and the light LOD it was weighed
            // with) x G. The weight: the target over the density of the point.
            // pk.w now includes a per-triangle map guide, not actual Le.
            var score = pk.w / max(e.w * emitter_lod(em), 1e-20);
            if (has(F_TEX) && m > 1u) {
                let a = emitter_attrs(em);
                let mat = material_at(material_of(a, em.inst));
                if (mat.tex1.x >= 0 && mat.tex1.w == 0) { score = emitter_score(mat, a, qb) * obj_power(a); }
            }
            ph = score * g;
        }
        if (stratify) {
            // 对二值阴影，最小化单次可见性追踪的条件二阶矩要求分数乘 sqrt(E[V²])。
            // 只改变候选间的中奖概率，中奖后用同一个 ph 回除；灯面密度、MIS 均不变。
            let h = u32(history[k]);
            ph *= sqrt(f32(1u + (h >> 8u)) / f32(1u + (h & 255u)));
        }
        let pdf_a = pk.p / (0.5 * a2);
        let w = ph / pdf_a;
        if (!(w > 0.0)) { continue; }
        wsum += w;
        if (bb.z * wsum < w) {
            pick_b = qb;
            pick_ph = ph;
            pick_i = ei;
            pick_pdf = pdf_a;
            stratum = k;
        }
    }
    let w_area = select(0.0, (wsum / f32(m)) / pick_ph, pick_ph > 0.0);
    return EmitCand(pick_i, pick_b, pick_ph, w_area, pick_pdf, stratum);
}

fn eval_emitter_cand(x: vec3<f32>, n: vec3<f32>, idx: u32, b: vec2<f32>, w_area: f32, pdf_a_in: f32) -> ES {
    var r = ES();
    if (!(w_area > 0.0) || idx >= P.counts.y) { return r; }
    let em = emitter_tri_at(idx);
    let cr = cross(em.e1, em.e2);
    let a2_sel = length(cr);
    if (!(a2_sel > 0.0)) { return r; }
    let lp = em.v0 + em.e1 * b.x + em.e2 * b.y;
    let ln = cr / a2_sel;
    let dl = lp - x;
    let d2 = dot(dl, dl);
    let dist = sqrt(d2);
    let l = dl / dist;
    var cos_l = dot(ln, -l);
    if (!emitter_is_card(em)) { cos_l = abs(cos_l); }
    if (cos_l <= 0.0) { return r; }
    var pick_pdf = pdf_a_in;
    if (!(pick_pdf > 0.0)) {
        pick_pdf = emitter_pmf(idx, em, x, n) / (0.5 * a2_sel);
    }
    if (!(pick_pdf > 0.0)) { return r; }
    r.le = emitter_radiance(em, b.x, b.y, l, dist);
    r.l = l;
    r.dist = dist;
    r.pdf_w = pick_pdf * d2 / cos_l;
    r.w = w_area * cos_l / d2;
    return r;
}

fn shade_emitter_sample(s: Surface, lb: Lobes, v: vec3<f32>, o: vec3<f32>, es: ES) -> ShadeOut {
    if (es.pdf_w > 0.0) {
        let f = eval_bsdf(s, lb, v, es.l);
        if (any(f > vec3<f32>(0.0))) {
            let vis = emitter_tr(light_origin(s, o, es.l), es.l, es.dist * 0.999, rng_dim(D_EMIT_VIS));
            if (vis > 0.0) {
                let frac = split_frac;
                let wgt = light_mis(es.pdf_w, s, lb, v, es.l) * tr1(vis);
                let r = es.le * f * wgt * es.w;
                dl_spec += r * frac;
                return ShadeOut(r, true);
            }
        }
    }
    return ShadeOut(vec3<f32>(0.0), false);
}

// 两个直接光入口只在候选预算上不同。先决定预算，避免为同一 RIS 遍历生成三份调用树。
// 灯树即使给出零预算也沿用原来的 RIS 语义，不以预算值判定是否改走 CDF。
fn direct_emitter(o: vec3<f32>, ne: vec3<f32>, s: Surface, lb: Lobes, v: vec3<f32>, full_budget: bool, history: vec4<f32>) -> ES {
    var count = 2u;
    if (lt_on()) {
        count = select(1u, u32(P.ltree.w), full_budget);
    } else if (seen_directly()) {
        count = select(EMIT_RIS_M / 2u, EMIT_RIS_M, full_budget);
    } else if (!(P.light_lod.w > 0.0)) {
        return sample_emitter(o, ne, rng_dim(D_EMIT));
    }
    let stratify = (P.execution.w & 1u) != 0u && full_budget && !s.anim;
    if (stratify) { count = surface_emitter_budget(s.roughness, count); }
    let c = draw_emitter_ris(o, ne, count, s, lb, v, false, stratify, history, rng_dim(D_EMIT));
    var sample = eval_emitter_cand(o, ne, c.idx, c.b, c.w_area, c.pdf_a);
    sample.stratum = c.stratum;
    return sample;
}

// One emissive triangle point by the emitter CDF (area x emissive-factor luminance); radiance includes the emissive
// map (coarse mip) and animation, so signs spill their own colours.
fn sample_emitter(x: vec3<f32>, n: vec3<f32>, rd: u32) -> ES {
    return sample_emitter_point(x, emitter_draw(x, n, rd), rd);
}
fn sample_emitter_point(x: vec3<f32>, pk: EPick, rd: u32) -> ES {
    var r = ES();
    let e = pk.e;
    if (pk.p <= 0.0) { return r; } // switched off (power 0)
    let em = emitter_tri_at(bitcast<u32>(e.x));
    let v0 = em.v0;
    let e1 = em.e1;
    let e2 = em.e2;
    let bb = rng2(rng_sub(rd, 1u));
    var b1 = bb.x;
    var b2 = bb.y;
    if (b1 + b2 > 1.0) { b1 = 1.0 - b1; b2 = 1.0 - b2; }
    let lp = v0 + e1 * b1 + e2 * b2;
    let cr = cross(e1, e2);
    let area = 0.5 * length(cr);
    let ln = cr / (2.0 * area);
    let dl = lp - x;
    let d2 = dot(dl, dl);
    let dist = sqrt(d2);
    let l = dl / dist;
    var cos_l = dot(ln, -l);
    if (!emitter_is_card(em)) { cos_l = abs(cos_l); }
    if (cos_l <= 0.0 || (has(F_PEMIT) && !(cos_l > 0.0))) { return r; } // also a particle not shown (no area: NaN)
    r.le = emitter_radiance(em, b1, b2, l, dist);
    r.l = l;
    r.dist = dist;
    r.pdf_w = pk.p / area * d2 / cos_l;
    r.w = 1.0 / r.pdf_w;
    return r;
}

fn hg_phase(g: f32, c: f32) -> f32 {
    let d = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (4.0 * PI * d * sqrt(d));
}

// 平行双界面的主透射束：外侧均为空气，出射方向与入射方向相同，
// 但出射点必须由折射后的真实几何交点决定。仅补普通直连被挡的方向灯。
fn sun_visibility(shadows: bool, o: vec3<f32>, l: vec3<f32>, rd: u32) -> vec3<f32> {
    var origin = o;
    var weight = vec3<f32>(1.0);
    // 每片出射后复用同一处可见性查询，避免为出射段展开第二份阴影遍历。
    loop {
        let straight = light_vis(shadows, origin, l, INF, rd);
        if (any(straight > vec3<f32>(0.0))) { return weight * straight; }
        @if(hwrt && solid_interior) if (shadows && !has(F_MEDIA) && !has(F_HMEDIA)) {
            let h = trace(origin,l,INF,TRACE_CLOSEST);
            if (h.tri == 0xffffffffu || is_proc(h)) { return straight; }
            let a = optical_candidate(h,l);
            if (!a.front || a.optical_id == 0u) { return straight; }
            let m = material_at(a.optical_id-1u);
            let n = m.layer.y;
            let inside = refract(l,a.ng,1.0/n);
            let ci = -dot(a.ng,l);
            let ct = -dot(a.ng,inside);
            if (ci <= 0.0 || ct <= 0.0) { return straight; }
            let p = origin + l*h.t;
            // 防自交沿光线推进，保留法向分离距离。沿法线平移会使斜射阴影
            // 额外移动 epsilon*tan(theta)，且误差随世界坐标放大。
            let entry = offset_origin(p,inside/ct);
            let q = trace(entry,inside,INF,TRACE_CLOSEST);
            if (q.tri == 0xffffffffu || is_proc(q)) { return straight; }
            let b = optical_candidate(q,inside);
            if (b.front || b.optical_object != a.optical_object || b.optical_id != a.optical_id || length(a.ng-b.ng)>1e-5) { return straight; }
            // 从出射平面反算全程，避免把防自交偏移算成玻璃厚度损失。
            let distance_m = q.t - dot(entry-p,b.ng)/ct;
            let exit_o = offset_origin(p+inside*distance_m,l/ci);
            let rs = (ci-n*ct)/(ci+n*ct);
            let rp = (n*ci-ct)/(n*ci+ct);
            let t = 1.0-0.5*(rs*rs+rp*rp);
            // 分离的平行板可逐片串接；严格前进防止浮点停滞。
            if (dot(exit_o-origin,l) <= 0.0) { return straight; }
            weight *= exp(-distance_m*(m.mp[5].xyz+m.mp[6].xyz))*(t*t);
            origin = exit_o;
            continue;
        }
        break;
    }
    return vec3<f32>(0.0);
}

// Directional lights alone, as `direct_light` takes them (one shadow ray a light): used by `guides` (avoids compiling
// local lights, emitter trees, and sky sampling into the output-resolution guide pass).
fn directional_only_light(s: Surface, lb: Lobes, v: vec3<f32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    let o = offset_origin(s.p, s.ng);
    for (var i = 0u; i < P.counts2.x; i++) {
        let li = light_at(i);
        let cos_max = li.dir.w;
        let to_light = -li.dir.xyz;
        let u = rng2(rng_sub(rng_dim(D_SUN), i));
        if (all(li.color.rgb <= vec3<f32>(0.0))) { continue; }
        let cos_t = 1.0 - u.x * (1.0 - cos_max);
        let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        let phi = 2.0 * PI * u.y;
        let l = basis(to_light) * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
        let f = eval_bsdf_k(s, lb, v, l, li.x.y);
        if (any(f > vec3<f32>(0.0))) {
            let vis = sun_visibility(li.ext.w >= 0.5, light_origin(s, o, l), l, rng_sub(rng_dim(D_SUN_VIS), i));
            if (any(vis > vec3<f32>(0.0))) {
                let pdf_l = 1.0 / (2.0 * PI * (1.0 - cos_max));
                sum += li.color.rgb * f * light_mis(pdf_l, s, lb, v, l) * vis;
            }
        }
    }
    return sum;
}

fn directional_only_unoccluded(s: Surface, lb: Lobes, v: vec3<f32>) -> vec3<f32> {
    shadow_hole = false;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < P.counts2.x; i++) {
        let li = light_at(i);
        let cos_max = li.dir.w;
        let to_light = -li.dir.xyz;
        let u = rng2(rng_sub(rng_dim(D_SUN), i));
        if (all(li.color.rgb <= vec3<f32>(0.0))) { continue; }
        let cos_t = 1.0 - u.x * (1.0 - cos_max);
        let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        let phi = 2.0 * PI * u.y;
        let l = basis(to_light) * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
        let f = eval_bsdf_k(s, lb, v, l, li.x.y);
        if (any(f > vec3<f32>(0.0))) {
            let pdf_l = 1.0 / (2.0 * PI * (1.0 - cos_max));
            sum += li.color.rgb * f * light_mis(pdf_l, s, lb, v, l);
        }
    }
    return sum;
}

@if(last_sun && !last_direct) fn sun_light(s: Surface, lb: Lobes, v: vec3<f32>) -> vec3<f32> {
    return directional_only_light(s, lb, v);
}

// Whether the sky is light-sampled.
fn env_sampled() -> bool { return P.counts2.y != 0u && (P.env.x > 0.5 || luminance(P.sky_color.rgb) > 0.0); }

// The sky's light sample at a surface (`o`: its shadow rays' origin): one direction by the map, MIS against the BSDF.
fn env_light(s: Surface, lb: Lobes, v: vec3<f32>, o: vec3<f32>) -> vec3<f32> {
    return sample_sky_light(s, lb, v, o, false);
}

// 缓存白漫反射的竞争项只有直接逃逸的单段射线。若先命中界面，训练器
// 不会沿折射方向继续到天空，不能扣除不存在的竞争项。无介质时保留原快路径。
fn sky_sample_weight(cache_gather: bool, o: vec3<f32>, pdf: f32, s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>) -> f32 {
    let w = light_mis(pdf, s, lb, v, l);
    if (cache_gather && has(F_GLASS) && w < 1.0) {
        if (trace(o, l, INF, TRACE_CLOSEST).tri != 0xffffffffu) { return 1.0; }
    }
    return w;
}
fn sample_sky_light(s: Surface, lb: Lobes, v: vec3<f32>, o: vec3<f32>, cache_gather: bool) -> vec3<f32> {
    let l = sample_surface_env(s.p, rng_dim(D_ENV));
    let f = eval_bsdf(s, lb, v, l);
    if (any(f > vec3<f32>(0.0))) {
        let pdf_e = surface_env_pdf(s.p, l);
        if (pdf_e > 0.0) {
            // 快速模式需要先取得辐亮度做轮盘；普通模式仍只在可见时读环境。
            // 共用一次遮挡遍历，MIS 必须在它写入 shadow_hole 之后求值。
            let fast = fast_bounce_on();
            var rad_e: vec3<f32>;
            if (fast) {
                rad_e = env_radiance(l);
                if (all(rad_e <= vec3<f32>(0.0))) { return vec3<f32>(0.0); }
                let w_ub = select(power_heuristic(pdf_e, pdf_bsdf(s, lb, v, l)), 1.0, nee_alone || has(F_MASKED) || (cache_gather && has(F_GLASS)));
                let ub = rad_e * f * (w_ub / pdf_e);
                let um = max(ub.x, max(ub.y, ub.z));
                let env_thr = 0.0012 * P.misc.x;
                if (um < env_thr) {
                    let q_e = max(um / max(env_thr, 1e-12), 0.05);
                    if (rng1(rng_sub(rng_dim(D_ENV_VIS), 0x71u)) > q_e) { return vec3<f32>(0.0); }
                    rad_e /= q_e;
                }
            }
            let vis = sky_tr(light_origin(s, o, l), l, rng_dim(D_ENV_VIS));
            if (any(vis > vec3<f32>(0.0))) {
                if (!fast) { rad_e = env_radiance(l); }
                return rad_e * f * sky_sample_weight(cache_gather, o, pdf_e, s, lb, v, l) / pdf_e * tr3(vis);
            }
        }
    }
    return vec3<f32>(0.0);
}

fn direct_light(s: Surface, lb: Lobes, v: vec3<f32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    dl_spec = vec3<f32>(0.0);
    let o = offset_origin(s.p, s.ng);
    let sun_n = select(P.counts2.x, 0u, dl_part == DL_SAMPLED);
    var sun_active = 0u;
    var sun_umbra = true;
    var sun_clear = true;
    // Directional lights: uniformly sampled cone (soft shadows), MIS against BSDF sampling.
    for (var i = 0u; i < sun_n; i++) {
        let li = light_at(i);
        let cos_max = li.dir.w;
        let to_light = -li.dir.xyz;
        let u = rng2(rng_sub(rng_dim(D_SUN), i));
        let cos_t = 1.0 - u.x * (1.0 - cos_max);
        let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        let phi = 2.0 * PI * u.y;
        let tb = basis(to_light);
        let l = tb * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
        // A light gone black (a moon that has set, the sun at night) costs neither its BSDF nor its shadow ray.
        if (all(li.color.rgb <= vec3<f32>(0.0))) { continue; }
        sun_active += 1u;
        let f = eval_bsdf_k(s, lb, v, l, li.x.y);
        if (any(f > vec3<f32>(0.0))) {
            let vis = sun_visibility(li.ext.w >= 0.5, light_origin(s, o, l), l, rng_sub(rng_dim(D_SUN_VIS), i));
            if (any(vis > vec3<f32>(0.0))) {
                sun_umbra = false;
                if (any(vis < vec3<f32>(0.9999)) || (has(F_MASKED) && shadow_hole)) { sun_clear = false; }
                let pdf_l = 1.0 / (2.0 * PI * (1.0 - cos_max));
                let frac = split_frac;
                let wgt = light_mis(pdf_l, s, lb, v, l);
                let v3 = vis;
                sum += li.color.rgb * f * wgt * v3;
                dl_spec += li.color.rgb * f * wgt * v3 * frac;
            } else {
                sun_clear = false;
            }
        } else {
            sun_clear = false;
            if (two_sided(lb) || dot(s.ng, to_light) > -0.25) { sun_umbra = false; }
        }
    }
    if (cur_depth == 0u) {
        dl_det += sum;
        dl_det_spec += dl_spec;
        if (sun_active == 0u || sun_umbra) {
            dl_sun_tag = 4.0;
        } else if (sun_clear) {
            dl_sun_tag = 8.0;
        } else {
            dl_sun_tag = 0.0;
        }
    }
    if (dl_part == DL_SUN) { return sum; }
    // gpu.rs `KernelSwitches::light_pick`: past the camera hit, the directional lights and one of the other kinds a
    // scene has (local lights, emitters, the sky), weighted by their number.
    @if(light_pick) let has_local = P.counts.x > P.counts2.x;
    @if(light_pick) let has_emit = emitters_on();
    @if(light_pick) let has_env = P.counts2.y != 0u && (P.env.x > 0.5 || luminance(P.sky_color.rgb) > 0.0);
    @if(light_pick) var take_local = true;
    @if(light_pick) var take_emit = true;
    @if(light_pick) var take_env = true;
    @if(light_pick) var pick_w = 1.0;
    @if(light_pick) let kinds = u32(has_local) + u32(has_emit) + u32(has_env);
    @if(light_pick) if (cur_depth > 0u && kinds > 1u) {
        var k = min(u32(rng1(rng_dim(D_PICK)) * f32(kinds)), kinds - 1u);
        take_local = has_local && k == 0u;
        if (has_local) { k -= 1u; }
        take_emit = has_emit && k == 0u;
        if (has_emit) { k -= 1u; }
        take_env = has_env && k == 0u;
        pick_w = f32(kinds);
    }
    @if(light_pick) let sum_sun = sum;
    @if(light_pick) let spec_sun = dl_spec;
    @if(!light_pick) sum += local_lights(s, lb, v, o, s.p, false, vec3<f32>(0.0), rng_dim(D_LOCAL));
    @if(light_pick) if (take_local) { sum += local_lights(s, lb, v, o, s.p, false, vec3<f32>(0.0), rng_dim(D_LOCAL)); }
    // Emissive triangles (incl. rect lights)
    // (Rough glass takes emitters from both sides: as a point without a hemisphere does, the samples and `emit_mis`
    // alike. The tree's bound has no two-sided cosine; without one the estimate is the same, its noise a little more.)
    var ne = s.n;
    if (two_sided(lb)) { ne = vec3<f32>(0.0); }
    mis_x = o;
    mis_n = ne;
    var emitters = select(0u, P.counts.y, emitters_on());
    @if(light_pick) if (!take_emit) { emitters = 0u; }
    if (dl_part == DL_REST) { emitters = 0u; }
    if (emitters > 0u) {
        let es = direct_emitter(o, ne, s, lb, v, cur_depth == 0u, vec4<f32>(0.0));
        if (es.pdf_w > 0.0) {
            let f = eval_bsdf(s, lb, v, es.l);
            if (any(f > vec3<f32>(0.0))) {
                let vis = emitter_tr(light_origin(s, o, es.l), es.l, es.dist * 0.999, rng_dim(D_EMIT_VIS));
                if (vis > 0.0) {
                    let frac = split_frac;
                    let wgt = light_mis(es.pdf_w, s, lb, v, es.l) * tr1(vis);
                    sum += es.le * f * wgt * es.w;
                    dl_spec += es.le * f * wgt * es.w * frac;
                }
            }
        }
    }
    // Environment
    var env_on = env_sampled() && !lights_only && dl_part != DL_SAMPLED;
    @if(light_pick) env_on = take_env && has_env && !lights_only && dl_part != DL_SAMPLED;
    if (env_on) {
        // (`split_frac` is the sky sample's where its BSDF was not 0; where it was, e is 0.)
        let e = env_light(s, lb, v, o);
        sum += e;
        dl_spec += e * split_frac;
    }
    @if(light_pick) if (pick_w > 1.0) {
        sum = sum_sun + (sum - sum_sun) * pick_w;
        dl_spec = spec_sun + (dl_spec - spec_sun) * pick_w;
    }
    return sum;
}

// Camera-hit resampled lights alone (`DL_SAMPLED` for `direct`'s non-reservoir mirror/glass fallback, without compiling
// directional sun cones or sky environment sampling into `direct`).
fn direct_light_sampled(s: Surface, lb: Lobes, v: vec3<f32>, history: ptr<function, vec4<f32>>) -> vec3<f32> {
    dl_part = DL_SAMPLED;
    dl_spec = vec3<f32>(0.0);
    let o = offset_origin(s.p, s.ng);
    var sum = local_lights(s, lb, v, o, s.p, false, vec3<f32>(0.0), rng_dim(D_LOCAL));
    var ne = s.n;
    if (two_sided(lb)) { ne = vec3<f32>(0.0); }
    mis_x = o;
    mis_n = ne;
    if (emitters_on() && P.counts.y > 0u) {
        let es = direct_emitter(o, ne, s, lb, v, true, *history);
        if (es.pdf_w > 0.0) {
            let f = eval_bsdf(s, lb, v, es.l);
            if (any(f > vec3<f32>(0.0))) {
                let vis = emitter_tr(light_origin(s, o, es.l), es.l, es.dist * 0.999, rng_dim(D_EMIT_VIS));
                if ((P.execution.w & 2u) != 0u && !s.anim) {
                    (*history)[es.stratum] = observe_emitter((*history)[es.stratum], vis > 0.0);
                }
                if (vis > 0.0) {
                    let frac = split_frac;
                    let wgt = light_mis(es.pdf_w, s, lb, v, es.l) * tr1(vis);
                    sum += es.le * f * wgt * es.w;
                    dl_spec += es.le * f * wgt * es.w * frac;
                }
            }
        }
    }
    dl_part = DL_ALL;
    return sum;
}
