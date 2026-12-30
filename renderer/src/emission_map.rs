//! Relative proposal power, not radiance or surface area. Initial static mesh UVs
//! are sampled once; edits may make this guide suboptimal, never unsupported.
use crate::scene::{GpuMaterial, GpuTriAttr, Texture};
use glam::Vec2;

const FLOOR: f32 = 1.0 / 32.0;
const SAMPLES: u32 = 64;

fn decode(c: u8) -> f32 {
    let x = f32::from(c) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn proposal(a: &GpuTriAttr, m: &GpuMaterial, textures: &[Texture]) -> f32 {
    if m.tex1[0] < 0 || m.tex1[3] != 0 || (m.mp[7][3] == 1.0 && m.mp[7][1] > 0.0) {
        return 1.0;
    }
    let Some(tex) = textures.get(m.tex1[0] as usize) else {
        return 1.0;
    };
    let (w, h) = tex.rgba.dimensions();
    if w == 0 || h == 0 {
        return 1.0;
    }
    let weights = [
        0.2126 * m.emissive[0],
        0.7152 * m.emissive[1],
        0.0722 * m.emissive[2],
    ];
    let lum: f32 = weights.iter().sum();
    if lum <= 0.0 {
        return 1.0;
    }
    // Mirror mesh_uv: repeat, rotate, offset. Transform each vertex only once.
    let (s, c) = m.uv2[2].sin_cos();
    let uv = |x: f32, y: f32| {
        let (u, v) = (x * m.uv[0], y * m.uv[1]);
        Vec2::new(c * u - s * v + m.uv2[0], s * u + c * v + m.uv2[1])
    };
    let p = uv(a.n0[3], a.n1[3]);
    let d1 = uv(a.n2[3], a.uv[0]) - p;
    let d2 = uv(a.uv[1], a.uv[2]) - p;
    let index = |u: f32, size: u32| {
        let f = if tex.wrap {
            u - u.floor()
        } else {
            u.clamp(0.0, 1.0)
        };
        ((f * size as f32) as u32).min(size - 1)
    };
    // Equal-area Hammersley quadrature. A missed sub-texel patch must still
    // be sampled; only the shader evaluates the actual continuous emission.
    static LINEAR: std::sync::LazyLock<[f32; 256]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|k| decode(k as u8)));
    let mut sum = 0.0;
    for k in 0..SAMPLES {
        let r = ((k as f32 + 0.5) / SAMPLES as f32).sqrt();
        let v = (k.reverse_bits() as f32 + 2147483648.0 / SAMPLES as f32) * (1.0 / 4294967296.0);
        let q = p + d1 * (r * (1.0 - v)) + d2 * (r * v);
        let rgb = tex.rgba.get_pixel(index(q.x, w), index(q.y, h));
        sum += weights[0] * LINEAR[rgb[0] as usize]
            + weights[1] * LINEAR[rgb[1] as usize]
            + weights[2] * LINEAR[rgb[2] as usize];
    }
    (sum / (lum * SAMPLES as f32)).clamp(FLOOR, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn textured_proposal_preserves_support_and_linear_intensity() {
        let image =
            image::RgbaImage::from_fn(3, 1, |x, _| image::Rgba([[0, 128, 255][x as usize]; 4]));
        let mut tex = Texture {
            width: 3,
            height: 1,
            rgba: image.into(),
            srgb: true,
            key: String::new(),
            wrap: true,
        };
        let a = GpuTriAttr::zeroed();
        let mut m = GpuMaterial::default();
        m.emissive = [10.0, 2.0, 0.0, 0.0];
        let power = |t: &Texture, m: &GpuMaterial| proposal(&a, m, std::slice::from_ref(t));
        assert_eq!(power(&tex, &m), FLOOR);
        m.uv2[0] = -0.5;
        assert!((power(&tex, &m) - 0.21586).abs() < 1e-5);
        tex.wrap = false;
        assert_eq!(power(&tex, &m), FLOOR);
        m.uv2[0] = 1.0;
        assert!((power(&tex, &m) - 1.0).abs() < 1e-5);
        m.tex1[0] = -1;
        assert_eq!(power(&tex, &m), 1.0);
    }
}
