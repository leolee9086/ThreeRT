//! 世界空间接触宽阶段诊断。候选只决定是否值得精查，不等于光学界面。
use crate::scene::{self, Scene};
use glam::DVec3;
use std::time::Instant;

struct Face {
    local: usize,
    key: (usize, u32),
    p: [DVec3; 3],
    n: DVec3,
    lo: DVec3,
    hi: DVec3,
    err: f64,
    marked: bool,
}

impl Face {
    fn new(key: (usize, u32), p: [DVec3; 3], mirrored: bool) -> Option<Self> {
        let a = p[1] - p[0];
        let b = p[2] - p[0];
        let n = a.cross(b).try_normalize()?;
        let n = if mirrored { -n } else { n };
        let lo = p[0].min(p[1]).min(p[2]);
        let hi = p[0].max(p[1]).max(p[2]);
        // 与着色器重建误差同量级。仅放宽候选，绝不把微小气隙直接合并。
        let err = f32::EPSILON as f64
            * (4. * lo.abs().max(hi.abs()).max_element() + 8. * (hi - lo).max_element());
        if !err.is_finite() {
            return None;
        }
        Some(Self {
            local: 0,
            key,
            p,
            n,
            lo: lo - DVec3::splat(err),
            hi: hi + DVec3::splat(err),
            err,
            marked: false,
        })
    }

    fn possible(&self, other: &Self) -> bool {
        if self.key == other.key || self.n.dot(other.n) > -0.999999 {
            return false;
        }
        if self.lo.cmpgt(other.hi).any() || other.lo.cmpgt(self.hi).any() {
            return false;
        }
        // 对方顶点在本面上的有符号距离区间必须包含零（含重建误差）。
        let crosses = |a: &Self, b: &Self| {
            let t = a.err + b.err;
            let d = b.p.map(|v| (v - a.p[0]).dot(a.n));
            !d.iter().all(|&x| x > t) && !d.iter().all(|&x| x < -t)
        };
        crosses(self, other) && crosses(other, self)
    }
}

// 超支和动态几何返回未知，不能把没有完成的搜索当成不存在接触。
fn scan(faces: &mut [Face], budget: usize) -> Option<usize> {
    faces.sort_unstable_by(|a, b| a.lo.x.total_cmp(&b.lo.x));
    let mut remaining = budget;
    for i in 0..faces.len() {
        let (left, right) = faces.split_at_mut(i + 1);
        let a = &mut left[i];
        for b in right {
            if b.lo.x > a.hi.x {
                break;
            }
            remaining = remaining.checked_sub(1)?;
            if !(a.marked && b.marked) && a.possible(b) {
                a.marked = true;
                b.marked = true;
            }
        }
    }
    Some(faces.iter().filter(|f| f.marked).count())
}

fn gather(sc: &Scene) -> Option<Vec<Face>> {
    let mut faces = Vec::new();
    for (id, inst) in sc.instances.iter().enumerate() {
        let mesh = &sc.meshes[inst.mesh as usize];
        for (part, section) in mesh.sections(&sc.sections).iter().enumerate() {
            let mat = scene::row_material(sc.rows.get(inst.rows as usize + part)?);
            if sc.materials.get(mat as usize)?.tex1[2] & scene::MAT_INTERIOR == 0 {
                continue;
            }
            if mesh.deforms || inst.masked || inst.hidden {
                return None;
            }
            let first = mesh.first as usize + section.first as usize;
            let count = section.count as usize;
            if faces.len() + count > 250_000 {
                return None;
            }
            let mirrored = inst.world.determinant() < 0.;
            for (offset, tri) in sc.pool_tris.get(first..first + count)?.iter().enumerate() {
                let p = tri.map(|v| inst.world.transform_point3(v.into()).as_dvec3());
                let mut face = Face::new((id, mat), p, mirrored)?;
                face.local = section.first as usize + offset;
                faces.push(face);
            }
        }
    }
    Some(faces)
}

// 每个实例一个相对偏移；零表示无授权。局部三角编号与 BLAS 的模型空间索引一致。
fn bitmap(count: usize, list: &[Face], size_of: impl Fn(usize) -> u32) -> Option<Vec<u32>> {
    const MAX_WORDS: usize = 1 << 20;
    if count == 0 || count > MAX_WORDS {
        return None;
    }
    let mut words = vec![0u32; count];
    for f in list.iter().filter(|f| !f.marked) {
        let slot = words.get_mut(f.key.0)?;
        let n = size_of(f.key.0);
        if f.local >= n as usize {
            return None;
        }
        *slot = n.div_ceil(32);
    }
    let mut size = count;
    for v in &mut words {
        let n = *v as usize;
        if n == 0 {
            continue;
        }
        *v = size as u32;
        size = size.checked_add(n)?;
        if size > MAX_WORDS {
            return None;
        }
    }
    words.resize(size, 0);
    for f in list.iter().filter(|f| !f.marked) {
        let base = words[f.key.0] as usize;
        words[base + f.local / 32] |= 1 << (f.local % 32);
    }
    Some(words)
}

// 0 全枚举；1 位图；2 静态场景没有接触候选。只有完整扫描才能返回 2。
pub(crate) fn diagnose(sc: &mut Scene, timings: &mut Vec<(String, f64)>, force_map: bool) -> u8 {
    if !sc
        .materials
        .iter()
        .any(|m| m.tex1[2] & scene::MAT_INTERIOR != 0)
    {
        return 0;
    }
    let start = Instant::now();
    let mut faces = gather(sc);
    let count = faces.as_ref().map_or(-1., |v| v.len() as f64);
    let marked = faces.as_mut().and_then(|v| scan(v, 8_000_000));
    let mut free = 0;
    let mut mode = 0;
    if let (Some(n), Some(list)) = (marked, &faces) {
        if n == 0 && !list.is_empty() && !force_map {
            mode = 2;
            free = list.len();
        } else if n < list.len() && sc.cutout_maps.len() <= (u32::MAX as usize - (1 << 20)) {
            if let Some(bits) = bitmap(sc.instances.len(), list, |i| {
                sc.meshes[sc.instances[i].mesh as usize].count
            }) {
                free = list.len() - n;
                mode = 1;
                timings.push(("contact_bitmap_bytes".into(), (bits.len() * 4) as f64));
                sc.cutout_maps.extend(bits);
            }
        }
    }
    timings.push(("contact_free_triangles".into(), free as f64));
    timings.push(("interior_faces".into(), count));
    timings.push((
        "contact_candidates".into(),
        marked.map_or(-1., |n| n as f64),
    ));
    timings.push((
        "contact_scan_ms".into(),
        start.elapsed().as_secs_f64() * 1000.,
    ));
    mode
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair() -> [Face; 2] {
        let a = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let b = [DVec3::ZERO, DVec3::Y * 0.5, DVec3::X * 0.5];
        [
            Face::new((0, 1), a, false).unwrap(),
            Face::new((0, 2), b, false).unwrap(),
        ]
    }
    #[test]
    fn split_and_mirror() {
        assert_eq!(scan(&mut pair(), 1), Some(2));
        let [a, b] = pair();
        let [p, q, r] = b.p;
        let mirror = Face::new((1, 1), [p, r, q], true).unwrap();
        assert_eq!(scan(&mut [a, mirror], 1), Some(2));
    }
    #[test]
    fn no_false_certainty() {
        assert_eq!(scan(&mut pair(), 0), None);
        assert!(Face::new((0, 0), [DVec3::ZERO; 3], false).is_none());
        let [a, b] = pair();
        let gap = Face::new(b.key, b.p.map(|p| p + DVec3::Z * 0.001), false).unwrap();
        assert_eq!(scan(&mut [a, gap], 1), Some(0));
    }
    #[test]
    fn bitmap_boundaries() {
        let [mut a, mut b] = pair();
        a.local = 31;
        b.local = 32;
        let mut faces = [a, b];
        assert_eq!(bitmap(2, &faces, |_| 33).unwrap(), [2, 0, 1u32 << 31, 1]);
        faces[0].marked = true;
        assert_eq!(bitmap(2, &faces, |_| 33).unwrap(), [2, 0, 0, 1]);
        faces[1].key.0 = 1;
        assert_eq!(bitmap(2, &faces, |_| 33).unwrap(), [0, 2, 0, 1]);
        assert!(bitmap(2, &faces, |_| 32).is_none());
        assert!(bitmap(2, &faces, |_| u32::MAX).is_none());
        assert!(bitmap(1, &faces, |_| 33).is_none());
    }
    #[test]
    fn exclude_same_boundary() {
        let [a, mut b] = pair();
        b.key = a.key;
        assert_eq!(scan(&mut [a, b], 1), Some(0));
    }
}
