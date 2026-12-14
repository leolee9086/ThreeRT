//! 显式均匀介质的网格局部空间验收；不改写渲染顶点或猜测补洞。
use anyhow::{Result, ensure};
use glam::Vec3;
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct Boundary {
    vertices: HashMap<[u32; 3], usize>,
    points: Vec<Vec3>,
    corners: Vec<usize>,
}

// 每个角同时代表一条从该角发出的有向半边。
fn next(h: usize) -> usize {
    if h % 3 == 2 { h - 2 } else { h + 1 }
}

impl Boundary {
    pub(crate) fn add(&mut self, points: &[Vec3], indices: &[u32]) -> Result<()> {
        ensure!(
            !indices.is_empty() && indices.len() % 3 == 0,
            "三角形索引不完整"
        );
        for &i in indices {
            let &p = points
                .get(i as usize)
                .ok_or_else(|| anyhow::anyhow!("顶点索引 {i} 越界"))?;
            ensure!(p.is_finite(), "顶点 {i} 坐标非有限");
            // UV / 法线缝可以拆点；只规范化 ±0，不把微小间隙当成同一点。
            let key = p.to_array().map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            let id = self.vertices.entry(key).or_insert_with(|| {
                self.points.push(p);
                self.points.len() - 1
            });
            self.corners.push(*id);
        }
        Ok(())
    }

    pub(crate) fn check(self) -> Result<()> {
        let Self {
            vertices,
            points,
            corners: c,
        } = self;
        drop(vertices);
        let mut edges = HashMap::with_capacity(c.len());
        for (face, tri) in c.chunks_exact(3).enumerate() {
            let [a, b, d] = [0, 1, 2].map(|i| points[tri[i]].as_dvec3());
            ensure!(
                (b - a).cross(d - a).length_squared() > 0.,
                "退化三角形 {face}"
            );
            for h in 3 * face..3 * face + 3 {
                let edge = (c[h], c[next(h)]);
                ensure!(
                    edges.insert(edge, h).is_none(),
                    "三角形 {face} 出现同向重边：绕序不一致或非流形"
                );
            }
        }
        let mut twin = Vec::with_capacity(c.len());
        for h in 0..c.len() {
            let key = (c[next(h)], c[h]);
            twin.push(
                *edges
                    .get(&key)
                    .ok_or_else(|| anyhow::anyhow!("开放边界：三角形 {} 缺少反向邻边", h / 3))?,
            );
        }
        drop(edges);
        // 边完全配对仍可能有两个壳只在一点接触。每个顶点必须仅有一个扇环。
        let mut seen = vec![false; c.len()];
        let mut fan = vec![false; points.len()];
        for start in 0..c.len() {
            if seen[start] {
                continue;
            }
            ensure!(
                !fan[c[start]],
                "非流形顶点 {:?} 存在多个扇环",
                points[c[start]]
            );
            fan[c[start]] = true;
            let mut h = start;
            while !seen[h] {
                seen[h] = true;
                h = next(twin[h]);
            }
        }
        // 逐连通壳求有向体积。以壳上一点为原点，避免远离原点时大数相消。
        let mut visited = vec![false; c.len() / 3];
        let mut stack = Vec::new();
        for seed in 0..visited.len() {
            if visited[seed] {
                continue;
            }
            let origin = points[c[seed * 3]].as_dvec3();
            let mut volume6 = 0.;
            stack.push(seed);
            visited[seed] = true;
            while let Some(face) = stack.pop() {
                let base = face * 3;
                let [a, b, d] = [0, 1, 2].map(|j| points[c[base + j]].as_dvec3() - origin);
                volume6 += a.dot(b.cross(d));
                for &h in &twin[base..base + 3] {
                    if !visited[h / 3] {
                        visited[h / 3] = true;
                        stack.push(h / 3);
                    }
                }
            }
            ensure!(
                volume6 > 0.,
                "三角形 {seed} 所在壳朝内或体积为零；当前要求每个独立壳朝外"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: [Vec3; 4] = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    const F: [u32; 12] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    #[test]
    fn split_seams_and_crack() {
        for gap in [-0.0, 1e-8] {
            let mut b = Boundary::default();
            b.add(&P, &F[..3]).unwrap();
            let mut q = P;
            q[0].x = gap;
            b.add(&q, &F[3..]).unwrap();
            assert_eq!(b.check().is_ok(), gap == 0.);
        }
    }
    #[test]
    fn invalid_faces() {
        let mut flipped = F;
        flipped.swap(0, 1);
        for indices in [&F[..9], &flipped, &[0, 0, 1], &[1, 2, 9], &[1, 2]] {
            let mut b = Boundary::default();
            assert!(b.add(&P, indices).and_then(|_| b.check()).is_err());
        }
    }
    #[test]
    fn touching_and_inverted_components() {
        for (shift, valid) in [(Vec3::ZERO, false), (Vec3::splat(4.), true)] {
            let mut b = Boundary::default();
            b.add(&P, &F).unwrap();
            let q = P.map(|p| shift - p * 0.5);
            let mut reversed = F;
            reversed.reverse();
            b.add(&q, &reversed).unwrap();
            assert_eq!(b.check().is_ok(), valid);
            if valid {
                let mut b = Boundary::default();
                b.add(&P, &F).unwrap();
                b.add(&q, &F).unwrap();
                assert!(b.check().unwrap_err().to_string().contains("朝内"));
            }
        }
    }
}
