//! 静态网格库的任务视图。只保存原索引的连续段和真正生成的三角形。
//! 法线、切线（包括生成的切线）、UV 和材质号只能取自同一个原始面。
use super::{Model, ModelSource, ModelTri, Prim};
use crate::interior_boundary::Boundary;
use anyhow::{ensure, Context, Result};
use glam::{DVec3, Mat3, Mat4, Vec3};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ops::Range,
};

/// 原面、空集，或按原绕序排列的凸多边形。交点使用原三角形的重心坐标。
pub enum FaceSelection {
    Keep,
    Remove,
    Cut(Vec<DVec3>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshChoice {
    Original,
    Empty,
    Derived { mesh: usize, fragments: usize },
}

/// 尚未注册的视图。原库与其他任务不可能看到半成品。
pub struct MeshViews {
    model: Model,
    optical: HashSet<usize>,
    next: usize,
}

enum Part {
    Original {
        primitive: usize,
        indices: Range<usize>,
    },
    Fragments(Range<usize>),
}

#[derive(Default)]
pub(super) struct Variant {
    parts: Vec<Part>,
    fragments: Vec<ModelTri>,
    pub(super) materials: Vec<Option<usize>>,
    count: usize,
}

impl MeshViews {
    pub(crate) fn new(model: &Model) -> Result<Self> {
        ensure!(
            model.local_meshes.is_some() && model.views.is_empty(),
            "派生需要原始静态网格库"
        );
        let optical = model
            .gltf
            .0
            .materials()
            .filter(|m| m.extension_value("RAYWEFT_interior").is_some())
            .filter_map(|m| m.index())
            .collect();
        Ok(Self {
            model: Model {
                source: model.source.clone(),
                views: HashMap::new(),
            },
            optical,
            // 有的文件只在活动场景里使用了部分 mesh，不能拿已解码的个数分配新号。
            next: model.gltf.0.meshes().len(),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.model.views.is_empty()
    }

    pub(crate) fn finish(self) -> Model {
        self.model
    }

    /// 每个面只分类一次；回调失败、取消或显式介质不闭合时，不分配编号。
    pub fn select(
        &mut self,
        mesh: usize,
        mut select: impl FnMut(Option<usize>, [Vec3; 3]) -> Result<FaceSelection>,
    ) -> Result<MeshChoice> {
        let index = self.model.local_meshes.as_ref().unwrap();
        let span = index
            .get(&mesh.to_string())
            .with_context(|| format!("未知局部网格 {mesh}"))?;
        let mut view = Variant::default();
        let mut changed = false;
        let mut seen = HashSet::new();
        for primitive in span.clone() {
            let p = &self.model.prims[primitive];
            let before = view.count;
            let mut start = 0;
            for (face, t) in p.indices.as_chunks::<3>().0.iter().enumerate() {
                let xyz = t.map(|i| p.positions[i as usize]);
                let selection = select(p.material, xyz)?;
                if matches!(selection, FaceSelection::Keep) {
                    continue;
                }
                changed = true;
                let offset = face * 3;
                view.keep(primitive, start..offset);
                start = offset + 3;
                if let FaceSelection::Cut(poly) = selection {
                    view.cut(&local_triangle(p, *t), &poly)?;
                }
            }
            view.keep(primitive, start..p.indices.len() / 3 * 3);
            if view.count != before && seen.insert(p.material) {
                view.materials.push(p.material);
            }
        }
        if !changed {
            return Ok(MeshChoice::Original);
        }
        if view.count == 0 {
            return Ok(MeshChoice::Empty);
        }
        if view
            .materials
            .iter()
            .flatten()
            .any(|i| self.optical.contains(i))
        {
            view.check_boundaries(&self.model, &self.optical)
                .with_context(|| {
                    format!("局部网格 {mesh} 裁后显式介质必须保持闭合，可改用只裁画面")
                })?;
        }
        let mesh = self.next;
        self.next = self.next.checked_add(1).context("局部网格编号耗尽")?;
        let fragments = view.fragments.len();
        self.model.views.insert(mesh.to_string(), view);
        Ok(MeshChoice::Derived { mesh, fragments })
    }
}

impl Variant {
    fn keep(&mut self, primitive: usize, indices: Range<usize>) {
        if !indices.is_empty() {
            self.count += indices.len() / 3;
            self.parts.push(Part::Original { primitive, indices });
        }
    }

    fn cut(&mut self, tri: &ModelTri, polygon: &[DVec3]) -> Result<()> {
        ensure!(
            polygon.len() >= 3
                && polygon.iter().all(|w| w.is_finite()
                    && w.min_element() >= 0.0
                    && (w.element_sum() - 1.).abs() <= 1e-10),
            "无效的重心多边形"
        );
        let start = self.fragments.len();
        for edge in polygon[1..].windows(2) {
            let weights = [polygon[0], edge[0], edge[1]];
            let mix = |v: [Vec3; 3]| {
                weights.map(|w| {
                    (v[0].as_dvec3() * w.x + v[1].as_dvec3() * w.y + v[2].as_dvec3() * w.z)
                        .as_vec3()
                })
            };
            let p = mix(tri.p);
            let [a, b, c] = p.map(|q| q.as_dvec3());
            // 须以 GPU 将收到的坐标判断退化，不能留下零面积发光面。
            if (b - a).cross(c - a) == DVec3::ZERO {
                continue;
            }
            let [s, t, u] = tri.uv.map(|q| q.as_dvec2());
            let uv = weights.map(|w| (s * w.x + t * w.y + u * w.z).as_vec2());
            // 与 hit_tangent、表面法线求值一致：按命中点归一，手性只取源面的首角。
            let tangent = tri
                .tangent
                .map(|frame| mix(frame.map(|v| v.0)).map(|v| (v, frame[0].1)));
            self.fragments.push(ModelTri {
                p,
                n: mix(tri.n),
                uv,
                tangent,
                material: tri.material,
            });
        }
        let end = self.fragments.len();
        if end != start {
            self.parts.push(Part::Fragments(start..end));
            self.count += end - start;
        }
        Ok(())
    }

    fn check_boundaries(&self, source: &ModelSource, optical: &HashSet<usize>) -> Result<()> {
        let mut boundaries = BTreeMap::<usize, Boundary>::new();
        let mut add = |material: Option<usize>, points: &[Vec3], indices: &[u32]| -> Result<()> {
            if let Some(id) = material.filter(|i| optical.contains(i)) {
                boundaries.entry(id).or_default().add(points, indices)?;
            }
            Ok(())
        };
        for part in &self.parts {
            match part {
                Part::Original { primitive, indices } => {
                    let p = &source.prims[*primitive];
                    add(p.material, &p.positions, &p.indices[indices.clone()])?;
                }
                Part::Fragments(range) => {
                    for t in &self.fragments[range.clone()] {
                        add(t.material, &t.p, &[0, 1, 2])?;
                    }
                }
            }
        }
        for (id, boundary) in boundaries {
            boundary
                .check()
                .with_context(|| format!("RAYWEFT_interior 材质 {id}"))?;
        }
        Ok(())
    }

    pub(super) fn triangles(&self, source: &ModelSource, world: Mat4) -> Vec<ModelTri> {
        let mut out = Vec::with_capacity(self.count);
        for part in &self.parts {
            match part {
                Part::Original { primitive, indices } => {
                    let p = &source.prims[*primitive];
                    out.extend(
                        p.indices[indices.clone()]
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|&t| local_triangle(p, t)),
                    );
                }
                Part::Fragments(range) => out.extend_from_slice(&self.fragments[range.clone()]),
            }
        }
        // 静态建场只要局部角，实例矩阵由 TLAS 施加。也支持直接查询世界坐标。
        if world != Mat4::IDENTITY {
            let normal = Mat3::from_mat4(world).inverse().transpose();
            let mirror = world.determinant() < 0.;
            for t in &mut out {
                let order = if mirror { [0, 2, 1] } else { [0, 1, 2] };
                t.p = order.map(|i| world.transform_point3(t.p[i]));
                t.n = order.map(|i| normal * t.n[i]);
                t.uv = order.map(|i| t.uv[i]);
                t.tangent = t.tangent.map(|f| {
                    order.map(|i| {
                        (
                            world.transform_vector3(f[i].0),
                            if mirror { -f[i].1 } else { f[i].1 },
                        )
                    })
                });
            }
        }
        out
    }
}

/// 和原始库的单位矩阵路径共用此函数。三角形没有顶点法线时，原面和所有碎片都用同一面法线。
pub(super) fn local_triangle(p: &Prim, ids: [u32; 3]) -> ModelTri {
    let at = ids.map(|i| i as usize);
    let xyz = at.map(|i| p.positions[i]);
    let n = match &p.normals {
        Some(n) => at.map(|i| n[i].normalize_or_zero()),
        None => [(xyz[1] - xyz[0]).cross(xyz[2] - xyz[0]).normalize_or_zero(); 3],
    };
    let tangent = p.tangents.as_ref().map(|f| {
        at.map(|i| {
            let [x, y, z, hand] = f[i];
            (Vec3::new(x, y, z).normalize_or_zero(), hand)
        })
    });
    ModelTri {
        p: xyz,
        n,
        uv: at.map(|i| p.uvs[i]),
        tangent,
        material: p.material,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{model_gltf, HostModel};
    use glam::Vec2;
    use std::{path::Path, sync::Arc};

    #[test]
    fn shared_source_is_private_per_registration() -> Result<()> {
        use FaceSelection::*;
        let data = || gltf::import_slice(super::super::tests::RIGID.as_bytes()).unwrap();
        assert!(HostModel::register(data())?.mesh_views().is_err());
        let source = HostModel::register_meshes(data())?;
        let mut views = source.mesh_views()?;
        assert_eq!(views.select(0, |_, _| Ok(Keep))?, MeshChoice::Original);
        assert_eq!(views.select(0, |_, _| Ok(Remove))?, MeshChoice::Empty);
        assert!(views.select(0, |_, _| anyhow::bail!("取消")).is_err());
        assert!(views
            .select(0, |_, _| Ok(Cut(vec![DVec3::NAN; 3])))
            .is_err());
        assert!(views.select(1, |_, _| Ok(Keep)).is_err());
        assert!(views.is_empty());
        let keep_left = |_, _| Ok(Cut(vec![DVec3::X, (DVec3::X + DVec3::Y) * 0.5, DVec3::Z]));
        assert_eq!(
            views.select(0, keep_left)?,
            MeshChoice::Derived {
                mesh: 1,
                fragments: 1
            }
        );
        let mut other = source.mesh_views()?;
        let opposite = |_, _| Ok(Cut(vec![(DVec3::X + DVec3::Y) * 0.5, DVec3::Y, DVec3::Z]));
        assert_eq!(
            other.select(0, opposite)?,
            MeshChoice::Derived {
                mesh: 1,
                fragments: 1
            }
        );
        assert_eq!(
            views.select(0, opposite)?,
            MeshChoice::Derived {
                mesh: 2,
                fragments: 1
            }
        );
        let a = HostModel::register_views(views)?;
        let b = HostModel::register_views(other)?;
        assert_ne!(a.uri(), b.uri());
        assert!(Arc::ptr_eq(&a.model().source, &source.model().source));
        let read = |h: &HostModel, id: usize| {
            h.model()
                .triangles(Mat4::IDENTITY, Some(&[id.to_string()]), None)
        };
        assert_eq!(read(&source, 0)?, read(&a, 0)?);
        assert!(read(&source, 1).is_err());
        assert_eq!(read(&a, 2)?, read(&b, 1)?);
        assert!(read(&b, 2).is_err());
        drop(source);
        let key = ["1".to_string()];
        let resolved = model_gltf(a.uri(), Path::new(""))?;
        assert_eq!(resolved.used_materials(Some(&key)), [None]);
        assert_eq!(read(&a, 1)?[0].p, [Vec3::ZERO, Vec3::X * 0.5, Vec3::Y]);
        assert_eq!(read(&a, 1)?[0].n, [Vec3::Z; 3]);
        assert!(read(&a, 1)?[0].tangent.is_none());
        let mirror = Mat4::from_scale(Vec3::new(-2., 3., 1.));
        let placed = resolved.triangles(mirror, Some(&key), None)?;
        assert_eq!(placed[0].p, [Vec3::ZERO, Vec3::Y * 3., -Vec3::X]);
        Ok(())
    }

    #[test]
    fn fragment_preserves_corner_fields_until_shading() -> Result<()> {
        let mut v = Variant::default();
        let src = ModelTri {
            p: [Vec3::ZERO, Vec3::X, Vec3::Y],
            n: [Vec3::Z, Vec3::Y, Vec3::X],
            uv: [Vec2::ZERO, Vec2::X, Vec2::Y],
            tangent: Some([(Vec3::X, -1.), (Vec3::Z, 1.), (Vec3::Y, 1.)]),
            material: Some(3),
        };
        v.cut(
            &src,
            &[
                (DVec3::X + DVec3::Y) * 0.5,
                DVec3::Y,
                DVec3::Z,
                (DVec3::Z + DVec3::X) * 0.5,
            ],
        )?;
        assert_eq!(v.count, 2);
        assert_eq!(v.fragments[0].n[0], Vec3::new(0., 0.5, 0.5));
        assert_eq!(v.fragments[1].uv[2], Vec2::Y * 0.5);
        assert_eq!(
            v.fragments[1].tangent.unwrap()[0],
            (Vec3::new(0.5, 0., 0.5), -1.)
        );
        assert_eq!(v.fragments[1].material, Some(3));
        let mut collapsed = Variant::default();
        collapsed.cut(&src, &[DVec3::X, DVec3::X, DVec3::Z])?;
        assert_eq!(collapsed.count, 0);
        Ok(())
    }
}
