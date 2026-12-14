//! 远场光强网。角度单位为度，按水平面逐行存储；不压缩到等距贴图，不改峰值。
use crate::scene::{GpuLight, Retained};
use anyhow::{ensure, Result};
use std::sync::Arc;
#[derive(Debug, Clone)]
pub struct Web(Arc<Vec<f32>>);
impl Web {
    pub fn new(kind: u32, vertical: &[f32], horizontal: &[f32], cd: &[f32]) -> Result<Self> {
        let axis = |a: &[f32]| a.iter().all(|x| x.is_finite()) && a.windows(2).all(|w| w[0] < w[1]);
        ensure!(
            (1..=3).contains(&kind)
                && vertical.len() >= 2
                && !horizontal.is_empty()
                && axis(vertical)
                && axis(horizontal),
            "invalid photometric axes"
        );
        ensure!(
            vertical.len().checked_mul(horizontal.len()) == Some(cd.len())
                && cd.iter().all(|x| x.is_finite() && *x >= 0.),
            "invalid photometric intensity"
        );
        let mut data = vec![
            kind as f32,
            vertical.len() as f32,
            horizontal.len() as f32,
            0.,
        ];
        data.extend_from_slice(vertical);
        data.extend_from_slice(horizontal);
        data.extend_from_slice(cd);
        Ok(Self(Arc::new(data)))
    }
    /// 仅宿主场景明确给出遮罩时追加两项余弦值，原始实测角表不变。
    pub fn with_cone(mut self, inner: f32, outer: f32) -> Result<Self> {
        ensure!(
            (0.0..=std::f32::consts::PI).contains(&outer) && (0.0..=outer).contains(&inner),
            "invalid cone"
        );
        let data = Arc::make_mut(&mut self.0);
        ensure!(data[3] == 0., "duplicate cone");
        data[3] = data.len() as f32;
        data.extend([outer.cos(), inner.cos()]);
        Ok(self)
    }
}
impl Retained {
    pub(crate) fn set_web(&mut self, id: u32, light: &crate::desc::Light) {
        if let crate::desc::Light::Photometric { web, .. } = light {
            self.webs.insert(id, web.clone());
        } else {
            self.webs.remove(&id);
        }
    }
    /// 排序、删除、增量编辑之后重新解析灯 ID。不把尾部标量算作灯或参与光源抽样。
    pub(crate) fn light_data<'a>(
        &self,
        lights: &'a [GpuLight],
    ) -> std::borrow::Cow<'a, [GpuLight]> {
        if self.webs.is_empty() {
            return std::borrow::Cow::Borrowed(lights);
        }
        let mut packed = lights.to_vec();
        let mut offsets = std::collections::HashMap::new();
        for (i, id) in self.light_nodes.iter().enumerate() {
            if lights[i].pos[3] != 4. {
                continue;
            }
            let web = &self.webs[id].0;
            let offset = *offsets.entry(Arc::as_ptr(web)).or_insert_with(|| {
                let start = packed.len();
                packed.resize(start + web.len().div_ceil(20), GpuLight::default());
                bytemuck::cast_slice_mut::<_, f32>(&mut packed[start..])[..web.len()]
                    .copy_from_slice(web);
                start as f32
            });
            packed[i].x[3] = offset;
        }
        std::borrow::Cow::Owned(packed)
    }
}
#[test]
fn web_follows_sorted_nodes() {
    let web = Web::new(1, &[0., 50., 180.], &[0., 180.], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let mut r = Retained {
        light_nodes: vec![8, 3, 4],
        ..Default::default()
    };
    r.webs.insert(3, web.clone());
    r.webs.insert(4, web);
    let mut l = GpuLight::default();
    l.pos[3] = 4.;
    let list = [GpuLight::default(), l, l];
    let packed = r.light_data(&list);
    assert_eq!(packed.len(), 4);
    assert_eq!(packed[1].x[3], 3.);
    assert_eq!(packed[2].x[3], 3.);
    assert_eq!(packed[3].pos, [1., 3., 2., 0.]);
    assert_eq!(packed[3].ext[2], 6.);
}
