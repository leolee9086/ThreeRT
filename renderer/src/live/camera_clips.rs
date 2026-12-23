//! 仅修改相机首段的候选可见性。阴影、介质、发光面积和光照缓存仍属于完整场景。
//! 目录和框号均相对本段，环境或几何扩容只需更新一次段基址。
use super::*;
use anyhow::ensure;

type Rows = [[f32; 4]; 6];

#[derive(Debug, Clone, Copy)]
pub(super) struct Layout {
    // 两个词：框号数组和几何数组相对段首的词地址。
    directory: [u32; 2],
    count: usize,
    shared: bool,
}

impl Layout {
    fn new(
        capacity: usize,
        shared: bool,
        spans: &[[u32; 2]],
        refs: &[u32],
        count: usize,
    ) -> Result<Self> {
        ensure!(
            spans.len() == if shared { 1 } else { capacity },
            "相机裁剪区间与当前场景的对象槽不符"
        );
        // 先验证地址再写入队列，不向着色器暴露部分生效的区间。
        let first = 2 + spans.len() * 2;
        let rows = first + refs.len();
        let bytes = rows as u64 * 4 + count as u64 * size_of::<Rows>() as u64;
        ensure!(bytes <= u32::MAX as u64, "相机裁剪表超出字节寻址范围");
        ensure!(
            spans
                .iter()
                .all(|&[a, b]| a <= b && b as usize <= refs.len()),
            "相机裁剪区间越界"
        );
        ensure!(
            refs.iter().all(|&i| (i as usize) < count),
            "相机裁剪框号越界"
        );
        Ok(Self {
            directory: [first as u32, rows as u32],
            count,
            shared,
        })
    }

    fn row_byte(self, index: usize) -> u64 {
        self.directory[1] as u64 * 4 + (index * size_of::<Rows>()) as u64
    }
}

impl LiveCore {
    /// 渲染对象号和硬件实例编号不同。一件模型的多个网格实例可以共用这个对象槽。
    pub fn camera_object_slot(&self, id: u32) -> Option<usize> {
        self.sc.tables.retained.object(id).map(|slot| slot as usize)
    }

    pub fn camera_object_capacity(&self) -> usize {
        self.sc.tables.objects.len() / self.sc.tables.stride
    }

    /// 整场重建或增删对象后失效；原场景的纯移动、换镜头和改材质不必重新枚举对象。
    pub fn camera_clips_bound(&self) -> bool {
        self.sc.camera_clips.is_some()
    }

    pub(super) fn invalidate_clip_slots(&mut self) {
        if self.sc.camera_clips.is_some_and(|layout| !layout.shared) {
            self.clear_camera_clips();
        }
    }

    pub fn clear_camera_clips(&mut self) {
        self.sc.camera_clips = None;
        if self.sc.base.camera_clip[1] != 0.0 {
            self.sc.base.camera_clip[1] = 0.0;
            self.reset_history();
        }
    }

    /// `shared` 时所有实例共用一个区间，否则按对象槽寻址。空引用不改变光追快路径。
    /// 每框依次为世界原点、逆基的三行、局部下界和上界，行尾补零。
    pub fn set_camera_clips(
        &mut self,
        shared: bool,
        spans: &[[u32; 2]],
        refs: &[u32],
        rows: &[Rows],
    ) -> Result<()> {
        let layout = Layout::new(
            self.camera_object_capacity(),
            shared,
            spans,
            refs,
            rows.len(),
        )?;
        if refs.is_empty() {
            self.clear_camera_clips();
            self.sc.camera_clips = Some(layout);
            return Ok(());
        }
        ensure!(
            self.g.hwrt && self.sc.procs.is_empty(),
            "相机独立框目前仅支持硬件光追三角形场景"
        );
        let bytes = layout.row_byte(rows.len());
        let section = Stream::CameraClips;
        let up = &mut self.sc.up;
        if bytes > up.words.cap(section) {
            ensure!(
                self.g.buffer_fits(up.words.size_with(section, bytes)),
                "相机裁剪表与场景合计超出显卡缓冲上限"
            );
            up.words.grow(&self.g.device, &self.g.queue, section, bytes);
            self.g.rebind_scene(up);
        }
        let q = &self.g.queue;
        up.words
            .write(q, section, 0, bytemuck::cast_slice(&layout.directory));
        up.words.write(q, section, 8, bytemuck::cast_slice(spans));
        up.words.write(
            q,
            section,
            layout.directory[0] as u64 * 4,
            bytemuck::cast_slice(refs),
        );
        up.words
            .write(q, section, layout.row_byte(0), bytemuck::cast_slice(rows));
        self.sc.camera_clips = Some(layout);
        self.sc.base.camera_clip[1] = if shared { 1.0 } else { 2.0 };
        self.reset_history();
        Ok(())
    }

    /// 过滤关系不变，只传发生变换的框，不复制十万实例的区间和引用。
    pub fn move_camera_clips(&mut self, changes: &[(usize, Rows)]) -> Result<()> {
        let Some(layout) = self.sc.camera_clips else {
            return Err(anyhow!("场景对象已变化，请重新绑定相机裁剪"));
        };
        ensure!(
            changes.iter().all(|(i, _)| *i < layout.count),
            "移动的相机裁剪框号越界"
        );
        if changes.is_empty() || self.sc.base.camera_clip[1] == 0.0 {
            return Ok(());
        }
        for (i, rows) in changes {
            self.sc.up.words.write(
                &self.g.queue,
                Stream::CameraClips,
                layout.row_byte(*i),
                bytemuck::bytes_of(rows),
            );
        }
        self.reset_history();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_clips_sparse_and_shared_offsets() {
        // 槽 1 空，槽 2 和槽 0 引用不同的框。最后一行更新恰好止于总长度。
        let sparse = Layout::new(3, false, &[[0, 1], [0, 0], [1, 3]], &[0, 1, 0], 2).unwrap();
        assert_eq!(sparse.directory, [8, 11]);
        assert_eq!(sparse.row_byte(1), 44 + 96);
        assert_eq!(sparse.row_byte(2), 44 + 192);
        let all = Layout::new(100_000, true, &[[0, 1]], &[0], 1).unwrap();
        assert_eq!(all.row_byte(1), 116);
        assert!(Layout::new(1, false, &[[0, 0]], &[], 1).is_ok());
    }

    #[test]
    fn camera_clips_reject_stale_and_invalid_indices() {
        for (n, span, refs) in [
            (2, [0, 1], [0]),
            (1, [1, 0], [0]),
            (1, [0, 2], [0]),
            (1, [0, 1], [1]),
        ] {
            assert!(Layout::new(n, false, &[span], &refs, 1).is_err());
        }
    }
}
