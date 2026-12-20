//! 即使不启用分页，也必须验证静止历史能随交互及时失效。
use super::{LiveCore, SensorHistory};
use anyhow::{Result, ensure};

// 读本次提交写入的整张 color_hist，不能通过 CPU 侧帧号推断着色器是否真的收敛。
fn max_age(core: &LiveCore) -> Result<f32> {
    let done = core.frame.wrapping_sub(core.film_epoch);
    let buf = core.targets.buf("color_hist");
    let bytes = u64::from(core.w) * u64::from(core.h) * 16;
    let pixels = super::inplace_tests::read_back::<[f32; 4]>(
        core,
        &buf.buffer,
        buf.offset + u64::from(done & 1) * bytes,
        bytes,
    );
    ensure!(
        pixels.iter().flatten().all(|x| x.is_finite()),
        "成片历史非有限"
    );
    Ok(pixels.iter().map(|p| p[3]).fold(0.0, f32::max))
}

#[test]
#[ignore = "需要真机读取传感器时域历史"]
fn fixed_sensor_yields_to_interaction() -> Result<()> {
    use SensorHistory::{Progressive, Responsive};
    let mut core = super::display::tests::fixture_lit(
        327,
        203,
        serde_json::json!({"mode":"manual", "ev100":0}),
        14,
    )?;
    core.set_scale(1.0);
    // w<=16 是交互重投影的置信度；其上的增量才是静止帧龄，不是 spp。
    const INTERACTIVE: f32 = 16.0;
    for _ in 0..32 {
        core.render_sensor(Progressive, |_, _| {});
    }
    assert_eq!(max_age(&core)?, INTERACTIVE + 32.0);
    let mut camera = core.cam;
    camera.pos += camera.right * 0.04;
    core.set_camera(camera);
    core.render_sensor(Progressive, |_, _| {});
    assert!(max_age(&core)? <= INTERACTIVE, "平移时沿用了静止长历史");
    core.render_sensor(Progressive, |_, _| {});
    assert_eq!(max_age(&core)?, INTERACTIVE + 1.0);
    core.render_sensor(Responsive, |_, _| {});
    assert!(max_age(&core)? <= INTERACTIVE);
    core.render_sensor(Progressive, |_, _| {});
    assert_eq!(max_age(&core)?, INTERACTIVE + 1.0);
    core.advance_time(1.0 / 60.0);
    core.render_sensor(Progressive, |_, _| {});
    assert!(max_age(&core)? <= INTERACTIVE);
    core.set_scale(0.75);
    core.render_sensor(Progressive, |_, _| {});
    assert!(max_age(&core)? <= INTERACTIVE);
    core.set_scale(1.0);
    core.render_sensor(Progressive, |_, _| {});
    assert!(max_age(&core)? <= INTERACTIVE, "尺寸改变后未重新确认历史");
    core.render_sensor(Progressive, |_, _| {});
    assert_eq!(max_age(&core)?, INTERACTIVE + 1.0);
    // 与编辑器提交灯具变更相同的失效信号，检查短历史窗口不会重新拉长。
    core.lit_changed = core.frame;
    for _ in 0..45 {
        core.render_sensor(Progressive, |_, _| {});
    }
    assert!(max_age(&core)? <= INTERACTIVE);
    core.render_sensor(Progressive, |_, _| {});
    assert_eq!(max_age(&core)?, INTERACTIVE + 1.0);
    core.reset_history();
    core.render_sensor(Progressive, |_, _| {});
    assert_eq!(max_age(&core)?, INTERACTIVE + 1.0);
    Ok(())
}
