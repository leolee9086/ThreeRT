# ThreeRT 分叉：光纬渲染约束

## 光纬只有一套统一光追渲染管线

**光纬的所有性能优化和改进必须在这套统一、完整的光追管线上成立。** 场景一直可编辑，没有可供选路的“简单场景”和“复杂场景”。

- 光纬使用 `PipelineMode::SceneIndependent`。设备创建时按硬件能力、绑定布局一次准备各阶段的唯一入口；同设备视口、摄影、全景、无窗口与换场共享不可变的入口集合。
- 禁止根据猜测或实际统计的材质、光照、几何、介质、可见性等场景特性，选择、编译、裁剪、预热或缓存管线变体。预编译多套再选、异步编译、着色器特化常量、功能白名单和“通用回退”同样禁止。
- 特性位只描述当帧数据和资源需求。允许按实际交点和参数做运行时计算，不允许它们改变光纬模块、入口或管线身份。各个计算阶段不是多套光追方案。
- `renderer/src/gpu` 负责设备契约；`renderer/src/live` 更新参数并提交，不能因编辑或出图进入其他 ThreeRT 宿主的场景编译路径。外部宿主接口不得成为光纬的旁路。

## 合入检查

- 对比不同特性位生成的运行时模块，并确认没有场景可覆盖常量。用真设备检查主追踪和各阶段句柄，跨编辑、换场和独立场景保持不变，按场景编译缓存不增长。
- 在 `renderer` 运行 `cargo test --release --no-default-features --lib -- scene_independent`；具备硬件光追时追加 `cargo test --release --no-default-features --lib -- --ignored --test-threads=1 scene_independent` 并检查 `independent_scene_reuses_device_not_writable_state`。
- 连续修改材质、灯光和环境，核对当帧数据及画面变化与恢复。固定样张或单场景跑分快不能证明契约成立。
