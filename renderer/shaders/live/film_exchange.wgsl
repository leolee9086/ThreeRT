// 矩形历史搬运。所有地址、跨度和行长都以 8 字节为单位。
// 原样复制打包的半精度、法线、随机状态和储备池，不做浮点解码。
struct Region {
    src: vec2<u32>,
    dst: vec2<u32>,
    extent: vec2<u32>,
};
@group(0) @binding(0) var<uniform> region: Region;
@group(0) @binding(1) var<storage, read> input_words: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> output_words: array<vec2<u32>>;

@compute @workgroup_size(64, 2)
fn exchange(@builtin(global_invocation_id) pos: vec3<u32>) {
    if (any(pos.xy >= region.extent)) { return; }
    let i = region.src.x + pos.y * region.src.y + pos.x;
    let j = region.dst.x + pos.y * region.dst.y + pos.x;
    output_words[j] = input_words[i];
}
