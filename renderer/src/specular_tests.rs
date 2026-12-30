//! 只检查导入边界和 GPU 参数约定；BRDF 的实际出光由白炉渲染回归验证。
use super::{gltf_material, GpuMaterial, MAT_GLTF_SPECULAR};
use serde_json::{json, Value};

fn import(extensions: Value) -> (GpuMaterial, Vec<(String, bool)>) {
    let data = json!({
        "asset": {"version": "2.0"},
        "images": [{"uri": "color.png"}, {"uri": "weight.png"}],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [{
            "pbrMetallicRoughness": {"metallicFactor": 0.25, "roughnessFactor": 0.5},
            "extensions": extensions
        }]
    });
    let doc = gltf::Gltf::from_slice(&serde_json::to_vec(&data).unwrap()).unwrap();
    let mut slots = Vec::new();
    let m = gltf_material(doc.materials().next(), &[], "sample", &mut |key, _, _| {
        slots.push(key);
        Ok(slots.len() as i32 - 1)
    })
    .unwrap();
    (m, slots)
}

#[test]
fn plain_and_default_extension_have_distinct_input_conventions() {
    let (plain, _) = import(json!({}));
    assert_eq!(plain.tex1[2] & MAT_GLTF_SPECULAR, 0);
    assert_eq!(plain.params[2], 0.5);
    let (m, slots) = import(json!({"KHR_materials_specular": {}}));
    assert_ne!(m.tex1[2] & MAT_GLTF_SPECULAR, 0);
    assert_eq!(m.layer[1], 1.5);
    assert_eq!(m.params, [0.25, 0.5, 1.0, 1.0]);
    assert_eq!(m.mp[0], [1.0, 1.0, 1.0, 0.0]);
    assert_eq!(m.mt, [-1; 8]);
    assert!(slots.is_empty());
}

#[test]
fn high_ior_preserves_rgb_and_weight_independently() {
    let (m, _) = import(json!({
        "KHR_materials_ior": {"ior": 1000},
        "KHR_materials_specular": {"specularColorFactor": [0.0, 0.25, 0.5], "specularFactor": 0.75}
    }));
    assert_eq!(m.layer[1], 1000.0);
    assert_eq!(m.mp[0], [0.0, 0.25, 0.5, 0.0]);
    assert_eq!(m.params[2], 0.75);
}

#[test]
fn color_is_srgb_and_alpha_can_share_its_slot() {
    for weight in [0, 1] {
        let (m, slots) = import(json!({"KHR_materials_specular": {
            "specularColorTexture": {"index": 0}, "specularTexture": {"index": weight}
        }}));
        assert_eq!(m.mt[..2], [0, weight]);
        assert_eq!(slots.len(), 1 + weight as usize);
        assert_eq!(slots[0], ("sample#img0".to_owned(), true));
        if weight == 1 {
            assert_eq!(slots[1], ("sample#img1".to_owned(), false));
        }
    }
}

#[test]
fn zero_weight_and_alpha_only_do_not_enable_a_color_map() {
    let (m, slots) = import(json!({"KHR_materials_specular": {
        "specularFactor": 0, "specularTexture": {"index": 1}
    }}));
    assert_eq!(m.params[2], 0.0);
    assert_eq!(m.mt[..2], [-1, 0]);
    assert_eq!(slots, [("sample#img1".to_owned(), false)]);
}

#[test]
fn transmission_and_legacy_gloss_keep_their_own_paths() {
    let (glass, _) = import(json!({
        "KHR_materials_transmission": {"transmissionFactor": 0.5},
        "KHR_materials_specular": {"specularFactor": 0}
    }));
    assert_eq!(glass.tex1[2] & MAT_GLTF_SPECULAR, 0);
    assert_eq!(glass.layer[0], 0.5);
    let (sg, _) = import(json!({"KHR_materials_pbrSpecularGlossiness": {
        "specularFactor": [0.2, 0.4, 0.8], "glossinessFactor": 0.75
    }}));
    assert_eq!(sg.tex1[2] & MAT_GLTF_SPECULAR, 0);
    assert_eq!(sg.mp[0], [0.2, 0.4, 0.8, 0.75]);
    assert_eq!(sg.params[1], 0.25);
}
