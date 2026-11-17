use std::path::PathBuf;

fn main() {
    let compiler = shaderc::Compiler::new().expect("failed to create shader compiler");
    let options = |env: shaderc::EnvVersion, spirv: shaderc::SpirvVersion| {
        let mut options = shaderc::CompileOptions::new().expect("failed to create compile options");
        options.set_target_env(shaderc::TargetEnv::Vulkan, env as u32);
        options.set_target_spirv(spirv);
        options.set_include_callback(|name, _, _, _| {
            Ok(shaderc::ResolvedInclude {
                resolved_name: name.to_string(),
                content: std::fs::read_to_string(format!("src/shaders/{name}")).map_err(|e| e.to_string())?,
            })
        });
        options
    };
    let options13 = options(shaderc::EnvVersion::Vulkan1_3, shaderc::SpirvVersion::V1_6);
    let options11 = std::env::var_os("CARGO_FEATURE_VULKAN11").map(|_| {
        let mut o = options(shaderc::EnvVersion::Vulkan1_1, shaderc::SpirvVersion::V1_3);
        o.add_macro_definition("VK11", None);
        o
    });
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=src/shaders");

    for entry in std::fs::read_dir("src/shaders").unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        println!("cargo:rerun-if-changed={}", path.display());
        let kind = match path.extension().and_then(|e| e.to_str()) {
            Some("vert") => shaderc::ShaderKind::Vertex,
            Some("frag") => shaderc::ShaderKind::Fragment,
            Some("comp") => shaderc::ShaderKind::Compute,
            _ => continue,
        };
        let source = std::fs::read_to_string(&path).unwrap();
        let spirv = compiler
            .compile_into_spirv(&source, kind, name, "main", Some(&options13))
            .unwrap_or_else(|e| panic!("failed to compile {name}: {e}"));
        std::fs::write(out.join(format!("{name}.spv")), spirv.as_binary_u8()).unwrap();
        if let Some(options11) = &options11 {
            let spirv = compiler
                .compile_into_spirv(&source, kind, name, "main", Some(options11))
                .unwrap_or_else(|e| panic!("failed to compile {name} for Vulkan 1.1: {e}"));
            std::fs::write(out.join(format!("{name}.vk11.spv")), spirv.as_binary_u8()).unwrap();
        }
    }
}
