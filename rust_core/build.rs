//! Compiles the XLA FFI adapter when the `ffi` feature is enabled.
#[cfg(feature = "ffi")]
use std::path::PathBuf;

fn main() {
    #[cfg(feature = "ffi")]
    {
        let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());

        // Cargo compilation instructions by printing to stdout. See https://doc.rust-lang.org/cargo/reference/build-scripts.html#outputs-of-the-build-script
        println!("cargo:rerun-if-changed=src");
        println!("cargo:rerun-if-changed=cbindgen.toml");
        println!("cargo:rerun-if-env-changed=JAX_FFI_INCLUDE_DIR");
        println!("cargo:rerun-if-env-changed=PYO3_PYTHON");

        let jax_include =
            std::env::var("JAX_FFI_INCLUDE_DIR").unwrap_or_else(|_| locate_jax_include());

        let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        let cbind_config = cbindgen::Config::from_file(manifest.join("cbindgen.toml"))
            .expect("failed to read cbindgen.toml");

        cbindgen::Builder::new()
            .with_crate(&manifest)
            .with_config(cbind_config)
            .generate()
            .expect("failed to generate C header")
            .write_to_file(out_dir.join("psrspin_core.h"));

        cc::Build::new()
            .cpp(true)
            .std("c++17") // XLA FFI headers require C++17
            .include(jax_include)
            .include(&out_dir)
            .file(manifest.join("src/ffi/handlers.cc"))
            .warnings(false)
            .compile("psrspin_ffi_handlers");
    }
}

#[cfg(feature = "ffi")]
fn locate_jax_include() -> String {
    let python = std::env::var("PYO3_PYTHON").unwrap_or_else(|_| "python3".into());
    let output = std::process::Command::new(&python)
        .args([
            "-c",
            "import pathlib, jaxlib; print(pathlib.Path(jaxlib.__file__).parent / 'include')",
        ])
        .output()
        .unwrap_or_else(|err| panic!("failed to run {python} to locate JAX FFI headers: {err}"));
    assert!(
        output.status.success(),
        "install jaxlib for {python} or set JAX_FFI_INCLUDE_DIR: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().into()
}
