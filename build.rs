//! Build script.
//!
//! With only the pure-Rust metrics (`psnr`, `ssim`) this does nothing: no C or
//! C++ compiler is invoked. When `ssimulacra2` or `butteraugli` is enabled it
//! compiles the vendored libjxl C++ subset they share (see `mod native`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(any(feature = "ssimulacra2", feature = "butteraugli"))]
    native::build();
}

/// Compiles the vendored C++ that `ssimulacra2` and `butteraugli` bind to.
///
/// Both metrics are bound via FFI to libjxl-derived C++ rather than
/// reimplemented; they share the same libjxl subset, Highway, and lcms2, so
/// those are compiled once here and the metric-specific sources are added per
/// feature. This module is only compiled when at least one of the two features
/// is enabled, so `cc` and `pkg-config` stay out of a pure-Rust build's graph.
#[cfg(any(feature = "ssimulacra2", feature = "butteraugli"))]
mod native {
    use std::path::{Path, PathBuf};
    use std::{env, fs};

    // The libjxl color management both metrics use links one lcms2 backend.
    // Cargo unifies features across a dependency graph, so both can end up
    // enabled (two dependants with different choices, or `--all-features`):
    // `system-lcms2` then wins, because `vendored-lcms2` is on by default and
    // the system library is only ever an explicit request.
    #[cfg(not(any(feature = "vendored-lcms2", feature = "system-lcms2")))]
    compile_error!(
        "the `ssimulacra2`/`butteraugli` metrics need an lcms2 backend: enable \
         `vendored-lcms2` or `system-lcms2`"
    );

    /// Minimal stand-in for the `jxl_export.h` that libjxl's CMake generates.
    ///
    /// We link the libjxl subset statically, so every visibility macro is a
    /// no-op.
    const JXL_EXPORT_H: &str = "\
#ifndef JXL_EXPORT_H
#define JXL_EXPORT_H
#define JXL_EXPORT
#define JXL_NO_EXPORT
#define JXL_DEPRECATED
#define JXL_DEPRECATED_EXPORT
#define JXL_DEPRECATED_NO_EXPORT
#define JXL_EXPORT_DEPRECATED
#endif
";

    /// Stops the compiler from merging a multiplication and an addition into one
    /// operation, which rounds differently. Where the target has that operation
    /// (aarch64, or x86-64 with `-march=x86-64-v3`), scores would otherwise depend on
    /// the compiler and its flags. Highway's explicit ones are intrinsics and stay.
    ///
    /// `cc` puts `CFLAGS` and `CXXFLAGS` after this flag, so `-ffp-contract=fast` there, or
    /// `-ffast-math` with Clang, still turns the merging back on.
    ///
    /// MSVC does not take this flag. Since Visual Studio 2022 it merges them only with
    /// `/fp:contract` or `/fp:fast`.
    const NO_FP_CONTRACT: &str = "-ffp-contract=off";

    /// Google Highway library sources (the `hwy` CMake target).
    const HIGHWAY_SOURCES: &[&str] = &[
        "aligned_allocator.cc",
        "nanobenchmark.cc",
        "per_target.cc",
        "print.cc",
        "targets.cc",
        "timer.cc",
    ];

    /// Butteraugli sources libjxl's `jxl.cmake` subset does not list. These are
    /// hand-vendored under `third_party/butteraugli/` (see its README); paths
    /// are relative to that root and mirror libjxl's `lib/` layout so the
    /// subset's `#include "lib/jxl/..."` resolve unchanged.
    #[cfg(feature = "butteraugli")]
    const BUTTERAUGLI_SOURCES: &[&str] = &[
        "lib/jxl/convolve_separable5.cc",
        "lib/jxl/convolve_separable7.cc",
        "lib/jxl/convolve_slow.cc",
        "lib/jxl/convolve_symmetric3.cc",
        "lib/jxl/convolve_symmetric5.cc",
        "lib/jxl/butteraugli/butteraugli.cc",
        "lib/jxl/enc_butteraugli_comparator.cc",
        "lib/jxl/enc_butteraugli_pnorm.cc",
        "lib/jxl/enc_comparator.cc",
    ];

    pub fn build() {
        let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let out = PathBuf::from(env::var("OUT_DIR").unwrap());

        let third_party = manifest.join("third_party");
        let s2_src = third_party.join("ssimulacra2/src");
        let s2_lib = s2_src.join("lib");
        let highway = third_party.join("highway");
        let lcms2 = third_party.join("lcms2");
        let shim = third_party.join("shim");
        #[cfg(feature = "butteraugli")]
        let butteraugli = third_party.join("butteraugli");

        // The libjxl subset (in the ssimulacra2 submodule) and Highway are
        // needed by both metrics; assert on a shared subset header rather than
        // on ssimulacra2.cc.
        assert_submodule(&s2_lib.join("jxl/image.h"), "ssimulacra2");
        assert_submodule(&highway.join("hwy/highway.h"), "highway");
        #[cfg(feature = "ssimulacra2")]
        assert_submodule(&s2_src.join("ssimulacra2.cc"), "ssimulacra2");
        #[cfg(feature = "butteraugli")]
        assert!(
            butteraugli
                .join("lib/jxl/butteraugli/butteraugli.cc")
                .exists(),
            "third_party/butteraugli is missing its vendored libjxl sources",
        );

        for path in [&third_party, &shim] {
            println!("cargo:rerun-if-changed={}", path.display());
        }

        // Write the stand-in jxl_export.h that libjxl headers include as
        // "jxl/jxl_export.h"; `out` is added to the include path below.
        let export_dir = out.join("jxl");
        fs::create_dir_all(&export_dir).expect("create OUT_DIR/jxl");
        fs::write(export_dir.join("jxl_export.h"), JXL_EXPORT_H).expect("write jxl_export.h");

        // The libjxl subset + each enabled metric's sources + our shims, as one
        // archive. Compiled before highway/lcms2 so the static-link order
        // resolves dependencies left-to-right.
        let mut jxl = base_build();
        jxl.include(&s2_src) // resolves "lib/jxl/..." and "ssimulacra2.h"
            .include(s2_lib.join("include")) // resolves "jxl/cms_interface.h"
            .include(&highway)
            .include(&out) // resolves the generated "jxl/jxl_export.h"
            .include(&shim)
            .define("JPEGXL_MAJOR_VERSION", "0")
            .define("JPEGXL_MINOR_VERSION", "8")
            .define("JPEGXL_PATCH_VERSION", "0")
            .define("JXL_INTERNAL_LIBRARY_BUILD", None);

        // Unoptimized builds (which `cargo test` uses) get a hook that makes the
        // next shim call throw, so the tests can force a C++ exception. Release
        // builds do not contain it.
        println!("cargo:rustc-check-cfg=cfg(iqa_shim_faults)");
        if env::var("PROFILE").as_deref() == Ok("debug") {
            println!("cargo:rustc-cfg=iqa_shim_faults");
            jxl.define("IQA_SHIM_FAULTS", None);
        }

        // The vendored butteraugli root resolves the few extra "lib/jxl/..."
        // headers (convolve-inl.h, the butteraugli + comparator headers) the
        // subset omits. Its file set is disjoint from the subset, so the two
        // "lib/jxl" roots compose: shared headers resolve from the subset.
        #[cfg(feature = "butteraugli")]
        jxl.include(&butteraugli);

        // lcms2 headers for the jxl color-management sources. Vendored by
        // default; the system path returns pkg-config's include dirs instead.
        for dir in lcms2_include_dirs(&lcms2) {
            jxl.include(dir);
        }

        // The shared libjxl subset (needed by both metrics).
        for src in jxl_cmake_sources(&s2_lib.join("jxl.cmake")) {
            // Compiled through a shim that gives it a `cbrtf` which rounds the
            // same on every platform.
            if src == "jxl/enc_xyb.cc" {
                jxl.file(shim.join("enc_xyb_shim.cc"));
            } else {
                jxl.file(s2_lib.join(src));
            }
        }

        // ssimulacra2-specific sources + its shim.
        #[cfg(feature = "ssimulacra2")]
        {
            jxl.file(s2_src.join("ssimulacra2.cc"));
            jxl.file(shim.join("ssimulacra2_shim.cc"));
        }

        // butteraugli-specific sources + its shim.
        #[cfg(feature = "butteraugli")]
        {
            for src in BUTTERAUGLI_SOURCES {
                jxl.file(butteraugli.join(src));
            }
            jxl.file(shim.join("butteraugli_shim.cc"));
        }

        jxl.compile("iqa_native");

        // Highway, then lcms2: emitted after the archive that needs them.
        let mut hwy = base_build();
        hwy.include(&highway);
        for src in HIGHWAY_SOURCES {
            hwy.file(highway.join("hwy").join(src));
        }
        hwy.compile("hwy");

        // lcms2 last: compile the vendored archive (or re-probe the system
        // library) so its link directives land after the archive needing them.
        link_lcms2(&lcms2);
    }

    /// Resolves the lcms2 header include directories for the jxl build.
    ///
    /// `system-lcms2` takes precedence, so the vendored variant is compiled only
    /// without it.
    #[cfg(all(feature = "vendored-lcms2", not(feature = "system-lcms2")))]
    fn lcms2_include_dirs(lcms2: &Path) -> Vec<PathBuf> {
        assert_submodule(&lcms2.join("include/lcms2.h"), "lcms2");
        vec![lcms2.join("include")]
    }

    #[cfg(feature = "system-lcms2")]
    fn lcms2_include_dirs(_lcms2: &Path) -> Vec<PathBuf> {
        pkg_config::Config::new()
            .cargo_metadata(false)
            .probe("lcms2")
            .expect("lcms2 not found — install liblcms2-dev (Debian) / lcms2 (Homebrew)")
            .include_paths
    }

    /// Compiles the vendored lcms2 sources into `liblcms2.a`.
    ///
    /// lcms2 is plain C (unlike the C++ jxl subset), so it gets its own
    /// `cc::Build`. The math library is added explicitly: lcms2 calls `pow`/
    /// `sqrt`, and a static C archive does not pull `libm` in on its own.
    #[cfg(all(feature = "vendored-lcms2", not(feature = "system-lcms2")))]
    fn link_lcms2(lcms2: &Path) {
        let mut build = cc::Build::new();
        // Vendored code, not ours to fix; silence its warnings like the rest.
        build
            .warnings(false)
            .flag_if_supported(NO_FP_CONTRACT)
            .include(lcms2.join("include"));
        for entry in fs::read_dir(lcms2.join("src")).expect("read third_party/lcms2/src") {
            let path = entry.expect("read third_party/lcms2/src entry").path();
            if path.extension().is_some_and(|ext| ext == "c") {
                build.file(path);
            }
        }
        build.compile("lcms2");

        if cfg!(unix) {
            println!("cargo:rustc-link-lib=m");
        }
    }

    #[cfg(feature = "system-lcms2")]
    fn link_lcms2(_lcms2: &Path) {
        // Re-probe with cargo metadata enabled so the link directives are
        // emitted last in the link line.
        pkg_config::Config::new()
            .probe("lcms2")
            .expect("lcms2 not found — install liblcms2-dev (Debian) / lcms2 (Homebrew)");
    }

    /// A `cc::Build` configured for C++11 with libjxl's expected flags.
    ///
    /// Exceptions stay enabled: the shims catch them, so that a failed C++
    /// allocation becomes an error instead of unwinding into Rust.
    fn base_build() -> cc::Build {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++11")
            .flag_if_supported("-fno-rtti")
            .flag_if_supported(NO_FP_CONTRACT)
            // libjxl is warning-heavy; it is vendored code, not ours to fix.
            .warnings(false);
        // Disable Highway's SVE targets, so that aarch64 uses NEON. libjxl v0.8
        // gives wrong scores or aborts on them: its mirror tables hold four
        // lanes on SVE whatever the vector length (`convolve-inl.h`), and its
        // vertical blur steps by `MaxLanes`, not `Lanes` (`gauss_blur.cc`).
        // `SVE2_128` itself works, but Highway measures the vector length with
        // the enabled targets only, so alone it would also run on wider vectors.
        if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
            build.define(
                "HWY_DISABLED_TARGETS",
                "(HWY_SVE | HWY_SVE2 | HWY_SVE_256 | HWY_SVE2_128)",
            );
        }
        // MSVC runs destructors during unwinding only when asked to.
        if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            build.flag("/EHsc");
        }
        build
    }

    /// Extracts the uncommented `.cc` entries from libjxl's `jxl.cmake` source
    /// list, returning paths relative to `lib/`.
    fn jxl_cmake_sources(cmake: &Path) -> Vec<String> {
        let text =
            fs::read_to_string(cmake).unwrap_or_else(|e| panic!("read {}: {e}", cmake.display()));
        text.lines()
            .map(str::trim)
            .filter(|line| !line.starts_with('#'))
            .filter(|line| line.ends_with(".cc"))
            .map(str::to_owned)
            .collect()
    }

    fn assert_submodule(probe: &Path, name: &str) {
        assert!(
            probe.exists(),
            "third_party/{name} is not checked out (missing {}).\n\
             Run: git submodule update --init --recursive",
            probe.display(),
        );
    }
}
