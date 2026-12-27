// Compiles libjxl's `enc_xyb.cc` with a `cbrtf` that rounds the same everywhere.
//
// Its `ToXYB` calls `cbrtf` for one constant, the cube root of the opsin bias,
// and adds that to every sample. The result of `cbrtf` depends on the C library:
// MSVC's is one unit in the last place above the correctly rounded value, which
// SSIMULACRA2 amplifies to differences in the third decimal of a score or more.
//
// The vendored file calls `cbrtf` unqualified from inside `namespace jxl`, so the
// function below hides the library's. `build.rs` compiles this file in place of
// `enc_xyb.cc`.

#include <cmath>

namespace jxl {

// Rounds the cube root in double precision. For the bias that is the correctly
// rounded result: the exact root is 9e7 units in the last place of a double away
// from where the rounding to `float` would change, and no C library is that far off.
static inline float cbrtf(float x) {
  return static_cast<float>(std::cbrt(static_cast<double>(x)));
}

}  // namespace jxl

#include "lib/jxl/enc_xyb.cc"
