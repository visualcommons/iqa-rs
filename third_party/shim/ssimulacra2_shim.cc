// C-ABI shim around the cloudinary/ssimulacra2 C++ reference.
//
// `ComputeSSIMULACRA2` takes `jxl::ImageBundle`s, not raw buffers, so this
// shim builds one from the caller's packed RGB float data, tagged with the color
// the caller declares; the reference then converts it to linear sRGB. Images with
// alpha are blended and scored as the reference's own `main` does.
//
// The vendored C++ fails in two ways. An exception, such as `std::bad_alloc`
// from a container, is caught at the C boundary below and reported as a failure;
// letting it unwind into Rust would be undefined behaviour. A failed `JXL_CHECK`
// traps and cannot be caught, so Rust validates everything it can before
// calling. What remains, chiefly a failed image allocation, still ends the
// process.

#include "ssimulacra2_shim.h"

#include <algorithm>
#include <cmath>
#include <new>

#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/common.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_metadata.h"
#include "shim_bundle.h"
#include "ssimulacra2.h"

namespace {

#ifdef IQA_SHIM_FAULTS
thread_local bool throw_next = false;
#endif

// The computation itself. May throw.
S2Result Compute(const float* orig_rgb, const float* dist_rgb,
                 const float* orig_alpha, const float* dist_alpha,
                 unsigned width, unsigned height, const IqaColor* color) {
  S2Result result = {0.0, IQA_STATUS_FAILED};
  if (orig_rgb == nullptr || dist_rgb == nullptr || color == nullptr) {
    return result;
  }
  const bool has_alpha = orig_alpha != nullptr;
  if (has_alpha != (dist_alpha != nullptr)) return result;
  // The reference algorithm requires at least 8x8; smaller inputs would hit a
  // JXL_CHECK abort inside libjxl.
  if (width < 8 || height < 8) return result;

  // Keep libjxl's default intensity target, as the reference does: its XYB
  // conversion scales light by the ratio of the two.
  const float intensity_target = jxl::kDefaultIntensityTarget;
  jxl::ColorEncoding encoding;
  if (!iqa_shim::MakeEncoding(*color, intensity_target, &encoding)) {
    result.status = IQA_STATUS_UNSUPPORTED_COLOR;
    return result;
  }
  jxl::ImageMetadata metadata;
  iqa_shim::SetMetadata(intensity_target, has_alpha, &metadata);
  jxl::ImageBundle orig = iqa_shim::MakeBundle(&metadata, encoding, orig_rgb,
                                               orig_alpha, width, height);
  jxl::ImageBundle dist = iqa_shim::MakeBundle(&metadata, encoding, dist_rgb,
                                               dist_alpha, width, height);

#ifdef IQA_SHIM_FAULTS
  // After the bundles exist, so that unwinding has destructors to run.
  if (throw_next) {
    throw_next = false;
    throw std::bad_alloc();
  }
#endif

  double score;
  if (has_alpha) {
    // As `ssimulacra2_main.cc`: blend on a dark and a bright background, and
    // report the worse score.
    score = std::min(ComputeSSIMULACRA2(orig, dist, 0.1f).Score(),
                     ComputeSSIMULACRA2(orig, dist, 0.9f).Score());
  } else {
    score = ComputeSSIMULACRA2(orig, dist).Score();
  }
  if (std::isnan(score) || std::isinf(score)) return result;

  result.score = score;
  result.status = IQA_STATUS_OK;
  return result;
}

}  // namespace

extern "C" S2Result iqa_ssimulacra2_rgb_f32(
    const float* orig_rgb, const float* dist_rgb, const float* orig_alpha,
    const float* dist_alpha, unsigned width, unsigned height,
    const IqaColor* color) {
  try {
    return Compute(orig_rgb, dist_rgb, orig_alpha, dist_alpha, width, height,
                   color);
  } catch (...) {
    return S2Result{0.0, IQA_STATUS_FAILED};
  }
}

#ifdef IQA_SHIM_FAULTS
extern "C" void iqa_ssimulacra2_throw_next(void) { throw_next = true; }
#endif
