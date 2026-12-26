// C-ABI shim around libjxl's Butteraugli comparator.
//
// `ButteraugliDistance` takes `jxl::ImageBundle`s, not raw buffers, so this
// shim builds one from the caller's packed RGB float data, tagged with the color
// the caller declares (the same approach as `ssimulacra2_shim.cc`). libjxl then
// converts it to linear sRGB and blends any alpha. The shim fills a per-pixel
// diffmap and pools it into a scalar distance with the caller's `pnorm`, so the
// p-norm is configurable rather than fixed at Butteraugli's internal default.
//
// The vendored C++ fails in two ways. An exception, such as `std::bad_alloc`
// from a container, is caught at the C boundary below and reported as a failure;
// letting it unwind into Rust would be undefined behaviour. A failed `JXL_CHECK`
// traps and cannot be caught, so Rust validates everything it can before
// calling. What remains, chiefly a failed image allocation, still ends the
// process.

#include "butteraugli_shim.h"

#include <cmath>
#include <new>

#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/enc_butteraugli_comparator.h"
#include "lib/jxl/enc_butteraugli_pnorm.h"
#include "lib/jxl/enc_color_management.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_metadata.h"
#include "shim_bundle.h"

namespace {

#ifdef IQA_SHIM_FAULTS
thread_local bool throw_next = false;
#endif

// The computation itself. May throw.
BaResult Compute(const float* orig_rgb, const float* dist_rgb,
                 const float* orig_alpha, const float* dist_alpha,
                 unsigned width, unsigned height, const IqaColor* color,
                 float intensity_target, float hf_asymmetry, double pnorm) {
  BaResult result = {0.0, IQA_STATUS_FAILED};
  if (orig_rgb == nullptr || dist_rgb == nullptr || color == nullptr) {
    return result;
  }
  const bool has_alpha = orig_alpha != nullptr;
  if (has_alpha != (dist_alpha != nullptr)) return result;
  // The reference algorithm requires at least 8x8; smaller inputs would hit a
  // JXL_CHECK abort inside libjxl.
  if (width < 8 || height < 8) return result;

  jxl::ColorEncoding encoding;
  if (!iqa_shim::MakeEncoding(*color, intensity_target, &encoding)) {
    result.status = IQA_STATUS_UNSUPPORTED_COLOR;
    return result;
  }
  // The images and the comparator must share one intensity target. The conversion
  // of PQ and HLG divides nits by the images', and the comparator multiplies by
  // its own (`params` below).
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

  jxl::ButteraugliParams params;
  params.hf_asymmetry = hf_asymmetry;
  params.intensity_target = intensity_target;

  // `ButteraugliDistance` converts to linear sRGB, runs the comparator, and
  // writes the per-pixel diffmap into `diffmap`. With alpha it runs on a black
  // and on a white background, and each pixel of `diffmap` is the larger of the
  // two. We discard its own (fixed) pooled score and re-pool the diffmap with the
  // caller's `pnorm`.
  jxl::ImageF diffmap;
  jxl::ButteraugliDistance(orig, dist, params, jxl::GetJxlCms(), &diffmap,
                           /*pool=*/nullptr);
  double score = jxl::ComputeDistanceP(diffmap, params, pnorm);
  if (std::isnan(score) || std::isinf(score)) return result;

  result.score = score;
  result.status = IQA_STATUS_OK;
  return result;
}

}  // namespace

extern "C" BaResult iqa_butteraugli_rgb_f32(
    const float* orig_rgb, const float* dist_rgb, const float* orig_alpha,
    const float* dist_alpha, unsigned width, unsigned height,
    const IqaColor* color, float intensity_target, float hf_asymmetry,
    double pnorm) {
  try {
    return Compute(orig_rgb, dist_rgb, orig_alpha, dist_alpha, width, height,
                   color, intensity_target, hf_asymmetry, pnorm);
  } catch (...) {
    return BaResult{0.0, IQA_STATUS_FAILED};
  }
}

#ifdef IQA_SHIM_FAULTS
extern "C" void iqa_butteraugli_throw_next(void) { throw_next = true; }
#endif
