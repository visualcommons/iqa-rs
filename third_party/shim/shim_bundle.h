// Builds the libjxl inputs both shims need: a `ColorEncoding` from the caller's
// `IqaColor`, and an `ImageBundle` from packed samples.
//
// C++ only, and included by the two `.cc` files alone.

#ifndef IQA_SHIM_BUNDLE_H_
#define IQA_SHIM_BUNDLE_H_

#include <cstddef>
#include <utility>

#include "lib/jxl/base/padded_bytes.h"
#include "lib/jxl/color_encoding_internal.h"
#include "lib/jxl/enc_color_management.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_bundle.h"
#include "lib/jxl/image_metadata.h"
#include "shim_color.h"

namespace iqa_shim {

inline jxl::CIExy ToXy(const double xy[2]) {
  jxl::CIExy out;
  out.x = xy[0];
  out.y = xy[1];
  return out;
}

// Whether libjxl takes both coordinates. It treats zero as invalid, and its
// `Customxy` holds millionths, of which it can encode -2^21 to 2^21 - 1.
inline bool IsEncodable(const double xy[2]) {
  for (int i = 0; i < 2; ++i) {
    if (!(xy[i] != 0.0 && -2.097152 <= xy[i] && xy[i] <= 2.097151)) {
      return false;
    }
  }
  return true;
}

// Sets `out` to `color`. Returns false if libjxl cannot convert that color to
// linear sRGB, which the metrics would otherwise find out in a `JXL_CHECK` that
// ends the process.
inline bool MakeEncoding(const IqaColor& color, float intensity_target,
                         jxl::ColorEncoding* out) {
  // libjxl refuses these itself, but it prints each refusal to stderr unless it
  // is compiled with `NDEBUG`. The calls below still check for, and print, what
  // is left: colors so extreme that they do not survive the ICC profile, such as
  // a coordinate that rounding there moves past the limit.
  if (!IsEncodable(color.red) || !IsEncodable(color.green) ||
      !IsEncodable(color.blue) || !IsEncodable(color.white)) {
    return false;
  }
  // `AdaptToXYZD50` in color_encoding_internal.cc.
  if (color.white[0] < 0.0 || color.white[0] > 1.0 || color.white[1] < 0.0 ||
      color.white[1] > 1.0) {
    return false;
  }
  // `kMaxGamma` in color_encoding_internal.cc.
  if (color.transfer == IQA_TRANSFER_GAMMA &&
      !(1.0 <= color.gamma && color.gamma <= 8192.0)) {
    return false;
  }

  out->SetColorSpace(jxl::ColorSpace::kRGB);
  jxl::PrimariesCIExy primaries;
  primaries.r = ToXy(color.red);
  primaries.g = ToXy(color.green);
  primaries.b = ToXy(color.blue);
  // Both recognize the standard values, so BT.709 becomes `Primaries::kSRGB`.
  if (!out->SetWhitePoint(ToXy(color.white))) return false;
  if (!out->SetPrimaries(primaries)) return false;

  switch (color.transfer) {
    case IQA_TRANSFER_SRGB:
      out->tf.SetTransferFunction(jxl::TransferFunction::kSRGB);
      break;
    case IQA_TRANSFER_BT709:
      out->tf.SetTransferFunction(jxl::TransferFunction::k709);
      break;
    case IQA_TRANSFER_GAMMA:
      // libjxl takes the exponent from light to sample.
      if (!out->tf.SetGamma(1.0 / color.gamma)) return false;
      break;
    case IQA_TRANSFER_LINEAR:
      out->tf.SetTransferFunction(jxl::TransferFunction::kLinear);
      break;
    case IQA_TRANSFER_PQ:
      out->tf.SetTransferFunction(jxl::TransferFunction::kPQ);
      break;
    case IQA_TRANSFER_HLG:
      out->tf.SetTransferFunction(jxl::TransferFunction::kHLG);
      break;
    default:
      return false;
  }
  if (!out->CreateICC()) return false;
  if (out->IsSRGB()) return true;

  // libjxl hands a color to its CMS as an ICC profile and reads the fields back
  // from it. Only if it recognizes PQ or HLG there does it apply the intensity
  // target; otherwise it would use the relative curve in the profile.
  jxl::ColorEncoding parsed;
  jxl::PaddedBytes icc = out->ICC();
  if (!parsed.SetICC(std::move(icc))) return false;
  if (out->tf.IsPQ() && !parsed.tf.IsPQ()) return false;
  if (out->tf.IsHLG() && !parsed.tf.IsHLG()) return false;

  jxl::ColorSpaceTransform transform(jxl::GetJxlCms());
  return transform.Init(*out, jxl::ColorEncoding::LinearSRGB(false),
                        intensity_target, /*xsize=*/1, /*num_threads=*/1);
}

// Describes images whose full scale is `intensity_target` nits, with straight
// alpha if `has_alpha`.
inline void SetMetadata(float intensity_target, bool has_alpha,
                        jxl::ImageMetadata* metadata) {
  metadata->SetIntensityTarget(intensity_target);
  // The images hold floats; the number only says that there is an alpha channel.
  metadata->SetAlphaBits(has_alpha ? 32 : 0, /*alpha_is_premultiplied=*/false);
}

// Copies one channel of `packed`, which interleaves `stride` of them, into
// `plane`.
//
// Highway pads each row up to a SIMD-vector multiple; those trailing lanes are
// uninitialized at allocation. Butteraugli's convolutions use unaligned loads
// that touch them, so leaving them unset makes the score depend on whatever
// garbage the allocation happened to contain -- nondeterministic across builds,
// and only invisible when the width is already vector-aligned (e.g. 64).
// Replicate the last real pixel across the padding (edge clamp) so every lane it
// can read is defined and the boundary stays benign. SSIMULACRA2 clamps its reads
// to `xsize()-1` (see `Downsample` in ssimulacra2.cc), so there the fill changes
// nothing and only guards against a libjxl change.
inline void FillPlane(const float* packed, size_t stride, jxl::ImageF* plane) {
  const size_t width = plane->xsize();
  const size_t row_pixels = static_cast<size_t>(plane->PixelsPerRow());
  for (size_t y = 0; y < plane->ysize(); ++y) {
    float* row = plane->Row(y);
    const float* src = packed + y * width * stride;
    for (size_t x = 0; x < width; ++x) row[x] = src[x * stride];
    for (size_t x = width; x < row_pixels; ++x) row[x] = row[width - 1];
  }
}

// Builds a bundle by copying `rgb` (packed, row-major, 1.0 is full scale) and,
// unless it is null, `alpha`. `metadata` must agree about the alpha and outlive
// the returned bundle.
inline jxl::ImageBundle MakeBundle(const jxl::ImageMetadata* metadata,
                                   const jxl::ColorEncoding& encoding,
                                   const float* rgb, const float* alpha,
                                   size_t width, size_t height) {
  jxl::ImageF r(width, height), g(width, height), b(width, height);
  FillPlane(rgb + 0, 3, &r);
  FillPlane(rgb + 1, 3, &g);
  FillPlane(rgb + 2, 3, &b);
  jxl::ImageBundle bundle(metadata);
  bundle.SetFromImage(jxl::Image3F(std::move(r), std::move(g), std::move(b)),
                      encoding);
  if (alpha != nullptr) {
    jxl::ImageF plane(width, height);
    FillPlane(alpha, 1, &plane);
    bundle.SetAlpha(std::move(plane), /*alpha_is_premultiplied=*/false);
  }
  return bundle;
}

}  // namespace iqa_shim

#endif  // IQA_SHIM_BUNDLE_H_
