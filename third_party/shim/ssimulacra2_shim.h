/* C-ABI shim around the cloudinary/ssimulacra2 C++ reference.
 *
 * This header is deliberately pure C so `bindgen` never has to parse C++. It
 * is iqa-rs's own code, kept beside the vendored submodule rather than inside
 * it. The matching implementation is `ssimulacra2_shim.cc`. */

#ifndef IQA_SSIMULACRA2_SHIM_H_
#define IQA_SSIMULACRA2_SHIM_H_

#include "shim_color.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Outcome of a SSIMULACRA2 computation. `score` is set only if `status` is
 * `IQA_STATUS_OK`. */
typedef struct S2Result {
  double score;
  int status;
} S2Result;

/* Computes the SSIMULACRA2 score between two images.
 *
 * `orig_rgb` and `dist_rgb` are tightly packed, row-major RGB buffers of
 * `width * height * 3` floats, encoded as `color` says, in which 1.0 is full
 * scale. `orig_alpha` and `dist_alpha` are both null, or both buffers of
 * `width * height` floats in 0.0..=1.0: straight alpha.
 * Images with alpha are blended on a dark and a bright background, as the
 * reference tool does, and the worse score counts. Both images must be at least
 * 8x8.
 *
 * Returns `IQA_STATUS_FAILED` on invalid input or if the C++ code throws; no
 * exception leaves this function. A failed `JXL_CHECK`, such as an image plane
 * that cannot be allocated, ends the process instead. */
S2Result iqa_ssimulacra2_rgb_f32(const float* orig_rgb, const float* dist_rgb,
                                 const float* orig_alpha,
                                 const float* dist_alpha, unsigned width,
                                 unsigned height, const IqaColor* color);

#ifdef IQA_SHIM_FAULTS
/* Test hook, absent from release builds: makes this thread's next call to
 * `iqa_ssimulacra2_rgb_f32` throw inside the C++ code. */
void iqa_ssimulacra2_throw_next(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* IQA_SSIMULACRA2_SHIM_H_ */
