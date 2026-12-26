/* Types shared by the C ABI of `ssimulacra2_shim.h` and `butteraugli_shim.h`.
 *
 * Pure C, like those headers. `src/color.rs` mirrors these declarations. */

#ifndef IQA_SHIM_COLOR_H_
#define IQA_SHIM_COLOR_H_

/* Transfer functions, as `IqaColor.transfer`. */
enum {
  IQA_TRANSFER_SRGB = 0,
  IQA_TRANSFER_BT709 = 1,
  IQA_TRANSFER_GAMMA = 2,
  IQA_TRANSFER_LINEAR = 3,
  IQA_TRANSFER_PQ = 4,
  IQA_TRANSFER_HLG = 5
};

/* The color encoding of RGB samples. Chromaticities are CIE 1931 (x, y). */
typedef struct IqaColor {
  double red[2];
  double green[2];
  double blue[2];
  double white[2];
  /* The exponent from sample to light. Read only for `IQA_TRANSFER_GAMMA`. */
  double gamma;
  int transfer;
} IqaColor;

/* Outcomes of a metric, as the `status` of its result. */
enum {
  /* Invalid input, a C++ exception, or a score that is not finite. */
  IQA_STATUS_FAILED = 0,
  IQA_STATUS_OK = 1,
  /* libjxl cannot convert the color to linear sRGB. */
  IQA_STATUS_UNSUPPORTED_COLOR = 2
};

#endif /* IQA_SHIM_COLOR_H_ */
