% gen-pu21-goldens.m - score the fixtures of tests/pu21_reference.rs with the authors'
% PU21 code. Run it through scripts/gen-pu21-goldens.sh, which fetches that code.
%
% What is whose:
%   - the encoder, the luminance, and which of them each metric gets: the authors'
%     pu21_encoder.m and pu21_metric.m;
%   - the light of the `gamma` case: the authors' pu21_display_model_gog.m;
%   - the light of the other cases, which the authors expect as input: this file, from
%     IEC 61966-2-1, BT.1886, and BT.2100-3;
%   - `psnr`: the `image` package of Octave;
%   - `ssim`: a stand-in, below, for the function of MATLAB, which Octave lacks.

pkg load image; % Also makes this a script file, not a function file.

% Stands in for `ssim(A, REF, 'DynamicRange', L)` of MATLAB's Image Processing Toolbox.
%
% The SSIM is that of its authors' `ssim_index.m`, which drops the pixels near the edges.
% MATLAB returns a value for every pixel, so the planes are first extended by the reach of
% the window. Its documentation does not say with what. tests/pu21_reference.rs has the
% evidence for repeating the outermost pixels.
function score = ssim(a, ref, name, range)
  assert(strcmp(name, 'DynamicRange'));
  extend = @(x) x(min(max((1:rows(x) + 10) - 5, 1), rows(x)), ...
                  min(max((1:columns(x) + 10) - 5, 1), columns(x)));
  window = fspecial('gaussian', 11, 1.5);
  score = ssim_index(extend(a), extend(ref), [0.01 0.03], window, range);
end

% The samples of a binary PPM file, scaled to 16 bits if it has 8, as height x width x 3
% doubles.
function samples = read_ppm(path)
  file = fopen(path, 'r');
  assert(file >= 0, path);
  assert(strcmp(fgetl(file), 'P6'));
  header = fscanf(file, '%d', 3);
  assert(any(header(3) == [255 65535]));
  fread(file, 1);
  type = {'uint8', 'uint16'}{1 + (header(3) == 65535)};
  samples = fread(file, Inf, type, 0, 'ieee-be') * (65535 / header(3));
  fclose(file);
  assert(numel(samples) == 3 * header(1) * header(2));
  samples = permute(reshape(samples, 3, header(1), header(2)), [3 2 1]);
end

% `Store` of tests/common/mod.rs: the signal, with full scale at 1.
function signal = store(samples, bits)
  if bits == 32
    signal = double(single(samples) / single(65535) * single(1.25) - single(0.125));
  else
    signal = floor(samples / 2^(16 - bits)) / (2^bits - 1);
  end
end

function light = srgb(v)
  light = sign(v) .* ifelse_(abs(v) <= 0.04045, abs(v) / 12.92, ((abs(v) + 0.055) / 1.055).^2.4);
end

% BT.2100-3, table 4.
function light = pq(v)
  m1 = 2610 / 16384; m2 = 2523 / 32; c1 = 107 / 128; c2 = 2413 / 128; c3 = 2392 / 128;
  root = v.^(1 / m2);
  light = 10000 * (max(root - c1, 0) ./ (c2 - c3 * root)).^(1 / m1);
end

% BT.2100-3, table 5 and note 5f, for a display with zero black.
function light = hlg(v, peak)
  a = 0.17883277; b = 1 - 4 * a; c = 0.5 - a * log(4 * a);
  scene = ifelse_(v <= 0.5, v.^2 / 3, (exp((v - c) / a) + b) / 12);
  if peak >= 400 && peak <= 2000
    gamma = 1.2 + 0.42 * log10(peak / 1000);
  else
    gamma = 1.2 * 1.111^log2(peak / 1000);
  end
  light = peak * luminance(scene, [0.2627 0.6780 0.0593]).^(gamma - 1) .* scene;
end

function out = ifelse_(condition, yes, no)
  out = no;
  out(condition) = yes(condition);
end

function y = luminance(light, weights)
  y = weights(1) * light(:, :, 1) + weights(2) * light(:, :, 2) + weights(3) * light(:, :, 3);
end

% Luminance of the primaries, computed with NumPy; the same as `color_case_weights` of
% tests/common/mod.rs. Empty where `pu21_metric.m` computes luminance itself: its weights
% are those of BT.709, and it takes a luminance image too.
bt709 = [];
bt2020 = [0.2627 0.6780 0.0593];
p3 = [0.228974564070 0.691738521837 0.079286914094];
prophoto = [0.288071128229 0.711843217810 0.000085653961];

% {case, fixture, bits (32 = float), light, luminance weights, gray}, as `cases` in
% tests/pu21_reference.rs.
gog = @(v) pu21_display_model_gog(100, Inf, 2.2).forward(v);
cases = {
  'linear_4000_float',    'full',  32, @(v) 4000 * v,       bt709,    false;
  'linear_50000_16_bit',  'full',  16, @(v) 50000 * v,      bt709,    false;
  'pq_10_bit',            'full',  10, @pq,                 bt2020,   false;
  'hlg_1000_10_bit',      'full',  10, @(v) hlg(v, 1000),   bt2020,   false;
  'hlg_4000_12_bit',      'full',  12, @(v) hlg(v, 4000),   bt2020,   false;
  'srgb_100_8_bit',       'full',   8, @(v) 100 * srgb(v),  bt709,    false;
  'gamma_100_8_bit',      'full',   8, gog,                 bt709,    false;
  'p3_500_12_bit',        'full',  12, @(v) 500 * srgb(v),  p3,       false;
  'bt2020_203_10_bit',    'full',  10, @(v) 203 * v.^2.4,   bt2020,   false;
  'prophoto_120_16_bit',  'full',  16, @(v) 120 * v.^1.8,   prophoto, false;
  'srgb_100_small',       'small',  8, @(v) 100 * srgb(v),  bt709,    false;
  'photo_stream', '../photos/stream', 8, @(v) 100 * srgb(v), bt709, false;
  'photo_fruit', '../photos/fruit', 8, @(v) 100 * srgb(v), bt709, false;
  'photo_flower', '../photos/flower', 8, @(v) 100 * srgb(v), bt709, false;
  'photo_stone', '../photos/stone', 8, @(v) 100 * srgb(v), bt709, false;
  'pq_gray_16_bit',       'full',  16, @pq,                 bt2020,   true;
};

% The authors warn about light they clamp, which some cases have on purpose.
warning('off', 'all');
fixtures = argv(){1};
% The two arguments after the metric are the defaults, which Octave does not fill in: no
% display model, as the images are light already, and no correction of the camera curve.
score = @(pair, metric) pu21_metric(pair{1}, pair{2}, metric, [], ...
                                    struct('crf_correction', false));
printf('// The authors'' PU21 code, via scripts/gen-pu21-goldens.sh.\n');
printf('const GOLDENS: &[(&str, [f64; 3])] = &[\n');
for i = 1:rows(cases)
  [name, fixture, bits, light, weights, gray] = cases{i, :};
  image = cell(1, 2);
  plane = cell(1, 2);
  suffix = {'_dist.ppm', '_ref.ppm'};
  for j = 1:2
    samples = read_ppm(fullfile(fixtures, [fixture suffix{j}]));
    if gray
      samples = samples(:, :, 2);
    end
    image{j} = light(store(samples, bits));
    if gray || isempty(weights)
      plane{j} = image{j};
    else
      plane{j} = luminance(image{j}, weights);
    end
  end
  printf('    ("%s", [%.12f, %.12f, %.12f]),\n', name, ...
         score(image, 'PSNR'), ...
         score(plane, 'PSNRY'), ...
         score(plane, 'SSIM'));
end
printf('];\n');
