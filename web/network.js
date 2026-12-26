// The trained CNN in plain JavaScript: src/preprocess.py and src/models.py, without a library.
// web/test_page.py checks both parts against Python.

const SIZE = 32;

// ---- shrinking a photo: Pillow's LANCZOS resize, to the last bit ---------------------------------------------

const sinc = (x) => (x === 0 ? 1 : Math.sin(x * Math.PI) / (x * Math.PI));
const lanczos = (x) => (x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0);

/** For each output pixel: where its input pixels start and how much each counts, as whole numbers of 1/2^22. */
function shares(from, to) {
  const scale = from / to, wide = Math.max(scale, 1), reach = 3 * wide;
  return Array.from({ length: to }, (_, i) => {
    const center = (i + 0.5) * scale;
    const start = Math.max(0, Math.trunc(center - reach + 0.5));
    const end = Math.min(from, Math.trunc(center + reach + 0.5));
    const part = Array.from({ length: end - start }, (_, k) => lanczos((k + start - center + 0.5) / wide));
    const sum = part.reduce((a, b) => a + b, 0);
    return { start, part: part.map((p) => Math.trunc(p / sum * 2 ** 22 + (p < 0 ? -0.5 : 0.5))) };
  });
}

/** A square photo (RGBA bytes, side x side) as 32 x 32 RGB bytes. First along the rows, then down the columns. */
export function shrink(rgba, side) {
  const all = shares(side, SIZE);
  const rows = new Uint8ClampedArray(side * SIZE * 3), out = new Uint8ClampedArray(SIZE * SIZE * 3);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < SIZE; x++) {
      const { start, part } = all[x];
      let r = 2 ** 21, g = 2 ** 21, b = 2 ** 21;
      for (let k = 0, at = (y * side + start) * 4; k < part.length; k++, at += 4) {
        r += rgba[at] * part[k];
        g += rgba[at + 1] * part[k];
        b += rgba[at + 2] * part[k];
      }
      const to = (y * SIZE + x) * 3;
      rows[to] = r >> 22;
      rows[to + 1] = g >> 22;
      rows[to + 2] = b >> 22;
    }
  }
  for (let y = 0; y < SIZE; y++) {
    const { start, part } = all[y];
    for (let x = 0; x < SIZE * 3; x++) {
      let sum = 2 ** 21;
      for (let k = 0; k < part.length; k++) sum += rows[(start + k) * SIZE * 3 + x] * part[k];
      out[y * SIZE * 3 + x] = sum >> 22;
    }
  }
  return out;
}

// ---- the network -----------------------------------------------------------------------------------------------

/** 3x3 convolution with a border of zeros, then ReLU. Channels come one after the other: [channel][row][column]. */
function convolve(input, size, { from, to, weights, bias }) {
  const wide = size + 2, padded = new Float32Array(from * wide * wide), out = new Float32Array(to * size * size);
  for (let c = 0; c < from; c++) {
    for (let y = 0; y < size; y++) {
      padded.set(input.subarray((c * size + y) * size, (c * size + y + 1) * size), (c * wide + y + 1) * wide + 1);
    }
  }
  for (let o = 0; o < to; o++) {
    const start = o * size * size, end = start + size * size;
    out.fill(bias[o], start, end);
    for (let c = 0; c < from; c++) {
      const w = (o * from + c) * 9;
      const a = weights[w], b = weights[w + 1], d = weights[w + 2], e = weights[w + 3], f = weights[w + 4],
        g = weights[w + 5], h = weights[w + 6], i = weights[w + 7], j = weights[w + 8];
      for (let y = 0, at = start; y < size; y++) {
        let p = (c * wide + y) * wide, q = p + wide, r = q + wide;
        for (let x = 0; x < size; x++, at++, p++, q++, r++) {
          out[at] += a * padded[p] + b * padded[p + 1] + d * padded[p + 2]
            + e * padded[q] + f * padded[q + 1] + g * padded[q + 2]
            + h * padded[r] + i * padded[r + 1] + j * padded[r + 2];
        }
      }
    }
    for (let k = start; k < end; k++) if (out[k] < 0) out[k] = 0;
  }
  return out;
}

/** The largest of every 2x2 pixels. */
function pool(input, size, channels) {
  const half = size / 2, out = new Float32Array(channels * half * half);
  for (let c = 0, at = 0; c < channels; c++) {
    for (let y = 0; y < size; y += 2) {
      for (let x = 0; x < size; x += 2, at++) {
        const p = (c * size + y) * size + x;
        out[at] = Math.max(input[p], input[p + 1], input[p + size], input[p + size + 1]);
      }
    }
  }
  return out;
}

export class Network {
  /** `bytes` is model.bin, `info` info.json (both from web/build.py). */
  constructor(bytes, info) {
    this.info = info;
    const classes = info.classes.length, last = info.layers.at(-1)[1];
    const scales = info.layers.reduce((n, [, to]) => n + 2 * to, 0) + classes * last + classes;
    const total = scales * 4 + info.layers.reduce((n, [from, to]) => n + from * to * 9, 0);
    if (bytes.byteLength !== total) throw new Error(`model.bin has ${bytes.byteLength} bytes, not ${total}`);
    const floats = new Float32Array(bytes, 0, scales);
    let at = 0, small = scales * 4;
    const take = (n) => floats.subarray(at, at += n);
    this.layers = info.layers.map(([from, to]) => ({ from, to, scale: take(to), bias: take(to) }));
    this.last = { weights: take(classes * last), bias: take(classes) };
    for (const layer of this.layers) {
      const each = layer.from * 9;
      layer.weights = Float32Array.from(new Int8Array(bytes, small, layer.to * each), (w, i) => w * layer.scale[Math.floor(i / each)]);
      small += layer.to * each;
    }
  }

  /** 32 x 32 RGB bytes -> a score from 0 to 1 per class, and how much each of 4 x 4 areas spoke for the winner. */
  run(pixels) {
    const { mean, std } = this.info;
    let x = new Float32Array(3 * SIZE * SIZE), size = SIZE;
    for (let i = 0; i < SIZE * SIZE; i++) {
      for (let c = 0; c < 3; c++) x[c * SIZE * SIZE + i] = (pixels[i * 3 + c] / 255 - mean[c]) / std[c];
    }
    this.layers.forEach((layer, i) => {
      x = convolve(x, size, layer);
      if (i % 2) {
        x = pool(x, size, layer.to);
        size /= 2;
      }
    });
    // The last step averages the areas, so each class's sum splits exactly into one part per area.
    const { weights, bias } = this.last, areas = size * size, channels = x.length / areas;
    const parts = Array.from(bias, (_, k) => {
      const part = new Array(areas).fill(0);
      for (let c = 0; c < channels; c++) {
        for (let a = 0; a < areas; a++) part[a] += weights[k * channels + c] * x[c * areas + a] / areas;
      }
      return part;
    });
    const sums = parts.map((part, k) => part.reduce((a, b) => a + b, bias[k])), top = Math.max(...sums);
    const powers = sums.map((s) => Math.exp(s - top)), all = powers.reduce((a, b) => a + b, 0);
    return { scores: powers.map((p) => p / all), areas: parts[sums.indexOf(top)] };
  }
}
