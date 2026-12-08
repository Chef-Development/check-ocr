// Decoding, turning, cutting and scaling photos with sharp. Everything sent on to the model server
// is PNG, so nothing is compressed twice; the photo itself goes to the server as it came.
import sharp from 'sharp';

// The photo's pixels as 8-bit RGB, as PIL's Image.convert('RGB') gives them: alpha dropped, no
// EXIF turning and no colour management (training never applied either).
export async function decode(bytes) {
  const { data, info } = await sharp(bytes, { failOn: 'error', autoOrient: false })
    .removeAlpha()
    .toColourspace('srgb')
    .raw()
    .toBuffer({ resolveWithObject: true });
  if (info.channels !== 3) throw new Error(`expected 3 channels after decoding, got ${info.channels}`);
  return { data, width: info.width, height: info.height };
}

// Brief 11, decision 9: the photo's EXIF orientation, applied. A phone photo held sideways is stored
// sideways with a tag that says so; the turned pixels are what is read, stored and shown, as PNG.
// A photo with no tag, or with tag 1 (nothing to turn), is returned as it came.
export async function orient(bytes) {
  const { orientation = null } = await sharp(bytes, { failOn: 'error' }).metadata();
  if (orientation == null || orientation === 1) return { bytes, orientation, turned: false };
  const { data, info } = await sharp(bytes, { failOn: 'error', autoOrient: true })
    .removeAlpha()
    .toColourspace('srgb')
    .raw()
    .toBuffer({ resolveWithObject: true });
  const png = await toPng({ data, width: info.width, height: info.height });
  return { bytes: png, orientation, turned: true };
}

const fromRaw = (img) => sharp(img.data, { raw: { width: img.width, height: img.height, channels: 3 } });

// The photo turned by 180 degrees (an exact reordering of the pixels).
export async function turn180(img) {
  const { data, info } = await fromRaw(img).rotate(180).raw().toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height };
}

export async function toPng(img) {
  return fromRaw(img).png({ compressionLevel: 1 }).toBuffer();
}

// A crop as crops.cut makes it with PIL's bicubic resize: the whole-pixel region of a cutPlan,
// scaled to the planned size (not at all when the size is unchanged), as PNG.
//
// Reducing, sharp's resize with the cubic (Catmull-Rom) kernel is PIL's filter. Enlarging, sharp's
// resize ignores the kernel and samples with an offset from PIL's pixel centres (mean difference
// 2.4 levels, up to 85, on development crops), so an enlargement is an affine scaling about pixel
// centres with libvips' bicubic (also Catmull-Rom) instead, on the region padded with copies of its
// edge pixels, where affine would otherwise read black. That leaves fixed-point rounding and the edge
// handling: report 10 measures what is left.
const PAD = 3;
export async function cutPng(img, plan) {
  const { left, top, width, height, outWidth, outHeight } = plan;
  const region = fromRaw(img).extract({ left, top, width, height });
  if (outWidth === width && outHeight === height) return region.png({ compressionLevel: 1 }).toBuffer();
  if (outWidth < width || outHeight < height) {
    return region.resize(outWidth, outHeight, { kernel: 'cubic', fit: 'fill' }).png({ compressionLevel: 1 }).toBuffer();
  }
  const padded = await region.extend({ top: PAD, bottom: PAD, left: PAD, right: PAD, extendWith: 'copy' })
    .raw().toBuffer({ resolveWithObject: true });
  // Output pixel x samples input x' with x' + 0.5 = (x + 0.5) * width / outWidth, as PIL does;
  // padded pixel PAD is the region's first pixel.
  const scaled = await sharp(padded.data, { raw: padded.info })
    .affine([outWidth / width, 0, 0, outHeight / height],
      { idx: 0.5 - PAD, idy: 0.5 - PAD, odx: -0.5, ody: -0.5, interpolator: 'bicubic' })
    .raw().toBuffer({ resolveWithObject: true });
  if (scaled.info.width < outWidth || scaled.info.height < outHeight) {
    throw new Error(`enlarged crop is ${scaled.info.width} x ${scaled.info.height}, expected ${outWidth} x ${outHeight}`);
  }
  return sharp(scaled.data, { raw: scaled.info }).extract({ left: 0, top: 0, width: outWidth, height: outHeight })
    .png({ compressionLevel: 1 }).toBuffer();
}

export const dataUrl = (bytes, type = 'image/png') => `data:${type};base64,${Buffer.from(bytes).toString('base64')}`;

// The media type of an image from its first bytes (the photo is sent on under its own type).
export function sniff(bytes) {
  const b = Buffer.from(bytes.subarray(0, 12));
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'image/jpeg';
  if (b.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) return 'image/png';
  if (b.subarray(0, 4).toString('latin1') === 'RIFF' && b.subarray(8, 12).toString('latin1') === 'WEBP') return 'image/webp';
  return null;
}
