//! Image preprocessing for MNIST-style classifiers.
//!
//! The `mnist-8.onnx` fixture expects a `1x1x28x28` float32 tensor with values
//! in `[0, 1]` and performs no internal normalization (verified against the
//! ONNX binary: no Div/Sub nodes before the first Conv). Preprocessing must
//! therefore happen on the host. This module decodes a PNG/JPEG, composites
//! transparency over a white background, converts to grayscale, resizes to
//! 28x28 (bilinear), optionally inverts dark-on-light scans into MNIST's
//! white-on-black convention, and produces the f32 buffer in row-major NCHW
//! order (single channel).

use anyhow::{anyhow, Result};
use image::{DynamicImage, RgbImage};

/// MNIST input side (28x28, single channel).
pub const MNIST_SIZE: u32 = 28;
/// Number of floats in one preprocessed MNIST input.
pub const MNIST_PIXELS: usize = (MNIST_SIZE * MNIST_SIZE) as usize;

/// Decode PNG/JPEG bytes and run the full MNIST pipeline. Returns
/// `MNIST_PIXELS` f32 values in `[0, 1]`, row-major (NCHW, single channel).
pub fn decode_image_to_mnist(bytes: &[u8], invert: bool) -> Result<Vec<f32>> {
    let img = image::load_from_memory(bytes).map_err(|e| anyhow!("image decode failed: {e}"))?;
    let gray = grayscale_28x28(&img);
    Ok(normalize(&gray, invert))
}

/// Read an image file and run `decode_image_to_mnist`.
pub fn decode_image_to_mnist_file(
    path: impl AsRef<std::path::Path>,
    invert: bool,
) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
    decode_image_to_mnist(&bytes, invert)
}

/// Composite alpha over a white background, convert to grayscale and resize to
/// 28x28 with bilinear filtering. Returns `MNIST_PIXELS` u8 luma values in
/// row-major order. A transparent pixel reads as paper (255), not black.
pub fn grayscale_28x28(img: &DynamicImage) -> Vec<u8> {
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width(), rgba.height());
    let mut rgb = RgbImage::new(w, h);
    for (x, y, px) in rgba.enumerate_pixels() {
        let a = u32::from(px[3]);
        let r = (u32::from(px[0]) * a + 255 * (255 - a) + 127) / 255;
        let g = (u32::from(px[1]) * a + 255 * (255 - a) + 127) / 255;
        let b = (u32::from(px[2]) * a + 255 * (255 - a) + 127) / 255;
        rgb.put_pixel(x, y, image::Rgb([r as u8, g as u8, b as u8]));
    }
    DynamicImage::ImageRgb8(rgb)
        .resize_exact(
            MNIST_SIZE,
            MNIST_SIZE,
            image::imageops::FilterType::Triangle,
        )
        .to_luma8()
        .into_raw()
}

/// Scale u8 luma to f32 in `[0, 1]`. When `invert` is true the value is flipped
/// first (`v' = 1 - v`), turning dark ink on light paper into the white-on-black
/// convention MNIST was trained on.
pub fn normalize(gray: &[u8], invert: bool) -> Vec<f32> {
    gray.iter()
        .map(|&px| {
            let v = if invert {
                255 - u16::from(px)
            } else {
                u16::from(px)
            };
            f32::from(v) / 255.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn rgba_image(w: u32, h: u32, fill: [u8; 4]) -> DynamicImage {
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(w, h, Rgba(fill)))
    }

    fn png_bytes(img: &DynamicImage) -> Vec<u8> {
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("png encode");
        buf
    }

    #[test]
    fn normalize_maps_to_unit_range() {
        let gray = [0u8, 128, 255];
        let out = normalize(&gray, false);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 128.0 / 255.0).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);

        let inv = normalize(&gray, true);
        assert!((inv[0] - 1.0).abs() < 1e-6);
        assert!((inv[1] - 127.0 / 255.0).abs() < 1e-6);
        assert!((inv[2] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn constant_images_stay_constant_after_resize() {
        let black = rgba_image(28, 28, [0, 0, 0, 255]);
        assert!(grayscale_28x28(&black).iter().all(|&v| v == 0));

        let white = rgba_image(28, 28, [255, 255, 255, 255]);
        assert!(grayscale_28x28(&white).iter().all(|&v| v == 255));

        // Upscaling a constant image stays constant.
        let small_white = rgba_image(7, 7, [255, 255, 255, 255]);
        assert!(grayscale_28x28(&small_white).iter().all(|&v| v == 255));
    }

    #[test]
    fn transparent_pixels_composite_over_white() {
        // Fully transparent black is indistinguishable from white paper.
        let img = rgba_image(4, 4, [0, 0, 0, 0]);
        assert!(grayscale_28x28(&img).iter().all(|&v| v == 255));
    }

    #[test]
    fn png_roundtrip_decodes_to_zeros() {
        let black = rgba_image(28, 28, [0, 0, 0, 255]);
        let out = decode_image_to_mnist(&png_bytes(&black), false).unwrap();
        assert_eq!(out.len(), MNIST_PIXELS);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn white_image_with_invert_matches_zero_golden() {
        let white = rgba_image(28, 28, [255, 255, 255, 255]);
        let out = decode_image_to_mnist(&png_bytes(&white), true).unwrap();
        assert_eq!(out.len(), MNIST_PIXELS);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn garbage_bytes_are_a_clear_error() {
        assert!(decode_image_to_mnist(b"not an image", false).is_err());
    }
}
