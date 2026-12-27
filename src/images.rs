//! Opening pictures: any supported format, turned upright, on white where transparent.
use crate::cv::Rgb;
use anyhow::{bail, Context, Result};
use image::{DynamicImage, ImageDecoder, ImageReader};
use std::io::Cursor;

pub const EXTS: [&str; 10] = ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff", "webp", "jfif", "ico"];

/// Largest picture that is opened, unpacked: about 700 megapixels in colour.
const MAX_BYTES: u64 = 2 << 30;

pub fn decode(bytes: &[u8]) -> Result<Rgb> {
    let mut r = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    r.no_limits(); // the usual limit is too low for large scans
    let mut d = r.into_decoder().context("not a picture this app can open")?;
    if d.total_bytes() > MAX_BYTES {
        bail!("the picture is too large"); // a tiny file can claim any size, and running out of memory would end the app
    }
    let turn = d.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut im = DynamicImage::from_decoder(d).context("the picture is damaged")?;
    im.apply_orientation(turn);
    Ok(to_rgb(im))
}

pub fn to_rgb(im: DynamicImage) -> Rgb {
    let (w, h) = (im.width() as usize, im.height() as usize);
    let px = if im.color().has_alpha() {
        let a = im.into_rgba8();
        a.pixels().flat_map(|p| {
            let k = p[3] as u32;
            [0, 1, 2].map(|c| ((p[c] as u32 * k + 255 * (255 - k) + 127) / 255) as u8)
        }).collect()
    } else {
        im.into_rgb8().into_raw()
    };
    Rgb { w, h, px }
}

/// A small copy, at most `size` pixels on its longer side.
pub fn thumbnail(im: &Rgb, size: usize) -> Rgb {
    let k = (size as f64 / im.w.max(im.h) as f64).min(1.0);
    let (w, h) = (((im.w as f64 * k) as u32).max(1), ((im.h as f64 * k) as u32).max(1));
    let Some(buf) = image::RgbImage::from_raw(im.w as u32, im.h as u32, im.px.clone()) else { return im.clone() };
    let t = image::imageops::thumbnail(&buf, w, h);
    Rgb { w: w as usize, h: h as usize, px: t.into_raw() }
}

pub fn png(im: &Rgb) -> Result<Vec<u8>> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;
    let mut out = vec![];
    PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Sub)
        .write_image(&im.px, im.w as u32, im.h as u32, image::ExtendedColorType::Rgb8)?;
    Ok(out)
}

/// Quick to make and to show; used to hand pictures to the window.
pub fn bmp(im: &Rgb) -> Vec<u8> {
    let row = (im.w * 3).next_multiple_of(4);
    let size = 54 + row * im.h;
    let mut o = Vec::with_capacity(size);
    o.extend_from_slice(b"BM");
    o.extend_from_slice(&(size as u32).to_le_bytes());
    o.extend_from_slice(&[0; 4]);
    for v in [54u32, 40, im.w as u32, (-(im.h as i32)) as u32] {
        o.extend_from_slice(&v.to_le_bytes());
    }
    o.extend_from_slice(&[1, 0, 24, 0]);
    o.extend_from_slice(&[0; 24]);
    for line in im.px.chunks_exact(im.w * 3) {
        for p in line.chunks_exact(3) {
            o.extend_from_slice(&[p[2], p[1], p[0]]);
        }
        o.resize(o.len() + row - im.w * 3, 0);
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_pictures_and_refuses_bad_ones() {
        let im = Rgb { w: 3, h: 2, px: (0..18).collect() };
        for file in [png(&im).unwrap(), bmp(&im)] {
            let back = decode(&file).unwrap();
            assert_eq!((back.w, back.h, back.px), (3, 2, im.px.clone()));
        }
        assert!(decode(b"not a picture").is_err());
        // a header that claims 60000 x 60000 pixels
        let mut huge = bmp(&im);
        huge[18..22].copy_from_slice(&60000i32.to_le_bytes());
        huge[22..26].copy_from_slice(&60000i32.to_le_bytes());
        assert!(decode(&huge).is_err_and(|e| e.to_string().contains("too large")));
    }
}
