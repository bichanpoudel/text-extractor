//! The image operations EasyOCR takes from OpenCV and Pillow, reproduced so that the networks
//! see the same pixels as before.

#[derive(Clone)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Rgb {
    /// Copy of a rectangle, which must lie inside the image.
    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Rgb {
        let mut px = Vec::with_capacity((x1 - x0) * (y1 - y0) * 3);
        for y in y0..y1 {
            px.extend_from_slice(&self.px[(y * self.w + x0) * 3..(y * self.w + x1) * 3]);
        }
        Rgb { w: x1 - x0, h: y1 - y0, px }
    }
    /// Standard deviation of all channel values: near zero for a blank picture.
    pub fn std(&self) -> f64 {
        let n = self.px.len().max(1) as f64;
        let (mut s, mut s2) = (0u64, 0u64);
        for p in &self.px {
            s += *p as u64;
            s2 += *p as u64 * *p as u64;
        }
        let m = s as f64 / n;
        (s2 as f64 / n - m * m).max(0.0).sqrt()
    }
    /// EasyOCR feeds RGB data to a BGR conversion; the models are used to that weighting.
    pub fn gray(&self) -> Gray {
        let px = self.px.chunks_exact(3).map(|p| ((3735 * p[0] as u32 + 19235 * p[1] as u32 + 9798 * p[2] as u32 + (1 << 14)) >> 15) as u8).collect();
        Gray { w: self.w, h: self.h, px }
    }
}

impl Gray {
    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Gray {
        let mut px = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            px.extend_from_slice(&self.px[y * self.w + x0..y * self.w + x1]);
        }
        Gray { w: x1 - x0, h: y1 - y0, px }
    }
    /// Turned counter-clockwise by a multiple of 90 degrees.
    pub fn rotate(&self, quarter_turns: usize) -> Gray {
        let (w, h) = (self.w, self.h);
        let (nw, nh) = if quarter_turns % 2 == 1 { (h, w) } else { (w, h) };
        let mut px = vec![0; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                let (sx, sy) = match quarter_turns % 4 {
                    0 => (x, y),
                    1 => (w - 1 - y, x),
                    2 => (w - 1 - x, h - 1 - y),
                    _ => (y, h - 1 - x),
                };
                px[y * nw + x] = self.px[sy * w + sx];
            }
        }
        Gray { w: nw, h: nh, px }
    }
}

/// cv2.resize(..., INTER_LINEAR) for 8-bit images, with OpenCV's fixed-point rounding.
pub fn resize_linear(src: &[u8], w: usize, h: usize, ch: usize, nw: usize, nh: usize) -> Vec<u8> {
    if (w, h) == (nw, nh) {
        return src.to_vec();
    }
    let mut out = vec![0u8; nw * nh * ch];
    if w == nw * 2 && h == nh * 2 {
        // OpenCV averages 2x2 blocks for an exact halving
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..ch {
                    let at = |dx: usize, dy: usize| src[((2 * y + dy) * w + 2 * x + dx) * ch + c] as u32;
                    out[(y * nw + x) * ch + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) >> 2) as u8;
                }
            }
        }
        return out;
    }
    let axis = |n: usize, m: usize| -> Vec<(usize, usize, i32, i32)> {
        let scale = n as f64 / m as f64;
        (0..m)
            .map(|d| {
                let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let mut s = f.floor() as i64;
                let mut t = f - s as f32;
                if s < 0 {
                    (s, t) = (0, 0.0);
                }
                if s >= n as i64 - 1 {
                    (s, t) = (n as i64 - 1, 0.0);
                }
                let s = s as usize;
                (s, (s + 1).min(n - 1), ((1.0 - t) * 2048.0).round_ties_even() as i32, (t * 2048.0).round_ties_even() as i32)
            })
            .collect()
    };
    let (xs, ys) = (axis(w, nw), axis(h, nh));
    let row = |y: usize| -> Vec<i32> {
        let line = &src[y * w * ch..(y + 1) * w * ch];
        let mut r = Vec::with_capacity(nw * ch);
        for (a, b, ka, kb) in &xs {
            for c in 0..ch {
                r.push(line[a * ch + c] as i32 * ka + line[b * ch + c] as i32 * kb);
            }
        }
        r
    };
    let mut cache: [(usize, Vec<i32>); 2] = [(usize::MAX, vec![]), (usize::MAX, vec![])];
    for (y, (a, b, ka, kb)) in ys.iter().enumerate() {
        if cache[0].0 != *a {
            if cache[1].0 == *a {
                cache.swap(0, 1);
            } else {
                cache[0] = (*a, row(*a));
            }
        }
        if cache[1].0 != *b {
            cache[1] = (*b, row(*b));
        }
        let (r0, r1) = (&cache[0].1, &cache[1].1);
        for (d, (p, q)) in out[y * nw * ch..(y + 1) * nw * ch].iter_mut().zip(r0.iter().zip(r1)) {
            *d = ((((ka * (p >> 4)) >> 16) + ((kb * (q >> 4)) >> 16) + 2) >> 2).clamp(0, 255) as u8;
        }
    }
    out
}

/// Pillow's Image.resize(..., BICUBIC) for 8-bit grey images.
pub fn resize_bicubic(g: &Gray, nw: usize, nh: usize) -> Gray {
    if (g.w, g.h) == (nw, nh) {
        return g.clone();
    }
    fn weights(n: usize, m: usize) -> Vec<(usize, Vec<i64>)> {
        let scale = n as f64 / m as f64;
        let fs = scale.max(1.0);
        let support = 2.0 * fs;
        let k = |x: f64| {
            let (x, a) = (x.abs(), -0.5);
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        };
        (0..m)
            .map(|i| {
                let c = (i as f64 + 0.5) * scale;
                let lo = ((c - support + 0.5) as i64).max(0) as usize;
                let hi = ((c + support + 0.5) as i64).min(n as i64) as usize;
                let w: Vec<f64> = (lo..hi).map(|x| k((x as f64 - c + 0.5) / fs)).collect();
                let s: f64 = w.iter().sum();
                (lo, w.iter().map(|v| (v / s * (1u64 << 22) as f64).round() as i64).collect())
            })
            .collect()
    }
    let clip = |v: i64| ((v + (1 << 21)) >> 22).clamp(0, 255) as u8;
    let (wx, wy) = (weights(g.w, nw), weights(g.h, nh));
    let mut mid = vec![0u8; nw * g.h];
    for y in 0..g.h {
        let line = &g.px[y * g.w..(y + 1) * g.w];
        for (x, (lo, k)) in wx.iter().enumerate() {
            mid[y * nw + x] = clip(k.iter().zip(&line[*lo..]).map(|(a, b)| a * *b as i64).sum());
        }
    }
    let mut px = vec![0u8; nw * nh];
    for (y, (lo, k)) in wy.iter().enumerate() {
        for x in 0..nw {
            px[y * nw + x] = clip(k.iter().enumerate().map(|(i, a)| a * mid[(lo + i) * nw + x] as i64).sum());
        }
    }
    Gray { w: nw, h: nh, px }
}

pub type Quad = [[f64; 2]; 4];

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Cuts a tilted box out of the image and straightens it.
pub fn four_point(img: &Gray, [tl, tr, br, bl]: Quad) -> Option<Gray> {
    let w = (dist(br, bl) as usize).max(dist(tr, tl) as usize);
    let h = (dist(tr, br) as usize).max(dist(tl, bl) as usize);
    if w < 1 || h < 1 {
        return None;
    }
    // homography from the output rectangle to the box in the image
    let (ow, oh) = ((w.max(2) - 1) as f64, (h.max(2) - 1) as f64);
    let src = [[0.0, 0.0], [ow, 0.0], [ow, oh], [0.0, oh]];
    let mut m = [[0f64; 9]; 8];
    for (i, (s, d)) in src.iter().zip([tl, tr, br, bl]).enumerate() {
        m[2 * i] = [s[0], s[1], 1.0, 0.0, 0.0, 0.0, -s[0] * d[0], -s[1] * d[0], d[0]];
        m[2 * i + 1] = [0.0, 0.0, 0.0, s[0], s[1], 1.0, -s[0] * d[1], -s[1] * d[1], d[1]];
    }
    for c in 0..8 {
        let p = (c..8).max_by(|a, b| m[*a][c].abs().total_cmp(&m[*b][c].abs()))?;
        m.swap(c, p);
        if m[c][c].abs() < 1e-12 {
            return None;
        }
        let pivot = m[c];
        for (r, row) in m.iter_mut().enumerate() {
            if r != c {
                let f = row[c] / pivot[c];
                for k in c..9 {
                    row[k] -= f * pivot[k];
                }
            }
        }
    }
    let k: Vec<f64> = (0..8).map(|i| m[i][8] / m[i][i]).collect();
    let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= img.w as i64 || y >= img.h as i64 { 0.0 } else { img.px[y as usize * img.w + x as usize] as f64 };
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (x, y) = (x as f64, y as f64);
            let q = k[6] * x + k[7] * y + 1.0;
            // OpenCV samples on a 1/32 pixel grid
            let sx = ((k[0] * x + k[1] * y + k[2]) / q * 32.0).round() / 32.0;
            let sy = ((k[3] * x + k[4] * y + k[5]) / q * 32.0).round() / 32.0;
            let (ix, iy) = (sx.floor(), sy.floor());
            let (fx, fy, ix, iy) = (sx - ix, sy - iy, ix as i64, iy as i64);
            let v = (at(ix, iy) * (1.0 - fx) + at(ix + 1, iy) * fx) * (1.0 - fy) + (at(ix, iy + 1) * (1.0 - fx) + at(ix + 1, iy + 1) * fx) * fy;
            px.push(v.round() as u8);
        }
    }
    Some(Gray { w, h, px })
}

/// Smallest rectangle around the points, clockwise.
fn min_area_rect(mut pts: Vec<[i64; 2]>) -> Quad {
    pts.sort_unstable();
    pts.dedup();
    let cross = |o: [i64; 2], a: [i64; 2], b: [i64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut hull: Vec<[i64; 2]> = vec![];
    for pass in 0..2 {
        let start = hull.len();
        let it: Box<dyn Iterator<Item = &[i64; 2]>> = if pass == 0 { Box::new(pts.iter()) } else { Box::new(pts.iter().rev()) };
        for p in it {
            while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], *p) <= 0 {
                hull.pop();
            }
            hull.push(*p);
        }
        hull.pop();
    }
    if hull.is_empty() {
        let p = [pts[0][0] as f64, pts[0][1] as f64];
        return [p; 4];
    }
    let mut best = (f64::MAX, [[0.0; 2]; 4]);
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let (dx, dy) = ((b[0] - a[0]) as f64, (b[1] - a[1]) as f64);
        let n = dx * dx + dy * dy;
        if n == 0.0 {
            continue;
        }
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &hull {
            let (x, y) = (p[0] as f64, p[1] as f64);
            let (u, v) = (x * dx + y * dy, -x * dy + y * dx);
            (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
        }
        let area = (u1 - u0) * (v1 - v0) / n;
        if area < best.0 - 1e-9 {
            let c = |u: f64, v: f64| [(u * dx - v * dy) / n, (u * dy + v * dx) / n];
            best = (area, [c(u0, v0), c(u1, v0), c(u1, v1), c(u0, v1)]);
        }
    }
    best.1
}

/// CRAFT post-processing: boxes in heat-map pixels, clockwise from the top left corner.
pub fn boxes_from_maps(text: &[f32], link: &[f32], w: usize, h: usize) -> Vec<Quad> {
    const TEXT: f32 = 0.7;
    const LINK: f32 = 0.4;
    const LOW: f32 = 0.4;
    let on: Vec<bool> = text.iter().zip(link).map(|(t, l)| *t > LOW || *l > LINK).collect();
    let mut seen = vec![false; w * h];
    let mut out = vec![];
    let mut stack = vec![];
    for start in 0..w * h {
        if !on[start] || seen[start] {
            continue;
        }
        let mut comp = vec![];
        stack.push(start);
        seen[start] = true;
        let (mut x0, mut x1, mut y0, mut y1, mut peak) = (w, 0, h, 0, 0f32);
        while let Some(i) = stack.pop() {
            comp.push(i);
            let (x, y) = (i % w, i / w);
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            peak = peak.max(text[i]);
            let mut go = |j: usize| {
                if on[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                go(i - 1)
            }
            if x + 1 < w {
                go(i + 1)
            }
            if y > 0 {
                go(i - w)
            }
            if y + 1 < h {
                go(i + w)
            }
        }
        if comp.len() < 10 || peak < TEXT {
            continue;
        }
        let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
        let grow = ((comp.len() as f64 * bw.min(bh) as f64 / (bw * bh) as f64).sqrt() * 2.0) as usize;
        let (sx, ex) = (x0.saturating_sub(grow), (x1 + grow + 2).min(w));
        let (sy, ey) = (y0.saturating_sub(grow), (y1 + grow + 2).min(h));
        // Dilation by a (grow+1) square: only the row extremes matter for the bounding rectangle
        let (before, after) = (grow - (grow + 1) / 2, (grow + 1) / 2);
        let mut rows: Vec<Option<(usize, usize)>> = vec![None; h];
        let mut any = false;
        for i in &comp {
            if !(link[*i] > LINK && text[*i] <= LOW) {
                any = true;
                let (x, y) = (i % w, i / w);
                let r = rows[y].get_or_insert((x, x));
                *r = (r.0.min(x), r.1.max(x));
            }
        }
        if !any {
            continue;
        }
        let mut pts = vec![];
        for y in sy..ey {
            let mut r: Option<(usize, usize)> = None;
            // output row y sees input rows y-after ..= y+before
            for q in y.saturating_sub(after).max(sy)..=(y + before).min(ey - 1) {
                if let Some((a, b)) = rows[q] {
                    r = Some(r.map_or((a, b), |(c, d)| (a.min(c), b.max(d))));
                }
            }
            if let Some((a, b)) = r {
                pts.push([a.saturating_sub(before).max(sx) as i64, y as i64]);
                pts.push([(b + after).min(ex - 1) as i64, y as i64]);
            }
        }
        let (l, r) = (pts.iter().map(|p| p[0]).min().unwrap() as f64, pts.iter().map(|p| p[0]).max().unwrap() as f64);
        let (t, b) = (pts[0][1] as f64, pts[pts.len() - 1][1] as f64);
        let mut q = min_area_rect(pts);
        let (a, c) = (dist(q[0], q[1]), dist(q[1], q[2]));
        if (1.0 - a.max(c) / (a.min(c) + 1e-5)).abs() <= 0.1 {
            q = [[l, t], [r, t], [r, b], [l, b]];
        }
        let first = (0..4).min_by(|a, b| (q[*a][0] + q[*a][1]).total_cmp(&(q[*b][0] + q[*b][1]))).unwrap();
        q.rotate_left(first);
        out.push(q);
    }
    out
}
