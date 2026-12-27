//! PDF support: draws pages and reads their text.
//!
//! Real text inside a PDF is taken straight from the file (exact and instant). Pictures on the page, and
//! pages that are only a scan, are read with the OCR engine, and both are merged in reading order.
use crate::cv::Rgb;
use crate::langs;
use crate::ocr::{group_lines, OcrBox, OcrResult};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, HashSet};
use std::ffi::{c_char, c_double, c_float, c_int, c_uint, c_ulong, c_void, CString};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;
use unicode_properties::{GeneralCategory as Cat, UnicodeGeneralCategory};

const DPI: f64 = 200.0;
const MAX_SIDE: f64 = 2560.0; // the text detector does not look at anything larger than this

/// Old Nepali/Hindi fonts that draw Devanagari shapes for plain ASCII letters. The text stored in such a
/// PDF is gibberish ("g]kfn" for "Nepal"), so those pages must be read from the picture instead.
const LEGACY_FONTS: [&str; 24] = [
    "preeti", "kantipur", "himal", "sagarmatha", "pcsnepali", "pcs nepali", "ganess", "ganesh", "kanchan", "aakriti", "fontasy", "navjeevan",
    "shangrila", "krutidev", "kruti dev", "devlys", "chanakya", "shreedev", "shree-dev", "suvidha", "shusha", "jagahimali", "sumode", "rukmini",
];

type P = *mut c_void;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Matrix {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct RectF {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

macro_rules! pdfium {
    ($($name:ident($($t:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($t),*) $(-> $r)?,)* }
        impl Api {
            fn load() -> Result<Api> {
                let lib = unsafe { libloading::Library::new(crate::store::library("pdfium.dll")?)? };
                let api = Api { $($name: unsafe { *lib.get(concat!(stringify!($name), "\0").as_bytes())? },)* };
                std::mem::forget(lib);
                unsafe { (api.FPDF_InitLibrary)() };
                Ok(api)
            }
        }
    };
}
pdfium! {
    FPDF_InitLibrary();
    FPDF_LoadDocument(*const c_char, *const c_char) -> P;
    FPDF_CloseDocument(P);
    FPDF_GetLastError() -> c_ulong;
    FPDF_GetPageCount(P) -> c_int;
    FPDF_LoadPage(P, c_int) -> P;
    FPDF_ClosePage(P);
    FPDF_GetPageWidthF(P) -> c_float;
    FPDF_GetPageHeightF(P) -> c_float;
    FPDF_PageToDevice(P, c_int, c_int, c_int, c_int, c_int, c_double, c_double, *mut c_int, *mut c_int) -> c_int;
    FPDFBitmap_CreateEx(c_int, c_int, c_int, P, c_int) -> P;
    FPDFBitmap_FillRect(P, c_int, c_int, c_int, c_int, c_ulong) -> c_int;
    FPDFBitmap_Destroy(P);
    FPDF_RenderPageBitmap(P, P, c_int, c_int, c_int, c_int, c_int, c_int);
    FPDFDOC_InitFormFillEnvironment(P, P) -> P;
    FPDFDOC_ExitFormFillEnvironment(P);
    FORM_OnAfterLoadPage(P, P);
    FORM_OnBeforeClosePage(P, P);
    FPDF_FFLDraw(P, P, P, c_int, c_int, c_int, c_int, c_int, c_int);
    FPDFText_LoadPage(P) -> P;
    FPDFText_ClosePage(P);
    FPDFText_CountChars(P) -> c_int;
    FPDFText_GetUnicode(P, c_int) -> c_uint;
    FPDFText_GetLooseCharBox(P, c_int, *mut RectF) -> c_int;
    FPDFPage_CountObjects(P) -> c_int;
    FPDFPage_GetObject(P, c_int) -> P;
    FPDFPage_RemoveObject(P, P) -> c_int;
    FPDFPageObj_Destroy(P);
    FPDFPageObj_GetType(P) -> c_int;
    FPDFPageObj_GetBounds(P, *mut c_float, *mut c_float, *mut c_float, *mut c_float) -> c_int;
    FPDFPageObj_GetMatrix(P, *mut Matrix) -> c_int;
    FPDFPageObj_GetFillColor(P, *mut c_uint, *mut c_uint, *mut c_uint, *mut c_uint) -> c_int;
    FPDFPageObj_CountMarks(P) -> c_int;
    FPDFPageObj_GetMark(P, c_ulong) -> P;
    FPDFPageObjMark_GetName(P, *mut u16, c_ulong, *mut c_ulong) -> c_int;
    FPDFPageObjMark_GetParamStringValue(P, *const c_char, *mut u16, c_ulong, *mut c_ulong) -> c_int;
    FPDFFormObj_CountObjects(P) -> c_int;
    FPDFFormObj_GetObject(P, c_ulong) -> P;
    FPDFTextObj_GetFont(P) -> P;
    FPDFTextObj_GetFontSize(P, *mut c_float) -> c_int;
    FPDFFont_GetBaseFontName(P, *mut c_char, usize) -> usize;
    FPDFPage_GetAnnotCount(P) -> c_int;
    FPDFPage_GetAnnot(P, c_int) -> P;
    FPDFPage_CloseAnnot(P);
    FPDFPage_RemoveAnnot(P, c_int) -> c_int;
    FPDFAnnot_GetSubtype(P) -> c_int;
    FPDFAnnot_GetRect(P, *mut RectF) -> c_int;
}
const OBJ_TEXT: c_int = 1;
const OBJ_IMAGE: c_int = 3;
const OBJ_FORM: c_int = 5;
const ANNOT_FREETEXT: c_int = 3;
const ANNOT_STAMP: c_int = 13;
const ANNOT_WIDGET: c_int = 20;
const ANNOT_WATERMARK: c_int = 23;

/// PDFium is not thread-safe, so every use of it holds this lock.
fn api() -> Result<(&'static Api, MutexGuard<'static, ()>)> {
    static LOCK: Mutex<()> = Mutex::new(());
    static API: OnceLock<Option<Api>> = OnceLock::new();
    let guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    match API.get_or_init(|| Api::load().map_err(|e| eprintln!("pdfium: {e:#}")).ok()) {
        Some(a) => Ok((a, guard)),
        None => bail!("PDF support could not be loaded"),
    }
}

#[derive(Debug)]
pub struct NeedsPassword;
impl std::fmt::Display for NeedsPassword {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("this PDF needs a password")
    }
}
impl std::error::Error for NeedsPassword {}

struct Doc {
    a: &'static Api,
    doc: P,
    _lock: MutexGuard<'static, ()>,
}
impl Doc {
    fn open(path: &str, password: Option<&str>) -> Result<Doc> {
        let (a, lock) = api()?;
        let (p, pw) = (CString::new(path)?, password.map(CString::new).transpose()?);
        let doc = unsafe { (a.FPDF_LoadDocument)(p.as_ptr(), pw.as_ref().map_or(std::ptr::null(), |s| s.as_ptr())) };
        if doc.is_null() {
            match unsafe { (a.FPDF_GetLastError)() } {
                4 => return Err(NeedsPassword.into()),
                2 => bail!("the file could not be opened"),
                _ => bail!("this PDF is damaged or not really a PDF"),
            }
        }
        Ok(Doc { a, doc, _lock: lock })
    }
    /// `forms`: also draw filled-in form fields.
    fn page(&self, index: usize, forms: bool) -> Result<Page<'_>> {
        let a = self.a;
        let n = unsafe { (a.FPDF_GetPageCount)(self.doc) }.max(0) as usize;
        if index >= n {
            bail!("this PDF has only {n} page{}", if n == 1 { "" } else { "s" });
        }
        unsafe {
            let mut info = Box::new([0u64; 128]); // FPDF_FORMFILLINFO with no callbacks
            info[0] = 2; // version
            let form = if forms { (a.FPDFDOC_InitFormFillEnvironment)(self.doc, info.as_mut_ptr().cast()) } else { std::ptr::null_mut() };
            let page = (a.FPDF_LoadPage)(self.doc, index as c_int);
            if page.is_null() {
                if !form.is_null() {
                    (a.FPDFDOC_ExitFormFillEnvironment)(form);
                }
                bail!("this page of the PDF is damaged");
            }
            if !form.is_null() {
                (a.FORM_OnAfterLoadPage)(page, form);
            }
            Ok(Page { a, page, form, _info: info, _doc: self })
        }
    }
}
impl Drop for Doc {
    fn drop(&mut self) {
        unsafe { (self.a.FPDF_CloseDocument)(self.doc) }
    }
}

struct Page<'d> {
    a: &'static Api,
    page: P,
    form: P,
    _info: Box<[u64; 128]>,
    _doc: &'d Doc,
}
impl Drop for Page<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.form.is_null() {
                (self.a.FORM_OnBeforeClosePage)(self.page, self.form);
            }
            (self.a.FPDF_ClosePage)(self.page);
            if !self.form.is_null() {
                (self.a.FPDFDOC_ExitFormFillEnvironment)(self.form);
            }
        }
    }
}

impl Page<'_> {
    fn size(&self) -> (f64, f64) {
        unsafe { ((self.a.FPDF_GetPageWidthF)(self.page) as f64, (self.a.FPDF_GetPageHeightF)(self.page) as f64) }
    }
    fn scale(&self) -> f64 {
        let (w, h) = self.size();
        (DPI / 72.0).min(MAX_SIDE / w.max(h).max(1.0))
    }
    fn render(&self, scale: f64) -> Result<Rgb> {
        let (pw, ph) = self.size();
        let (w, h) = (((pw * scale).ceil() as usize).max(1), ((ph * scale).ceil() as usize).max(1));
        let mut buf = vec![0u32; w * h];
        unsafe {
            let bmp = (self.a.FPDFBitmap_CreateEx)(w as c_int, h as c_int, 3, buf.as_mut_ptr().cast(), (w * 4) as c_int);
            if bmp.is_null() {
                bail!("the page could not be drawn");
            }
            (self.a.FPDFBitmap_FillRect)(bmp, 0, 0, w as c_int, h as c_int, 0xFFFF_FFFF);
            let flags = 0x01 | 0x10; // annotations, RGB byte order
            (self.a.FPDF_RenderPageBitmap)(bmp, self.page, 0, 0, w as c_int, h as c_int, 0, flags);
            if !self.form.is_null() {
                (self.a.FPDF_FFLDraw)(self.form, bmp, self.page, 0, 0, w as c_int, h as c_int, 0, flags);
            }
            (self.a.FPDFBitmap_Destroy)(bmp);
        }
        let px = buf.iter().flat_map(|p| { let b = p.to_le_bytes(); [b[0], b[1], b[2]] }).collect();
        Ok(Rgb { w, h, px })
    }
    /// PDF-space rectangle to pixels (handles rotation and crop box): [left, top, right, bottom].
    fn to_px(&self, w: usize, h: usize, l: f64, b: f64, r: f64, t: f64) -> [i64; 4] {
        let at = |x: f64, y: f64| {
            let (mut px, mut py) = (0, 0);
            unsafe { (self.a.FPDF_PageToDevice)(self.page, 0, 0, w as c_int, h as c_int, 0, x, y, &mut px, &mut py) };
            (px as i64, py as i64)
        };
        let ((x0, y0), (x1, y1)) = (at(l, b), at(r, t));
        [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
    }
    fn objects(&self) -> Vec<P> {
        unsafe { (0..(self.a.FPDFPage_CountObjects)(self.page)).map(|i| (self.a.FPDFPage_GetObject)(self.page, i)).collect() }
    }

    fn lines(&self, w: usize, h: usize) -> Vec<Line> {
        let a = self.a;
        let mut out = vec![];
        unsafe {
            let tp = (a.FPDFText_LoadPage)(self.page);
            if tp.is_null() {
                return out;
            }
            let mut chars: Vec<(u32, Option<[i64; 4]>)> = vec![];
            for i in 0..(a.FPDFText_CountChars)(tp) {
                let mut cp = (a.FPDFText_GetUnicode)(tp, i);
                if cp == 10 || cp == 13 {
                    out.extend(make_line(&chars));
                    chars.clear();
                    continue;
                }
                if matches!(cp, 0x02 | 0xFFFE | 0xAD) {
                    cp = 0x2D; // hyphen at the end of a line
                }
                if cp == 0 || cp >= 0x110000 {
                    cp = 0xFFFD;
                }
                let mut r = RectF::default();
                let space = char::from_u32(cp).is_some_and(char::is_whitespace);
                let b = (!space && (a.FPDFText_GetLooseCharBox)(tp, i, &mut r) != 0)
                    .then(|| self.to_px(w, h, r.left as f64, r.bottom as f64, r.right as f64, r.top as f64));
                chars.push((cp, b));
            }
            out.extend(make_line(&chars));
            (a.FPDFText_ClosePage)(tp);
        }
        out
    }

    /// Font names of the text, and PDF-space bounds of the pictures, also inside groups.
    fn contents(&self) -> (HashSet<String>, Vec<[f64; 4]>) {
        fn walk(a: &Api, obj: P, mats: &[Matrix], depth: usize, fonts: &mut HashSet<String>, rects: &mut Vec<[f64; 4]>) {
            unsafe {
                match (a.FPDFPageObj_GetType)(obj) {
                    OBJ_FORM if depth <= 8 => {
                        let inner = with_matrix(a, obj, mats);
                        for k in 0..(a.FPDFFormObj_CountObjects)(obj) {
                            walk(a, (a.FPDFFormObj_GetObject)(obj, k as c_ulong), &inner, depth + 1, fonts, rects);
                        }
                    }
                    OBJ_IMAGE => {
                        let (mut l, mut b, mut r, mut t) = (0f32, 0f32, 0f32, 0f32);
                        if (a.FPDFPageObj_GetBounds)(obj, &mut l, &mut b, &mut r, &mut t) != 0 {
                            let mut pts = [(l, b), (l, t), (r, b), (r, t)].map(|(x, y)| (x as f64, y as f64));
                            for m in mats {
                                pts = pts.map(|(x, y)| (m.a as f64 * x + m.c as f64 * y + m.e as f64, m.b as f64 * x + m.d as f64 * y + m.f as f64));
                            }
                            let f = |i: usize, g: fn(f64, f64) -> f64| pts.iter().map(|p| if i == 0 { p.0 } else { p.1 }).reduce(g).unwrap();
                            rects.push([f(0, f64::min), f(1, f64::min), f(0, f64::max), f(1, f64::max)]);
                        }
                    }
                    OBJ_TEXT => {
                        let font = (a.FPDFTextObj_GetFont)(obj);
                        if !font.is_null() {
                            let mut buf = [0u8; 256];
                            let n = (a.FPDFFont_GetBaseFontName)(font, buf.as_mut_ptr().cast(), buf.len());
                            let name = String::from_utf8_lossy(&buf[..n.min(buf.len())]).trim_end_matches('\0').to_lowercase();
                            fonts.insert(name.rsplit('+').next().unwrap_or("").to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
        let (mut fonts, mut rects) = (HashSet::new(), vec![]);
        for o in self.objects() {
            walk(self.a, o, &[], 0, &mut fonts, &mut rects);
        }
        (fonts, rects)
    }

    /// Filled form fields, stamps and typed notes: visible, but not part of the page's text.
    fn annotation_rects(&self) -> Vec<[f64; 4]> {
        let a = self.a;
        let mut out = vec![];
        unsafe {
            for i in 0..(a.FPDFPage_GetAnnotCount)(self.page) {
                let an = (a.FPDFPage_GetAnnot)(self.page, i);
                if an.is_null() {
                    continue;
                }
                let mut r = RectF::default();
                if matches!((a.FPDFAnnot_GetSubtype)(an), ANNOT_FREETEXT | ANNOT_STAMP | ANNOT_WIDGET) && (a.FPDFAnnot_GetRect)(an, &mut r) != 0 {
                    out.push([r.left as f64, r.top.min(r.bottom) as f64, r.right as f64, r.top.max(r.bottom) as f64]);
                }
                (a.FPDFPage_CloseAnnot)(an);
            }
        }
        out
    }

    /// Has the program that made the PDF labelled this as a watermark?
    fn marked_watermark(&self, obj: P) -> bool {
        let a = self.a;
        unsafe {
            for i in 0..(a.FPDFPageObj_CountMarks)(obj).max(0) {
                let m = (a.FPDFPageObj_GetMark)(obj, i as c_ulong);
                for by_name in [true, false] {
                    let (mut buf, mut n) = ([0u16; 64], 0);
                    let got = if by_name {
                        (a.FPDFPageObjMark_GetName)(m, buf.as_mut_ptr(), 128, &mut n)
                    } else {
                        (a.FPDFPageObjMark_GetParamStringValue)(m, c"Subtype".as_ptr(), buf.as_mut_ptr(), 128, &mut n)
                    };
                    if got != 0 && String::from_utf16_lossy(&buf).to_lowercase().split('\0').next().is_some_and(|s| s.contains("watermark")) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// A large word stamped across the page: see-through, or slanted.
    fn is_watermark(&self, obj: P) -> bool {
        /// False if this holds anything that is not watermark lettering.
        fn look(a: &Api, o: P, mats: &[Matrix], alpha: u32, depth: usize, page_w: f64, found: &mut bool) -> bool {
            unsafe {
                let (mut r, mut g, mut b, mut own) = (0, 0, 0, 0);
                let alpha = if (a.FPDFPageObj_GetFillColor)(o, &mut r, &mut g, &mut b, &mut own) != 0 { alpha.min(own) } else { alpha };
                let kind = (a.FPDFPageObj_GetType)(o);
                if kind == OBJ_FORM {
                    let inner = with_matrix(a, o, mats);
                    let n = (a.FPDFFormObj_CountObjects)(o);
                    return depth < 8 && n > 0 && n <= 50 && (0..n).all(|k| look(a, (a.FPDFFormObj_GetObject)(o, k as c_ulong), &inner, alpha, depth + 1, page_w, found));
                }
                let mut m = Matrix::default();
                if kind != OBJ_TEXT || (a.FPDFPageObj_GetMatrix)(o, &mut m) == 0 {
                    return false;
                }
                let mut size = 0f32;
                (a.FPDFTextObj_GetFontSize)(o, &mut size);
                let (mut u, mut v) = ((m.a as f64, m.b as f64), (m.c as f64, m.d as f64));
                for x in mats {
                    let t = |(p, q): (f64, f64)| (x.a as f64 * p + x.c as f64 * q, x.b as f64 * p + x.d as f64 * q);
                    (u, v) = (t(u), t(v));
                }
                let height = (size as f64).abs() * v.0.hypot(v.1);
                let turn = u.1.atan2(u.0).to_degrees().abs() % 90.0;
                let (slanted, faint) = (turn > 15.0 && turn < 75.0, alpha < 160);
                let hit = (slanted && (height >= 24.0 || faint)) || (faint && height >= (page_w * 0.05).max(30.0));
                *found |= hit;
                hit
            }
        }
        let mut found = false;
        self.marked_watermark(obj) || (look(self.a, obj, &[], 255, 0, self.size().0, &mut found) && found)
    }

    /// Leaves watermarks out of this in-memory copy of the page, so the text under them can be read.
    /// The PDF file, and the page shown in the viewer, are not changed.
    fn hide_watermarks(&self) -> bool {
        let a = self.a;
        let marks: Vec<P> = self.objects().into_iter().filter(|o| self.is_watermark(*o)).collect();
        let mut hid = false;
        unsafe {
            let gone: Vec<P> = marks.into_iter().filter(|o| (a.FPDFPage_RemoveObject)(self.page, *o) != 0).collect();
            hid |= !gone.is_empty();
            for i in (0..(a.FPDFPage_GetAnnotCount)(self.page)).rev() {
                let an = (a.FPDFPage_GetAnnot)(self.page, i);
                if !an.is_null() {
                    let kind = (a.FPDFAnnot_GetSubtype)(an);
                    (a.FPDFPage_CloseAnnot)(an);
                    if kind == ANNOT_WATERMARK {
                        hid |= (a.FPDFPage_RemoveAnnot)(self.page, i) != 0;
                    }
                }
            }
            for o in gone {
                (a.FPDFPageObj_Destroy)(o);
            }
        }
        hid
    }
}

fn with_matrix(a: &Api, obj: P, mats: &[Matrix]) -> Vec<Matrix> {
    let mut m = Matrix::default();
    let mut v = vec![];
    if unsafe { (a.FPDFPageObj_GetMatrix)(obj, &mut m) } != 0 {
        v.push(m);
    }
    v.extend_from_slice(mats);
    v
}

// ----------------------------------------------------------------------------
pub fn page_count(path: &str, password: Option<&str>) -> Result<usize> {
    let d = Doc::open(path, password)?;
    Ok(unsafe { (d.a.FPDF_GetPageCount)(d.doc) }.max(0) as usize)
}

pub fn render(path: &str, index: usize, password: Option<&str>) -> Result<Rgb> {
    let d = Doc::open(path, password)?;
    let p = d.page(index, true)?;
    p.render(p.scale())
}

/// (full width, full height, small picture)
pub fn thumbnail(path: &str, index: usize, password: Option<&str>, size: usize) -> Result<(usize, usize, Rgb)> {
    let d = Doc::open(path, password)?;
    let p = d.page(index, true)?;
    let ((w, h), s) = (p.size(), p.scale());
    let small = p.render(size as f64 * 3.0 / w.max(h).max(1.0))?;
    Ok(((w * s).ceil() as usize, (h * s).ceil() as usize, crate::images::thumbnail(&small, size)))
}

/// One line of real PDF text, and its pieces with their pixel boxes.
struct Line {
    text: String,
    parts: Vec<(String, [i64; 4])>,
    b: [i64; 4],
}

fn union(a: [i64; 4], b: [i64; 4]) -> [i64; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

fn join(units: &[u32]) -> String {
    // characters outside the basic plane can arrive as two surrogate halves
    let mut u = vec![];
    for c in units {
        match char::from_u32(*c) {
            Some(c) => u.extend_from_slice(c.encode_utf16(&mut [0; 2])),
            None => u.push(*c as u16),
        }
    }
    String::from_utf16_lossy(&u).trim().to_string()
}

fn make_line(chars: &[(u32, Option<[i64; 4]>)]) -> Option<Line> {
    let text = join(&chars.iter().map(|c| c.0).collect::<Vec<_>>());
    if text.is_empty() {
        return None;
    }
    let (mut parts, mut units, mut cur): (Vec<(String, [i64; 4])>, Vec<u32>, Option<[i64; 4]>) = (vec![], vec![], None);
    for (ch, b) in chars {
        if let Some(b) = b {
            if let Some(c) = cur {
                let gap = (b[0] - c[2]).max(c[0] - b[2]).max(b[1] - c[3]).max(c[1] - b[3]);
                if gap as f64 > 2.5 * (c[3] - c[1]).min(c[2] - c[0]).max(8) as f64 {
                    parts.push((join(&units), c)); // e.g. the next table column
                    units.clear();
                    cur = None;
                }
            }
            cur = Some(cur.map_or(*b, |c| union(c, *b)));
        }
        units.push(*ch);
    }
    if let Some(c) = cur {
        parts.push((join(&units), c));
    }
    let b = parts.iter().map(|p| p.1).reduce(union)?;
    Some(Line { text, parts, b })
}

/// Clamps to the page, joins touching pieces (scans are often stored in strips), drops specks.
fn merge_regions(rects: Vec<[i64; 4]>, w: i64, h: i64) -> Vec<[i64; 4]> {
    let mut out: Vec<[i64; 4]> = rects.into_iter().map(|r| [r[0].max(0), r[1].max(0), r[2].min(w), r[3].min(h)]).filter(|r| r[2] > r[0] && r[3] > r[1]).collect();
    if out.len() > 300 {
        return vec![[0, 0, w, h]]; // drawn from hundreds of fragments: just look at the page
    }
    'again: loop {
        for i in 0..out.len() {
            for j in i + 1..out.len() {
                let (a, b) = (out[i], out[j]);
                if a[0] <= b[2] + 4 && b[0] <= a[2] + 4 && a[1] <= b[3] + 4 && b[1] <= a[3] + 4 {
                    out[i] = union(a, b);
                    out.remove(j);
                    continue 'again;
                }
            }
        }
        break;
    }
    out.retain(|r| r[2] - r[0] >= 24 && r[3] - r[1] >= 14);
    if out.iter().any(|r| ((r[2] - r[0]) * (r[3] - r[1])) as f64 > 0.6 * (w * h) as f64) {
        return vec![[0, 0, w, h]];
    }
    out
}

/// Is the text stored in the PDF real text, rather than mis-encoded gibberish?
fn trustworthy(lines: &[Line], fonts: &HashSet<String>) -> bool {
    let dev = |c: char| ('\u{900}'..='\u{97f}').contains(&c);
    let chars: Vec<char> = lines.iter().flat_map(|l| l.text.chars()).filter(|c| !c.is_whitespace()).collect();
    if chars.is_empty() {
        return false;
    }
    let bad = chars.iter().filter(|c| **c == '\u{fffd}' || matches!(c.general_category(), Cat::Control | Cat::PrivateUse | Cat::Unassigned | Cat::Surrogate)).count();
    if bad as f64 > 0.03 * chars.len() as f64 {
        return false;
    }
    let words: Vec<&str> = lines.iter().flat_map(|l| l.text.split_whitespace()).filter(|w| w.chars().any(dev)).collect();
    if words.is_empty() {
        return !fonts.iter().any(|f| LEGACY_FONTS.iter().any(|n| f.contains(n)));
    }
    // a word can't start with a vowel sign; many doing so means the letters are scrambled
    let broken = words.iter().filter(|w| w.chars().next().is_some_and(|c| dev(c) && matches!(c.general_category(), Cat::NonspacingMark | Cat::SpacingMark))).count();
    broken as f64 <= 0.03 * words.len() as f64
}

/// Reads one page. `img` is the page as shown; `ocr(picture, paragraph)` runs the OCR engine.
pub fn read_page(
    path: &str, index: usize, password: Option<&str>, img: &Rgb, paragraph: bool, force_ocr: bool,
    ocr: &mut dyn FnMut(&Rgb, bool) -> Result<OcrResult>,
) -> Result<OcrResult> {
    let t0 = Instant::now();
    let mut clean = None; // the page without its watermark
    let (mut lines, mut regions) = (vec![], vec![]);
    {
        let d = Doc::open(path, password)?;
        {
            let p = d.page(index, true)?;
            if p.hide_watermarks() {
                clean = Some(p.render(p.scale())?);
            }
        }
        if !force_ocr {
            let (w, h) = clean.as_ref().map_or((img.w, img.h), |c| (c.w, c.h));
            let p = d.page(index, false)?;
            p.hide_watermarks();
            lines = p.lines(w, h);
            let (fonts, mut rects) = p.contents();
            rects.extend(p.annotation_rects());
            if trustworthy(&lines, &fonts) {
                regions = merge_regions(rects.iter().map(|r| p.to_px(w, h, r[0], r[1], r[2], r[3])).collect(), w as i64, h as i64);
            } else {
                lines.clear();
            }
        }
    }
    let img = clean.as_ref().unwrap_or(img);
    if lines.is_empty() {
        // a scan, a drawing, or unreadable text: read the whole page
        if img.std() < 0.5 {
            return Ok(OcrResult { script: "Blank page".into(), seconds: t0.elapsed().as_secs_f64(), ..Default::default() });
        }
        let mut r = ocr(img, paragraph)?;
        r.seconds = t0.elapsed().as_secs_f64();
        return Ok(r);
    }

    let parts: Vec<&(String, [i64; 4])> = lines.iter().flat_map(|l| &l.parts).filter(|p| !p.0.is_empty()).collect();
    let mut boxes: Vec<OcrBox> = parts
        .iter()
        .map(|(t, b)| {
            let [x0, y0, x1, y1] = b.map(|v| v as f64);
            OcrBox { quad: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], text: t.clone(), conf: 1.0 }
        })
        .collect();
    let mut blocks: Vec<([i64; 4], String)> = vec![]; // place and text of each picture
    for r in regions {
        let (x0, y0) = ((r[0] - 4).max(0), (r[1] - 4).max(0));
        let (x1, y1) = ((r[2] + 4).min(img.w as i64), (r[3] + 4).min(img.h as i64));
        let crop = img.crop(x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        if crop.std() < 2.0 {
            continue;
        }
        let res = ocr(&crop, false)?;
        let mut keep = vec![];
        for mut b in res.boxes {
            for p in &mut b.quad {
                *p = [p[0] + x0 as f64, p[1] + y0 as f64];
            }
            let mid = |a: usize| b.quad.iter().map(|p| p[a]).sum::<f64>() / 4.0;
            let ys = b.quad.map(|p| p[1]);
            let tall = (ys.iter().cloned().fold(f64::MIN, f64::max) - ys.iter().cloned().fold(f64::MAX, f64::min)).max(1.0);
            let (cx, cy) = (mid(0), mid(1));
            // already there as real text?
            let covered = parts.iter().any(|(_, n)| {
                let n = n.map(|v| v as f64);
                n[3] - n[1] < 4.0 * tall && n[0] <= cx && cx <= n[2] && n[1] - 3.0 <= cy && cy <= n[3] + 3.0
            });
            if !b.text.trim().is_empty() && !covered {
                keep.push(b);
            }
        }
        if keep.is_empty() {
            continue;
        }
        let s = langs::table().scripts.iter().find(|s| s.short() == res.script);
        let f = |a: usize, g: fn(f64, f64) -> f64| keep.iter().flat_map(|b| b.quad.map(|p| p[a])).reduce(g).unwrap() as i64;
        let place = [f(0, f64::min), f(1, f64::min), f(0, f64::max), f(1, f64::max)];
        blocks.push((place, group_lines(&keep, s.is_some_and(|s| s.rtl), s.is_some_and(|s| s.no_space))));
        boxes.extend(keep);
    }
    let len = |b: &OcrBox| b.text.chars().count() as f64;
    let total: f64 = boxes.iter().map(len).sum::<f64>().max(1.0);
    Ok(OcrResult {
        script: if blocks.is_empty() { "PDF text" } else { "PDF text + pictures" }.into(),
        confidence: boxes.iter().map(|b| b.conf * len(b)).sum::<f64>() / total,
        text: merge_text(&lines, blocks, paragraph),
        boxes,
        auto: false,
        seconds: t0.elapsed().as_secs_f64(),
    })
}

fn join_lines(run: &[&Line], paragraph: bool) -> String {
    if !paragraph {
        return run.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n");
    }
    let mut out = String::new();
    let mut prev: Option<&Line> = None;
    for l in run {
        if let Some(p) = prev {
            let size = (p.b[3] - p.b[1]).max(1) as f64;
            let gap = (l.b[1] - p.b[3]) as f64;
            if !(-size < gap && gap < 0.6 * size) {
                out.push_str("\n\n");
            } else if out.ends_with('-') && l.text.chars().next().is_some_and(char::is_lowercase) {
                out.pop();
            } else {
                out.push(' ');
            }
        }
        out.push_str(&l.text);
        prev = Some(l);
    }
    out
}

/// The PDF's own line order, with each picture's text placed after the line just above it.
fn merge_text(lines: &[Line], mut blocks: Vec<([i64; 4], String)>, paragraph: bool) -> String {
    blocks.sort_by_key(|b| (b.0[1], b.0[0]));
    let mut after: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    for (b, text) in blocks {
        let mut best: Option<(i64, i64)> = None; // (bottom edge, line number)
        for (i, l) in lines.iter().enumerate() {
            let l = l.b;
            if l[2].min(b[2]) <= l[0].max(b[0]) {
                continue; // in another column
            }
            if (l[1] + l[3]) as f64 / 2.0 <= b[1] as f64 + 2.0 && best.is_none_or(|x| l[3] >= x.0) {
                best = Some((l[3], i as i64));
            }
        }
        let pos = best.map(|x| x.1).unwrap_or_else(|| lines.iter().position(|l| l.b[1] >= b[1]).unwrap_or(lines.len()) as i64 - 1);
        after.entry(pos).or_default().push(text);
    }
    let mut out = after.remove(&-1).unwrap_or_default();
    let mut run = vec![];
    for (i, l) in lines.iter().enumerate() {
        run.push(l);
        if let Some(t) = after.remove(&(i as i64)) {
            out.push(join_lines(&run, paragraph));
            run.clear();
            out.extend(t);
        }
    }
    if !run.is_empty() {
        out.push(join_lines(&run, paragraph));
    }
    out.join("\n\n")
}
