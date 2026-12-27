//! Drag and drop onto the window: files and folders, Google Drive links, and pictures.
//! (The web view's own handling only knows files, and hides their paths.)
use std::cell::Cell;
use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::rc::Rc;
use windows::core::{implement, Ref, BOOL};
use windows::Win32::Foundation::{HWND, LPARAM, POINTL};
use windows::Win32::System::Com::{IDataObject, DVASPECT_CONTENT, FORMATETC, TYMED_HGLOBAL};
use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
use windows::Win32::System::Ole::*;
use windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS;
use windows::Win32::UI::Shell::{DragQueryFileW, HDROP};
use windows::Win32::UI::WindowsAndMessaging::EnumChildWindows;

pub enum Drag {
    /// Something usable is over the window (number of items).
    Enter(usize),
    Leave,
    Files(Vec<String>),
    Text(String),
    Picture(crate::cv::Rgb),
}

fn format(id: u16) -> FORMATETC {
    FORMATETC { cfFormat: id, ptd: std::ptr::null_mut(), dwAspect: DVASPECT_CONTENT.0, lindex: -1, tymed: TYMED_HGLOBAL.0 as u32 }
}

fn has(d: &IDataObject, id: CLIPBOARD_FORMAT) -> bool {
    unsafe { d.QueryGetData(&format(id.0)) }.is_ok()
}

fn files(d: &IDataObject) -> Vec<String> {
    let mut out = vec![];
    unsafe {
        let Ok(mut m) = d.GetData(&format(CF_HDROP.0)) else { return out };
        let h = HDROP(m.u.hGlobal.0);
        for i in 0..DragQueryFileW(h, u32::MAX, None) {
            let mut buf = vec![0u16; DragQueryFileW(h, i, None) as usize + 1];
            let n = DragQueryFileW(h, i, Some(&mut buf)) as usize;
            out.push(OsString::from_wide(&buf[..n]).to_string_lossy().into_owned());
        }
        ReleaseStgMedium(&mut m);
    }
    out
}

fn bytes(d: &IDataObject, id: CLIPBOARD_FORMAT) -> Option<Vec<u8>> {
    unsafe {
        let mut m = d.GetData(&format(id.0)).ok()?;
        let h = m.u.hGlobal;
        let p = GlobalLock(h) as *const u8;
        let out = (!p.is_null()).then(|| std::slice::from_raw_parts(p, GlobalSize(h)).to_vec());
        let _ = GlobalUnlock(h);
        ReleaseStgMedium(&mut m);
        out
    }
}

fn text(d: &IDataObject) -> Option<String> {
    let b = bytes(d, CF_UNICODETEXT)?;
    let u: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).take_while(|c| *c != 0).collect();
    Some(String::from_utf16_lossy(&u))
}

fn picture(d: &IDataObject) -> Option<crate::cv::Rgb> {
    let b = bytes(d, CF_DIB)?;
    let dec = image::codecs::bmp::BmpDecoder::new_without_file_header(std::io::Cursor::new(b)).ok()?;
    Some(crate::images::to_rgb(image::DynamicImage::from_decoder(dec).ok()?))
}

type Handler = Rc<dyn Fn(Drag)>;

#[implement(IDropTarget)]
struct Target {
    on: Handler,
    ok: Cell<bool>,
}

impl IDropTarget_Impl for Target_Impl {
    fn DragEnter(&self, data: Ref<IDataObject>, _: MODIFIERKEYS_FLAGS, _: &POINTL, effect: *mut DROPEFFECT) -> windows::core::Result<()> {
        let mut n = 0;
        if let Some(d) = data.as_ref() {
            n = files(d).len();
            if n == 0 && (has(d, CF_DIB) || text(d).is_some_and(|t| !crate::net::find_links(&t).is_empty())) {
                n = 1;
            }
        }
        self.ok.set(n > 0);
        if n > 0 {
            (self.on)(Drag::Enter(n));
        }
        unsafe { *effect = if n > 0 { DROPEFFECT_COPY } else { DROPEFFECT_NONE } };
        Ok(())
    }
    fn DragOver(&self, _: MODIFIERKEYS_FLAGS, _: &POINTL, effect: *mut DROPEFFECT) -> windows::core::Result<()> {
        unsafe { *effect = if self.ok.get() { DROPEFFECT_COPY } else { DROPEFFECT_NONE } };
        Ok(())
    }
    fn DragLeave(&self) -> windows::core::Result<()> {
        if self.ok.replace(false) {
            (self.on)(Drag::Leave);
        }
        Ok(())
    }
    fn Drop(&self, data: Ref<IDataObject>, _: MODIFIERKEYS_FLAGS, _: &POINTL, effect: *mut DROPEFFECT) -> windows::core::Result<()> {
        if self.ok.replace(false) {
            (self.on)(Drag::Leave);
            if let Some(d) = data.as_ref() {
                let f = files(d);
                if !f.is_empty() {
                    (self.on)(Drag::Files(f));
                } else if let Some(t) = text(d).filter(|t| !crate::net::find_links(t).is_empty()) {
                    (self.on)(Drag::Text(t));
                } else if let Some(p) = picture(d) {
                    (self.on)(Drag::Picture(p));
                }
            }
        }
        unsafe { *effect = DROPEFFECT_COPY };
        Ok(())
    }
}

/// Takes over drops on every part of the window.
pub fn register(hwnd: isize, on: impl Fn(Drag) + 'static) {
    unsafe extern "system" fn each(h: HWND, p: LPARAM) -> BOOL {
        unsafe { (*(p.0 as *mut Vec<HWND>)).push(h) };
        true.into()
    }
    let on: Handler = Rc::new(on);
    let mut all = vec![HWND(hwnd as _)];
    unsafe {
        let _ = OleInitialize(None);
        let _ = EnumChildWindows(Some(all[0]), Some(each), LPARAM(&mut all as *mut _ as isize));
        for h in all {
            let t: IDropTarget = Target { on: on.clone(), ok: Cell::new(false) }.into();
            let _ = RevokeDragDrop(h);
            let _ = RegisterDragDrop(h, &t);
        }
    }
}
