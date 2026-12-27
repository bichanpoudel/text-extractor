//! Everything behind the window: the list of files, the OCR worker, the clipboard, dialogs and settings.
//! The page (ui/app.js) sends commands and gets events back.
use crate::cv::Rgb;
use crate::ocr::{Engine, OcrResult, Options};
use crate::{images, is_supported, langs, net, ocr, pdf, store, Msg};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering::SeqCst};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const CACHE_BYTES: usize = 400 << 20; // full-size pictures kept in memory; others are read again when needed
const THUMB: usize = 112;
const IDLE: Duration = Duration::from_secs(300); // then the language models leave the GPU

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// One image, or one page of a PDF.
struct Entry {
    name: String,
    path: Option<String>,
    data: Option<Vec<u8>>, // a pasted image, as PNG
    page: Option<usize>,
    password: Option<String>,
    print: Option<u64>, // fingerprint of a pasted image
    thumb: Mutex<Option<Vec<u8>>>,
}

impl Entry {
    fn load(&self) -> Result<Rgb> {
        match (&self.path, self.page) {
            (Some(p), Some(i)) => pdf::render(p, i, self.password.as_deref()),
            (Some(p), None) => images::decode(&std::fs::read(p).context("the file could not be read")?),
            _ => images::decode(self.data.as_deref().unwrap_or_default()),
        }
    }
}

#[derive(Default)]
struct Files {
    next: u32,
    pasted: u32,
    all: HashMap<u32, Arc<Entry>>,
    cache: VecDeque<(u32, Arc<Rgb>)>, // most recently used last
}

struct Job {
    ids: Vec<u32>,
    options: Options,
    pdf_ocr: bool,
}

pub struct Backend {
    send: Mutex<Box<dyn Fn(Msg) + Send>>,
    hwnd: AtomicIsize,
    settings: Mutex<Map<String, Value>>,
    files: Mutex<Files>,
    thumbs: (Mutex<VecDeque<u32>>, Condvar),
    jobs: Mutex<Option<Sender<Job>>>,
    cancel: AtomicBool,
    skip: Mutex<HashSet<u32>>,
    prints: Mutex<HashSet<u64>>, // clipboard images already added, or copied by us
    snip_until: Mutex<Option<Instant>>,
    adding: Mutex<()>,
    drive: Mutex<Option<Vec<net::Link>>>, // Some while downloading: links to do next
    drive_cancel: AtomicBool,
    packs: Mutex<HashMap<String, Arc<AtomicBool>>>,
    device: Mutex<Option<Value>>,
}

struct Owner(isize);
impl wry::raw_window_handle::HasWindowHandle for Owner {
    fn window_handle(&self) -> std::result::Result<wry::raw_window_handle::WindowHandle<'_>, wry::raw_window_handle::HandleError> {
        use wry::raw_window_handle::*;
        let h = std::num::NonZeroIsize::new(self.0).ok_or(HandleError::Unavailable)?;
        Ok(unsafe { WindowHandle::borrow_raw(Win32WindowHandle::new(h).into()) })
    }
}
impl wry::raw_window_handle::HasDisplayHandle for Owner {
    fn display_handle(&self) -> std::result::Result<wry::raw_window_handle::DisplayHandle<'_>, wry::raw_window_handle::HandleError> {
        Ok(wry::raw_window_handle::DisplayHandle::windows())
    }
}

/// Fingerprint that recognises the same picture again.
fn fingerprint(im: &Rgb) -> u64 {
    let mut h = DefaultHasher::new();
    (im.w, im.h).hash(&mut h);
    for y in 0..32 {
        for x in 0..32 {
            let i = (y * im.h / 32 * im.w + x * im.w / 32) * 3;
            im.px.get(i..i + 3).hash(&mut h);
        }
    }
    h.finish()
}

fn settings_file() -> PathBuf {
    store::data_dir().join("settings.json")
}

fn base_name(p: &str) -> String {
    Path::new(p).file_name().map_or(p.into(), |n| n.to_string_lossy().into_owned())
}

fn same_file_key(p: &str, page: Option<usize>) -> (String, Option<usize>) {
    (p.to_lowercase().replace('/', "\\"), page)
}

impl Backend {
    pub fn new(send: Box<dyn Fn(Msg) + Send>) -> Backend {
        let settings = std::fs::read(settings_file()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        Backend {
            send: Mutex::new(send),
            hwnd: AtomicIsize::new(0),
            settings: Mutex::new(settings),
            files: Default::default(),
            thumbs: Default::default(),
            jobs: Default::default(),
            cancel: Default::default(),
            skip: Default::default(),
            prints: Default::default(),
            snip_until: Default::default(),
            adding: Default::default(),
            drive: Default::default(),
            drive_cancel: Default::default(),
            packs: Default::default(),
            device: Default::default(),
        }
    }

    fn send(&self, m: Msg) {
        (lock(&self.send))(m)
    }
    pub fn js(&self, v: Value) {
        self.send(Msg::Js(v))
    }
    fn toast(&self, text: impl Into<String>) {
        self.js(json!({"t": "toast", "text": text.into()}))
    }
    fn alert(&self, title: &str, text: impl Into<String>) {
        self.js(json!({"t": "alert", "title": title, "text": text.into()}))
    }
    pub fn set_window(&self, hwnd: isize) {
        self.hwnd.store(hwnd, SeqCst)
    }
    pub fn setting(&self, key: &str) -> Value {
        lock(&self.settings).get(key).cloned().unwrap_or(Value::Null)
    }
    pub fn set_setting(&self, key: &str, v: Value) {
        let mut s = lock(&self.settings);
        s.insert(key.into(), v);
        let tmp = settings_file().with_extension("tmp");
        if std::fs::write(&tmp, serde_json::to_vec_pretty(&*s).unwrap_or_default()).is_ok() {
            let _ = std::fs::rename(tmp, settings_file());
        }
    }
    fn option(&self, key: &str, default: bool) -> bool {
        self.setting(key).as_bool().unwrap_or(default)
    }

    // ------------------------------------------------------------------ start and stop
    pub fn start(self: &Arc<Self>, open: Vec<String>) {
        let (tx, rx) = mpsc::channel::<Job>();
        *lock(&self.jobs) = Some(tx);
        let me = self.clone();
        std::thread::spawn(move || {
            let mut eng = match Engine::new() {
                Ok(e) => e,
                Err(e) => return me.js(json!({"t": "engine_error", "text": format!("{e:#}")})),
            };
            me.show_device(&eng);
            if let Err(e) = eng.warm_up() {
                eprintln!("warm-up: {e:#}");
            }
            loop {
                match rx.recv_timeout(IDLE) {
                    Ok(job) => me.work(&mut eng, job),
                    Err(RecvTimeoutError::Timeout) => eng.unload(),
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
        });
        for _ in 0..std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2).clamp(2, 6)) {
            let me = self.clone();
            std::thread::spawn(move || me.make_thumbs());
        }
        let me = self.clone();
        std::thread::spawn(move || me.watch_clipboard());
        if !open.is_empty() {
            self.clone().add_paths(open, None);
        }
    }

    /// Tells the page what does the reading, when that changed.
    fn show_device(&self, eng: &Engine) {
        let d = json!({"t": "device", "name": eng.using(), "gpu": eng.using() != "CPU"});
        let mut last = lock(&self.device);
        if last.as_ref() != Some(&d) {
            *last = Some(d.clone());
            self.js(d);
        }
    }

    pub fn stop(&self) {
        self.cancel.store(true, SeqCst);
        self.drive_cancel.store(true, SeqCst);
        for c in lock(&self.packs).values() {
            c.store(true, SeqCst);
        }
    }

    // ------------------------------------------------------------------ commands from the page
    pub fn command(self: Arc<Self>, v: Value) {
        let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        let ids = || v["ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect::<Vec<_>>()).unwrap_or_default();
        let id = v["id"].as_u64().unwrap_or(u64::MAX) as u32;
        // anything that can take a moment runs on its own thread, so the window never waits
        let run = |f: Box<dyn FnOnce(Arc<Backend>) + Send>| {
            let me = self.clone();
            std::thread::spawn(move || f(me));
        };
        match v["cmd"].as_str().unwrap_or_default() {
            "ready" => {
                let t = langs::table();
                self.js(json!({"t": "init", "settings": *lock(&self.settings), "scripts": t.scripts, "names": t.names, "models_dir": store::models_dir()}));
                self.send_packs();
                if let Some(d) = lock(&self.device).clone() {
                    self.js(d);
                }
                // files that were added before the page was ready
                let f = lock(&self.files);
                let mut have: Vec<_> = f.all.iter().collect();
                have.sort_by_key(|e| e.0);
                if !have.is_empty() {
                    let items: Vec<Value> = have.iter().map(|(i, e)| item(**i, e)).collect();
                    self.js(json!({"t": "added", "items": items}));
                    lock(&self.thumbs.0).extend(have.iter().map(|e| *e.0));
                    self.thumbs.1.notify_all();
                }
            }
            "set" => {
                self.set_setting(&s("key"), v["value"].clone());
                if v["key"] == "theme" {
                    self.send(Msg::Theme(s("value")));
                }
            }
            "add_dialog" => run(Box::new(|me| me.add_dialog())),
            "paste" => {
                let in_text = v["in_text"].as_bool().unwrap_or(false);
                run(Box::new(move |me| me.paste(in_text)))
            }
            "clip_links" => run(Box::new(|me| {
                let t = arboard::Clipboard::new().and_then(|mut c| c.get_text()).unwrap_or_default();
                me.js(json!({"t": "drive_dialog", "text": if net::is_only_links(&t) { t.trim() } else { "" }}));
            })),
            "drive" => self.add_drive(&s("text")),
            "drive_cancel" => {
                self.drive_cancel.store(true, SeqCst);
            }
            "pdf_password" => self.add_paths(vec![s("path")], Some(s("password"))),
            "capture" => self.capture(),
            "extract" => {
                let o = &v["options"];
                let on = |k: &str| o[k].as_bool().unwrap_or(false);
                let langs = v["langs"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                self.cancel.store(false, SeqCst);
                let job = Job {
                    ids: ids(),
                    options: Options { script: s("script"), langs, paragraph: on("paragraph"), best: on("best"), rotated: on("rotated") },
                    pdf_ocr: on("pdf_ocr"),
                };
                if lock(&self.jobs).as_ref().is_none_or(|j| j.send(job).is_err()) {
                    self.js(json!({"t": "finished"}));
                }
            }
            "stop" => self.cancel.store(true, SeqCst),
            "remove" => self.remove(&ids()),
            "copy_text" => {
                let (text, note) = (s("text"), s("note"));
                run(Box::new(move |me| match arboard::Clipboard::new().and_then(|mut c| c.set_text(text)) {
                    Ok(()) => me.js(json!({"t": "copied", "note": note})),
                    Err(e) => me.toast(format!("Could not copy: {e}")),
                }))
            }
            "copy_image" => run(Box::new(move |me| match me.copy_image(id) {
                Ok(()) => me.toast("✓  Image copied"),
                Err(e) => me.toast(format!("Could not copy the image: {e}")),
            })),
            "save" => {
                let (name, text, note) = (s("name"), s("text"), s("note"));
                run(Box::new(move |me| me.save(&name, &text, &note)))
            }
            "save_many" => run(Box::new(move |me| me.save_many(&v["files"]))),
            "reveal" => {
                if let Some(p) = lock(&self.files).all.get(&id).and_then(|e| e.path.clone()) {
                    use std::os::windows::process::CommandExt;
                    let _ = std::process::Command::new("explorer.exe").raw_arg(format!("/select,\"{p}\"")).spawn();
                }
            }
            "open_models" => {
                let _ = std::process::Command::new("explorer.exe").arg(store::models_dir()).spawn();
            }
            "lang_download" => self.download_language(s("key")),
            "lang_cancel" => {
                if let Some(c) = lock(&self.packs).get(&s("key")) {
                    c.store(true, SeqCst);
                }
            }
            "lang_delete" => {
                if let Err(e) = net::delete_pack(&s("key")) {
                    self.alert("Delete failed", format!("{e:#}\n\nIf the language was just used, close the app and try again."));
                }
                self.send_packs();
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------ adding
    fn add_dialog(&self) {
        let mut all: Vec<&str> = images::EXTS.to_vec();
        all.push("pdf");
        let mut d = rfd::FileDialog::new()
            .set_parent(&Owner(self.hwnd.load(SeqCst)))
            .set_title("Choose images or PDFs (select as many as you like)")
            .add_filter("Images and PDFs", &all)
            .add_filter("PDF files", &["pdf"])
            .add_filter("All files", &["*"]);
        if let Some(dir) = self.setting("last_dir").as_str().filter(|d| Path::new(d).is_dir()) {
            d = d.set_directory(dir);
        }
        if let Some(files) = d.pick_files() {
            if let Some(dir) = files.first().and_then(|f| f.parent()) {
                self.set_setting("last_dir", dir.to_string_lossy().into());
            }
            self.add_now(files.iter().map(|p| p.to_string_lossy().into_owned()).collect(), None);
        }
    }

    pub fn add_paths(self: Arc<Self>, paths: Vec<String>, password: Option<String>) {
        std::thread::spawn(move || self.add_now(paths, password));
    }

    fn add_now(&self, paths: Vec<String>, password: Option<String>) {
        fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
            let mut inside: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().collect();
            inside.sort_by_key(|e| e.file_name());
            let mut dirs = vec![];
            for e in inside {
                match e.file_type() {
                    Ok(t) if t.is_dir() => dirs.push(e.path()),
                    Ok(t) if t.is_file() && wanted(&e.path()) => out.push(e.path()),
                    _ => {}
                }
            }
            if depth < 32 {
                dirs.iter().for_each(|d| walk(d, depth + 1, out));
            }
        }
        fn wanted(p: &Path) -> bool {
            p.extension().is_some_and(|e| is_supported(&e.to_string_lossy()))
        }
        let _one_at_a_time = lock(&self.adding);
        let (mut files, mut skipped) = (vec![], 0);
        for p in paths.iter().map(|p| std::path::absolute(p).unwrap_or_else(|_| p.into())) {
            if p.is_dir() {
                walk(&p, 0, &mut files);
            } else if wanted(&p) {
                files.push(p);
            } else {
                skipped += 1;
            }
        }
        let mut known: HashMap<_, u32> = lock(&self.files).all.iter().filter_map(|(i, e)| Some((same_file_key(e.path.as_ref()?, e.page), *i))).collect();
        let (mut items, mut bad, mut dup, mut select) = (vec![], vec![], None, None);
        for f in files {
            let path = f.to_string_lossy().into_owned();
            let name = base_name(&path);
            let mut pages = vec![None];
            if path.to_lowercase().ends_with(".pdf") {
                match pdf::page_count(&path, password.as_deref()) {
                    Ok(n) => pages = (0..n).map(Some).collect(),
                    Err(e) if e.is::<pdf::NeedsPassword>() => {
                        self.js(json!({"t": "password", "path": path, "name": name, "again": password.is_some()}));
                        continue;
                    }
                    Err(e) => {
                        bad.push(format!("{name}: {e}"));
                        continue;
                    }
                }
            }
            let mut first = None;
            for page in pages {
                let key = same_file_key(&path, page);
                if let Some(i) = known.get(&key) {
                    dup.get_or_insert(*i);
                    continue;
                }
                let e = Entry {
                    name: page.map_or(name.clone(), |p| format!("{name} · p. {}", p + 1)),
                    path: Some(path.clone()),
                    data: None,
                    page,
                    password: password.clone(),
                    print: None,
                    thumb: Mutex::new(None),
                };
                let (id, v) = self.insert(e);
                known.insert(key, id);
                items.push(v);
                lock(&self.thumbs.0).push_back(id);
                first.get_or_insert(id);
            }
            select = first.or(select);
        }
        self.thumbs.1.notify_all();
        if !bad.is_empty() {
            bad.truncate(10);
            self.alert("Could not open", bad.join("\n"));
        }
        self.js(json!({"t": "added", "items": items, "select": select, "dup": dup, "skipped": skipped}));
    }

    fn insert(&self, e: Entry) -> (u32, Value) {
        let mut f = lock(&self.files);
        let id = f.next;
        f.next += 1;
        let v = item(id, &e);
        f.all.insert(id, Arc::new(e));
        (id, v)
    }

    pub fn add_picture(&self, im: Rgb, prefix: &str) {
        let print = fingerprint(&im);
        lock(&self.prints).insert(print);
        let n = {
            let mut f = lock(&self.files);
            if let Some((id, _)) = f.all.iter().find(|(_, e)| e.print == Some(print)) {
                return self.js(json!({"t": "added", "items": [], "dup": id}));
            }
            f.pasted += 1;
            f.pasted
        };
        let data = match images::png(&im) {
            Ok(d) => d,
            Err(e) => return self.toast(format!("Could not add the image: {e}")),
        };
        let thumb = images::png(&images::thumbnail(&im, THUMB)).ok();
        let e = Entry { name: format!("{prefix} {n}"), path: None, data: Some(data), page: None, password: None, print: Some(print), thumb: Mutex::new(thumb) };
        let (id, mut v) = self.insert(e);
        (v["w"], v["h"]) = (im.w.into(), im.h.into());
        self.cache(id, Arc::new(im));
        self.js(json!({"t": "added", "items": [v]}));
    }

    fn remove(&self, ids: &[u32]) {
        let mut f = lock(&self.files);
        for i in ids {
            f.all.remove(i);
        }
        f.cache.retain(|c| !ids.contains(&c.0));
        lock(&self.skip).extend(ids);
    }

    // ------------------------------------------------------------------ pictures
    fn cache(&self, id: u32, im: Arc<Rgb>) {
        let mut f = lock(&self.files);
        f.cache.retain(|c| c.0 != id);
        f.cache.push_back((id, im));
        let mut total: usize = f.cache.iter().map(|c| c.1.px.len()).sum();
        while total > CACHE_BYTES && f.cache.len() > 1 {
            total -= f.cache.pop_front().map_or(0, |c| c.1.px.len());
        }
    }

    fn image(&self, id: u32) -> Result<Arc<Rgb>> {
        let e = {
            let mut f = lock(&self.files);
            if let Some(i) = f.cache.iter().position(|c| c.0 == id) {
                let c = f.cache.remove(i).unwrap();
                let im = c.1.clone();
                f.cache.push_back(c);
                return Ok(im);
            }
            f.all.get(&id).cloned().context("this image was removed")?
        };
        let im = Arc::new(e.load()?);
        if lock(&self.files).all.contains_key(&id) {
            self.cache(id, im.clone());
        }
        Ok(im)
    }

    /// Serves /img/<id> and /thumb/<id> to the page.
    pub fn picture(&self, path: &str) -> Result<(&'static str, Vec<u8>)> {
        let (kind, id) = path.trim_start_matches('/').split_once('/').context("not found")?;
        let id: u32 = id.parse()?;
        match kind {
            "thumb" => {
                let e = lock(&self.files).all.get(&id).cloned().context("not found")?;
                let t = lock(&e.thumb).clone();
                Ok(("image/png", t.context("not found")?))
            }
            "img" => Ok(("image/bmp", images::bmp(&*self.image(id)?))),
            _ => Err(anyhow!("not found")),
        }
    }

    fn make_thumbs(&self) {
        loop {
            let id = {
                let mut q = lock(&self.thumbs.0);
                loop {
                    match q.pop_front() {
                        Some(i) => break i,
                        None => q = self.thumbs.1.wait(q).unwrap_or_else(|p| p.into_inner()),
                    }
                }
            };
            let Some(e) = lock(&self.files).all.get(&id).cloned() else { continue };
            let r = catch_unwind(AssertUnwindSafe(|| -> Result<(usize, usize)> {
                let (w, h, small) = match (&e.path, e.page) {
                    (Some(p), Some(i)) => pdf::thumbnail(p, i, e.password.as_deref(), THUMB)?,
                    _ => {
                        let im = e.load()?;
                        (im.w, im.h, images::thumbnail(&im, THUMB))
                    }
                };
                *lock(&e.thumb) = Some(images::png(&small)?);
                Ok((w, h))
            }));
            self.js(match r.unwrap_or_else(|_| Err(anyhow!("the file is damaged"))) {
                Ok((w, h)) => json!({"t": "thumb", "id": id, "w": w, "h": h}),
                Err(e) => json!({"t": "thumb", "id": id, "error": format!("could not open ({e})")}),
            });
        }
    }

    // ------------------------------------------------------------------ reading
    fn work(&self, eng: &mut Engine, job: Job) {
        let n = job.ids.len();
        for (k, id) in job.ids.iter().enumerate() {
            if self.cancel.load(SeqCst) {
                break;
            }
            if lock(&self.skip).contains(id) {
                continue;
            }
            let Some(e) = lock(&self.files).all.get(id).cloned() else { continue };
            self.js(json!({"t": "started", "id": id}));
            let status = |m: String| self.js(json!({"t": "status", "text": if n > 1 { format!("[{}/{n}]  {m}", k + 1) } else { m }}));
            let r = catch_unwind(AssertUnwindSafe(|| -> Result<OcrResult> {
                let img = self.image(*id)?;
                match (&e.path, e.page) {
                    (Some(p), Some(i)) => {
                        status("Reading PDF page…".into());
                        pdf::read_page(p, i, e.password.as_deref(), &img, job.options.paragraph, job.pdf_ocr, &mut |im, paragraph| {
                            eng.run(im, &Options { paragraph, ..job.options.clone() }, &status)
                        })
                    }
                    _ => eng.run(&img, &job.options, &status),
                }
            }));
            self.js(match r.unwrap_or_else(|_| Err(anyhow!("something unexpected in this file")))  {
                Ok(r) => json!({"t": "done", "id": id, "result": r}),
                Err(e) => json!({"t": "failed", "id": id, "error": format!("{e:#}")}),
            });
            self.show_device(eng);
        }
        lock(&self.skip).clear();
        self.js(json!({"t": "finished"}));
    }

    // ------------------------------------------------------------------ clipboard and screen capture
    fn paste(&self, in_text: bool) {
        let Ok(mut c) = arboard::Clipboard::new() else { return self.toast("The clipboard is busy. Try again.") };
        let text = c.get_text().unwrap_or_default();
        if net::is_only_links(&text) {
            return self.js(json!({"t": "drive_links", "text": text}));
        }
        if in_text && !text.is_empty() {
            return self.js(json!({"t": "paste_text", "text": text}));
        }
        if let Some(im) = clipboard_image(&mut c) {
            return self.add_picture(im, "Pasted image");
        }
        match c.get().file_list() {
            Ok(f) if !f.is_empty() => self.add_now(f.iter().map(|p| p.to_string_lossy().into_owned()).collect(), None),
            _ => self.toast("The clipboard has no image or Google Drive link."),
        }
    }

    fn capture(&self) {
        use windows::core::w;
        use windows::Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL};
        *lock(&self.snip_until) = Some(Instant::now() + Duration::from_secs(90));
        let r = unsafe { ShellExecuteW(None, w!("open"), w!("ms-screenclip:"), None, None, SW_SHOWNORMAL) };
        if r.0 as isize > 32 {
            self.js(json!({"t": "status", "text": "Select an area of the screen…"}));
        } else {
            *lock(&self.snip_until) = None;
            self.alert("Capture screen", "Press Win+Shift+S to take a screenshot, then press Ctrl+V here.");
        }
    }

    fn watch_clipboard(&self) {
        use windows::Win32::System::DataExchange::{GetClipboardSequenceNumber, IsClipboardFormatAvailable};
        use windows::Win32::System::Ole::{CF_BITMAP, CF_DIB};
        let mut last = unsafe { GetClipboardSequenceNumber() };
        loop {
            std::thread::sleep(Duration::from_millis(350));
            let now = unsafe { GetClipboardSequenceNumber() };
            if now == last {
                continue;
            }
            last = now;
            let snip = lock(&self.snip_until).is_some_and(|t| Instant::now() < t);
            let picture = unsafe { IsClipboardFormatAvailable(CF_DIB.0 as u32).is_ok() || IsClipboardFormatAvailable(CF_BITMAP.0 as u32).is_ok() };
            if !picture || !(snip || self.option("watch_clipboard", true)) {
                continue;
            }
            // the program that is copying may still hold the clipboard
            let im = (0..4).find_map(|_| {
                std::thread::sleep(Duration::from_millis(60));
                clipboard_image(&mut arboard::Clipboard::new().ok()?)
            });
            let Some(im) = im else { continue };
            if lock(&self.prints).contains(&fingerprint(&im)) {
                continue; // already added, or copied by this app
            }
            *lock(&self.snip_until) = None;
            self.add_picture(im, if snip { "Screen capture" } else { "Clipboard image" });
            if snip {
                self.send(Msg::Raise);
            }
        }
    }

    fn copy_image(&self, id: u32) -> Result<()> {
        let im = self.image(id)?;
        lock(&self.prints).insert(fingerprint(&im));
        let rgba: Vec<u8> = im.px.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        arboard::Clipboard::new()?.set_image(arboard::ImageData { width: im.w, height: im.h, bytes: rgba.into() })?;
        Ok(())
    }

    // ------------------------------------------------------------------ saving
    fn save(&self, name: &str, text: &str, note: &str) {
        let p = Path::new(name);
        let mut d = rfd::FileDialog::new()
            .set_parent(&Owner(self.hwnd.load(SeqCst)))
            .set_title("Save text")
            .add_filter("Text", &["txt"])
            .set_file_name(safe_name(&base_name(name)));
        let last = self.setting("last_dir");
        if let Some(dir) = p.parent().filter(|d| d.is_dir()).or(last.as_str().map(Path::new).filter(|d| d.is_dir())) {
            d = d.set_directory(dir);
        }
        if let Some(f) = d.save_file() {
            match std::fs::write(&f, text) {
                Ok(()) => self.toast(format!("✓  {note}")),
                Err(e) => self.alert("Could not save", e.to_string()),
            }
        }
    }

    fn save_many(&self, files: &Value) {
        let d = rfd::FileDialog::new().set_parent(&Owner(self.hwnd.load(SeqCst))).set_title("Choose a folder for the .txt files");
        let Some(dir) = d.pick_folder() else { return };
        let (mut n, mut used) = (0, HashSet::new());
        for f in files.as_array().into_iter().flatten() {
            let base = safe_name(f["name"].as_str().unwrap_or("text"));
            let text = f["text"].as_str().unwrap_or_default();
            if let Err(e) = std::fs::write(free_path(&dir, &base, text, &mut used), text) {
                return self.alert("Could not save", e.to_string());
            }
            n += 1;
        }
        self.toast(format!("✓  Saved {n} file{}", if n == 1 { "" } else { "s" }));
    }

    // ------------------------------------------------------------------ Google Drive
    pub fn add_drive(self: Arc<Self>, text: &str) {
        let links = net::find_links(text);
        if links.is_empty() {
            return self.alert("Google Drive link", "That is not a Google Drive link.");
        }
        {
            let mut q = lock(&self.drive);
            if let Some(q) = q.as_mut() {
                q.extend(links); // already downloading: do these next
                return self.toast("Added to the downloads.");
            }
            *q = Some(vec![]);
        }
        self.drive_cancel.store(false, SeqCst);
        std::thread::spawn(move || {
            let folder = std::env::var_os("USERPROFILE").map(PathBuf::from).unwrap_or_default().join("Downloads").join("Text Extractor");
            let mut links = links;
            let last = Mutex::new(Instant::now() - Duration::from_secs(1));
            loop {
                self.js(json!({"t": "drive", "text": "Opening the link…", "done": 0, "total": 0}));
                let (paths, problems) = net::fetch_drive(links, &folder, &self.drive_cancel, &|name, done, total| {
                    let mut l = lock(&last);
                    if l.elapsed() > Duration::from_millis(100) || done == total {
                        *l = Instant::now();
                        self.js(json!({"t": "drive", "text": name, "done": done, "total": total}));
                    }
                });
                let cancelled = self.drive_cancel.load(SeqCst);
                if !paths.is_empty() {
                    self.add_now(paths.iter().map(|p| p.to_string_lossy().into_owned()).collect(), None);
                }
                if cancelled {
                    self.toast("Download cancelled.");
                } else if !problems.is_empty() {
                    let more = if problems.len() > 8 { format!("\n…and {} more", problems.len() - 8) } else { String::new() };
                    let list: Vec<String> = problems.iter().take(8).map(|p| format!("• {p}.")).collect();
                    self.alert("Google Drive", format!("Could not get the file:\n\n{}{more}", list.join("\n")));
                }
                let mut q = lock(&self.drive);
                match q.as_mut() {
                    Some(next) if !next.is_empty() && !cancelled => links = std::mem::take(next),
                    _ => {
                        *q = None;
                        break;
                    }
                }
            }
            self.js(json!({"t": "drive"}));
        });
    }

    // ------------------------------------------------------------------ languages
    fn send_packs(&self) {
        let active = lock(&self.packs);
        let packs: Vec<Value> = langs::table().packs.iter().map(|p| json!({
            "key": p.key, "title": p.title, "detail": p.detail, "mb": p.mb,
            "installed": store::is_installed(&p.key), "builtin": store::is_builtin(&p.key), "active": active.contains_key(&p.key),
        })).collect();
        let ready: Vec<&str> = ocr::installed_scripts().iter().map(|s| s.name.as_str()).collect();
        self.js(json!({"t": "packs", "packs": packs, "ready": ready}));
    }

    fn download_language(self: Arc<Self>, key: String) {
        let Some(p) = langs::pack(&key) else { return };
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut a = lock(&self.packs);
            if a.contains_key(&key) || store::is_installed(&key) {
                return;
            }
            a.insert(key.clone(), cancel.clone());
        }
        self.send_packs();
        std::thread::spawn(move || {
            let r = net::download_pack(p, &cancel, &|done, total| self.js(json!({"t": "pack_progress", "key": p.key, "done": done, "total": total})));
            lock(&self.packs).remove(&key);
            self.send_packs();
            match r {
                Ok(()) => self.toast(format!("✓  {} is ready", p.title)),
                Err(e) if e.is::<net::Cancelled>() => {}
                Err(e) => self.alert("Download failed", format!("{}:\n{e:#}\n\nCheck your internet and try again.", p.title)),
            }
        });
    }
}

fn item(id: u32, e: &Entry) -> Value {
    json!({"id": id, "name": e.name, "path": e.path, "page": e.page})
}

fn safe_name(s: &str) -> String {
    let n: String = s.chars().map(|c| if c.is_control() || "<>:\"/\\|?*".contains(c) { '_' } else { c }).collect();
    n.trim_end_matches([' ', '.']).to_string()
}

fn clipboard_image(c: &mut arboard::Clipboard) -> Option<Rgb> {
    let im = c.get_image().ok()?;
    let (w, h) = (im.width, im.height);
    let px: Vec<u8> = im.bytes.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    (w > 0 && h > 0 && px.len() == w * h * 3).then_some(Rgb { w, h, px })
}

/// Where to save `text`: `base.txt`, or `base (2).txt`… when that name is taken by something else.
fn free_path(dir: &Path, base: &str, text: &str, used: &mut HashSet<String>) -> PathBuf {
    for k in 1.. {
        let name = if k == 1 { base.to_string() } else { format!("{base} ({k})") };
        let path = dir.join(format!("{name}.txt"));
        let free = !path.exists() || std::fs::read(&path).is_ok_and(|b| b == text.as_bytes());
        if used.insert(name.to_lowercase()) && free {
            return path;
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_never_replaces_other_files() {
        let dir = std::env::temp_dir().join(format!("text-extractor-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "mine").unwrap();
        let mut used = HashSet::new();
        assert_eq!(free_path(&dir, "a", "new", &mut used), dir.join("a (2).txt"));
        assert_eq!(free_path(&dir, "A", "new", &mut used), dir.join("A (3).txt")); // the same name on Windows
        assert_eq!(free_path(&dir, "b", "new", &mut used), dir.join("b.txt"));
        assert_eq!(free_path(&dir, "a", "mine", &mut HashSet::new()), dir.join("a.txt")); // saved before, unchanged
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
