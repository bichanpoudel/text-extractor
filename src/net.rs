//! Downloads: language models (over many connections at once, since GitHub can be slow per connection)
//! and files from Google Drive links.
use crate::langs::{self, Pack};
use crate::{onnx, store};
use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use ureq::http::Response;
use ureq::{Agent, Body, ResponseExt};

fn agent() -> &'static Agent {
    static A: OnceLock<Agent> = OnceLock::new();
    A.get_or_init(|| {
        let tls = ureq::tls::TlsConfig::builder().provider(ureq::tls::TlsProvider::NativeTls).root_certs(ureq::tls::RootCerts::PlatformVerifier).build();
        Agent::config_builder()
            .tls_config(tls)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(45)))
            .max_idle_connections_per_host(16)
            .user_agent("Mozilla/5.0 TextExtractor/2.0")
            .build()
            .into()
    })
}

#[derive(Debug)]
pub struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}
impl std::error::Error for Cancelled {}

// ---------------------------------------------------------------------------- language models
fn part(url: &str, from: u64, to: u64) -> Result<Response<Body>> {
    let r = agent().get(url).header("Range", format!("bytes={from}-{to}")).call()?;
    if r.status().as_u16() != 206 {
        bail!("the server answered {}", r.status());
    }
    Ok(r)
}

/// Final address (after redirects) and size.
fn resolve(url: &str) -> Result<(String, u64)> {
    let r = part(url, 0, 0)?;
    let size = r.headers().get("content-range").and_then(|v| v.to_str().ok()?.rsplit('/').next()?.parse().ok());
    Ok((r.get_uri().to_string(), size.context("the server did not say how large the file is")?))
}

/// Runs `f` until it works, waiting longer each time.
fn retry<T>(times: u64, cancel: &AtomicBool, f: impl Fn() -> Result<T>) -> Result<T> {
    let mut n = 0;
    loop {
        match f() {
            Ok(v) => return Ok(v),
            Err(e) if n + 1 >= times || cancel.load(Relaxed) => return Err(e),
            Err(_) => {
                n += 1;
                std::thread::sleep(Duration::from_secs((2 * n).min(10)));
            }
        }
    }
}

/// Downloads, checks, converts and installs one language. `progress(done, total)` in bytes.
pub fn download_pack(p: &Pack, cancel: &AtomicBool, progress: &(dyn Fn(u64, u64) + Sync)) -> Result<()> {
    let zip_path = store::models_dir().join(format!("{}.zip.part", p.key));
    let res = fetch_zip(p, &zip_path, cancel, progress).and_then(|_| install(p, &zip_path));
    let _ = std::fs::remove_file(&zip_path);
    res
}

fn fetch_zip(p: &Pack, path: &Path, cancel: &AtomicBool, progress: &(dyn Fn(u64, u64) + Sync)) -> Result<()> {
    let (url, total) = retry(6, cancel, || resolve(&p.url)).context("could not reach the download server")?;
    let url = Mutex::new(url);
    File::create(path)?.set_len(total)?;
    let n = (total / (512 * 1024)).clamp(1, 16);
    let chunk = total / n;
    let done = AtomicU64::new(0);
    let running = AtomicU64::new(n);
    let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|s| {
        for i in 0..n {
            let (url, done, failed, running) = (&url, &done, &failed, &running);
            s.spawn(move || {
                let end = if i == n - 1 { total } else { (i + 1) * chunk };
                let pos = AtomicU64::new(i * chunk);
                let r = retry(9, cancel, || {
                    let from = pos.load(Relaxed);
                    if from >= end {
                        return Ok(());
                    }
                    let u = url.lock().unwrap().clone();
                    let attempt = || -> Result<()> {
                        let mut r = part(&u, from, end - 1)?.into_body().into_reader();
                        let mut f = File::options().write(true).open(path)?;
                        f.seek(SeekFrom::Start(from))?;
                        let mut buf = vec![0; 64 * 1024];
                        while pos.load(Relaxed) < end {
                            if cancel.load(Relaxed) {
                                bail!(Cancelled);
                            }
                            let k = r.read(&mut buf)?.min((end - pos.load(Relaxed)) as usize);
                            if k == 0 {
                                bail!("the connection dropped");
                            }
                            f.write_all(&buf[..k])?;
                            pos.fetch_add(k as u64, Relaxed);
                            done.fetch_add(k as u64, Relaxed);
                        }
                        Ok(())
                    };
                    attempt().inspect_err(|_| {
                        if !cancel.load(Relaxed) {
                            if let Ok((u, _)) = resolve(&p.url) {
                                *url.lock().unwrap() = u; // signed addresses expire
                            }
                        }
                    })
                });
                if let Err(e) = r {
                    *failed.lock().unwrap() = Some(e);
                }
                running.fetch_sub(1, Relaxed);
            });
        }
        while running.load(Relaxed) > 0 {
            std::thread::sleep(Duration::from_millis(200));
            progress(done.load(Relaxed), total);
        }
    });
    if cancel.load(Relaxed) {
        bail!(Cancelled);
    }
    match failed.into_inner().unwrap() {
        Some(e) => Err(e.context("the download failed")),
        None => Ok(()),
    }
}

fn install(p: &Pack, zip_path: &Path) -> Result<()> {
    use md5::{Digest, Md5};
    let mut pth = vec![];
    zip::ZipArchive::new(File::open(zip_path)?)?.by_name(&p.filename).context("the download is incomplete")?.take(1 << 30).read_to_end(&mut pth)?;
    let sum: String = Md5::digest(&pth).iter().map(|b| format!("{b:02x}")).collect();
    if sum != p.md5 {
        bail!("the downloaded file is damaged. Try again");
    }
    for (ending, bytes) in onnx::convert(&pth, p.gen)? {
        let path = store::model_file(&p.key, ending);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(())
}

pub fn delete_pack(key: &str) -> Result<()> {
    langs::pack(key).context("unknown language")?;
    for part in store::parts(key) {
        let f = store::model_file(key, part);
        if f.exists() {
            std::fs::remove_file(f)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------- Google Drive
const HOSTS: [&str; 3] = ["drive.google.com", "docs.google.com", "drive.usercontent.google.com"];
const PRIVATE: &str = "it is private. Ask the owner to share it as “Anyone with the link”, or download it in your browser and drop the file here";
const BLOCKED: &str = "the owner has turned off downloading for this file. Ask the owner to allow downloads or to send you the PDF";
const QUOTA: &str = "too many people have downloaded it recently, so Google is refusing for now. Try again later";
const MISSING: &str = "it was not found. The link may be wrong, or the file was deleted";

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    File,
    Doc,
    Sheet,
    Slides,
    Folder,
    Open, // type not known yet
}
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Link {
    kind: Kind,
    id: String,
    key: String, // resource key, needed by some older links
}

macro_rules! re {
    ($s:expr) => {{
        static R: OnceLock<Regex> = OnceLock::new();
        R.get_or_init(|| Regex::new($s).expect("valid pattern"))
    }};
}

fn unescape(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&#x27;", "'").replace("&#x3D;", "=").replace("&#61;", "=").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ").replace("&amp;", "&")
}

fn unquote(s: &str) -> String {
    let (b, mut out, mut i) = (s.as_bytes(), vec![], 0);
    while i < b.len() {
        let hex = (b[i] == b'%').then(|| s.get(i + 1..i + 3)).flatten().and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(hex.unwrap_or(b[i]));
        i += if hex.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn quote(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn host_of(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |x| x.1);
    rest.split(['/', '?', '#']).next().unwrap_or("").to_lowercase()
}

fn parse(url: &str) -> Option<Link> {
    if !HOSTS.contains(&host_of(url).as_str()) {
        return None;
    }
    let rest = url.split_once("://").map_or(url, |x| x.1);
    let rest = rest.split('#').next().unwrap_or("");
    let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
    let get = |k: &str| query.split('&').find_map(|p| p.split_once('=').filter(|x| x.0 == k)).map(|x| unquote(x.1)).unwrap_or_default();
    let link = |kind, id: &str| Some(Link { kind, id: id.into(), key: get("resourcekey") });
    if let Some(m) = re!(r"/(document|spreadsheets|presentation)/(?:u/\d+/)?d/([A-Za-z0-9_-]{15,})").captures(path) {
        return link(match &m[1] { "document" => Kind::Doc, "spreadsheets" => Kind::Sheet, _ => Kind::Slides }, &m[2]);
    }
    if let Some(m) = re!(r"/folders/([A-Za-z0-9_-]{15,})").captures(path) {
        return link(Kind::Folder, &m[1]);
    }
    if let Some(m) = re!(r"/file/(?:u/\d+/)?d/([A-Za-z0-9_-]{15,})").captures(path) {
        return link(Kind::File, &m[1]);
    }
    let id = get("id");
    if !re!(r"^[A-Za-z0-9_-]{15,}$").is_match(&id) {
        return None;
    }
    link(if path.to_lowercase().ends_with("folderview") { Kind::Folder } else if path.ends_with("/uc") || path.ends_with("/download") { Kind::File } else { Kind::Open }, &id)
}

/// Every Google Drive link in the text, without repeats.
pub fn find_links(text: &str) -> Vec<Link> {
    let mut seen = HashSet::new();
    re!(r#"(?i)(?:https?://)?(?:drive\.usercontent|drive|docs)\.google\.com/[^\s<>"'“”]+"#)
        .find_iter(text)
        .filter_map(|m| parse(m.as_str().trim_end_matches([')', '.', ',', ';', ']'])))
        .filter(|l| seen.insert(l.clone()))
        .collect()
}

/// True if the text is nothing but Drive links, so pasting it clearly means "open these".
pub fn is_only_links(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    !words.is_empty() && words.len() <= 50 && words.iter().all(|w| re!(r"(?i)^(?:https?://)?[a-z.]*google\.com/").is_match(w) && find_links(w).len() == 1)
}

fn get(url: &str) -> Result<Response<Body>> {
    // in English, so that Google's error pages can be recognised
    let mut r = agent().get(url).header("Accept-Language", "en").call().map_err(|_| anyhow!("could not reach Google Drive. Check your internet"))?;
    if !r.status().is_success() {
        let code = r.status().as_u16();
        let page = page_text(&mut r, 200_000);
        bail!("{}", reason(&page, code));
    }
    if r.get_uri().host() == Some("accounts.google.com") {
        bail!(PRIVATE);
    }
    Ok(r)
}

fn page_text(r: &mut Response<Body>, limit: u64) -> String {
    let mut b = vec![];
    let _ = r.body_mut().as_reader().take(limit).read_to_end(&mut b);
    String::from_utf8_lossy(&b).into_owned()
}

fn reason(page: &str, code: u16) -> String {
    let t = unescape(page).to_lowercase();
    let has = |s: &str| t.contains(s);
    if has("permission to download") || has("owners and editors can download") {
        BLOCKED.into()
    } else if has("quota exceeded") || has("too many users") {
        QUOTA.into()
    } else if code == 404 || has("file you have requested does not exist") {
        MISSING.into()
    } else if code == 401 || code == 403 || has("you need access") || has("sign in") {
        PRIVATE.into()
    } else if code != 200 {
        format!("Google Drive did not give the file (error {code})")
    } else {
        "Google Drive did not give the file".into()
    }
}

fn with_key(url: String, l: &Link) -> String {
    if l.key.is_empty() { url } else { format!("{url}&resourcekey={}", quote(&l.key)) }
}

fn file_url(l: &Link) -> String {
    let id = &l.id;
    with_key(match l.kind {
        Kind::Doc => format!("https://docs.google.com/document/d/{id}/export?format=pdf"),
        Kind::Sheet => format!("https://docs.google.com/spreadsheets/d/{id}/export?format=pdf"),
        Kind::Slides => format!("https://docs.google.com/presentation/d/{id}/export/pdf?"),
        _ => format!("https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"),
    }, l)
}

fn is_wanted(name: &str) -> bool {
    Path::new(name).extension().is_some_and(|e| crate::is_supported(&e.to_string_lossy()))
}

fn list_folder(l: &Link, cancel: &AtomicBool, depth: usize, seen: &mut HashSet<String>) -> Result<Vec<Link>> {
    if cancel.load(Relaxed) || !seen.insert(l.id.clone()) {
        return Ok(vec![]);
    }
    let mut r = get(&with_key(format!("https://drive.google.com/embeddedfolderview?id={}", l.id), l))?;
    let page = page_text(&mut r, 20_000_000);
    if !page.contains("flip-") {
        bail!("{}", reason(&page, 200));
    }
    let mut out = vec![];
    for block in page.split("<div class=\"flip-entry\"").skip(1) {
        let Some(x) = re!(r#"<a href="([^"]+)""#).captures(block).and_then(|m| parse(&unescape(&m[1]))) else { continue };
        let name = re!(r#"class="flip-entry-title">([^<]*)"#).captures(block).map(|m| unescape(&m[1])).unwrap_or_default();
        if x.kind == Kind::Folder {
            if depth < 3 {
                out.extend(list_folder(&x, cancel, depth + 1, seen).unwrap_or_default()); // skip subfolders that are not shared
            }
        } else if x.kind != Kind::File || is_wanted(&name) {
            out.push(x);
        }
    }
    Ok(out)
}

fn clean_name(name: &str) -> String {
    let name = re!(r#"[<>:"/\\|?*\x00-\x1f]"#).replace_all(name, "_");
    let name = name.trim_matches([' ', '.']);
    let (stem, ext) = name.rfind('.').filter(|i| *i > 0).map_or((name, ""), |i| name.split_at(i));
    let mut stem: String = stem.chars().take(120).collect::<String>().trim_end_matches([' ', '.']).into();
    if re!(r"(?i)^(con|prn|aux|nul|com\d|lpt\d)$").is_match(&stem) {
        stem.insert(0, '_');
    }
    if stem.is_empty() {
        stem = "Google Drive file".into();
    }
    stem + &ext.chars().take(10).collect::<String>()
}

fn header_name(r: &Response<Body>) -> String {
    let h = r.headers().get("content-disposition").map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned()).unwrap_or_default();
    if let Some(m) = re!(r"(?i)filename\*=UTF-8''([^;]+)").captures(&h) {
        return unquote(m[1].trim());
    }
    re!(r#"(?i)filename="?([^";]+)"#).captures(&h).map(|m| m[1].to_string()).unwrap_or_default()
}

/// Gives the finished download its real name. Never overwrites a different file.
fn keep(tmp: &Path, folder: &Path, name: &str) -> Result<PathBuf> {
    let (stem, ext) = name.rfind('.').map_or((name, ""), |i| name.split_at(i));
    for n in 1.. {
        let dst = folder.join(if n == 1 { name.to_string() } else { format!("{stem} ({n}){ext}") });
        if !dst.exists() {
            std::fs::rename(tmp, &dst)?;
            return Ok(dst);
        }
        let same_size = std::fs::metadata(&dst)?.len() == std::fs::metadata(tmp)?.len();
        if same_size && std::fs::read(&dst)? == std::fs::read(tmp)? {
            std::fs::remove_file(tmp)?; // the same file, downloaded earlier
            return Ok(dst);
        }
    }
    unreachable!()
}

/// Address behind "Download anyway" on Google's "too big to scan for viruses" page.
fn confirm_url(page: &str) -> Option<String> {
    let form = re!(r#"(?s)<form[^>]+action="([^"]+)"(.*?)</form>"#).captures(page)?;
    let u = unescape(&form[1]);
    if !u.starts_with("https://") || !HOSTS.contains(&host_of(&u).as_str()) {
        return None;
    }
    let fields: Vec<String> = re!(r"<input[^>]+>").find_iter(&form[2]).filter_map(|t| {
        let n = re!(r#"name="([^"]*)""#).captures(t.as_str())?;
        let v = re!(r#"value="([^"]*)""#).captures(t.as_str()).map(|v| unescape(&v[1])).unwrap_or_default();
        Some(format!("{}={}", quote(&n[1]), quote(&v)))
    }).collect();
    Some(format!("{}?{}", u.split('?').next()?, fields.join("&")))
}

fn download_file(l: &Link, folder: &Path, cancel: &AtomicBool, progress: &dyn Fn(&str, u64, u64)) -> Result<PathBuf> {
    let is = |r: &Response<Body>, t: &str| r.headers().get("content-type").is_some_and(|v| v.as_bytes().starts_with(t.as_bytes()));
    let mut r = get(&file_url(l))?;
    if is(&r, "text/html") {
        let page = page_text(&mut r, 500_000);
        r = get(&confirm_url(&page).ok_or_else(|| anyhow!(reason(&page, 200)))?)?;
        if is(&r, "text/html") {
            bail!("{}", reason(&page_text(&mut r, 500_000), 200));
        }
    }
    let mut name = clean_name(&header_name(&r));
    if !is_wanted(&name) {
        if !is(&r, "application/pdf") {
            bail!("“{name}” is not a PDF or image");
        }
        name += ".pdf";
    }
    let total = r.headers().get("content-length").and_then(|v| v.to_str().ok()?.parse().ok()).unwrap_or(0u64);
    std::fs::create_dir_all(folder)?;
    let tmp = folder.join(format!(".{}.part", &l.id[..l.id.len().min(40)]));
    let res = (|| {
        let mut f = File::create(&tmp)?;
        let mut body = r.into_body().into_reader();
        let (mut buf, mut done) = (vec![0; 1 << 16], 0u64);
        loop {
            if cancel.load(Relaxed) {
                bail!(Cancelled);
            }
            let k = body.read(&mut buf).map_err(|_| anyhow!("the connection dropped. Try again"))?;
            if k == 0 {
                break;
            }
            f.write_all(&buf[..k])?;
            done += k as u64;
            progress(&name, done, total);
        }
        drop(f);
        if done == 0 || (total > 0 && done != total) {
            bail!("the download was cut off. Try again");
        }
        keep(&tmp, folder, &name)
    })();
    let _ = std::fs::remove_file(&tmp);
    res
}

/// Downloads every link, folders included. Returns the files and the problems.
pub fn fetch_drive(links: Vec<Link>, folder: &Path, cancel: &AtomicBool, progress: &dyn Fn(&str, u64, u64)) -> (Vec<PathBuf>, Vec<String>) {
    let (mut paths, mut problems, mut todo) = (vec![], vec![], vec![]);
    for mut l in links {
        progress("Opening the link…", 0, 0);
        let r = (|| -> Result<()> {
            if l.kind == Kind::Open {
                let real = get(&with_key(format!("https://drive.google.com/open?id={}", l.id), &l))?;
                l = parse(&real.get_uri().to_string()).filter(|x| x.kind != Kind::Open).unwrap_or(Link { kind: Kind::File, ..l.clone() });
            }
            if l.kind == Kind::Folder {
                let inside = list_folder(&l, cancel, 0, &mut HashSet::new())?;
                if inside.is_empty() {
                    bail!("no PDFs or images were found in this folder");
                }
                todo.extend(inside);
            } else {
                todo.push(l.clone());
            }
            Ok(())
        })();
        if let Err(e) = r {
            problems.push(e.to_string());
        }
    }
    let mut seen = HashSet::new();
    todo.retain(|l| seen.insert(l.clone()));
    let n = todo.len();
    for (i, l) in todo.iter().enumerate() {
        if cancel.load(Relaxed) {
            break;
        }
        let head = if n > 1 { format!("{} of {n}: ", i + 1) } else { String::new() };
        match download_file(l, folder, cancel, &|name, d, t| progress(&format!("{head}{name}"), d, t)) {
            Ok(p) if !paths.contains(&p) => paths.push(p),
            Ok(_) => {}
            Err(e) if e.is::<Cancelled>() => break,
            Err(e) => problems.push(format!("{head}{e}")),
        }
    }
    (paths, problems)
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: &str = "1AbCdEfGhIjKlMnOpQrStUv";

    #[test]
    fn recognises_every_kind_of_drive_link() {
        for (url, kind) in [
            (format!("https://drive.google.com/file/d/{ID}/view?usp=sharing"), Kind::File),
            (format!("https://docs.google.com/document/d/{ID}/edit"), Kind::Doc),
            (format!("https://docs.google.com/spreadsheets/u/0/d/{ID}/edit#gid=0"), Kind::Sheet),
            (format!("docs.google.com/presentation/d/{ID}"), Kind::Slides),
            (format!("https://drive.google.com/drive/u/1/folders/{ID}"), Kind::Folder),
            (format!("https://drive.google.com/open?id={ID}"), Kind::Open),
            (format!("https://drive.google.com/uc?export=download&id={ID}"), Kind::File),
        ] {
            let l = find_links(&url);
            assert_eq!(l.len(), 1, "{url}");
            assert_eq!((l[0].kind, l[0].id.as_str()), (kind, ID), "{url}");
            assert!(is_only_links(&url), "{url}");
        }
        assert!(find_links(&format!("https://drive.google.com.evil.example/file/d/{ID}")).is_empty());
        assert!(!is_only_links(&format!("see https://drive.google.com/file/d/{ID}/view")));
        assert_eq!(find_links(&format!("a drive.google.com/file/d/{ID}/view?resourcekey=0-x, b"))[0].key, "0-x");
    }

    #[test]
    fn makes_safe_file_names() {
        assert_eq!(clean_name("a/b:c?.pdf"), "a_b_c_.pdf");
        assert_eq!(clean_name("CON.pdf"), "_CON.pdf");
        assert_eq!(clean_name(""), "Google Drive file");
        assert_eq!(clean_name("..\\..\\x.pdf"), "_.._x.pdf");
    }
}
