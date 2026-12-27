//! Text Extractor: reads the text in images and PDFs on the GPU.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod cv;
mod dnd;
mod images;
mod langs;
mod net;
mod ocr;
mod onnx;
mod pdf;
mod pth;
mod store;

use anyhow::Context;
use backend::Backend;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::sync::Arc;
use tao::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use tao::event::{Event, StartCause, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::platform::windows::{IconExtWindows, WindowExtWindows};
use tao::window::{Icon, Theme, WindowBuilder};
use wry::http::Response;
use wry::{WebContext, WebViewBuilder, WebViewBuilderExtWindows};

const ORIGIN: &str = "http://app.localhost";

pub enum Msg {
    /// An event for the page.
    Js(Value),
    Theme(String),
    /// Bring the window to the front.
    Raise,
}

/// Can a file with this ending (no dot) be opened?
pub fn is_supported(ext: &str) -> bool {
    let e = ext.to_ascii_lowercase();
    e == "pdf" || images::EXTS.contains(&e.as_str())
}

fn fatal(text: &str) {
    rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title("Text Extractor").set_description(text).show();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--json") {
        std::process::exit(match command_line(&args[1..]) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e:#}");
                1
            }
        });
    }
    if let Err(e) = run(args) {
        fatal(&format!("Text Extractor could not start:\n\n{e:#}"));
        std::process::exit(1);
    }
}

/// `TextExtractor.exe --json file…`: prints what it reads, without opening the window.
fn command_line(files: &[String]) -> anyhow::Result<()> {
    let mut eng = ocr::Engine::new()?;
    eprintln!("{}", eng.device);
    let o = ocr::Options { script: "AUTO".into(), ..Default::default() };
    let mut out = serde_json::Map::new();
    for f in files {
        // file.pdf#3 is the third page
        let (path, page) = f.rsplit_once('#').and_then(|(p, n)| Some((p, n.parse::<usize>().ok()?.checked_sub(1)?))).map_or((f.as_str(), None), |(p, n)| (p, Some(n)));
        let r = if path.to_lowercase().ends_with(".pdf") {
            let i = page.unwrap_or(0);
            pdf::render(path, i, None)
                .and_then(|img| pdf::read_page(path, i, None, &img, false, false, &mut |im, p| eng.run(im, &ocr::Options { paragraph: p, ..o.clone() }, &|_| {})))
        } else {
            std::fs::read(path).map_err(Into::into).and_then(|b| images::decode(&b)).and_then(|im| eng.run(&im, &o, &|_| {}))
        };
        out.insert(f.clone(), serde_json::to_value(r.with_context(|| f.clone())?)?);
    }
    use std::io::Write;
    std::io::stdout().write_all(&serde_json::to_vec(&out)?)?;
    Ok(())
}

fn run(args: Vec<String>) -> anyhow::Result<()> {
    unsafe {
        let _ = windows::Win32::UI::Shell::SetCurrentProcessExplicitAppUserModelID(windows::core::w!("TextExtractor.GPU.OCR"));
    }
    let event_loop = EventLoopBuilder::<Msg>::with_user_event().build();
    let proxy = event_loop.create_proxy();
    let backend = Arc::new(Backend::new(Box::new(move |m| {
        let _ = proxy.send_event(m);
    })));

    let theme_of = |mode: &str| match mode {
        "light" => Some(Theme::Light),
        "dark" => Some(Theme::Dark),
        _ => None,
    };
    let mut wb = WindowBuilder::new()
        .with_title("Text Extractor — GPU OCR")
        .with_min_inner_size(LogicalSize::new(900.0, 560.0))
        .with_window_icon(Icon::from_resource(1, None).ok())
        .with_theme(theme_of(backend.setting("theme").as_str().unwrap_or("system")))
        .with_visible(false);
    let g = backend.setting("window");
    let num = |k: &str| g[k].as_f64();
    let screen = event_loop.primary_monitor();
    if let (Some(w), Some(h)) = (num("w"), num("h")) {
        wb = wb.with_inner_size(PhysicalSize::new(w, h));
        let (x, y) = (num("x").unwrap_or(60.0), num("y").unwrap_or(60.0));
        // only where a screen still is
        let visible = event_loop.available_monitors().any(|m| {
            let (p, s) = (m.position(), m.size());
            x + 80.0 > p.x as f64 && x + 80.0 < p.x as f64 + s.width as f64 && y + 10.0 > p.y as f64 && y + 40.0 < p.y as f64 + s.height as f64
        });
        if visible {
            wb = wb.with_position(PhysicalPosition::new(x, y));
        }
        wb = wb.with_maximized(g["max"].as_bool().unwrap_or(false));
    } else if let Some(m) = screen {
        let (s, k) = (m.size(), m.scale_factor());
        let (w, h) = ((1440.0 * k).min(s.width as f64 * 0.9), (880.0 * k).min(s.height as f64 * 0.88));
        wb = wb.with_inner_size(PhysicalSize::new(w, h)).with_position(PhysicalPosition::new(m.position().x as f64 + (s.width as f64 - w) / 2.0, m.position().y as f64 + (s.height as f64 - h) / 2.5));
    }
    let window = wb.build(&event_loop)?;
    backend.set_window(window.hwnd());

    let (b1, b2) = (backend.clone(), backend.clone());
    let dark = window.theme() == Theme::Dark;
    let mut ctx = WebContext::new(Some(store::data_dir().join("WebView2")));
    let webview = WebViewBuilder::new_with_web_context(&mut ctx)
        .with_background_color(if dark { (15, 17, 21, 255) } else { (238, 240, 244, 255) })
        .with_asynchronous_custom_protocol("app".into(), move |_, req, reply| {
            let path = req.uri().path().to_string();
            let b = b1.clone();
            std::thread::spawn(move || {
                let (kind, body): (&str, Cow<'static, [u8]>) = match path.as_str() {
                    "/" => ("text/html; charset=utf-8", include_bytes!("../ui/index.html").into()),
                    "/app.js" => ("text/javascript; charset=utf-8", include_bytes!("../ui/app.js").into()),
                    "/style.css" => ("text/css; charset=utf-8", include_bytes!("../ui/style.css").into()),
                    "/icon.png" => ("image/png", include_bytes!("../icon.png").into()),
                    p => match b.picture(p) {
                        Ok((kind, body)) => (kind, body.into()),
                        Err(e) => {
                            let r = Response::builder().status(404).header("Content-Type", "text/plain; charset=utf-8");
                            reply.respond(r.body(format!("{e:#}").into_bytes()).expect("valid response"));
                            return;
                        }
                    },
                };
                let r = Response::builder()
                    .header("Content-Type", kind)
                    .header("Cache-Control", "no-store")
                    .header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'");
                reply.respond(r.body(body).expect("valid response"));
            });
        })
        .with_ipc_handler(move |req| {
            if req.uri().host() == Some("app.localhost") {
                if let Ok(v) = serde_json::from_str::<Value>(req.body()) {
                    b2.clone().command(v);
                }
            }
        })
        .with_navigation_handler(|url| url.starts_with(ORIGIN))
        .with_hotkeys_zoom(false)
        .with_browser_accelerator_keys(false)
        .with_devtools(cfg!(debug_assertions))
        .with_url(ORIGIN)
        .build(&window)
        .map_err(|e| anyhow::anyhow!("the window could not be created ({e}). Microsoft Edge WebView2 may be missing."))?;

    let b3 = backend.clone();
    dnd::register(window.hwnd(), move |d| match d {
        dnd::Drag::Enter(n) => b3.js(json!({"t": "drag", "n": n})),
        dnd::Drag::Leave => b3.js(json!({"t": "drag", "n": 0})),
        dnd::Drag::Files(f) => b3.clone().add_paths(f, None),
        dnd::Drag::Text(t) => b3.clone().add_drive(&t),
        dnd::Drag::Picture(p) => b3.add_picture(p, "Dropped image"),
    });
    window.set_visible(true);
    let _ = webview.focus();
    backend.start(args);

    event_loop.run(move |event, _, flow| {
        *flow = ControlFlow::Wait;
        match event {
            Event::NewEvents(StartCause::Init) => {}
            Event::UserEvent(Msg::Js(v)) => {
                let _ = webview.evaluate_script(&format!("ev({v})"));
            }
            Event::UserEvent(Msg::Theme(mode)) => window.set_theme(theme_of(&mode)),
            Event::UserEvent(Msg::Raise) => {
                window.set_minimized(false);
                window.set_focus();
            }
            Event::WindowEvent { event: WindowEvent::Focused(true), .. } => {
                let _ = webview.focus();
            }
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => {
                let max = window.is_maximized();
                if !window.is_minimized() {
                    let mut g = backend.setting("window");
                    if !g.is_object() {
                        g = json!({});
                    }
                    g["max"] = max.into();
                    if let (false, Ok(p)) = (max, window.outer_position()) {
                        let s = window.inner_size();
                        (g["x"], g["y"], g["w"], g["h"]) = (p.x.into(), p.y.into(), s.width.into(), s.height.into());
                    }
                    if g["w"].is_number() {
                        backend.set_setting("window", g);
                    }
                }
                window.set_visible(false);
                backend.stop();
                *flow = ControlFlow::Exit;
            }
            _ => {}
        }
    })
}
