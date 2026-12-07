//! The GPUI front-end.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpui::{
    div, img, prelude::*, px, rgb, Context, IntoElement, ObjectFit, Render, RenderImage,
    SharedString, Window,
};

use crate::engine::{Cmd, Engine, InputKind, Mode, Preset, Settings, Shared};
use crate::picker;

const BG: u32 = 0x0e0e12;
const PANEL: u32 = 0x16161c;
const CARD: u32 = 0x1d1d25;
const BORDER: u32 = 0x2c2c36;
const TEXT: u32 = 0xe6e6ec;
const MUTED: u32 = 0x8b8b98;
const ACCENT: u32 = 0x4f8cff;

pub struct Studio {
    settings: Settings,
    engine: Option<Engine>,
    shared: Option<Arc<Mutex<Shared>>>,
    preview: Option<Arc<RenderImage>>,
    still: Option<Arc<RenderImage>>,
    checker: Option<Arc<RenderImage>>,
    checker_key: (usize, usize),
    seen_preview: u64,
    seen_still: u64,
    seen_state: u64,
    notice: Option<String>,
    background: [u8; 3],
}

impl Studio {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let settings = Settings::from_env();
        let mut this = Self {
            settings,
            engine: None,
            shared: None,
            preview: None,
            still: None,
            checker: None,
            checker_key: (0, 0),
            seen_preview: 0,
            seen_still: 0,
            seen_state: 0,
            notice: None,
            background: [0, 0, 0],
        };
        this.start_polling(cx);
        if std::env::var("BIREFNET_AUTOSTART").as_deref() == Ok("1") {
            this.start_engine(cx);
        }
        this
    }

    fn start_polling(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let mut delay = Duration::from_millis(100);
            loop {
                cx.background_executor().timer(delay).await;
                match this.update(cx, |this, cx| {
                    this.tick(cx);
                    this.engine.is_some()
                }) {
                    Ok(true) => delay = Duration::from_millis(16),
                    Ok(false) => delay = Duration::from_millis(100),
                    Err(_) => break,
                }
            }
        })
        .detach();
    }

    fn tick(&mut self, cx: &mut Context<Self>) {
        let Some(shared) = self.shared.clone() else {
            return;
        };
        let (preview, pseq, still, sseq, state_seq, replay) = {
            let mut s = shared.lock().unwrap();
            // Zero heap allocations while idle: only compare monotonic sequence counters.
            let still = if s.still_seq > self.seen_still {
                s.still.clone()
            } else {
                None
            };
            (
                s.preview.take(),
                s.preview_seq,
                still,
                s.still_seq,
                s.state_seq,
                s.replay,
            )
        };

        let mut dirty = false;
        if let Some(p) = preview {
            if pseq > self.seen_preview {
                self.seen_preview = pseq;
                if !replay && self.checker_key != (p.w, p.h) {
                    self.checker = Some(checker_image(p.w, p.h));
                    self.checker_key = (p.w, p.h);
                }
                self.preview = Some(render_image(p));
                dirty = true;
            }
        }
        if sseq > self.seen_still {
            self.seen_still = sseq;
            if let Some(st) = &still {
                if self.checker_key != (st.w, st.h) {
                    self.checker = Some(checker_image(st.w, st.h));
                    self.checker_key = (st.w, st.h);
                }
            }
            self.still = still.map(render_image);
            dirty = true;
        }
        if state_seq != self.seen_state {
            self.seen_state = state_seq;
            dirty = true;
        }
        if dirty {
            cx.notify();
        }
    }

    fn start_engine(&mut self, cx: &mut Context<Self>) {
        self.notice = None;
        if let Err(e) = self.settings.validate() {
            self.notice = Some(e);
            cx.notify();
            return;
        }
        if self.engine.is_some() {
            return;
        }
        let engine = Engine::start(self.settings.clone());
        self.shared = Some(engine.shared());
        self.engine = Some(engine);
        self.preview = None;
        self.still = None;
        self.checker = None;
        self.checker_key = (0, 0);
        self.seen_preview = 0;
        self.seen_still = 0;
        self.seen_state = 0;
        cx.notify();
    }

    fn stop_engine(&mut self, cx: &mut Context<Self>) {
        self.engine = None;
        self.shared = None;
        self.preview = None;
        self.still = None;
        self.seen_state = 0;
        cx.notify();
    }

    fn choose_model(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async { picker::choose_folder("选择 BiRefNet 模型目录") })
                .await;
            if let Some(path) = picked {
                let _ = this.update(cx, |this, cx| {
                    this.settings.model_dir = path;
                    this.notice = None;
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn choose_media(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async { picker::choose_media_file() })
                .await;
            if let Some(path) = picked {
                let _ = this.update(cx, |this, cx| {
                    this.settings.input = InputKind::File;
                    this.settings.file = Some(path);
                    this.notice = None;
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn save_still(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = &self.engine else {
            return;
        };
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async { picker::choose_save_file("保存抠图 PNG", "cutout.png") })
                .await;
            let Some(mut path) = picked else { return };
            if path.extension().is_none() {
                path.set_extension("png");
            }
            let _ = this.update(cx, |this, _cx| {
                if let Some(engine) = &this.engine {
                    engine.send(Cmd::SaveStill { path });
                }
            });
        })
        .detach();
        let _ = engine;
    }

    fn save_video(&mut self, cx: &mut Context<Self>, hq: bool) {
        if self.engine.is_none() {
            return;
        }
        cx.spawn(async move |this, cx| {
            let default = if hq { "cutout_hq.mov" } else { "cutout.mov" };
            let picked = cx
                .background_executor()
                .spawn(async move { picker::choose_save_file("保存视频", default) })
                .await;
            let Some(mut path) = picked else { return };
            if !matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("mov" | "MOV")
            ) {
                path.set_extension("mov");
            }
            let _ = this.update(cx, |this, _cx| {
                let background = this.background;
                if let Some(engine) = &this.engine {
                    engine.send(Cmd::SaveVideo {
                        path,
                        hq,
                        background,
                    });
                }
            });
        })
        .detach();
    }

    fn reprocess_source(&mut self, cx: &mut Context<Self>) {
        if let Some(engine) = &self.engine {
            engine.send(Cmd::Reprocess);
        }
        cx.notify();
    }

    fn reprocess_video(&mut self, cx: &mut Context<Self>) {
        let Some(shared) = self.shared.clone() else {
            return;
        };
        let Some(src) = shared.lock().unwrap().can_reprocess.clone() else {
            return;
        };
        let path = src.with_file_name(format!(
            "{}_hq.mov",
            src.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("cutout")
        ));
        if let Some(engine) = &self.engine {
            engine.send(Cmd::SaveVideo {
                path,
                hq: true,
                background: self.background,
            });
        }
        cx.notify();
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        // Engine's Drop joins the worker thread.
        self.engine.take();
    }
}

impl Render for Studio {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        #[allow(clippy::type_complexity)]
        let (status, error, busy, recording, rec_count, rec_ms, progress, last_saved, has_reprocess, ready, fps, infer_ms, fw, fh, replay, replay_frames) = {
            match &self.shared {
                Some(shared) => {
                    let s = shared.lock().unwrap();
                    (
                        s.status.clone(),
                        s.error.clone(),
                        s.busy,
                        s.recording,
                        s.rec_count,
                        s.rec_ms,
                        s.progress,
                        s.last_saved.clone(),
                        s.can_reprocess.is_some(),
                        s.ready,
                        s.fps,
                        s.infer_ms,
                        s.frame_w,
                        s.frame_h,
                        s.replay,
                        s.replay_frames,
                    )
                }
                None => (
                    String::new(),
                    None,
                    false,
                    false,
                    0,
                    0,
                    None,
                    None,
                    false,
                    false,
                    0.0,
                    0.0,
                    0,
                    0,
                    false,
                    0,
                ),
            }
        };

        let running = self.engine.is_some();
        let photo = self.settings.mode == Mode::Photo;

        // ---- sidebar -------------------------------------------------
        let mode_label = if photo { "拍照" } else { "视频" };
        let sidebar = div()
            .w(px(330.))
            .h_full()
            .flex()
            .flex_col()
            .gap_4()
            .p_5()
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT))
                            .child("BiRefNet Studio"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child("MLX 实时人像抠图"),
                    ),
            )
            .child(self.section_model(cx))
            .child(self.section_mode(cx, running))
            .child(self.section_source(cx, running))
            .child(self.section_quality(cx, running))
            .child(self.section_size(cx, running))
            .child(self.section_frame_size(cx, running))
            .child(div().flex_1())
            .child(if running {
                action("stop", "停止", true, false, cx.listener(|this, _, _, cx| {
                    this.stop_engine(cx);
                }))
                .into_any_element()
            } else {
                action("start", "开始", !self.settings.model_dir.as_os_str().is_empty(), true, cx.listener(|this, _, _, cx| {
                    this.start_engine(cx);
                }))
                .into_any_element()
            });

        // ---- main area ----------------------------------------------
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .px_5()
            .py_3()
            .border_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(TEXT))
                            .child(format!("{mode_label}模式")),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child(if fw > 0 {
                                if replay {
                                    format!("{fw}×{fh}  ·  回放中  ·  {fps:.1} fps")
                                } else if fps > 0.0 {
                                    format!("{fw}×{fh}  ·  {fps:.1} fps  ·  推理 {infer_ms:.0} ms")
                                } else {
                                    format!("{fw}×{fh}  ·  单图就绪  ·  推理 {infer_ms:.0} ms")
                                }
                            } else {
                                "等待画面…".to_string()
                            }),
                    )
                    .when(replay, |d| {
                        d.child(
                            div()
                                .px_2()
                                .py_0p5()
                                .rounded_sm()
                                .bg(rgb(0x263f66))
                                .text_xs()
                                .text_color(rgb(0xcfe0ff))
                                .child(format!("回放 {replay_frames} 帧")),
                        )
                    }),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(if recording { rgb(0xff6b6b) } else { rgb(MUTED) })
                    .child(if recording {
                        format!("● 录制中 {rec_count} 帧  {:.1}s", rec_ms as f64 / 1000.0)
                    } else {
                        status.clone()
                    }),
            );

        // Photo mode keeps showing the live matte until the shutter is pressed.
        let shown = if photo {
            self.still.clone().or_else(|| self.preview.clone())
        } else {
            self.preview.clone()
        };
        let checker = if replay && !photo {
            None
        } else {
            self.checker.clone()
        };
        let preview_area = div()
            .flex_1()
            .relative()
            .overflow_hidden()
            .bg(rgb(0x0b0b0f))
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .when(shown.is_none(), |d| {
                        d.child(
                            div()
                                .text_sm()
                                .text_color(rgb(MUTED))
                                .child(if running { "等待第一帧…" } else { "选择模型后点击「开始」" }),
                        )
                    })
                    .when_some(checker, |d, chk| {
                        d.child(img(chk).absolute().inset_0().size_full().object_fit(ObjectFit::Contain))
                    })
                    .when_some(shown, |d, frame| {
                        d.child(img(frame).absolute().inset_0().size_full().object_fit(ObjectFit::Contain))
                    }),
            );

        let mut controls = div().flex().items_center().gap_3().px_5().py_3();
        if photo {
            controls = controls
                .child(action(
                    "capture",
                    "拍照",
                    ready,
                    true,
                    cx.listener(|this, _, _, cx| {
                        this.still = None;
                        if let Some(engine) = &this.engine {
                            engine.send(Cmd::Capture);
                        }
                        cx.notify();
                    }),
                ))
                .child(action(
                    "save-still",
                    "保存 PNG",
                    ready && self.still.is_some() && !busy,
                    false,
                    cx.listener(|this, _, _, cx| this.save_still(cx)),
                ))
                .child(action(
                    "retake",
                    "返回预览",
                    !busy,
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.still = None;
                        if let Some(engine) = &this.engine {
                            engine.send(Cmd::ClearStill);
                        }
                        cx.notify();
                    }),
                ));
            if let Some(p) = &last_saved {
                controls = controls.child(
                    div()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(format!("已保存 {}", p.display())),
                );
            }
        } else {
            controls = controls
                .child(action(
                    "record",
                    if recording { "停止录制" } else { "开始录制" },
                    ready && !busy && !replay,
                    !recording,
                    cx.listener(|this, _, _, cx| {
                        let Some(shared) = &this.shared else { return };
                        let rec = shared.lock().unwrap().recording;
                        if let Some(engine) = &this.engine {
                            engine.send(if rec {
                                Cmd::StopRecording
                            } else {
                                Cmd::StartRecording
                            });
                        }
                        cx.notify();
                    }),
                ))
                .child(action(
                    "save-video",
                    "保存视频",
                    rec_count > 0 && !busy && !recording,
                    false,
                    cx.listener(|this, _, _, cx| this.save_video(cx, false)),
                ))
                .child(action(
                    "save-video-hq",
                    "高精度保存",
                    rec_count > 0 && !busy && !recording,
                    false,
                    cx.listener(|this, _, _, cx| this.save_video(cx, true)),
                ))
                .child(action(
                    "reprocess",
                    "用高精度重处理",
                    has_reprocess && !busy && !recording,
                    false,
                    cx.listener(|this, _, _, cx| this.reprocess_video(cx)),
                ))
                .when(self.settings.input == InputKind::File, |d| {
                    d.child(action(
                        "reprocess-source",
                        "重新处理视频",
                        replay && !busy && !recording,
                        false,
                        cx.listener(|this, _, _, cx| this.reprocess_source(cx)),
                    ))
                })
                .child(div().flex_1())
                .child(background_picker(
                    self.background,
                    cx.listener(|this, bg, _, cx| {
                        this.background = *bg;
                        cx.notify();
                    }),
                ));

            if let Some((done, total)) = progress {
                controls = controls.child(
                    div()
                        .text_xs()
                        .text_color(rgb(MUTED))
                        .child(format!("处理中 {done}/{total}")),
                );
            }
        }

        let notice = self.notice.clone().or(error);
        let footer = div().px_5().pb_2().child(
            div()
                .text_xs()
                .text_color(if notice.is_some() { rgb(0xff7b72) } else { rgb(MUTED) })
                .child(notice.unwrap_or_default()),
        );

        div()
            .flex()
            .flex_row()
            .size_full()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .child(sidebar)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .h_full()
                    .child(header)
                    .child(preview_area)
                    .child(controls)
                    .child(footer),
            )
    }
}

impl Studio {
    fn section_model(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let path = if self.settings.model_dir.as_os_str().is_empty() {
            "未选择模型目录".to_string()
        } else {
            self.settings.model_dir.display().to_string()
        };
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(label("模型"))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .truncate()
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(CARD))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child(path),
                    )
                    .child(action(
                        "pick-model",
                        "选择…",
                        self.engine.is_none(),
                        false,
                        cx.listener(|this, _, _, cx| this.choose_model(cx)),
                    )),
            )
    }

    fn section_mode(&mut self, cx: &mut Context<Self>, running: bool) -> impl IntoElement {
        let mut row = div().flex().gap_2();
        for (mode, label_text) in [(Mode::Photo, "拍照"), (Mode::Video, "视频")] {
            row = row.child(pill(
                if mode == Mode::Photo { "mode-photo" } else { "mode-video" },
                label_text,
                self.settings.mode == mode,
                !running,
                cx.listener(move |this, _, _, cx| {
                    this.settings.mode = mode;
                    if mode == Mode::Photo {
                        this.settings.size = 1024;
                    }
                    cx.notify();
                }),
            ));
        }
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(label("模式"))
            .child(row)
    }

    fn section_source(&mut self, cx: &mut Context<Self>, running: bool) -> impl IntoElement {
        let mut row = div().flex().gap_2();
        for (kind, label_text) in [(InputKind::Camera, "摄像头"), (InputKind::File, "文件")] {
            row = row.child(pill(
                if kind == InputKind::Camera { "src-camera" } else { "src-file" },
                label_text,
                self.settings.input == kind,
                !running,
                cx.listener(move |this, _, _, cx| {
                    this.settings.input = kind;
                    cx.notify();
                }),
            ));
        }
        let file = self
            .settings
            .file
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "未选择文件".to_string());
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(label("画面来源"))
            .child(row)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .when(self.settings.input == InputKind::File, |d| {
                        d.child(
                            div()
                                .flex_1()
                                .truncate()
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgb(CARD))
                                .text_xs()
                                .text_color(rgb(MUTED))
                                .child(file),
                        )
                        .child(action(
                            "pick-media",
                            "文件…",
                            !running,
                            false,
                            cx.listener(|this, _, _, cx| this.choose_media(cx)),
                        ))
                    }),
            )
    }

    fn section_quality(&mut self, cx: &mut Context<Self>, running: bool) -> impl IntoElement {
        let mut row = div().flex().flex_wrap().gap_2();
        for p in [Preset::Standard, Preset::Fast, Preset::Balanced, Preset::Turbo] {
            row = row.child(pill(
                match p {
                    Preset::Standard => "q-standard",
                    Preset::Fast => "q-fast",
                    Preset::Balanced => "q-balanced",
                    Preset::Turbo => "q-turbo",
                },
                p.label(),
                self.settings.preset == p,
                !running,
                cx.listener(move |this, _, _, cx| {
                    this.settings.preset = p;
                    cx.notify();
                }),
            ));
        }
        row = row.child(pill(
            "q-q8",
            "低显存 Q8",
            self.settings.q8,
            !running,
            cx.listener(|this, _, _, cx| {
                this.settings.q8 = !this.settings.q8;
                cx.notify();
            }),
        ));
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(label("画质预设"))
            .child(row)
    }

    fn section_frame_size(&mut self, cx: &mut Context<Self>, running: bool) -> impl IntoElement {
        let mut row = div().flex().gap_2();
        for (value, text, id) in [
            (0usize, "原始", "frame-original"),
            (1920, "1920", "frame-1920"),
            (1280, "1280", "frame-1280"),
        ] {
            row = row.child(pill(
                id,
                text,
                self.settings.max_size == value,
                !running,
                cx.listener(move |this, _, _, cx| {
                    this.settings.max_size = value;
                    cx.notify();
                }),
            ));
        }
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(label("画面长边"))
            .child(row)
    }

    fn section_size(&mut self, cx: &mut Context<Self>, running: bool) -> impl IntoElement {
        let mut row = div().flex().gap_2();
        for size in [512usize, 768, 1024] {
            row = row.child(pill(
                match size {
                    512 => "size-512",
                    768 => "size-768",
                    _ => "size-1024",
                },
                format!("{size}²"),
                self.settings.size == size,
                !running,
                cx.listener(move |this, _, _, cx| {
                    this.settings.size = size;
                    cx.notify();
                }),
            ));
        }
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(label("推理分辨率"))
            .child(row)
    }
}

fn label(text: &str) -> impl IntoElement {
    div()
        .text_xs()
        .text_color(rgb(MUTED))
        .child(text.to_string())
}

fn pill(
    id: &'static str,
    text: impl Into<SharedString>,
    selected: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px_3()
        .py_1()
        .rounded_md()
        .text_sm()
        .when(selected, |d| {
            d.bg(rgb(0x263f66))
                .text_color(rgb(0xffffff))
                .border_1()
                .border_color(rgb(ACCENT))
        })
        .when(!selected, |d| {
            d.bg(rgb(CARD))
                .text_color(rgb(0xb8b8c4))
                .border_1()
                .border_color(rgb(BORDER))
                .hover(|s| s.bg(rgb(0x26262f)))
        })
        .when(!enabled, |d| d.opacity(0.45))
        .when(enabled, |d| d.on_click(on_click))
        .child(text.into().to_string())
}

fn action(
    id: &'static str,
    text: impl Into<SharedString>,
    enabled: bool,
    primary: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px_4()
        .py_2()
        .rounded_md()
        .text_sm()
        .when(primary, |d| d.bg(rgb(0x2b6cf0)).text_color(rgb(0xffffff)))
        .when(!primary, |d| {
            d.bg(rgb(CARD))
                .text_color(rgb(0xd6d6de))
                .border_1()
                .border_color(rgb(BORDER))
                .hover(|s| s.bg(rgb(0x26262f)))
        })
        .when(!enabled, |d| d.opacity(0.4))
        .when(enabled, |d| d.on_click(on_click))
        .child(text.into().to_string())
}

fn background_picker(
    current: [u8; 3],
    on_pick: impl Fn(&[u8; 3], &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let on_pick = std::rc::Rc::new(on_pick);
    let mut row = div().flex().items_center().gap_1().child(label("视频背景"));
    for (name, color) in [
        ("color-black", [0u8, 0, 0]),
        ("color-white", [255u8, 255, 255]),
        ("color-green", [0u8, 177, 64]),
    ] {
        let on_pick = on_pick.clone();
        row = row.child(
            div()
                .id(name)
                .size_5()
                .rounded_sm()
                .bg(gpui::Rgba {
                    r: color[0] as f32 / 255.0,
                    g: color[1] as f32 / 255.0,
                    b: color[2] as f32 / 255.0,
                    a: 1.0,
                })
                .when(current == color, |d| d.border_2().border_color(rgb(ACCENT)))
                .when(current != color, |d| d.border_1().border_color(rgb(BORDER)))
                .on_click(move |_, window, cx| on_pick(&color, window, cx)),
        );
    }
    row
}

fn render_image(p: Arc<crate::engine::Preview>) -> Arc<RenderImage> {
    let (w, h) = (p.w, p.h);
    let raw = match Arc::try_unwrap(p) {
        Ok(owned) => owned.bgra,
        Err(shared) => shared.bgra.clone(),
    };
    let buf = image::RgbaImage::from_raw(w as u32, h as u32, raw).expect("preview buffer size");
    Arc::new(RenderImage::new(smallvec::smallvec![image::Frame::new(buf)]))
}

fn checker_image(w: usize, h: usize) -> Arc<RenderImage> {
    let cell = 24usize;
    let mut raw = vec![0u8; w * h * 4];
    for y in 0..h {
        let row = &mut raw[y * w * 4..(y + 1) * w * 4];
        let by = y / cell;
        for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let on = ((x / cell) + by).is_multiple_of(2);
            let v = if on { 0x2a } else { 0x1e };
            // BGRA byte order for GPUI: B = v + 6, G = v, R = v, A = 255
            *px = [v + 6, v, v, 255];
        }
    }
    let buf = image::RgbaImage::from_raw(w as u32, h as u32, raw).expect("checker buffer size");
    Arc::new(RenderImage::new(smallvec::smallvec![image::Frame::new(buf)]))
}
