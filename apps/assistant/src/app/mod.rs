//! The app: one window of egui, on winit, drawn by wgpu. The same code
//! runs on Android, iOS, macOS, Linux and Windows; each gives it a
//! [`Platform`].

mod audio;

use crate::worker::{State, Worker};
use egui::{Button, CentralPanel, Key, Panel, RichText, ScrollArea, TextEdit, ViewportId, vec2};
use egui_wgpu::{RendererOptions, WgpuConfiguration, winit::Painter};
use std::{
    num::NonZeroU32,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
    window::{Window, WindowId},
};

/// What the platform gives the app.
pub struct Platform {
    /// The directory of the models.
    pub models: PathBuf,
    /// Whether the app may record, asking for it if not.
    pub microphone: Box<dyn Fn() -> bool>,
    /// Shows or hides the on-screen keyboard, where it does not follow text
    /// fields by itself.
    pub keyboard: Box<dyn Fn(bool)>,
    /// Points that the system's bars and keyboard take, at the top and the
    /// bottom, given the pixels of a point.
    pub insets: Box<dyn Fn(f32) -> (f32, f32)>,
    /// A WAV file to ask once the models are ready, for tests.
    pub question: Option<PathBuf>,
}

impl Platform {
    /// A computer's: models in `models`, a microphone allowed by the
    /// system, a keyboard.
    pub fn desktop(models: PathBuf) -> Self {
        Self {
            models,
            microphone: Box::new(|| true),
            keyboard: Box::new(|_| {}),
            insets: Box::new(|_| (0.0, 0.0)),
            question: None,
        }
    }
}

/// Runs the app until its window closes.
pub fn run(event_loop: EventLoop<()>, platform: Platform) {
    let mut app = App {
        proxy: event_loop.create_proxy(),
        platform,
        egui: egui::Context::default(),
        painter: None,
        window: None,
        input: None,
        worker: None,
        recording: None,
        pressing: false,
        typed: String::new(),
        notice: None,
        keyboard: false,
        repaint_at: None,
    };
    app.egui.all_styles_mut(|style| {
        use egui::{FontId, TextStyle};
        style.text_styles = [
            (TextStyle::Small, FontId::proportional(13.0)),
            (TextStyle::Body, FontId::proportional(18.0)),
            (TextStyle::Button, FontId::proportional(18.0)),
            (TextStyle::Heading, FontId::proportional(22.0)),
            (TextStyle::Monospace, FontId::monospace(16.0)),
        ]
        .into();
        style.spacing.item_spacing = vec2(8.0, 10.0);
    });
    if let Err(e) = event_loop.run_app(&mut app) {
        log::error!("The event loop failed: {e}");
    }
}

struct App {
    platform: Platform,
    proxy: EventLoopProxy<()>,
    egui: egui::Context,
    painter: Option<Painter>,
    window: Option<Arc<Window>>,
    input: Option<egui_winit::State>,
    worker: Option<Worker>,
    recording: Option<audio::Recording>,
    /// Whether the button to talk is held.
    pressing: bool,
    typed: String,
    /// What went wrong with the microphone.
    notice: Option<String>,
    /// Whether the on-screen keyboard shows.
    keyboard: bool,
    repaint_at: Option<Instant>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = match &self.window {
            Some(window) => window.clone(),
            None => {
                let attributes = Window::default_attributes()
                    .with_title("NPU Assistant")
                    .with_inner_size(winit::dpi::LogicalSize::new(440.0, 760.0));
                match event_loop.create_window(attributes) {
                    Ok(window) => Arc::new(window),
                    Err(e) => {
                        log::error!("No window: {e}");
                        event_loop.exit();
                        return;
                    }
                }
            }
        };
        let egui = self.egui.clone();
        let painter = self.painter.get_or_insert_with(|| {
            pollster::block_on(Painter::new(
                egui,
                WgpuConfiguration::default(),
                false,
                RendererOptions::default(),
            ))
        });
        // Surfaces exist between resuming and suspending, on Android.
        if let Err(e) =
            pollster::block_on(painter.set_window(ViewportId::ROOT, Some(window.clone())))
        {
            log::error!("No surface to draw on: {e}");
            event_loop.exit();
            return;
        }
        if self.input.is_none() {
            self.input = Some(egui_winit::State::new(
                self.egui.clone(),
                ViewportId::ROOT,
                &window,
                Some(window.scale_factor() as f32),
                None,
                painter.max_texture_side(),
            ));
        }
        if self.worker.is_none() {
            let proxy = self.proxy.clone();
            let models = self.platform.models.clone();
            self.worker = Some(Worker::start(models, move || {
                let _ = proxy.send_event(());
            }));
        }
        window.request_redraw();
        self.window = Some(window);
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(painter) = &mut self.painter {
            let _ = pollster::block_on(painter.set_window(ViewportId::ROOT, None));
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, (): ()) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let (Some(window), Some(input)) = (self.window.clone(), self.input.as_mut()) else {
            return;
        };
        if input.on_window_event(&window, &event).repaint {
            window.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let (Some(painter), Some(width), Some(height)) = (
                    &mut self.painter,
                    NonZeroU32::new(size.width),
                    NonZeroU32::new(size.height),
                ) {
                    painter.on_window_resized(ViewportId::ROOT, width, height);
                }
            }
            WindowEvent::RedrawRequested => self.frame(&window),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        match self.repaint_at {
            Some(at) if at <= Instant::now() => {
                self.repaint_at = None;
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            Some(at) => event_loop.set_control_flow(ControlFlow::WaitUntil(at)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }
}

impl App {
    fn frame(&mut self, window: &Arc<Window>) {
        let Some(input) = self.input.as_mut() else {
            return;
        };
        let raw = input.take_egui_input(window);
        let egui = self.egui.clone();
        let mut output = egui.run_ui(raw, |ui| self.ui(ui));
        let typing = output.platform_output.ime.is_some();
        if typing != self.keyboard {
            self.keyboard = typing;
            (self.platform.keyboard)(typing);
        }
        if let Some(input) = self.input.as_mut() {
            input.handle_platform_output(window, std::mem::take(&mut output.platform_output));
        }
        let primitives = egui.tessellate(output.shapes, output.pixels_per_point);
        if let Some(painter) = &mut self.painter {
            let fill = egui.global_style().visuals.panel_fill;
            let background = egui::Rgba::from(fill).to_array();
            painter.paint_and_update_textures(
                ViewportId::ROOT,
                output.pixels_per_point,
                background,
                &primitives,
                &mut output.textures_delta,
                Vec::new(),
                window,
            );
        }
        let delay = (output.viewport_output.get(&ViewportId::ROOT)).map(|v| v.repaint_delay);
        match delay {
            Some(delay) if delay.is_zero() => window.request_redraw(),
            Some(delay) if delay < Duration::from_secs(3600) => {
                self.repaint_at = Some(Instant::now() + delay)
            }
            _ => {}
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui) {
        let Some(worker) = &self.worker else {
            return;
        };
        let state = worker.state();
        let free = state.ready && !state.busy;
        if free && let Some(path) = self.platform.question.take() {
            match std::fs::read(&path)
                .map_err(|e| e.to_string())
                .and_then(|b| crate::wav::read(&b))
            {
                Ok(audio) => _ = worker.ask(audio),
                Err(e) => self.notice = Some(format!("{}: {e}", path.display())),
            }
        }
        let (top, bottom) = (self.platform.insets)(ui.ctx().pixels_per_point());

        Panel::bottom("controls").show(ui, |ui| {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let field = TextEdit::singleline(&mut self.typed).hint_text("Or type a question");
                let field = ui.add_sized([ui.available_width() - 80.0, 40.0], field);
                let ask = ui.add_enabled(free, Button::new("Ask").min_size(vec2(72.0, 40.0)));
                let entered = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                if (ask.clicked() || entered) && !self.typed.trim().is_empty() {
                    let text = std::mem::take(&mut self.typed).trim().to_string();
                    worker.ask_text(text);
                    field.surrender_focus();
                }
            });
            let label = match (&self.recording, state.busy) {
                (Some(recording), _) => format!("Listening… {:.0} s", recording.seconds()),
                (None, true) => "Answering…".to_string(),
                (None, false) => "Hold to talk".to_string(),
            };
            let size = vec2(ui.available_width(), 110.0);
            let enabled = free || self.recording.is_some();
            let talk = ui.add_enabled_ui(enabled, |ui| {
                ui.add_sized(size, Button::new(RichText::new(label).size(24.0)))
            });
            // Held from a press on the button until the pointer is up: egui
            // lets go of a press longer than a click.
            let down = ui.input(|i| i.pointer.any_down());
            let held = down && (self.pressing || talk.inner.is_pointer_button_down_on());
            if held && !self.pressing {
                self.pressing = true;
                self.notice = None;
                if !(self.platform.microphone)() {
                    self.notice = Some("Allow the microphone, then hold the button again".into());
                } else if free {
                    match audio::Recording::start() {
                        Ok(recording) => self.recording = Some(recording),
                        Err(e) => self.notice = Some(format!("The microphone failed: {e}")),
                    }
                }
            }
            if !held && self.pressing {
                self.pressing = false;
                if let Some(recording) = self.recording.take() {
                    let audio = recording.stop();
                    log::info!(
                        "{:.1} s of audio, at a loudness of {:.4}",
                        audio.len() as f32 / crate::wav::RATE as f32,
                        crate::loudness(&audio),
                    );
                    // A press too short to say anything is no question.
                    if audio.len() > crate::wav::RATE / 4 {
                        worker.ask(audio);
                    }
                }
            }
            ui.add_space(8.0 + bottom);
        });

        CentralPanel::default().show(ui, |ui| {
            ui.add_space(top);
            show(ui, &state, self.notice.as_deref());
        });

        if self.recording.is_some() || state.busy || !state.ready {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
    }
}

/// The status, the question and its answer.
fn show(ui: &mut egui::Ui, state: &State, notice: Option<&str>) {
    let status = notice.unwrap_or(&state.status);
    ui.label(RichText::new(status).weak());
    if !state.question.is_empty() {
        ui.label(RichText::new(&state.question).heading().strong());
    }
    ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
        ui.label(RichText::new(state.answer.trim()).size(20.0));
    });
}
