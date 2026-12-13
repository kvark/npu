//! The app: one window of egui, on winit, drawn by Blade: with GLES on
//! Android, Metal on Apple's systems, Vulkan elsewhere. The same code runs
//! on Android, iOS, macOS, Linux and Windows; each gives it a [`Platform`].

mod audio;

use crate::worker::{State, Worker};
use blade_graphics as gpu;
use egui::{
    Button, CentralPanel, Key, Panel, Pos2, Rect, RichText, ScrollArea, TextEdit, ViewportId, vec2,
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalSize},
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
    window::{Window, WindowId},
};

/// Seconds of new audio before the worker hears a recording again, while
/// its button is held.
const STEP: f32 = 0.25;

/// Points that the system's bars and keyboard take of a window, at the top
/// and the bottom, given the pixels of a point.
pub type Insets = Box<dyn Fn(&Window, f32) -> (f32, f32)>;

/// What the platform gives the app.
pub struct Platform {
    /// The directory of the models.
    pub models: PathBuf,
    /// Whether the app may record, asking for it if not.
    pub microphone: Box<dyn Fn() -> bool>,
    /// Shows or hides the on-screen keyboard, where it does not follow text
    /// fields by itself.
    pub keyboard: Box<dyn Fn(bool)>,
    pub insets: Insets,
    /// The size of the window, where the system does not give it the screen.
    pub size: Option<LogicalSize<f64>>,
    /// A WAV file to ask once the models are ready, for tests.
    pub question: Option<PathBuf>,
}

impl Platform {
    /// A computer's: models in `models`, a microphone allowed by the
    /// system, a keyboard, a window of a phone's shape.
    pub fn desktop(models: PathBuf) -> Self {
        Self {
            models,
            microphone: Box::new(|| true),
            keyboard: Box::new(|_| {}),
            insets: Box::new(|_, _| (0.0, 0.0)),
            size: Some(LogicalSize::new(440.0, 760.0)),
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
        gpu: None,
        window: None,
        size: PhysicalSize::default(),
        input: None,
        worker: None,
        recording: None,
        pressing: false,
        listened: 0.0,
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
    if let Some(gpu) = app.gpu.take() {
        gpu.destroy();
    }
}

/// What Blade draws with. The context and egui's textures last as long as
/// the app; the surface, as long as its window, which Android takes away
/// when the app goes to the background.
struct Gpu {
    context: gpu::Context,
    surface: Option<gpu::Surface>,
    encoder: gpu::CommandEncoder,
    painter: blade_egui::GuiPainter,
    /// The last frame's submission, waited for before the next.
    last: Option<gpu::SyncPoint>,
}

fn surface_config(size: PhysicalSize<u32>) -> gpu::SurfaceConfig {
    gpu::SurfaceConfig {
        size: gpu::Extent {
            width: size.width.max(1),
            height: size.height.max(1),
            depth: 1,
        },
        usage: gpu::TextureUsage::TARGET,
        display_sync: gpu::DisplaySync::Block,
        ..Default::default()
    }
}

impl Gpu {
    fn new(window: &Window) -> Result<Self, String> {
        let context = unsafe {
            gpu::Context::init(gpu::ContextDesc {
                presentation: true,
                ..Default::default()
            })
        }
        .map_err(|e| format!("{e:?}"))?;
        let surface = (context
            .create_surface_configured(window, surface_config(window.inner_size())))
        .map_err(|e| format!("{e:?}"))?;
        let painter = blade_egui::GuiPainter::new(surface.info(), &context);
        let encoder = context.create_command_encoder(gpu::CommandEncoderDesc {
            name: "egui",
            buffer_count: 2,
            manual_barriers: false,
        });
        Ok(Self {
            context,
            surface: Some(surface),
            encoder,
            painter,
            last: None,
        })
    }

    fn wait(&mut self) {
        if let Some(last) = self.last.take() {
            let _ = self.context.wait_for(&last, !0);
        }
    }

    /// A new window's surface, after the last went with its window.
    fn attach(&mut self, window: &Window) -> Result<(), String> {
        let surface = (self.context)
            .create_surface_configured(window, surface_config(window.inner_size()))
            .map_err(|e| format!("{e:?}"))?;
        self.surface = Some(surface);
        Ok(())
    }

    fn detach(&mut self) {
        self.wait();
        if let Some(mut surface) = self.surface.take() {
            self.context.destroy_surface(&mut surface);
        }
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        self.wait();
        if let Some(surface) = &mut self.surface {
            self.context
                .reconfigure_surface(surface, surface_config(size));
        }
    }

    fn draw(
        &mut self,
        primitives: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        screen: &blade_egui::ScreenDescriptor,
    ) {
        let Some(surface) = &mut self.surface else {
            return;
        };
        let frame = surface.acquire_frame();
        self.encoder.start();
        self.encoder.init_texture(frame.texture());
        (self.painter).update_textures(&mut self.encoder, textures, &self.context);
        // egui's central panel covers the frame. The pass ends with its scope.
        {
            let mut pass = self.encoder.render(
                "egui",
                gpu::RenderTargetSet {
                    colors: &[gpu::RenderTarget {
                        view: frame.texture_view(),
                        init_op: gpu::InitOp::Clear(gpu::TextureColor::OpaqueBlack),
                        finish_op: gpu::FinishOp::Store,
                    }],
                    depth_stencil: None,
                },
            );
            (self.painter).paint(&mut pass, primitives, screen, &self.context);
        }
        self.encoder.present(frame);
        let submitted = self.context.submit(&mut self.encoder);
        self.painter.after_submit(&submitted);
        self.wait();
        self.last = Some(submitted);
    }

    fn destroy(mut self) {
        self.detach();
        self.painter.destroy(&self.context);
        self.context.destroy_command_encoder(&mut self.encoder);
    }
}

struct App {
    platform: Platform,
    proxy: EventLoopProxy<()>,
    egui: egui::Context,
    gpu: Option<Gpu>,
    window: Option<Window>,
    /// The window's size, as its last resize gave it: on iOS, the whole
    /// screen, where its inner size is the safe area.
    size: PhysicalSize<u32>,
    input: Option<egui_winit::State>,
    worker: Option<Worker>,
    recording: Option<audio::Recording>,
    /// Whether the button to talk is held.
    pressing: bool,
    /// Seconds of the recording the worker was last given to hear.
    listened: f32,
    typed: String,
    /// What went wrong with the microphone.
    notice: Option<String>,
    /// Whether the on-screen keyboard shows.
    keyboard: bool,
    repaint_at: Option<Instant>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // Android takes the window away on suspending: each resume makes one.
        let mut attributes = Window::default_attributes().with_title("NPU Assistant");
        attributes.inner_size = self.platform.size.map(Into::into);
        let window = match event_loop.create_window(attributes) {
            Ok(window) => window,
            Err(e) => {
                log::error!("No window: {e}");
                event_loop.exit();
                return;
            }
        };
        let drawing = match &mut self.gpu {
            Some(gpu) => gpu.attach(&window),
            None => Gpu::new(&window).map(|gpu| self.gpu = Some(gpu)),
        };
        if let Err(e) = drawing {
            log::error!("Nothing to draw with: {e}");
            event_loop.exit();
            return;
        }
        self.input = Some(egui_winit::State::new(
            self.egui.clone(),
            ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        ));
        if self.worker.is_none() {
            let proxy = self.proxy.clone();
            let models = self.platform.models.clone();
            self.worker = Some(Worker::start(models, move || {
                let _ = proxy.send_event(());
            }));
        }
        window.request_redraw();
        self.size = window.inner_size();
        self.window = Some(window);
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &mut self.gpu {
            gpu.detach();
        }
        self.window = None;
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, (): ()) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let (Some(window), Some(input)) = (&self.window, &mut self.input) else {
            return;
        };
        if input.on_window_event(window, &event).repaint {
            window.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                self.size = size;
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size);
                }
            }
            WindowEvent::RedrawRequested => self.frame(),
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
    fn frame(&mut self) {
        let (Some(window), Some(input)) = (&self.window, &mut self.input) else {
            return;
        };
        let mut raw = input.take_egui_input(window);
        // The whole window, as its last resize gave it: on iOS, the inner
        // size leaves out the system's bars, which the insets make room for.
        let points = egui_winit::pixels_per_point(&self.egui, window);
        let size = vec2(self.size.width as f32, self.size.height as f32) / points;
        raw.screen_rect = (size.min_elem() > 0.0).then(|| Rect::from_min_size(Pos2::ZERO, size));
        let egui = self.egui.clone();
        let mut output = egui.run_ui(raw, |ui| self.ui(ui));
        let (Some(window), Some(input)) = (&self.window, &mut self.input) else {
            return;
        };
        let typing = output.platform_output.ime.is_some();
        if typing != self.keyboard {
            self.keyboard = typing;
            (self.platform.keyboard)(typing);
        }
        input.handle_platform_output(window, std::mem::take(&mut output.platform_output));
        let primitives = egui.tessellate(output.shapes, output.pixels_per_point);
        let screen = blade_egui::ScreenDescriptor {
            physical_size: (self.size.width, self.size.height),
            scale_factor: output.pixels_per_point,
        };
        if let Some(gpu) = &mut self.gpu {
            gpu.draw(&primitives, &output.textures_delta, &screen);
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
        let (top, bottom) = match self.window {
            Some(ref window) => (self.platform.insets)(window, ui.ctx().pixels_per_point()),
            None => (0.0, 0.0),
        };

        Panel::bottom("controls").show_inside(ui, |ui| {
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
                        Ok(recording) => {
                            self.recording = Some(recording);
                            self.listened = 0.0;
                            worker.warm();
                        }
                        Err(e) => self.notice = Some(format!("The microphone failed: {e}")),
                    }
                }
            }
            // What there is so far, heard again whenever the worker is
            // free and there is more, so that the answer starts from it.
            if let Some(recording) = &self.recording
                && held
                && state.live
                && !state.hearing
                && recording.seconds() > (self.listened + STEP).max(0.5)
            {
                self.listened = recording.seconds();
                worker.listen(recording.heard());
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

        CentralPanel::default().show_inside(ui, |ui| {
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
