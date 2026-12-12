//! The app on a computer or an iPhone: the models are in the directory the
//! first argument names, `models` by default; on iOS, in the app's
//! documents, where the Files app puts them. A second argument names a WAV
//! file to ask, for tests.

fn main() {
    assistant::log_to_stderr(log::LevelFilter::Info);
    let mut args = std::env::args_os().skip(1);
    let models = if cfg!(target_os = "ios") {
        std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join("Documents")
    } else {
        args.next().unwrap_or_else(|| "models".into()).into()
    };
    let mut platform = assistant::app::Platform::desktop(models);
    // For tests: a WAV file to ask.
    platform.question = args.next().map(Into::into);
    if cfg!(target_os = "ios") {
        // The status bar and the home indicator.
        platform.insets = Box::new(|_| (48.0, 24.0));
    }
    let event_loop = winit::event_loop::EventLoop::new().expect("an event loop");
    assistant::app::run(event_loop, platform);
}
