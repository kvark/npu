//! The app on Android: a native activity, with no Java of its own. The
//! models are in the app's directory on the shared storage,
//! `/sdcard/Android/data/dev.npu.assistant/files`.

use crate::app::{Platform, run};
use jni::{JavaVM, objects::JObject};
use std::ffi::{CStr, CString, c_char};
use winit::{
    event_loop::EventLoop,
    platform::android::{
        EventLoopBuilderExtAndroid as _,
        activity::{AndroidApp, WindowManagerFlags},
    },
};

#[unsafe(no_mangle)]
fn android_main(app: AndroidApp) {
    let _ = log::set_logger(&Logcat).map(|()| log::set_max_level(log::LevelFilter::Info));
    std::panic::set_hook(Box::new(|info| log::error!("{info}")));
    // The library writes the DSP's code to the temporary directory.
    if let Some(cache) = app.internal_data_path() {
        unsafe { std::env::set_var("TMPDIR", cache) };
    }
    let models = app.external_data_path().unwrap_or_default();
    // The screen stays on while the app shows.
    app.set_window_flags(
        WindowManagerFlags::KEEP_SCREEN_ON,
        WindowManagerFlags::empty(),
    );
    let (permission, keyboard, insets) = (app.clone(), app.clone(), app.clone());
    let question = extra(&app, "wav").ok().flatten().map(Into::into);
    // `--es log debug`, for tests.
    if let Some(level) = extra(&app, "log").ok().flatten() {
        log::set_max_level(level.parse().unwrap_or(log::LevelFilter::Info));
    }
    let platform = Platform {
        models,
        microphone: Box::new(move || microphone(&permission).unwrap_or(false)),
        keyboard: Box::new(move |shown| match shown {
            true => keyboard.show_soft_input(true),
            false => keyboard.hide_soft_input(true),
        }),
        // What the bars and the keyboard leave of the window.
        insets: Box::new(move |_, pixels| {
            let (Some(window), rect) = (insets.native_window(), insets.content_rect()) else {
                return (0.0, 0.0);
            };
            let bottom = (window.height() - rect.bottom).max(0);
            (rect.top.max(0) as f32 / pixels, bottom as f32 / pixels)
        }),
        size: None,
        question,
    };
    let event_loop = EventLoop::builder()
        .with_android_app(app)
        .build()
        .expect("an event loop");
    run(event_loop, platform);
}

/// Whether the app may record; if not, asks.
fn microphone(app: &AndroidApp) -> jni::errors::Result<bool> {
    const PERMISSION: &str = "android.permission.RECORD_AUDIO";
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr() as *mut _) }?;
    let mut env = vm.attach_current_thread()?;
    // The activity's own reference, which stays.
    let activity = unsafe { JObject::from_raw(app.activity_as_ptr() as jni::sys::jobject) };
    let permission = env.new_string(PERMISSION)?;
    let granted = env
        .call_method(
            &activity,
            "checkSelfPermission",
            "(Ljava/lang/String;)I",
            &[(&permission).into()],
        )?
        .i()?
        == 0;
    if !granted {
        let permissions = env.new_object_array(1, "java/lang/String", &permission)?;
        env.call_method(
            &activity,
            "requestPermissions",
            "([Ljava/lang/String;I)V",
            &[(&permissions).into(), 1.into()],
        )?;
    }
    Ok(granted)
}

/// A string extra of the intent that started the activity: for tests,
/// `am start -n dev.npu.assistant/android.app.NativeActivity --es wav <path>`.
fn extra(app: &AndroidApp, name: &str) -> jni::errors::Result<Option<String>> {
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr() as *mut _) }?;
    let mut env = vm.attach_current_thread()?;
    let activity = unsafe { JObject::from_raw(app.activity_as_ptr() as jni::sys::jobject) };
    let intent =
        (env.call_method(&activity, "getIntent", "()Landroid/content/Intent;", &[])?).l()?;
    let name = env.new_string(name)?;
    let value = env
        .call_method(
            &intent,
            "getStringExtra",
            "(Ljava/lang/String;)Ljava/lang/String;",
            &[(&name).into()],
        )?
        .l()?;
    if value.is_null() {
        return Ok(None);
    }
    Ok(Some(env.get_string(&value.into())?.into()))
}

unsafe extern "C" {
    fn __android_log_write(priority: i32, tag: *const c_char, text: *const c_char) -> i32;
}

/// Messages to the system log, under the tag "assistant".
struct Logcat;

impl log::Log for Logcat {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let priority = match record.level() {
            log::Level::Error => 6,
            log::Level::Warn => 5,
            log::Level::Info => 4,
            log::Level::Debug => 3,
            log::Level::Trace => 2,
        };
        const TAG: &CStr = c"assistant";
        if let Ok(text) = CString::new(record.args().to_string().replace('\0', " ")) {
            unsafe { __android_log_write(priority, TAG.as_ptr(), text.as_ptr()) };
        }
    }

    fn flush(&self) {}
}
