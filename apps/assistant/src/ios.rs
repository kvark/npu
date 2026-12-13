//! The app on iOS: the microphone through the audio session, and the
//! system's bars from the window's safe area.

use crate::app::Platform;
use objc2_avf_audio::{
    AVAudioSession, AVAudioSessionCategoryRecord, AVAudioSessionRecordPermission,
};
use std::path::PathBuf;

/// The platform of an iPhone, with the models in `models`.
pub fn platform(models: PathBuf) -> Platform {
    Platform {
        models,
        microphone: Box::new(microphone),
        keyboard: Box::new(|_| {}),
        // What winit's inner size, the safe area, leaves of the screen: the
        // status bar, the notch, the home indicator.
        insets: Box::new(|window, pixels| {
            let top = window.inner_position().map_or(0, |p| p.y) as f32;
            let bottom =
                window.outer_size().height as f32 - window.inner_size().height as f32 - top;
            (top / pixels, bottom.max(0.0) / pixels)
        }),
        size: None,
        question: None,
    }
}

/// Whether the app may record, asking the first time; and if it may, the
/// audio session made to record, without which it has no input channels.
// AVAudioApplication, which replaces these calls, is of iOS 17; the app is
// of iOS 15.
#[allow(deprecated)]
fn microphone() -> bool {
    let session = unsafe { AVAudioSession::sharedInstance() };
    match unsafe { session.recordPermission() } {
        AVAudioSessionRecordPermission::Granted => {}
        AVAudioSessionRecordPermission::Undetermined => {
            let asked = block2::RcBlock::new(|_: objc2::runtime::Bool| {});
            unsafe { session.requestRecordPermission(&asked) };
            return false;
        }
        _ => return false,
    }
    let Some(category) = (unsafe { AVAudioSessionCategoryRecord }) else {
        return false;
    };
    let ready = unsafe { session.setCategory_error(category) }
        .and_then(|()| unsafe { session.setActive_error(true) });
    ready
        .map_err(|e| log::error!("No audio session to record: {e:?}"))
        .is_ok()
}
