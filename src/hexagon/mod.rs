//! The Hexagon DSP of Qualcomm chips, reached through FastRPC. For now it is
//! only found and described: sessions run on the CPU.

mod sys;

use crate::{Device, NotSupportedError};
use sys::{Attribute, CDSP};

/// The compute DSP that sessions run on.
pub(crate) fn device() -> Result<Device, NotSupportedError> {
    if !sys::available() {
        return Err(NotSupportedError::NoSupportedDeviceFound);
    }
    let cap = |attribute| sys::capability(CDSP, attribute);
    if cap(Attribute::DomainSupport) != Some(1) {
        return Err(NotSupportedError::NoSupportedDeviceFound);
    }
    let mut details = Vec::new();
    let mut detail = |name: &str, value: String| details.push((name.to_string(), value));
    if let Some(version) = cap(Attribute::ArchVersion) {
        detail("architecture", format!("v{:x}", version & 0xff));
    }
    let chip = std::process::Command::new("getprop")
        .arg("ro.soc.model")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    for (name, attribute) in [
        ("unsigned PD", Attribute::UnsignedPd),
        ("HVX 128-byte contexts", Attribute::Hvx128),
        ("VTCM page", Attribute::VtcmPage),
        ("VTCM pages", Attribute::VtcmCount),
        ("HMX depth", Attribute::HmxDepth),
        ("HMX spatial", Attribute::HmxSpatial),
    ] {
        if let Some(value) = cap(attribute) {
            detail(name, value.to_string());
        }
    }
    let name = match chip.is_empty() {
        true => "Qualcomm Hexagon DSP".to_string(),
        false => format!("{chip} Hexagon DSP"),
    };
    Ok(Device {
        name,
        driver: "adsprpc, through libcdsprpc.so".to_string(),
        details,
    })
}
