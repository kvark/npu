//! Hardware tests. They pass vacuously on machines without a supported NPU.

#![cfg(target_os = "linux")]

use npu::amdxdna::{BufferDesc, Context, ContextDesc, HwContextDesc, Memory, SyncDirection};

fn context() -> Option<Context> {
    match Context::init(ContextDesc::default()) {
        Ok(context) => Some(context),
        Err(e) => {
            eprintln!("Skipping: {e}");
            None
        }
    }
}

#[test]
fn capabilities() {
    let Some(context) = context() else { return };
    let array = &context.capabilities().array;
    assert!(array.columns > 0);
    assert_eq!(
        array.shim.count + array.mem.count + array.core.count,
        array.rows
    );
    assert!(array.core.count > 0);
}

#[test]
fn shared_buffer_roundtrip() {
    let Some(context) = context() else { return };
    let buffer = context
        .create_buffer(BufferDesc {
            name: "shared",
            size: 10_000,
            memory: Memory::Shared,
        })
        .unwrap();
    assert_ne!(buffer.device_address(), 0);
    let data = unsafe { std::slice::from_raw_parts_mut(buffer.data(), buffer.size() as usize) };
    for (i, byte) in data.iter_mut().enumerate() {
        *byte = i as u8;
    }
    context
        .sync_buffer(buffer.into(), buffer.size(), SyncDirection::ToDevice)
        .unwrap();
    context
        .sync_buffer(buffer.at(4096), 1000, SyncDirection::FromDevice)
        .unwrap();
    assert!(data.iter().enumerate().all(|(i, &byte)| byte == i as u8));
    context.destroy_buffer(buffer);
}

#[test]
fn device_buffers() {
    let Some(context) = context() else { return };
    let desc = |name| BufferDesc {
        name,
        size: 4096,
        memory: Memory::Device,
    };
    let a = context.create_buffer(desc("a")).unwrap();
    let b = context.create_buffer(desc("b")).unwrap();
    assert_ne!(a.device_address(), b.device_address());
    unsafe {
        a.data().write_bytes(0xAB, 4096);
        b.data().write_bytes(0xCD, 4096);
        assert_eq!(*a.data().add(4095), 0xAB);
        assert_eq!(*b.data(), 0xCD);
    }
    context.destroy_buffer(a);
    context.destroy_buffer(b);
}

#[test]
fn hw_context_lifecycle() {
    let Some(context) = context() else { return };
    let tiles_per_column = context.capabilities().array.core.count as u32;
    let hw = context
        .create_hw_context(HwContextDesc {
            name: "one column",
            num_tiles: tiles_per_column,
            priority: Default::default(),
        })
        .unwrap();
    context.destroy_hw_context(hw);
}
