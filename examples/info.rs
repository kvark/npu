//! Prints what the NPU reports about itself.

fn main() {
    let context = match npu::Context::init(npu::ContextDesc::default()) {
        Ok(context) => context,
        Err(e) => {
            eprintln!("No NPU: {e}");
            std::process::exit(1);
        }
    };
    let info = context.device_information();
    let [vendor, device, revision] = info.pci_id;
    println!(
        "{} [{vendor:04x}:{device:04x}] rev {revision:02x}",
        info.device_name
    );
    println!("  node:   {}", info.path.display());
    println!("  driver: {} {}", info.driver_name, info.driver_info);

    let caps = context.capabilities();
    if let Some([major, minor, patch, build]) = caps.firmware_version {
        println!("  firmware: {major}.{minor}.{patch}.{build}");
    }
    let array = &caps.array;
    println!(
        "  AIE {}.{} array: {} columns x {} rows",
        array.version[0], array.version[1], array.columns, array.rows
    );
    for (kind, rows) in [
        ("shim", array.shim),
        ("mem", array.mem),
        ("core", array.core),
    ] {
        println!(
            "    {kind:4} rows {}..{}: {} DMA channels, {} locks",
            rows.start,
            rows.start + rows.count,
            rows.dma_channels,
            rows.locks
        );
    }
    for clock in &caps.clocks {
        println!("  {}: {} MHz", clock.name, clock.frequency_mhz);
    }
}
