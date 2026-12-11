//! Prints the NPU that sessions run on.

fn main() {
    let device = match npu::device() {
        Ok(device) => device,
        Err(e) => {
            eprintln!("No NPU: {e}");
            std::process::exit(1);
        }
    };
    println!("{}", device.name);
    println!("  driver: {}", device.driver);
    for (name, value) in &device.details {
        println!("  {name}: {value}");
    }
}
