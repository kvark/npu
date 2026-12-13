//! Times operations of a session: a run of one, and a run of many in a
//! chain, whose difference gives the time of each operation past the first.
//! Cases of many rows are as in the prompt of a language model.
//!
//! Usage: bench [filter]. On the Hexagon DSP, `NPU_NO_HMX` keeps products
//! off its matrix unit.

use npu::{
    Bf16,
    DType::{self, BF16, Q8},
    Graph, NodeId, Session, SessionDesc, TensorType,
};

const CHAIN: usize = 21;
const RUNS: usize = 50;

type Build = Box<dyn Fn(&mut Graph, NodeId, usize) -> NodeId>;

/// Microseconds per run of a chain of `count` operations that `build` makes,
/// from `rows` vectors of `width`.
fn time(count: usize, rows: usize, width: usize, build: &Build) -> f64 {
    let mut g = Graph::new();
    let mut y = g.input("x", TensorType::f32(&[rows, width]));
    for i in 0..count {
        y = build(&mut g, y, i);
    }
    g.set_outputs(&[y]);
    // For comparisons: products on the DSP's vector units only.
    let desc = SessionDesc {
        hmx: std::env::var_os("NPU_NO_HMX").is_none(),
        ..SessionDesc::default()
    };
    let mut session = Session::with_desc(g.clone(), &desc);
    for (id, why) in session.cpu_operations().into_iter().take(1) {
        println!("{:?} on the CPU: {why}", g.node(id).op);
    }
    for node in g.nodes() {
        let npu::Op::Parameter { ref name } = node.op else {
            continue;
        };
        let count = node.ty.num_elements();
        match node.ty.dtype {
            DType::Q8 => {
                let columns = *node.ty.shape.last().unwrap();
                session.set_bytes(name, &npu::quantize_q8(&vec![0.01; count], columns));
            }
            _ => session.set(name, &vec![Bf16::from_f32(0.01); count]),
        }
    }
    session.set("x", &vec![0.1f32; rows * width]);
    session.run();
    let start = std::time::Instant::now();
    for _ in 0..RUNS {
        session.run();
    }
    start.elapsed().as_secs_f64() * 1e6 / RUNS as f64
}

/// Two matrix products: `rows x columns`, and back.
fn products(rows: usize, columns: usize, dtype: DType) -> Build {
    Box::new(move |g, y, i| {
        let w = g.parameter(&format!("w{i}"), TensorType::new(&[rows, columns], dtype));
        let y = g.matmul_bt(y, w);
        let v = g.parameter(&format!("v{i}"), TensorType::new(&[columns, rows], dtype));
        g.matmul_bt(y, v)
    })
}

/// SmolLM2's attention of one token over a cache of `length` rows, with the
/// products that make its `q`, `k` and `v`.
fn attention(length: usize) -> Build {
    Box::new(move |g, y, i| {
        let pos = g.constant(&[1], &[length as u32 - 1]);
        let [q, k, v] = [("q", 9), ("k", 3), ("v", 3)].map(|(name, heads)| {
            let ty = TensorType::new(&[heads * 64, 576], BF16);
            let w = g.parameter(&format!("{name}{i}"), ty);
            let y = g.matmul_bt(y, w);
            g.reshape(y, &[1, heads, 64])
        });
        let [k, v] = [("k cache", k), ("v cache", v)].map(|(name, value)| {
            let state = g.state(&format!("{name}{i}"), TensorType::f32(&[length, 3, 64]));
            g.write(state, value, pos)
        });
        let a = g.attention(q, k, v, pos);
        g.reshape(a, &[1, 576])
    })
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let cases: [(&str, usize, usize, Build); 14] = [
        ("add 576", 1, 576, Box::new(|g, y, _| g.add(y, y))),
        ("silu 1536", 1, 1536, Box::new(|g, y, _| g.silu(y))),
        ("mul 1536", 1, 1536, Box::new(|g, y, _| g.mul(y, y))),
        (
            "rms norm 576",
            1,
            576,
            Box::new(|g, y, i| {
                let w = g.parameter(&format!("w{i}"), TensorType::new(&[576], BF16));
                g.rms_norm(y, w, 1e-5)
            }),
        ),
        ("bf16 192x576", 1, 576, products(192, 576, BF16)),
        ("bf16 1536x576", 1, 576, products(1536, 576, BF16)),
        ("int8 192x576", 1, 576, products(192, 576, Q8)),
        ("int8 1536x576", 1, 576, products(1536, 576, Q8)),
        ("bf16 1536x576, 32 rows", 32, 576, products(1536, 576, BF16)),
        (
            "bf16 1536x576, 128 rows",
            128,
            576,
            products(1536, 576, BF16),
        ),
        ("int8 1536x576, 32 rows", 32, 576, products(1536, 576, Q8)),
        ("int8 1536x576, 128 rows", 128, 576, products(1536, 576, Q8)),
        ("attention over 64 rows", 1, 576, attention(64)),
        ("attention over 512 rows", 1, 576, attention(512)),
    ];
    for (name, rows, width, build) in cases.iter().filter(|c| c.0.contains(&filter)) {
        let [one, many] = [1, CHAIN].map(|count| time(count, *rows, *width, build));
        let each = (many - one) / (CHAIN - 1) as f64;
        println!("{name}: {one:.0} us for one, {each:.0} us for each more");
    }
}
