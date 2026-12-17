//! Time `nat` numbering of the first N reads of a FASTA file: one `number` call per sequence on
//! the CPU, and `number_many` of `nat:gpu` (built with a GPU feature). `number_many` exists only
//! for the GPU methods.
//!
//! cargo run --release --features anarcii,metal --example nat_many_bench -- reads.fasta [N] [batch...]
//!
//! The optional batch sizes cut the list into calls of that many sequences, for the GPU sweep.

use std::time::Instant;

use immunum::{Annotator, Chain, Method, Scheme};

const CHAINS: [Chain; 7] = [
    Chain::IGH,
    Chain::IGK,
    Chain::IGL,
    Chain::TRA,
    Chain::TRB,
    Chain::TRG,
    Chain::TRD,
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("a FASTA file");
    let count: usize = args.get(2).map_or(1000, |n| n.parse().unwrap());
    let sizes: Vec<usize> = args[3.min(args.len())..]
        .iter()
        .map(|n| n.parse().unwrap())
        .collect();
    let sequences: Vec<&str> = text
        .lines()
        .filter(|line| !line.starts_with('>') && !line.is_empty())
        .take(count)
        .collect();
    let refs = &sequences[..];
    let build = |method| Annotator::with_method(&CHAINS, Scheme::IMGT, Some(0.0), method);
    let report = |label: &str, seconds: f64, ok: usize| {
        println!(
            "{label:<28} {seconds:7.3} s  {:7.2} ms/seq  {ok} numbered",
            1000.0 * seconds / refs.len() as f64
        );
    };

    let cpu = build(Method::Nat).unwrap();
    let _ = cpu.number(refs[0]);
    let start = Instant::now();
    let ok = refs.iter().filter(|s| cpu.number(s).is_ok()).count();
    report("nat number loop (CPU)", start.elapsed().as_secs_f64(), ok);

    match build(Method::NatGpu) {
        Err(error) => println!("nat:gpu unavailable: {error}"),
        Ok(gpu) => {
            let _ = gpu.number_many(&refs[..refs.len().min(64)]).unwrap(); // warm up the kernels
            let start = Instant::now();
            let ok = gpu
                .number_many(refs)
                .unwrap()
                .iter()
                .filter(|r| r.is_ok())
                .count();
            report(
                "nat:gpu number_many (all)",
                start.elapsed().as_secs_f64(),
                ok,
            );
            for &size in &sizes {
                let start = Instant::now();
                let ok: usize = refs
                    .chunks(size)
                    .map(|chunk| {
                        gpu.number_many(chunk)
                            .unwrap()
                            .iter()
                            .filter(|r| r.is_ok())
                            .count()
                    })
                    .sum();
                report(
                    &format!("nat:gpu calls of {size}"),
                    start.elapsed().as_secs_f64(),
                    ok,
                );
            }
        }
    }
}
