//! Throwaway inference-speed measurement: the seq2seq model vs the single-pass NAT on
//! the same sequences. Run with:
//!
//! ```sh
//! cargo run --release --features anarcii --example nat_speed
//! ```
//!
//! Not part of the crate's benches; the criterion benches in benches/ are the real
//! harness. This exists to put one number on the NAT's latency win.

use std::time::Instant;

use immunum::types::Chain;
use immunum::{Annotator, Method, Scheme};

const SEQUENCES: [(&str, &str); 2] = [
    (
        "heavy",
        "QVTLKESGPTLVKPTQTLTLTCTFSGFSLRTSRVGVSWIRQPPGKALEWLAHIYWDDDKRYNPSLKSRLTISKDTSKNQVVLTMTNMDPVDTATYYCARRGFYGRKYEVNHFDYWGQGTTVTVSS",
    ),
    (
        "kappa",
        "DIVMTQSPDSLAVSLGERATINCKSSQSVLYSSNSKNYLAWYQDKPGQPPKLLIYWASTRESGVPDRFSGSGSGTDFTLTISSLQAEDVAVYYCQQYYSTPYSFGQGTKLEIK",
    ),
];

const ITERATIONS: usize = 50;

fn time_method(method: Method, name: &str) {
    let chains = [Chain::IGH, Chain::IGK, Chain::IGL];
    let annotator =
        Annotator::with_method(&chains, Scheme::IMGT, Some(0.0), method).expect("an annotator");
    // Warm-up: the model load and the caches.
    for (_, sequence) in SEQUENCES {
        let _ = annotator.number(sequence);
    }
    let start = Instant::now();
    let mut numbered = 0;
    for _ in 0..ITERATIONS {
        for (_, sequence) in SEQUENCES {
            if annotator.number(sequence).is_ok() {
                numbered += 1;
            }
        }
    }
    let elapsed = start.elapsed();
    let calls = (ITERATIONS * SEQUENCES.len()) as f64;
    println!(
        "{name}: {calls} sequences in {elapsed:?}, {:.0} us/sequence, {numbered} numbered",
        elapsed.as_micros() as f64 / calls
    );
}

fn main() {
    time_method(Method::BurnAntibody, "seq2seq (burn_antibody)");
    time_method(Method::Nat, "single-pass (nat)");
}
