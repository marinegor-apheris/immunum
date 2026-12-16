//! End-to-end agreement of the embedded NAT model against its ANARCII teacher,
//! through the shipping path (`Annotator::number`, the Viterbi decode plus
//! postprocess) rather than the trainer's raw argmax metrics.
//!
//! The input is the validation split with its teacher labels, written by
//!
//! ```sh
//! uv run --no-project scripts/train_nat.py --dump-val nat_val.jsonl \
//!     --label-cache <labels.parquet> --max-sequences 0 --seed 0
//! ```
//!
//! (flags matching the training run whose validation set is wanted). Each line
//! holds `sequence`, `chain`, `species` and one unified vocabulary label per
//! residue. Two modes are scored:
//!
//! - `infill`: the annotator is told the corpus chain (V-NAR reads as heavy —
//!   the model calls V-NAR domains H), the deployment mode where the caller
//!   already knows the chain and NAT only infills;
//! - `accept-all`: no restriction, so the model also has to call the chain.
//!
//! A teacher position id 4..=131 is IMGT position `id - 3`; SKIP rows and
//! insertion rows (id 132, and the student's insertion letters) are excluded
//! from the main-position comparison and reported separately.
//!
//! ```sh
//! cargo run --release --features anarcii --example nat_agreement -- <labels.jsonl>
//! ```

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

use immunum::types::{Chain, Scheme, ALL_CHAINS};
use immunum::{Annotator, Method};

const INSERTION: u16 = 132;
const POSITION_MIN: u16 = 4;
const POSITION_MAX: u16 = 131;

#[derive(serde::Deserialize)]
struct Row {
    sequence: String,
    chain: String,
    labels: Vec<u16>,
}

// The corpus chain as the annotator reads it. V-NAR domains number like a heavy
// V domain (the model itself calls them H), so they read as heavy chains here.
fn corpus_chain(name: &str) -> Chain {
    match name {
        "igh" | "vnar" => Chain::IGH,
        "igk" => Chain::IGK,
        "igl" => Chain::IGL,
        "tca" => Chain::TRA,
        "tcb" => Chain::TRB,
        "tcg" => Chain::TRG,
        "tcd" => Chain::TRD,
        other => panic!("unknown corpus chain '{other}'"),
    }
}

#[derive(Default)]
struct Score {
    sequences: usize,
    numbered: usize,
    failed: usize,
    chain_right: usize,
    span_right: usize,
    teacher_positions: usize,
    matched: usize,
    extra: usize,
    teacher_insertions: usize,
    student_insertions: usize,
    full: usize,
    teacher_empty: usize,
    errors: HashMap<String, usize>,
}

impl Score {
    fn report(&self, name: &str) {
        let position_agreement = if self.teacher_positions > 0 {
            self.matched as f64 / self.teacher_positions as f64
        } else {
            0.0
        };
        let full = if self.sequences > self.failed {
            self.full as f64 / (self.sequences - self.failed) as f64
        } else {
            0.0
        };
        println!(
            "--- {name}: {sequences} sequences, {failed} returned an error",
            sequences = self.sequences,
            failed = self.failed
        );
        println!(
            "    position agreement {position_agreement:.4} ({matched}/{teacher} teacher main positions; {extra} extra student positions)",
            matched = self.matched,
            teacher = self.teacher_positions,
            extra = self.extra
        );
        println!(
            "    numbered span right {span}/{count} ({span_share:.4}), chain right {chain}/{count} ({chain_share:.4}), full agreement {full:.4}",
            span = self.span_right,
            count = self.sequences - self.failed,
            span_share = self.span_right as f64 / (self.sequences - self.failed) as f64,
            chain = self.chain_right,
            chain_share = self.chain_right as f64 / (self.sequences - self.failed) as f64,
        );
        println!(
            "    insertions: {teacher_insertions} teacher rows, {student_insertions} student positions; {teacher_empty} teacher-empty sequences",
            teacher_insertions = self.teacher_insertions,
            student_insertions = self.student_insertions,
            teacher_empty = self.teacher_empty
        );
        let mut errors: Vec<(&String, &usize)> = self.errors.iter().collect();
        errors.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
        for (message, count) in errors.iter().take(3) {
            println!("    error [{count}x] {message}");
        }
    }
}

// One sequence's comparison. The teacher map is IMGT position -> residue for the
// main positions; the student's map comes from the shipping path. The spans are
// the first and last numbered residue index in the sequence.
fn score_row(annotator: &Annotator, row: &Row, score: &mut Score) {
    score.sequences += 1;
    score.teacher_insertions += row
        .labels
        .iter()
        .filter(|label| **label == INSERTION)
        .count();
    let mut teacher: HashMap<u8, char> = HashMap::new();
    let mut span: Option<(usize, usize)> = None;
    for (index, (character, label)) in row.sequence.chars().zip(row.labels.iter()).enumerate() {
        if (POSITION_MIN..=POSITION_MAX).contains(label) {
            teacher.insert((label - POSITION_MIN + 1) as u8, character);
            span = Some(match span {
                Some((start, _)) => (start, index),
                None => (index, index),
            });
        }
    }
    if teacher.is_empty() {
        score.teacher_empty += 1;
    }
    let called_chain = corpus_chain(&row.chain);
    let result = match annotator.number(&row.sequence) {
        Ok(result) => result,
        Err(error) => {
            *score.errors.entry(format!("{error:.80}")).or_insert(0) += 1;
            score.failed += 1;
            return;
        }
    };
    score.numbered += 1;
    if result.chain == called_chain {
        score.chain_right += 1;
    }
    let mut student: HashMap<u8, char> = HashMap::new();
    for (position, character) in result.residues(&row.sequence).expect("numbered residues") {
        if position.insertion.is_some() {
            score.student_insertions += 1;
        } else {
            student.insert(position.number, character);
        }
    }
    let student_span = Some((result.query_start, result.query_end));
    if student_span == span {
        score.span_right += 1;
    }
    let mut matched = 0;
    let mut extra = 0;
    for (number, character) in &student {
        if teacher.get(number) == Some(character) {
            matched += 1;
        }
        if !teacher.contains_key(number) {
            extra += 1;
        }
    }
    score.teacher_positions += teacher.len();
    score.matched += matched;
    score.extra += extra;
    if span.is_some() && student_span == span && extra == 0 && matched == teacher.len() {
        score.full += 1;
    }
}

fn read_rows(path: &str) -> Vec<Row> {
    let handle = BufReader::new(File::open(path).expect("labels file"));
    handle
        .lines()
        .map(|line| serde_json::from_str(&line.expect("line")).expect("valid JSONL row"))
        .collect()
}

fn main() {
    let path = env::args()
        .nth(1)
        .expect("usage: nat_agreement <labels.jsonl>");
    let rows = read_rows(&path);
    println!(
        "scoring {} validation rows from {path} through the shipping NAT path (IMGT, min-confidence 0.0)",
        rows.len()
    );

    let mut infill = Score::default();
    let infill_annotators: HashMap<String, Annotator> =
        ["igh", "igk", "igl", "tca", "tcb", "tcg", "tcd", "vnar"]
            .into_iter()
            .map(|name| {
                (
                    name.to_string(),
                    Annotator::with_method(
                        &[corpus_chain(name)],
                        Scheme::IMGT,
                        Some(0.0),
                        Method::Nat,
                    )
                    .expect("an annotator"),
                )
            })
            .collect();
    let start = Instant::now();
    for row in &rows {
        let annotator = infill_annotators.get(&row.chain).expect("known chain");
        score_row(annotator, row, &mut infill);
    }
    println!(
        "infill mode: {} seq/s",
        rows.len() as f64 / start.elapsed().as_secs_f64()
    );
    infill.report("infill (annotator told the corpus chain)");

    let mut accept_all = Score::default();
    let annotator = Annotator::with_method(ALL_CHAINS, Scheme::IMGT, Some(0.0), Method::Nat)
        .expect("an annotator");
    let start = Instant::now();
    for row in &rows {
        score_row(&annotator, row, &mut accept_all);
    }
    println!(
        "accept-all mode: {} seq/s",
        rows.len() as f64 / start.elapsed().as_secs_f64()
    );
    accept_all.report("accept-all (the model also calls the chain)");
}
