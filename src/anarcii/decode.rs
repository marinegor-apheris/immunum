//! The greedy decode loop: a port of the reference's autoregressive inference.
//!
//! The loop follows the reference's `_predict_numbering`: the encoder runs once on the whole
//! sequence, then the decoder writes one token per step from the token before it, at the
//! position equal to the number of tokens already cached, until it has written the chain
//! call and one label per source token. Neither the reference's source mask (which hides
//! only `<PAD>`, and the input has none) nor its causal mask (one query over the keys at
//! and before it, which a full cache already covers) can change anything for one sequence,
//! so neither is built.
//!
//! # Batches
//!
//! Several sequences decode together as one padded batch. Each is the reference's input
//! `[<SOS>, residues..., <EOS>]`, followed by `<PAD>` up to the batch's width, and a mask
//! keeps every key of the padding out of the encoder's self-attention and out of the
//! decoder's cross-attention (see [`model`](crate::anarcii::model)). Every row then decodes
//! one token per step like a sequence on its own: the rows share nothing but the matrix
//! products, so the token a row writes at a step depends only on that row's input and its
//! own earlier tokens. The batch runs for as many steps as its longest row has input ids; a
//! row's tokens past its own length are computed and thrown away, so each row keeps exactly
//! the one token per input id the reference writes.
//!
//! The chosen tokens and their top logits stay on the device while the steps run, with no
//! read-back between them (a read-back waits for everything queued, which on a GPU costs
//! more than the step itself), and come back in one read after the last step.
//!
//! Each row's tokens and top logits are handed to
//! [`postprocess::number`](crate::anarcii::postprocess::number) (or `align`), which turns
//! them into a numbering.

use std::sync::OnceLock;

use burn::tensor::kind::Int;
use burn::tensor::{Device, Tensor, TensorData};

use crate::alignment::AlignedPosition;
use crate::anarcii::model::{key_mask, Model, MAX_LENGTH};
use crate::anarcii::postprocess;
use crate::anarcii::tokenizer;
use crate::anarcii::weights;
use crate::anarcii::{Failure, ModelKind, ModelNumbering, MAX_SEQUENCE_LENGTH};
use crate::nat::NatDevice;

/// Numbers `sequence` with `kind` as the ANARCII package does, or says why it couldn't.
#[cfg(test)]
pub(crate) fn run(sequence: &str, kind: ModelKind) -> Result<ModelNumbering, Failure> {
    run_on(sequence, kind, NatDevice::Cpu)
}

/// [`run`] on a chosen device.
pub(crate) fn run_on(
    sequence: &str,
    kind: ModelKind,
    on: NatDevice,
) -> Result<ModelNumbering, Failure> {
    number_many(&[sequence], kind, postprocess::number, on)
        .pop()
        .expect("one result per sequence")
}

/// Aligns `sequence` with `kind`, or says why its output is no numbering. Unlike `run`, this
/// applies no rule of the package on the score: a low score is still a numbering, and the
/// annotator compares the confidence it gives with its own minimum.
pub(crate) fn align_on(
    sequence: &str,
    kind: ModelKind,
    on: NatDevice,
) -> Result<ModelNumbering, Failure> {
    number_many(&[sequence], kind, postprocess::align, on)
        .pop()
        .expect("one result per sequence")
}

/// [`run`] for many sequences at once: one result per sequence, in order, each as `run` gives
/// it for that sequence alone.
pub(crate) fn run_many(
    sequences: &[&str],
    kind: ModelKind,
    on: NatDevice,
) -> Vec<Result<ModelNumbering, Failure>> {
    number_many(sequences, kind, postprocess::number, on)
}

/// [`align`] for many sequences at once.
pub(crate) fn align_many(
    sequences: &[&str],
    kind: ModelKind,
    on: NatDevice,
) -> Vec<Result<ModelNumbering, Failure>> {
    number_many(sequences, kind, postprocess::align, on)
}

/// The post-processing step `run` and `align` choose between.
type Postprocessing =
    fn(&[u16], &[u16], &[f32], ModelKind) -> Result<postprocess::Numbering, Failure>;

/// The most sequences one batch holds: on the GPU a bigger batch is cheaper per sequence all
/// the way up (the steps are launch-bound).
const MAX_BATCH: usize = 256;

/// What `run` and `align` share: the model's tokens for every sequence, turned into numberings
/// by `postprocessing`.
///
/// The sequences are decoded sorted by length, in batches of at most [`MAX_BATCH`], so each
/// batch pads little; the results come back in the order of `sequences`.
fn number_many(
    sequences: &[&str],
    kind: ModelKind,
    postprocessing: Postprocessing,
    on: NatDevice,
) -> Vec<Result<ModelNumbering, Failure>> {
    let mut results: Vec<Option<Result<ModelNumbering, Failure>>> =
        (0..sequences.len()).map(|_| None).collect();
    let mut todo: Vec<usize> = Vec::new();
    for (index, sequence) in sequences.iter().enumerate() {
        // The model reads a bounded context, so anything longer is refused before it runs.
        if sequence.len() > MAX_SEQUENCE_LENGTH {
            results[index] = Some(Err(Failure {
                score: 0.0,
                reason: format!("Sequence is longer than {MAX_SEQUENCE_LENGTH} residues."),
            }));
        } else {
            todo.push(index);
        }
    }
    if !todo.is_empty() {
        let device = crate::nat::device_of(on);
        let model = model(kind, on);
        // Stable, so equal lengths keep their order
        todo.sort_by_key(|&index| sequences[index].len());
        for chunk in todo.chunks(MAX_BATCH) {
            // The input ids, `[<SOS>, residues..., <EOS>]`.
            let sources: Vec<Vec<u16>> = chunk
                .iter()
                .map(|&index| tokenizer::encode(sequences[index]))
                .collect();
            let predictions = predict_batch(model, &device, &sources, on, usize::MAX);
            for ((&index, src), (predicted, top_logits)) in
                chunk.iter().zip(&sources).zip(&predictions)
            {
                results[index] = Some(finish(src, predicted, top_logits, kind, postprocessing));
            }
        }
    }
    results
        .into_iter()
        .map(|result| result.expect("every sequence has a result"))
        .collect()
}

/// The numbering the post-processing makes of the tokens the model wrote for `src`.
fn finish(
    src: &[u16],
    predicted: &[u16],
    top_logits: &[f32],
    kind: ModelKind,
    postprocessing: Postprocessing,
) -> Result<ModelNumbering, Failure> {
    let numbering = postprocessing(src, predicted, top_logits, kind)?;
    // One state per numbered residue: the position, or an insertion between positions.
    let states: Vec<AlignedPosition> = numbering
        .numbering
        .iter()
        .filter(|entry| entry.residue != '-')
        .map(|entry| match entry.insertion {
            Some(_) => AlignedPosition::Insertion(),
            None => AlignedPosition::Aligned(entry.position),
        })
        .collect();
    // The reference can report a `query_end` past the last residue it placed when the
    // sequence runs on past IMGT 128. The result's `query_end` is the last numbered residue,
    // so the span and the states agree.
    let query_end = numbering.query_start + states.len().saturating_sub(1);
    Ok(ModelNumbering {
        chain: numbering.chain,
        score: numbering.score,
        query_start: numbering.query_start,
        query_end,
        states,
    })
}

/// The top logit of the first token the model of `kind` writes for each of `sequences`: what the
/// reference's window model scores a window by (see [`window`](crate::anarcii::window)).
pub(crate) fn first_step_tops(sequences: &[&str], kind: ModelKind, on: NatDevice) -> Vec<f32> {
    let mut scores = vec![0.0f32; sequences.len()];
    if sequences.is_empty() {
        return scores;
    }
    let device = crate::nat::device_of(on);
    let model = model(kind, on);
    let mut order: Vec<usize> = (0..sequences.len()).collect();
    order.sort_by_key(|&index| sequences[index].len());
    for chunk in order.chunks(MAX_BATCH) {
        let sources: Vec<Vec<u16>> = chunk
            .iter()
            .map(|&index| tokenizer::encode(sequences[index]))
            .collect();
        for (&index, (_, tops)) in chunk
            .iter()
            .zip(predict_batch(model, &device, &sources, on, 1))
        {
            scores[index] = tops[0];
        }
    }
    scores
}

/// The model of `kind` on `on`, loaded once per process and device and reused for every
/// sequence.
fn model(kind: ModelKind, on: NatDevice) -> &'static Model {
    const EMPTY: OnceLock<Model> = OnceLock::new();
    static CPU: [OnceLock<Model>; 5] = [EMPTY; 5];
    static GPU: [OnceLock<Model>; 5] = [EMPTY; 5];
    let slot = match kind {
        ModelKind::AntibodyAccuracy => 0,
        ModelKind::AntibodySpeed => 1,
        ModelKind::TcrAccuracy => 2,
        ModelKind::TcrSpeed => 3,
        ModelKind::Vnar => 4,
    };
    let models = match on {
        NatDevice::Cpu => &CPU,
        NatDevice::Gpu => &GPU,
    };
    models[slot].get_or_init(|| weights::load(kind, &crate::nat::device_of(on)))
}

/// The width a batch of `longest` input ids is padded to. On the GPU it rounds up to a
/// multiple of 8, so that the encoder and the cross-attention see only a few dozen shapes
/// however the lengths fall (a GPU backend compiles and tunes per shape); on the CPU there is
/// nothing to bound, and the sorted batch pads to its longest row.
fn padded_width(longest: usize, on: NatDevice) -> usize {
    match on {
        NatDevice::Cpu => longest,
        NatDevice::Gpu => longest.next_multiple_of(8).min(MAX_LENGTH),
    }
}

/// The rows a batch of `count` sequences runs with. On the GPU the count rounds up to a power
/// of two, the spare rows copies of the first one, for the same reason as [`padded_width`].
fn padded_rows(count: usize, on: NatDevice) -> usize {
    match on {
        NatDevice::Cpu => count,
        NatDevice::Gpu => count.next_power_of_two(),
    }
}

/// What the model writes for each of the input ids `sources`: the id of the token it chose at
/// every step, the chain call first, and the top logit of every step beside it. Row `i`'s
/// lists have `sources[i].len()` entries, as if it had been decoded alone.
fn predict_batch(
    model: &Model,
    device: &Device,
    sources: &[Vec<u16>],
    on: NatDevice,
    max_steps: usize,
) -> Vec<(Vec<u16>, Vec<f32>)> {
    let count = sources.len();
    let lengths: Vec<usize> = sources
        .iter()
        .map(|source| source.len().min(max_steps))
        .collect();
    // The reference decodes one token per input id, so the longest row decides the steps.
    let steps = *lengths.iter().max().expect("a batch is never empty");
    let source_lengths: Vec<usize> = sources.iter().map(Vec::len).collect();
    let width = padded_width(
        source_lengths
            .iter()
            .copied()
            .max()
            .expect("a batch is never empty"),
        on,
    );
    let rows = padded_rows(count, on);

    // Row `i` is `sources[i]` and then `<PAD>`; a spare row repeats row 0.
    let mut ids = vec![i64::from(tokenizer::PAD); rows * width];
    let source_of = |row: usize| if row < count { row } else { 0 };
    for row in 0..rows {
        for (slot, &id) in ids[row * width..].iter_mut().zip(&sources[source_of(row)]) {
            *slot = i64::from(id);
        }
    }
    let src = Tensor::<2, Int>::from_ints(TensorData::new(ids, [rows, width]), device);

    // A batch whose rows all fill its width has no padding, and so no mask: that is exactly
    // what one sequence on its own runs.
    let padded = (0..rows).any(|row| source_lengths[source_of(row)] < width);
    let (enc_src, mut state) = if padded {
        let real: Vec<usize> = (0..rows)
            .map(|row| source_lengths[source_of(row)])
            .collect();
        let mask = key_mask(&real, width, device);
        let enc_src = model.encode_masked(src.clone(), &mask);
        let state = model.decoder_state_masked(&enc_src, mask);
        (enc_src, state)
    } else {
        let enc_src = model.encode(src.clone());
        let state = model.decoder_state(&enc_src);
        (enc_src, state)
    };
    drop(enc_src);

    // Every step reads the token the step before chose, at the position equal to the number
    // of tokens already cached; the first step reads `<SOS>`.
    let mut input = src.slice([0..rows, 0..1]);
    let mut tokens = Vec::with_capacity(steps);
    let mut tops = Vec::with_capacity(steps);
    for _ in 0..steps {
        let logits = model.decode_step(input, &mut state);
        // The largest logit over the output tokens, and the token it belongs to.
        let (top, token) = logits.max_dim_with_indices(2);
        let token = token.squeeze_dims::<2>(&[2]);
        tops.push(top.squeeze_dims::<2>(&[2]));
        input = token.clone();
        tokens.push(token);
    }
    // The one read-back: [rows, steps] of each
    let tokens: Vec<i64> = Tensor::cat(tokens, 1)
        .into_data()
        .convert::<i64>()
        .try_to_vec::<i64>()
        .expect("integer token ids");
    let tops: Vec<f32> = Tensor::cat(tops, 1)
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .expect("float logits");

    (0..count)
        .map(|row| {
            let own = row * steps..row * steps + lengths[row];
            (
                tokens[own.clone()].iter().map(|&id| id as u16).collect(),
                tops[own].to_vec(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anarcii::postprocess::NumberingEntry;
    use crate::anarcii::tokenizer::ChainLetter;

    /// What the reference numbered for one sequence, as `scripts/anarcii_golden.py` wrote
    /// it to `fixtures/anarcii_golden.jsonl`.
    struct Golden {
        name: String,
        sequence: String,
        /// The chain the reference called, `None` when it could not number the sequence.
        chain: Option<ChainLetter>,
        score: f32,
        query_start: usize,
        query_end: usize,
        /// Every IMGT position with its residue, `'-'` where the reference left a gap.
        numbering: Vec<(String, char)>,
    }

    fn read_golden(name: &str) -> Golden {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/anarcii_golden.jsonl");
        let text = std::fs::read_to_string(&path).expect("the golden file to read");
        let line = text
            .lines()
            .find(|line| line.starts_with(&format!("{{\"name\":\"{name}\",")))
            .unwrap_or_else(|| panic!("{name} is not in the golden file"));
        let value: serde_json::Value = serde_json::from_str(line).expect("one JSON object");
        let numbering = value["numbering"]
            .as_array()
            .expect("`numbering` to be a list")
            .iter()
            .map(|entry| {
                let residue = entry[1].as_str().expect("a residue");
                assert_eq!(residue.len(), 1, "{name}: {residue}");
                (
                    entry[0].as_str().expect("a position label").to_string(),
                    residue.chars().next().unwrap(),
                )
            })
            .collect();
        Golden {
            name: name.to_string(),
            sequence: value["sequence"].as_str().expect("a sequence").to_string(),
            chain: match value["chain"].as_str().expect("a chain") {
                "H" => Some(ChainLetter::H),
                "K" => Some(ChainLetter::K),
                "L" => Some(ChainLetter::L),
                // The reference writes `F` for a sequence it could not number
                _ => None,
            },
            score: value["score"].as_f64().expect("a score") as f32,
            query_start: value["query_start"].as_u64().expect("a start") as usize,
            query_end: value["query_end"].as_u64().expect("an end") as usize,
            numbering,
        }
    }

    /// The position of a label such as `111A`.
    fn position(label: &str) -> u8 {
        label
            .trim_end_matches(char::is_alphabetic)
            .parse()
            .unwrap_or_else(|error| panic!("{label}: {error}"))
    }

    /// The insertion letter of a label such as `111A`.
    fn insertion(label: &str) -> Option<crate::types::InsertionCode> {
        label.trim_start_matches(char::is_numeric).parse().ok()
    }

    /// Numbers `golden`'s sequence through the whole chain, and checks it against the
    /// reference: the chain, the score, the stretch of the sequence that is numbered, and
    /// every position of the numbering with its insertion letter and its residue or gap.
    fn assert_matches_reference(golden: &Golden) {
        let result = run(&golden.sequence, ModelKind::AntibodyAccuracy)
            .unwrap_or_else(|failure| panic!("{}: {}", golden.name, failure.reason));

        let chain = golden
            .chain
            .unwrap_or_else(|| panic!("{}: the reference could not number it", golden.name));
        assert_eq!(result.chain, chain.into(), "{}", golden.name);
        assert!(
            (result.score - golden.score).abs() < 0.01,
            "{}: score {}, the reference {}",
            golden.name,
            result.score,
            golden.score
        );
        assert_eq!(result.query_start, golden.query_start, "{}", golden.name);
        assert_eq!(result.query_end, golden.query_end, "{}", golden.name);

        let kind = ModelKind::AntibodyAccuracy;
        let src = tokenizer::encode(&golden.sequence);
        let (predicted, top_logits) = predict_batch(
            &model(kind, NatDevice::Cpu),
            &weights::device(),
            &[src.clone()],
            NatDevice::Cpu,
            usize::MAX,
        )
        .pop()
        .expect("one row");
        let numbering =
            postprocess::number(&src, &predicted, &top_logits, kind).expect("a numbering");
        assert_eq!(
            numbering.numbering.len(),
            golden.numbering.len(),
            "{}",
            golden.name
        );
        for (entry, (label, residue)) in numbering.numbering.iter().zip(&golden.numbering) {
            assert_eq!(
                entry,
                &NumberingEntry {
                    position: position(label),
                    insertion: insertion(label),
                    residue: *residue,
                },
                "{}: at {}",
                golden.name,
                label
            );
        }
    }

    #[test]
    fn heavy_chains_match_the_reference() {
        for name in ["H0", "H1", "H2"] {
            assert_matches_reference(&read_golden(name));
        }
    }

    #[test]
    fn kappa_chains_match_the_reference() {
        for name in ["K0", "K1", "K2"] {
            assert_matches_reference(&read_golden(name));
        }
    }

    #[test]
    fn lambda_chains_match_the_reference() {
        for name in ["L0", "L1", "L2"] {
            assert_matches_reference(&read_golden(name));
        }
    }

    #[test]
    fn truncated_and_padded_chains_match_the_reference() {
        for name in [
            "heavy_n_truncated",
            "heavy_c_truncated",
            "kappa_c_truncated",
            "lambda_n_truncated",
            "heavy_padded",
            "kappa_padded",
        ] {
            assert_matches_reference(&read_golden(name));
        }
    }

    #[test]
    fn a_sequence_past_the_model_limit_is_refused_before_the_model_runs() {
        let numbered = read_golden("H0");
        let sequence = format!("{}{}", numbered.sequence, "G".repeat(MAX_SEQUENCE_LENGTH));

        let failure =
            run(&sequence, ModelKind::AntibodyAccuracy).expect_err("a sequence past the limit");

        assert_eq!(failure.score, 0.0);
        assert!(
            failure.reason.contains(&MAX_SEQUENCE_LENGTH.to_string()),
            "{}",
            failure.reason
        );
    }
}
