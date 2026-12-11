//! The greedy decode loop: a port of the reference's autoregressive inference.
//!
//! The loop follows the reference's `_predict_numbering`: the encoder runs once on the whole
//! sequence, then the decoder writes one token per step from the token before it, at the
//! position equal to the number of tokens already cached, until it has written the chain
//! call and one label per source token. Neither the reference's source mask (which hides
//! only `<PAD>`, and the input has none) nor its causal mask (one query over the keys at
//! and before it, which a full cache already covers) can change anything, so neither is
//! built.
//!
//! The token ids and their top logits are handed to
//! [`postprocess::number`](crate::anarcii::postprocess::number), which turns them into a
//! numbering.

use std::sync::OnceLock;

use burn::tensor::kind::Int;
use burn::tensor::{Device, Tensor, TensorData};

use crate::alignment::AlignedPosition;
use crate::anarcii::model::Model;
use crate::anarcii::postprocess;
use crate::anarcii::tokenizer;
use crate::anarcii::weights;
use crate::anarcii::{Failure, ModelKind, ModelNumbering, MAX_SEQUENCE_LENGTH};

/// Numbers `sequence` with `kind` as the ANARCII package does, or says why it couldn't.
pub(crate) fn run(sequence: &str, kind: ModelKind) -> Result<ModelNumbering, Failure> {
    number_with(sequence, kind, postprocess::number)
}

/// Aligns `sequence` with `kind`, or says why its output is no numbering. Unlike `run`, this
/// applies no rule of the package on the score: a low score is still a numbering, and the
/// annotator compares the confidence it gives with its own minimum.
pub(crate) fn align(sequence: &str, kind: ModelKind) -> Result<ModelNumbering, Failure> {
    number_with(sequence, kind, postprocess::align)
}

/// The post-processing step `run` and `align` choose between.
type Postprocessing =
    fn(&[u16], &[u16], &[f32], ModelKind) -> Result<postprocess::Numbering, Failure>;

/// What `run` and `align` share: the model's tokens for `sequence`, turned into a numbering by
/// `postprocessing`.
fn number_with(
    sequence: &str,
    kind: ModelKind,
    postprocessing: Postprocessing,
) -> Result<ModelNumbering, Failure> {
    // The model reads a bounded context, so anything longer is refused before it runs.
    if sequence.len() > MAX_SEQUENCE_LENGTH {
        return Err(Failure {
            score: 0.0,
            reason: format!("Sequence is longer than {MAX_SEQUENCE_LENGTH} residues."),
        });
    }

    let device = weights::device();
    let model = model(kind, &device);

    // The input ids, `[<SOS>, residues..., <EOS>]`.
    let src = tokenizer::encode(sequence);
    let (predicted, top_logits) = predict(model, &device, &src);
    let numbering = postprocessing(&src, &predicted, &top_logits, kind)?;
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

/// The model of `kind`, loaded once per process and reused for every sequence.
fn model(kind: ModelKind, device: &Device) -> &'static Model {
    static ANTIBODY_ACCURACY: OnceLock<Model> = OnceLock::new();
    static ANTIBODY_SPEED: OnceLock<Model> = OnceLock::new();
    static TCR_ACCURACY: OnceLock<Model> = OnceLock::new();
    static TCR_SPEED: OnceLock<Model> = OnceLock::new();
    static VNAR: OnceLock<Model> = OnceLock::new();
    match kind {
        ModelKind::AntibodyAccuracy => {
            ANTIBODY_ACCURACY.get_or_init(|| weights::load(kind, device))
        }
        ModelKind::AntibodySpeed => ANTIBODY_SPEED.get_or_init(|| weights::load(kind, device)),
        ModelKind::TcrAccuracy => TCR_ACCURACY.get_or_init(|| weights::load(kind, device)),
        ModelKind::TcrSpeed => TCR_SPEED.get_or_init(|| weights::load(kind, device)),
        ModelKind::Vnar => VNAR.get_or_init(|| weights::load(kind, device)),
    }
}

/// What the model writes for the input ids `src`: the id of the token it chose at every
/// step, the chain call first, and the top logit of every step beside it.
fn predict(model: &Model, device: &Device, src: &[u16]) -> (Vec<u16>, Vec<f32>) {
    let ids: Vec<i64> = src.iter().map(|&id| i64::from(id)).collect();
    let src = Tensor::<2, Int>::from_ints(TensorData::new(ids, [1, src.len()]), device);
    let enc_src = model.encode(src.clone());
    let mut state = model.decoder_state(&enc_src);

    // The reference decodes one token per input id: the chain call, then one label per
    // source token. Every step reads the token the step before chose, at the position
    // equal to the number of tokens already cached; the first step reads `src[0]`.
    let steps = src.dims()[1];
    let mut input = src.slice([0..1, 0..1]);
    let mut predicted = Vec::with_capacity(steps);
    let mut top_logits = Vec::with_capacity(steps);
    for _ in 0..steps {
        let logits = model.decode_step(input, &mut state);
        // The largest logit over the output tokens, and the token it belongs to.
        let (top, token) = logits.max_dim_with_indices(2);
        predicted.push(token.clone().squeeze_dims::<2>(&[2]).into_scalar());
        top_logits.push(top.squeeze_dims::<2>(&[2]).into_scalar());
        input = token.squeeze_dims::<2>(&[2]);
    }
    (predicted, top_logits)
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
    fn insertion(label: &str) -> Option<char> {
        label.chars().find(|character| character.is_alphabetic())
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
        let (predicted, top_logits) = predict(
            &weights::load(kind, &weights::device()),
            &weights::device(),
            &src,
        );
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
