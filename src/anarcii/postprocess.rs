//! Per-sequence post-processing of the model's predicted tokens into a numbering.
//!
//! Port of the second half of the reference's `ModelRunner._predict_numbering` (steps 5A to
//! 5F and 6): the score and its cut-off, the walk over the labels that pairs each one with
//! the residue it belongs to, the expansion of insertion runs, and the forward fill, back
//! fill and gap filling that leave a full numbering from position 1 to 128.

use std::collections::HashSet;

use crate::anarcii::tokenizer::{self, residue_letter, OutputToken};
use crate::anarcii::ModelKind;
use crate::types::{Chain, InsertionCode};

/// The fewest steps that must count towards the score before their mean logit is one: the
/// chain call and the numbered positions together.
const MIN_NUMBERED: usize = 50;

/// Whether a predicted token counts towards the score: the reference's `integer_mask`,
/// which leaves out only `<PAD>`, `<SOS>`, `<SKIP>` and the insertion token, so the chain
/// call counts too.
fn counts_toward_score(token: u16) -> bool {
    !matches!(
        token,
        tokenizer::PAD | tokenizer::SOS | tokenizer::SKIP | tokenizer::INSERTION
    )
}

/// A numbering the model produced for one sequence.
#[derive(Debug, PartialEq)]
pub(crate) struct Numbering {
    /// The chain the model called: `H`, `K` or `L`.
    pub chain: Chain,
    /// Mean of the top logits of the counted steps, as the reference picks them: see
    /// [`number`].
    pub score: f32,
    /// 0-based index of the first numbered residue in the sequence.
    pub query_start: usize,
    /// 0-based index of the last numbered residue in the sequence.
    pub query_end: usize,
    /// One entry per numbered position, including the gaps the reference fills in.
    pub numbering: Vec<NumberingEntry>,
}

/// One entry of a numbering: the residue at an IMGT position, or a filled-in gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct NumberingEntry {
    /// The IMGT position, 1 to 128.
    pub position: u8,
    /// The insertion letter, `None` when the position has no insertion.
    pub insertion: Option<InsertionCode>,
    /// The residue letter, or `'-'` for a gap the reference filled in.
    pub residue: char,
}

/// A sequence the model could not number, with the score it computed and a short reason,
/// as the reference reports it.
#[derive(Debug, PartialEq)]
pub(crate) struct Failure {
    /// The score computed for the sequence, or 0 when fewer than
    /// [`MIN_NUMBERED`] steps counted.
    pub score: f32,
    /// Why the numbering failed.
    pub reason: String,
}

/// Turns what the model produced for one sequence into a numbering, or a failure.
///
/// `src` is the input ids as [`encode`](crate::anarcii::tokenizer::encode) produced them,
/// with no padding: `[<SOS>, residues, <EOS>]`. `predicted` holds one token id per decode
/// step: the chain call first, then one label per source token (the reference's
/// `max_input[:, 1:]`). `top_logits` holds, for each of those steps, the value of the
/// logit the model gave its token (the reference's `scores` row).
pub(crate) fn number(
    src: &[u16],
    predicted: &[u16],
    top_logits: &[f32],
    kind: ModelKind,
) -> Result<Numbering, Failure> {
    build(src, predicted, top_logits, kind, true)
}

/// The same numbering without the reference's rules on the score. A low score is no failure
/// here: the score is still reported, and the annotator compares the confidence it gives with
/// its own minimum. What is still a failure is an output that is no numbering, such as no
/// chain call, a position numbered twice, or no position at all.
pub(crate) fn align(
    src: &[u16],
    predicted: &[u16],
    top_logits: &[f32],
    kind: ModelKind,
) -> Result<Numbering, Failure> {
    build(src, predicted, top_logits, kind, false)
}

// `refuse_low_scores` is the difference between `number` and `align`: whether the reference's
// rules on the score refuse the sequence.
fn build(
    src: &[u16],
    predicted: &[u16],
    top_logits: &[f32],
    kind: ModelKind,
    refuse_low_scores: bool,
) -> Result<Numbering, Failure> {
    // The model writes one token per decode step: the chain call plus one label per source
    // token, each with its top logit.
    if src.len() < 2 || predicted.len() != src.len() || top_logits.len() != predicted.len() {
        return Err(Failure {
            score: 0.0,
            reason: "Model output has the wrong shape.".to_string(),
        });
    }

    // The residues between the bookends. The reference indexes the full target, which
    // starts with the input's <SOS> and the chain call: the token at index `seq_position`
    // labels the residue at `seq_position - 2` (0-based), so `predicted[seq_position - 1]`
    // and `src[seq_position - 1]` are read throughout.
    let residues_len = src.len() - 2;

    // Where the numbering ends: the first <EOS> the model writes, but never past the step
    // after the sequence's own <EOS>. With no predicted <EOS> the reference searches the
    // whole unpadded target, which lands on that same step.
    let first_eos = predicted
        .iter()
        .position(|&token| token == tokenizer::EOS)
        .map_or(residues_len + 2, |index| index + 1);
    let eos_position = first_eos.min(residues_len + 2);

    // ### 5A   Check the score is valid: the mean top logit over the steps before the end
    // of the numbering whose token counts: a position, or the chain call.
    //
    // The reference reads each token at its index in the target but adds the score at that
    // same index, although its score row starts one step before the target's predictions
    // do. The score added for a token is therefore the top logit of the step that
    // predicted the next token, and the last one is the logit of the step that predicted
    // `<EOS>`. Both are kept, so the score is the reference's to the last digit.
    let mut score_sum = 0.0;
    let mut numbered = 0;
    let mut positions = 0;
    for index in 1..eos_position {
        if counts_toward_score(predicted[index - 1]) {
            score_sum += top_logits[index];
            numbered += 1;
        }
        if matches!(
            OutputToken::from_id(predicted[index - 1], kind),
            Some(OutputToken::Position(_))
        ) {
            positions += 1;
        }
    }
    // The reference gives a score of 0 to a numbering with too few counted steps. Without its
    // rules, the mean is reported whatever the count, as long as there is one.
    let score = if numbered >= MIN_NUMBERED {
        score_sum / numbered as f32
    } else if refuse_low_scores || numbered == 0 {
        0.0
    } else {
        score_sum / numbered as f32
    };
    if refuse_low_scores && score < kind.cutoff_score() {
        return Err(Failure {
            score,
            reason: if numbered >= MIN_NUMBERED {
                "Score less than cut off."
            } else {
                "Less than 50 non insertion residues numbered."
            }
            .to_string(),
        });
    }
    // The walk below needs one numbered position to start from. The reference never gets here
    // without one, because its rules on the score refuse such an output first.
    if !refuse_low_scores && positions == 0 {
        return Err(Failure {
            score,
            reason: "Model predicted no position.".to_string(),
        });
    }

    // The chain call is the first step. The reference records it verbatim, but a chain
    // type is needed here, so a call that is not a chain letter fails.
    let chain = match OutputToken::from_id(predicted[0], kind).and_then(OutputToken::chain) {
        Some(chain) => chain,
        None => {
            return Err(Failure {
                score,
                reason: "Could not apply numbering: model did not predict a chain type."
                    .to_string(),
            })
        }
    };

    // ### 5B   Walk the labels and build the numbering.
    let mut residues: Vec<char> = Vec::with_capacity(residues_len);
    let mut nums: Vec<(u8, Option<InsertionCode>)> = Vec::with_capacity(residues_len);
    let mut backfill_residues: Vec<char> = Vec::new();

    let mut started = false;
    let mut in_x_run = false;
    let mut x_count = 0;
    let mut start_index: Option<usize> = None;
    let mut end_index: Option<usize> = None;
    // A label the reference cannot convert: its `int()` or `build_inward_list` raises,
    // which it turns into a failure.
    let mut failure: Option<String> = None;

    for seq_position in 2..eos_position {
        let token = OutputToken::from_id(predicted[seq_position - 1], kind);
        let source_token = src[seq_position - 1];

        if source_token == tokenizer::EOS {
            // Break at the sequence's own <EOS>: the numbered residues end one label
            // earlier, hence the -3 for the shift of the register (<SOS>, chain call and
            // the zero-based count). `src` is bookended, so the first checkable position
            // is 3 and this cannot underflow.
            end_index = Some(seq_position - 3);
            break;
        }

        match token {
            // Break at a <SKIP> once numbering has started: the residue it labels is not
            // numbered, so the last numbered residue is one before it.
            Some(OutputToken::Skip) if started => {
                end_index = Some(seq_position - 3);
                break;
            }
            // A <SKIP> before numbering starts: keep the residue to back fill with later.
            Some(OutputToken::Skip) => {
                backfill_residues.push(residue_letter(source_token));
                continue;
            }
            // An insertion call: remember the run until an integer closes it.
            Some(OutputToken::Insertion) => {
                x_count += 1;
                in_x_run = true;
            }
            // The first position after a run of insertions: expand the run into labels
            // between the position before the run and this one.
            Some(OutputToken::Position(end_num)) if in_x_run => {
                // The position before the run, which bookends it. A run that started right
                // after the chain call has the chain call here, so it fails.
                let start_token = predicted[seq_position - x_count - 2];
                match OutputToken::from_id(start_token, kind) {
                    Some(OutputToken::Position(start_num)) => {
                        match build_inward_list(x_count, start_num, end_num) {
                            Ok(construction) => {
                                // The reference assigns the construction over the slots
                                // the X run left open, which are past the end of `nums`.
                                nums.extend(construction);
                                nums.push((end_num, None));
                                in_x_run = false;
                                x_count = 0;
                            }
                            Err(message) => {
                                failure = Some(format!("Could not apply numbering: {message}"));
                                break;
                            }
                        }
                    }
                    _ => {
                        failure = Some(format!(
                            "Could not apply numbering: invalid literal for int() with \
                             base 10: '{}'",
                            OutputToken::from_id(start_token, kind)
                                .map_or("an invalid id".to_string(), |token| format!("{token}")),
                        ));
                        break;
                    }
                }
            }
            // A position label, appended as is.
            Some(OutputToken::Position(num)) => nums.push((num, None)),
            // Anything else (a repeated chain call, <PAD>) is not a label: the reference's
            // `int()` fails on it and the numbering fails.
            _ => {
                failure = Some(match token {
                    Some(token) => format!(
                        "Could not apply numbering: invalid literal for int() with base \
                         10: '{token}'"
                    ),
                    None => "Could not apply numbering: invalid token id.".to_string(),
                });
                break;
            }
        }

        // The residue the label belongs to, appended after the label is dealt with. The
        // <SKIP> arm above `continue`s past this, so a skipped residue is not numbered.
        residues.push(residue_letter(source_token));
        if !started {
            start_index = Some(seq_position - 2);
        }
        started = true;
    }

    if let Some(reason) = failure {
        return Err(Failure { score, reason });
    }

    // The end index, unless the walk broke with one already. The reference writes
    // `if not end_index`, which also treats 0 as unset.
    let mut end_index = match end_index {
        Some(index) if index != 0 => index,
        _ => eos_position - 3,
    };

    // Duplicate labels fail: the reference compares (position, insertion) pairs.
    if nums.iter().copied().collect::<HashSet<_>>().len() != nums.len() {
        return Err(Failure {
            score,
            reason: "Model predicted duplicate numbers".to_string(),
        });
    }

    // ### 5C   Forward fill: when the model stopped numbering before the end of the
    // sequence but close to it, continue numbering from its last position. That last
    // position is 128 for a heavy chain and the reference's TCR `A` and `G` chains, and 127
    // otherwise.
    let fill_to = if matches!(chain, Chain::IGH | Chain::TRA | Chain::TRG) {
        128
    } else {
        127
    };
    // The label before the end of the numbering is the position to continue from; a
    // non-position there leaves the numbering alone.
    let last_predicted = match OutputToken::from_id(predicted[eos_position - 2], kind) {
        Some(OutputToken::Position(position)) => Some(position),
        _ => None,
    };
    if let Some(last_predicted) = last_predicted {
        if last_predicted != fill_to
            && last_predicted > 119
            && src[eos_position - 1] != tokenizer::EOS
            && src[eos_position - 1] != tokenizer::PAD
        {
            // How many positions are missing, and how much sequence is left to number. A
            // light chain numbered all the way to 128 has nothing missing.
            let missing_count = usize::from(fill_to).saturating_sub(usize::from(last_predicted));
            let sequence_left = residues_len + 2 - eos_position;
            let take = missing_count.min(sequence_left);
            let missing_nums: Vec<(u8, Option<InsertionCode>)> = (last_predicted + 1..=fill_to)
                .take(sequence_left)
                .map(|position| (position, None))
                .collect();
            let missing_residues: Vec<char> = src[eos_position - 1..eos_position - 1 + take]
                .iter()
                .map(|&id| residue_letter(id))
                .collect();
            nums.extend(missing_nums.iter().copied());
            residues.extend(missing_residues);
            end_index += missing_nums.len();
        }
    }

    // The first and last labels must be integers. Every label here is an integer by
    // construction, so only a numbering with no labels at all can fail this.
    let Some(&(first_num, _)) = nums.first() else {
        return Err(Failure {
            score,
            reason: "Could not apply numbering: list index out of range".to_string(),
        });
    };

    // ### 5D   Back fill: when numbering starts a little into the sequence and there are
    // skipped residues before it, hand the first positions to them. Only the first few
    // positions are worth back filling, hence the bound of 9.
    if first_num > 1 && first_num < 9 && !backfill_residues.is_empty() {
        // The positions below first_num, keeping only as many as there are skipped
        // residues to number: the last of them, closest to the numbering.
        let take = backfill_residues.len().min(usize::from(first_num) - 1);
        let vals = first_num - take as u8..first_num;
        let backfilled: Vec<char> = backfill_residues[backfill_residues.len() - take..].to_vec();
        nums.splice(..0, vals.map(|position| (position, None)));
        residues.splice(..0, backfilled);
        if let Some(start) = start_index {
            start_index = Some(start - take);
        }
    }

    // ### 5E   Fill the positions below the first one with gaps: the numbering always
    // starts at 1.
    let first_num = nums.first().map_or(0, |&(num, _)| num);
    for position in (1..first_num).rev() {
        nums.insert(0, (position, None));
        residues.insert(0, '-');
    }

    // ### 5F   Fill the gaps in the middle: 91, 93 becomes 91, 92, 93.
    let mut index = 1;
    while index < nums.len() {
        if nums[index].0 > nums[index - 1].0 + 1 {
            nums.insert(index, (nums[index - 1].0 + 1, None));
            residues.insert(index, '-');
        } else {
            index += 1;
        }
    }

    // And fill up to 128, so every position from 1 to 128 is present.
    let last_num = nums.last().map_or(0, |&(num, _)| num);
    for position in last_num + 1..=128 {
        nums.push((position, None));
        residues.push('-');
    }

    // A successful score numbered at least one residue, so its start is known.
    let Some(query_start) = start_index else {
        return Err(Failure {
            score,
            reason: "Could not apply numbering: list index out of range".to_string(),
        });
    };

    // ### 6   The result: pair each label with its residue. The reference zips the two
    // lists, which go out of step when the model left an insertion run unterminated: the
    // run's residues take the positions after the last label, and the tail of the labels
    // is dropped.
    let numbering = nums
        .into_iter()
        .zip(residues)
        .map(|((position, insertion), residue)| NumberingEntry {
            position,
            insertion,
            residue,
        })
        .collect();

    Ok(Numbering {
        chain,
        score,
        query_start,
        query_end: end_index,
        numbering,
    })
}

/// The positions an insertion run is numbered from: the third residue of each CDR.
pub(crate) const CDR_INSERTION_STARTS: [u8; 3] = [32, 60, 111];

/// The position ranges of the CDRs, where insertions are numbered inward between the two
/// positions around the run.
pub(crate) const CDR_RANGES: [(u8, u8); 3] = [(27, 38), (56, 65), (105, 117)];

/// The code of an insertion label: the reference's alphabet is `A` to `Z`, then `AA` to `ZZ`,
/// and a run longer than 52 starts it again.
fn insertion_letter(index: usize) -> InsertionCode {
    InsertionCode::from_index(index)
}

/// The labels for a run of `length` insertion tokens between the positions `start_num` and
/// `end_num`: `44A`, `44B`, `44C` outside a CDR, `111A`, `112B`, `112A` inside one.
///
/// Port of the reference's `build_inward_list`.
fn build_inward_list(
    length: usize,
    start_num: u8,
    end_num: u8,
) -> Result<Vec<(u8, Option<InsertionCode>)>, &'static str> {
    if CDR_INSERTION_STARTS.contains(&start_num) {
        // Inside a CDR the letters run inward: the first half of the run carries
        // `start_num` and the second half `end_num`, mirrored so the letters rise towards
        // the middle. An uneven length hands the middle letter to `end_num`.
        let midpoint = length / 2;
        let mut labels = Vec::with_capacity(length);
        for index in 0..midpoint {
            labels.push((start_num, Some(insertion_letter(index))));
        }
        for index in midpoint..length {
            let letter = if length % 2 == 1 {
                midpoint * 2 - index
            } else {
                midpoint * 2 - (index + 1)
            };
            labels.push((end_num, Some(insertion_letter(letter))));
        }
        Ok(labels)
    } else if CDR_RANGES
        .iter()
        .any(|&(start, end)| (start..=end).contains(&start_num))
    {
        Err("Forbidden cdr insertion predicted.")
    } else if (1..=128).contains(&start_num) {
        // Outside the CDRs every insertion continues the position before the run.
        Ok((0..length)
            .map(|index| (start_num, Some(insertion_letter(index))))
            .collect())
    } else {
        Err("Error in converting predicted insertions labels.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anarcii::tokenizer::{encode, ChainLetter};

    /// A one-entry numbering for assertions.
    fn entry(position: u8, insertion: Option<InsertionCode>, residue: char) -> NumberingEntry {
        NumberingEntry {
            position,
            insertion,
            residue,
        }
    }

    const ANTIBODY: ModelKind = ModelKind::AntibodyAccuracy;

    /// The predicted token ids for an antibody model: `chain` then `labels`, padded with
    /// `<EOS>` to one token per decode step of `src`.
    fn predicted(chain: OutputToken, labels: &[OutputToken], src: &[u16]) -> Vec<u16> {
        predicted_for(chain, labels, src, ANTIBODY)
    }

    /// The predicted token ids for `kind`.
    fn predicted_for(
        chain: OutputToken,
        labels: &[OutputToken],
        src: &[u16],
        kind: ModelKind,
    ) -> Vec<u16> {
        let mut tokens = vec![chain];
        tokens.extend_from_slice(labels);
        tokens.resize(src.len(), OutputToken::End);
        tokens.iter().map(|&token| token.id(kind)).collect()
    }

    /// `number` with the antibody accuracy model, which most tests exercise.
    fn number(src: &[u16], predicted: &[u16], top_logits: &[f32]) -> Result<Numbering, Failure> {
        super::number(src, predicted, top_logits, ANTIBODY)
    }

    /// `align` with the antibody accuracy model.
    fn align(src: &[u16], predicted: &[u16], top_logits: &[f32]) -> Result<Numbering, Failure> {
        super::align(src, predicted, top_logits, ANTIBODY)
    }

    /// Top logits, all `logit`, one per decode step.
    fn logits(len: usize, logit: f32) -> Vec<f32> {
        vec![logit; len]
    }

    #[test]
    fn a_complete_numbering_passes_through() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("a complete numbering");

        assert_eq!(numbering.chain, Chain::IGH);
        assert_eq!(numbering.score, 20.0);
        assert_eq!(numbering.query_start, 0);
        assert_eq!(numbering.query_end, 59);
        // 60 numbered residues, then gaps up to 128.
        assert_eq!(numbering.numbering.len(), 128);
        assert_eq!(numbering.numbering[0], entry(1, None, 'A'));
        assert_eq!(numbering.numbering[59], entry(60, None, 'A'));
        assert_eq!(numbering.numbering[60], entry(61, None, '-'));
        assert_eq!(numbering.numbering[127], entry(128, None, '-'));
    }

    #[test]
    fn a_kappa_chain_forward_fills_only_to_127() {
        // The model stops at 124 with residues left: a kappa chain is forward filled to
        // 127, and position 128 stays a gap. (The chain does not change the fill up to
        // 128, which the reference does for every chain.)
        let sequence = "A".repeat(130);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=124).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::K), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("a complete numbering");

        assert_eq!(numbering.chain, Chain::IGK);
        assert_eq!(numbering.query_end, 126);
        assert_eq!(numbering.numbering[123], entry(124, None, 'A'));
        assert_eq!(numbering.numbering[126], entry(127, None, 'A'));
        assert_eq!(numbering.numbering[127], entry(128, None, '-'));
        assert_eq!(numbering.numbering.len(), 128);
    }

    #[test]
    fn flanking_skips_are_back_and_forward_filled() {
        let sequence = "QQQQ".to_string() + &"A".repeat(55) + "QQQ";
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = vec![OutputToken::Skip; 4];
        labels.extend((2..=56).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::L), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0)).expect("skipped flanks");

        assert_eq!(numbering.chain, Chain::IGL);
        // One of the four skipped residues is numbered 1, the rest stay outside.
        assert_eq!(numbering.query_start, 3);
        assert_eq!(numbering.query_end, 58);
        assert_eq!(numbering.numbering[0], entry(1, None, 'Q'));
        assert_eq!(numbering.numbering[1], entry(2, None, 'A'));
        assert_eq!(numbering.numbering[55], entry(56, None, 'A'));
        assert_eq!(numbering.numbering[56], entry(57, None, '-'));
    }

    #[test]
    fn an_insertion_run_in_cdr3_is_expanded_inward() {
        // Five insertions between 111 and 112: 111A, 111B, 112C, 112B, 112A.
        let sequence = "A".repeat(121);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=111).map(OutputToken::Position).collect();
        labels.extend(vec![OutputToken::Insertion; 5]);
        labels.extend((112..=116).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("an insertion run in CDR3");

        assert_eq!(numbering.numbering[110], entry(111, None, 'A'));
        assert_eq!(
            numbering.numbering[111],
            entry(111, Some(InsertionCode::One('A')), 'A')
        );
        assert_eq!(
            numbering.numbering[112],
            entry(111, Some(InsertionCode::One('B')), 'A')
        );
        assert_eq!(
            numbering.numbering[113],
            entry(112, Some(InsertionCode::One('C')), 'A')
        );
        assert_eq!(
            numbering.numbering[114],
            entry(112, Some(InsertionCode::One('B')), 'A')
        );
        assert_eq!(
            numbering.numbering[115],
            entry(112, Some(InsertionCode::One('A')), 'A')
        );
        assert_eq!(numbering.numbering[116], entry(112, None, 'A'));
        assert_eq!(numbering.numbering[120], entry(116, None, 'A'));
        assert_eq!(numbering.numbering[121], entry(117, None, '-'));
        // 111 numbered residues, 5 insertions, 5 more residues, gaps to 128.
        assert_eq!(numbering.numbering.len(), 133);
        assert_eq!(numbering.query_end, 120);
    }

    #[test]
    fn an_even_insertion_run_in_cdr3_splits_around_the_middle() {
        // Four insertions between 111 and 112: 111A, 111B, 112B, 112A.
        let sequence = "A".repeat(119);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=111).map(OutputToken::Position).collect();
        labels.extend(vec![OutputToken::Insertion; 4]);
        labels.extend((112..=115).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("an insertion run in CDR3");

        assert_eq!(
            numbering.numbering[111],
            entry(111, Some(InsertionCode::One('A')), 'A')
        );
        assert_eq!(
            numbering.numbering[112],
            entry(111, Some(InsertionCode::One('B')), 'A')
        );
        assert_eq!(
            numbering.numbering[113],
            entry(112, Some(InsertionCode::One('B')), 'A')
        );
        assert_eq!(
            numbering.numbering[114],
            entry(112, Some(InsertionCode::One('A')), 'A')
        );
        assert_eq!(numbering.numbering[115], entry(112, None, 'A'));
        assert_eq!(numbering.numbering.len(), 132);
    }

    #[test]
    fn a_single_insertion_in_cdr3_lands_on_the_end_number() {
        let sequence = "A".repeat(115);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=111).map(OutputToken::Position).collect();
        labels.push(OutputToken::Insertion);
        labels.extend((112..=114).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("a single insertion in CDR3");

        assert_eq!(
            numbering.numbering[111],
            entry(112, Some(InsertionCode::One('A')), 'A')
        );
        assert_eq!(numbering.numbering[112], entry(112, None, 'A'));
    }

    #[test]
    fn an_insertion_run_in_a_framework_region_continues_the_position() {
        // Two insertions after 43, which is not in a CDR: 43A, 43B, then 44 is a gap.
        let sequence = "A".repeat(57);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=43).map(OutputToken::Position).collect();
        labels.extend(vec![OutputToken::Insertion; 2]);
        labels.extend((45..=56).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("an insertion run outside a CDR");

        assert_eq!(numbering.numbering[42], entry(43, None, 'A'));
        assert_eq!(
            numbering.numbering[43],
            entry(43, Some(InsertionCode::One('A')), 'A')
        );
        assert_eq!(
            numbering.numbering[44],
            entry(43, Some(InsertionCode::One('B')), 'A')
        );
        assert_eq!(numbering.numbering[45], entry(44, None, '-'));
        assert_eq!(numbering.numbering[46], entry(45, None, 'A'));
        // The gap shifts every later position one slot over.
        assert_eq!(numbering.numbering[56], entry(55, None, 'A'));
        assert_eq!(numbering.numbering[57], entry(56, None, 'A'));
        assert_eq!(numbering.numbering[58], entry(57, None, '-'));
        assert_eq!(numbering.numbering[129], entry(128, None, '-'));
        assert_eq!(numbering.numbering.len(), 130);
        assert_eq!(numbering.query_end, 56);
    }

    #[test]
    fn an_insertion_run_that_starts_at_the_chain_call_fails() {
        // The run is not bookended by an integer: the chain call stands where its start
        // position would be.
        let sequence = "A".repeat(58);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = vec![OutputToken::Insertion; 3];
        labels.extend((1..=55).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect_err("an unbookended run");

        assert_eq!(failure.score, 20.0);
        assert_eq!(
            failure.reason,
            "Could not apply numbering: invalid literal for int() with base 10: 'H'"
        );
    }

    #[test]
    fn an_insertion_run_before_a_skip_numbers_the_run_as_the_following_positions() {
        // The run is never closed, so its labels are missing: the residues of the run are
        // paired with the positions after the last numbered one, and the tail of the
        // labels is what the reference's zip drops.
        let sequence = "A".repeat(61);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=55).map(OutputToken::Position).collect();
        labels.extend(vec![OutputToken::Insertion; 3]);
        labels.extend(vec![OutputToken::Skip; 3]);
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("the labels before the run still number");

        assert_eq!(numbering.query_end, 57);
        assert_eq!(numbering.numbering[54], entry(55, None, 'A'));
        assert_eq!(numbering.numbering[55], entry(56, None, 'A'));
        assert_eq!(numbering.numbering[57], entry(58, None, 'A'));
        assert_eq!(numbering.numbering[58], entry(59, None, '-'));
        assert_eq!(numbering.numbering.len(), 128);
    }

    #[test]
    fn a_trailing_insertion_run_before_the_end_numbers_the_run_as_the_following_positions() {
        let sequence = "A".repeat(63);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        labels.extend(vec![OutputToken::Insertion; 3]);
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("the labels before the run still number");

        assert_eq!(numbering.query_end, 62);
        assert_eq!(numbering.numbering[59], entry(60, None, 'A'));
        // The run's residues take the positions 61 to 63, and 64 onwards is a gap.
        assert_eq!(numbering.numbering[60], entry(61, None, 'A'));
        assert_eq!(numbering.numbering[62], entry(63, None, 'A'));
        assert_eq!(numbering.numbering[63], entry(64, None, '-'));
        assert_eq!(numbering.numbering.len(), 128);
    }

    #[test]
    fn an_insertion_run_at_a_forbidden_cdr_position_fails() {
        // 110 is inside CDR3 but not one of its insertion starts.
        let sequence = "A".repeat(114);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=110).map(OutputToken::Position).collect();
        labels.push(OutputToken::Insertion);
        labels.extend((113..=115).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect_err("a forbidden insertion");

        assert_eq!(failure.score, 20.0);
        assert_eq!(
            failure.reason,
            "Could not apply numbering: Forbidden cdr insertion predicted."
        );
    }

    #[test]
    fn duplicate_positions_fail() {
        let sequence = "A".repeat(56);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=54).map(OutputToken::Position).collect();
        labels.push(OutputToken::Position(27));
        labels.push(OutputToken::Position(55));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect_err("a duplicate position");

        assert_eq!(failure.score, 20.0);
        assert_eq!(failure.reason, "Model predicted duplicate numbers");
    }

    #[test]
    fn too_few_numbered_positions_fail_with_a_zero_score() {
        let sequence = "A".repeat(40);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=40).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect_err("too few numbered positions");

        assert_eq!(failure.score, 0.0);
        assert_eq!(
            failure.reason,
            "Less than 50 non insertion residues numbered."
        );
    }

    // Without the reference's rules on the score, a sequence the reference refuses is
    // numbered, with the score it got.
    #[test]
    fn align_numbers_what_the_reference_refuses_on_the_score() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure = number(&src, &tokens, &logits(src.len(), 5.0)).expect_err("refused");
        assert_eq!(failure.reason, "Score less than cut off.");
        let numbering = align(&src, &tokens, &logits(src.len(), 5.0)).expect("numbered");
        assert_eq!(numbering.score, 5.0);
        assert_eq!(numbering.query_end, 59);
    }

    // A short numbering gets the mean of its logits as its score, not the reference's 0
    #[test]
    fn align_scores_a_short_numbering() {
        let sequence = "A".repeat(40);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=40).map(OutputToken::Position).collect();
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure = number(&src, &tokens, &logits(src.len(), 20.0)).expect_err("refused");
        assert_eq!(failure.score, 0.0);
        let numbering = align(&src, &tokens, &logits(src.len(), 20.0)).expect("numbered");
        assert_eq!(numbering.score, 20.0);
        assert_eq!(numbering.query_end, 39);
    }

    // What is still a failure without the rules: an output that is no numbering
    #[test]
    fn align_still_refuses_a_duplicate_position() {
        let sequence = "A".repeat(56);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=54).map(OutputToken::Position).collect();
        labels.push(OutputToken::Position(27));
        labels.push(OutputToken::Position(55));
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure = align(&src, &tokens, &logits(src.len(), 20.0)).expect_err("a duplicate");

        assert_eq!(failure.reason, "Model predicted duplicate numbers");
    }

    #[test]
    fn align_refuses_an_output_without_a_position() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels = vec![OutputToken::Skip; 60];
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure = align(&src, &tokens, &logits(src.len(), 20.0)).expect_err("no position");

        assert_eq!(failure.reason, "Model predicted no position.");
        assert_eq!(failure.score, 20.0);
    }

    #[test]
    fn a_low_score_fails_with_the_score_carried() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let failure = number(&src, &predicted, &logits(src.len(), 5.0))
            .expect_err("a score under the cut-off");

        assert_eq!(failure.score, 5.0);
        assert_eq!(failure.reason, "Score less than cut off.");
    }

    // The reference adds the score at a token's index in the target, where its score row
    // starts one step earlier, and its integer mask keeps the chain call: the score is the
    // mean, over the chain call and the positions, of the logit of the step after each.
    #[test]
    fn the_score_takes_each_counted_token_the_logit_of_the_next_step() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        // One distinct logit per step
        let logits: Vec<f32> = (0..src.len()).map(|step| step as f32).collect();

        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);
        let numbering = number(&src, &tokens, &logits).expect("a complete numbering");
        // The 61 counted tokens sit at target indices 1 to 61, and take the logits of
        // steps 1 to 61
        assert_eq!(numbering.score, 31.0);

        // An insertion token is left out, and takes no logit with it. The run sits in FR2,
        // where the reference allows insertions.
        let src = encode(&"A".repeat(70));
        let logits: Vec<f32> = (0..src.len()).map(|step| step as f32).collect();
        let mut labels: Vec<OutputToken> = (1..=50).map(OutputToken::Position).collect();
        labels.extend([OutputToken::Insertion; 3]);
        labels.extend((51..=60).map(OutputToken::Position));
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);
        let numbering = number(&src, &tokens, &logits).expect("a numbering with insertions");
        // The chain call is at target index 1, positions 1 to 50 at 2 to 51 and positions
        // 51 to 60 at 55 to 64: the logits of steps 1 to 51 and 55 to 64
        let expected = ((1..=51).chain(55..=64)).sum::<usize>() as f32 / 61.0;
        assert!(
            (numbering.score - expected).abs() < 1e-4,
            "{}",
            numbering.score
        );
    }

    #[test]
    fn the_chain_call_counts_towards_the_fifty_steps_needed() {
        // 49 positions and the chain call are the 50 counted steps the reference needs
        let src = encode(&"A".repeat(49));
        let labels: Vec<OutputToken> = (1..=49).map(OutputToken::Position).collect();
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);
        number(&src, &tokens, &logits(src.len(), 20.0)).expect("50 counted steps");

        let src = encode(&"A".repeat(48));
        let labels: Vec<OutputToken> = (1..=48).map(OutputToken::Position).collect();
        let tokens = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);
        let failure =
            number(&src, &tokens, &logits(src.len(), 20.0)).expect_err("49 counted steps");
        assert_eq!(
            failure.reason,
            "Less than 50 non insertion residues numbered."
        );
    }

    #[test]
    fn a_numbering_that_stops_early_is_forward_filled() {
        // The model stops at 124 with residues left, so 125 to 128 are numbered from the
        // sequence and the end index moves with them.
        let sequence = "A".repeat(130);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=124).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("a numbering that stops early");

        assert_eq!(numbering.query_end, 127);
        assert_eq!(numbering.numbering[123], entry(124, None, 'A'));
        assert_eq!(numbering.numbering[124], entry(125, None, 'A'));
        assert_eq!(numbering.numbering[127], entry(128, None, 'A'));
        assert_eq!(numbering.numbering.len(), 128);
    }

    #[test]
    fn a_numbering_that_stops_at_the_sequence_end_is_not_forward_filled() {
        // The sequence ends after 124 residues, so there is nothing left to number.
        let sequence = "A".repeat(124);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=124).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("a numbering that fills the sequence");

        assert_eq!(numbering.query_end, 123);
        assert_eq!(numbering.numbering[123], entry(124, None, 'A'));
        assert_eq!(numbering.numbering[124], entry(125, None, '-'));
        assert_eq!(numbering.numbering.len(), 128);
    }

    #[test]
    fn skipped_leading_residues_are_back_filled() {
        // Six skipped residues, numbering from 5: the first four positions take the last
        // four skipped residues.
        let sequence = "QQQQQQ".to_string() + &"A".repeat(54);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = vec![OutputToken::Skip; 6];
        labels.extend((5..=58).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("a back filled numbering");

        assert_eq!(numbering.query_start, 2);
        assert_eq!(numbering.query_end, 59);
        assert_eq!(numbering.numbering[0], entry(1, None, 'Q'));
        assert_eq!(numbering.numbering[3], entry(4, None, 'Q'));
        assert_eq!(numbering.numbering[4], entry(5, None, 'A'));
    }

    #[test]
    fn more_skips_than_positions_back_fill_from_the_last_positions() {
        // Six skipped residues, numbering from 3: only positions 1 and 2 are back filled,
        // with the last two skipped residues.
        let sequence = "QQQQQQ".to_string() + &"A".repeat(56);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = vec![OutputToken::Skip; 6];
        labels.extend((3..=58).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("a back filled numbering");

        assert_eq!(numbering.query_start, 4);
        assert_eq!(numbering.numbering[0], entry(1, None, 'Q'));
        assert_eq!(numbering.numbering[1], entry(2, None, 'Q'));
        assert_eq!(numbering.numbering[2], entry(3, None, 'A'));
    }

    #[test]
    fn a_late_start_is_filled_down_to_one_with_gaps() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (9..=68).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("a numbering with a late start");

        assert_eq!(numbering.query_start, 0);
        assert_eq!(numbering.numbering[0], entry(1, None, '-'));
        assert_eq!(numbering.numbering[7], entry(8, None, '-'));
        assert_eq!(numbering.numbering[8], entry(9, None, 'A'));
        assert_eq!(numbering.numbering.len(), 128);
    }

    #[test]
    fn a_missing_position_in_the_middle_is_filled_with_a_gap() {
        let sequence = "A".repeat(100);
        let src = encode(&sequence);
        let mut labels: Vec<OutputToken> = (1..=91).map(OutputToken::Position).collect();
        labels.extend((93..=101).map(OutputToken::Position));
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("a numbering with a middle gap");

        assert_eq!(numbering.numbering[90], entry(91, None, 'A'));
        assert_eq!(numbering.numbering[91], entry(92, None, '-'));
        assert_eq!(numbering.numbering[92], entry(93, None, 'A'));
        assert_eq!(numbering.query_end, 99);
    }

    #[test]
    fn a_non_chain_call_fails() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=61).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Position(5), &labels, &src);

        let failure =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect_err("no chain call");

        assert_eq!(failure.score, 20.0);
        assert_eq!(
            failure.reason,
            "Could not apply numbering: model did not predict a chain type."
        );
    }

    #[test]
    fn a_misshapen_output_fails() {
        let src = encode(&"A".repeat(60));
        let failure = number(&src, &[1, 2, 3], &[20.0]).expect_err("misshapen output");
        assert_eq!(failure.reason, "Model output has the wrong shape.");

        let failure = number(&src, &src, &[]).expect_err("misshapen logits");
        assert_eq!(failure.reason, "Model output has the wrong shape.");
    }

    #[test]
    fn an_empty_sequence_fails_on_the_score() {
        let src = encode("");
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &[], &src);

        let failure =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect_err("nothing numbered");

        assert_eq!(failure.score, 0.0);
        assert_eq!(
            failure.reason,
            "Less than 50 non insertion residues numbered."
        );
    }

    #[test]
    fn non_standard_residues_are_numbered_as_x() {
        // The tokenizer encodes them as X, so that is what comes back as the residue.
        let sequence = "B".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering = number(&src, &predicted, &logits(src.len(), 20.0))
            .expect("a numbering over X residues");

        assert_eq!(numbering.numbering[0], entry(1, None, 'X'));
    }

    #[test]
    fn every_position_is_accounted_for_in_a_full_numbering() {
        // A numbering from a gap at the start to a gap at the end holds every position
        // from 1 to 128 exactly once.
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (5..=64).map(OutputToken::Position).collect();
        let predicted = predicted(OutputToken::Chain(ChainLetter::H), &labels, &src);

        let numbering =
            number(&src, &predicted, &logits(src.len(), 20.0)).expect("a complete numbering");

        let mut seen: Vec<u8> = Vec::new();
        for entry in &numbering.numbering {
            seen.push(entry.position);
        }
        let expected: Vec<u8> = (1..=128).collect();
        assert_eq!(seen, expected);
        assert_eq!(numbering.numbering.len(), 128);
    }

    #[test]
    fn insertions_are_lettered_inward_around_the_cdr() {
        // The reference's own example: five insertions between 111 and 112.
        let labels = build_inward_list(5, 111, 112).expect("a run at a CDR insertion start");
        assert_eq!(
            labels,
            vec![
                (111, Some(InsertionCode::One('A'))),
                (111, Some(InsertionCode::One('B'))),
                (112, Some(InsertionCode::One('C'))),
                (112, Some(InsertionCode::One('B'))),
                (112, Some(InsertionCode::One('A'))),
            ]
        );

        let labels = build_inward_list(4, 111, 112).expect("a run at a CDR insertion start");
        assert_eq!(
            labels,
            vec![
                (111, Some(InsertionCode::One('A'))),
                (111, Some(InsertionCode::One('B'))),
                (112, Some(InsertionCode::One('B'))),
                (112, Some(InsertionCode::One('A'))),
            ]
        );

        // A single insertion carries the letter of the end number.
        let labels = build_inward_list(1, 111, 112).expect("a run at a CDR insertion start");
        assert_eq!(labels, vec![(112, Some(InsertionCode::One('A')))]);
    }

    #[test]
    fn insertions_outside_a_cdr_continue_the_start_number() {
        let labels = build_inward_list(3, 44, 45).expect("a run outside a CDR");
        assert_eq!(
            labels,
            vec![
                (44, Some(InsertionCode::One('A'))),
                (44, Some(InsertionCode::One('B'))),
                (44, Some(InsertionCode::One('C')))
            ]
        );
    }

    #[test]
    fn insertions_at_a_forbidden_cdr_position_are_rejected() {
        for position in [27, 33, 56, 61, 105, 116] {
            assert_eq!(
                build_inward_list(2, position, position + 1),
                Err("Forbidden cdr insertion predicted.")
            );
        }
        for position in [32, 60, 111] {
            assert!(build_inward_list(2, position, position + 1).is_ok());
        }
    }

    #[test]
    fn a_tcr_alpha_or_gamma_chain_forward_fills_to_128() {
        for (chain, expected) in [(ChainLetter::A, Chain::TRA), (ChainLetter::G, Chain::TRG)] {
            let sequence = "A".repeat(130);
            let src = encode(&sequence);
            let labels: Vec<OutputToken> = (1..=124).map(OutputToken::Position).collect();
            let kind = ModelKind::TcrAccuracy;
            let predicted = predicted_for(OutputToken::Chain(chain), &labels, &src, kind);

            let numbering = super::number(&src, &predicted, &logits(src.len(), 30.0), kind)
                .expect("a complete TCR numbering");

            assert_eq!(numbering.chain, expected);
            assert_eq!(numbering.numbering[126], entry(127, None, 'A'));
            assert_eq!(numbering.numbering[127], entry(128, None, 'A'));
        }
    }

    #[test]
    fn a_tcr_delta_chain_forward_fills_only_to_127() {
        let sequence = "A".repeat(130);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=124).map(OutputToken::Position).collect();
        let kind = ModelKind::TcrAccuracy;
        let predicted = predicted_for(OutputToken::Chain(ChainLetter::D), &labels, &src, kind);

        let numbering = super::number(&src, &predicted, &logits(src.len(), 30.0), kind)
            .expect("a complete TCR numbering");

        assert_eq!(numbering.chain, Chain::TRD);
        assert_eq!(numbering.numbering[126], entry(127, None, 'A'));
        assert_eq!(numbering.numbering[127], entry(128, None, '-'));
    }

    #[test]
    fn a_tcr_call_reads_the_tcr_chain_letters() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let kind = ModelKind::TcrAccuracy;
        let predicted = predicted_for(OutputToken::Chain(ChainLetter::B), &labels, &src, kind);

        let numbering = super::number(&src, &predicted, &logits(src.len(), 30.0), kind)
            .expect("a complete TCR numbering");

        assert_eq!(numbering.chain, Chain::TRB);
    }

    #[test]
    fn the_tcr_cut_off_is_25() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let kind = ModelKind::TcrAccuracy;
        let predicted = predicted_for(OutputToken::Chain(ChainLetter::A), &labels, &src, kind);

        // 20 is above the antibody cut-off but below the TCR one.
        let failure = super::number(&src, &predicted, &logits(src.len(), 20.0), kind)
            .expect_err("below the TCR cut-off");
        assert_eq!(failure.reason, "Score less than cut off.");
        let numbering = super::align(&src, &predicted, &logits(src.len(), 20.0), kind)
            .expect("no cut-off when aligning");
        assert_eq!(numbering.score, 20.0);

        assert!(super::number(&src, &predicted, &logits(src.len(), 25.0), kind).is_ok());
    }

    #[test]
    fn the_vnar_cut_off_is_24() {
        let sequence = "A".repeat(60);
        let src = encode(&sequence);
        let labels: Vec<OutputToken> = (1..=60).map(OutputToken::Position).collect();
        let kind = ModelKind::Vnar;
        let predicted = predicted_for(OutputToken::Chain(ChainLetter::H), &labels, &src, kind);

        assert!(super::number(&src, &predicted, &logits(src.len(), 24.0), kind).is_ok());
        let failure = super::number(&src, &predicted, &logits(src.len(), 23.9), kind)
            .expect_err("below the VNAR cut-off");
        assert_eq!(failure.reason, "Score less than cut off.");
    }
}
