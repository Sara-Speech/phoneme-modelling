import json
from pathlib import Path

import pytest
from transformers import Wav2Vec2CTCTokenizer

from phoneme_modelling.training.finetune_sara import (
    Labeler,
    collapse_ctc,
    edit_distance,
    non_phoneme_ids,
)

# a few rows of the Sara (TIMIT) checkpoint vocab, which writes tʃ as ʧ and r as ɹ
VOCAB = ["|", "[PAD]", "[UNK]", " ", "a", "aʊ", "ʊ", "s", "ʧ", "ʤ", "ɹ", "g", "ə"]


@pytest.fixture
def labeler(tmp_path: Path) -> Labeler:
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps({token: i for i, token in enumerate(VOCAB)}), encoding="utf-8")
    return Labeler(Wav2Vec2CTCTokenizer(str(vocab_path), pad_token="[PAD]", unk_token="[UNK]", word_delimiter_token="|"))


@pytest.mark.parametrize(
    "ipa, tokens",
    [
        ("s", ["s"]),
        ("tʃ", ["ʧ"]),  # the repo's tʃ is one checkpoint token
        ("dʒ", ["ʤ"]),
        ("ɡ", ["g"]),  # script ɡ (U+0261)
        ("r", ["ɹ"]),
        ("aʊs", ["aʊ", "s"]),  # longest token first
    ],
)
def test_labels_use_checkpoint_tokens(labeler: Labeler, ipa: str, tokens: list[str]) -> None:
    assert labeler.segment(ipa) == tokens


def test_a_symbol_outside_the_vocab_is_an_error(labeler: Labeler) -> None:
    with pytest.raises(ValueError):
        labeler.segment("θ")


def test_non_phoneme_ids_skip_padding_and_delimiters(labeler: Labeler) -> None:
    skip = non_phoneme_ids(labeler.tokenizer)
    assert {VOCAB.index("[PAD]"), VOCAB.index("|"), VOCAB.index(" ")} <= skip
    assert VOCAB.index("s") not in skip


def test_ctc_collapse_merges_repeats_but_not_across_a_blank() -> None:
    assert collapse_ctc([7, 7, 1, 7, 12, 12], skip={1}) == [7, 7, 12]


@pytest.mark.parametrize("reference, hypothesis, distance", [
    ([1], [1], 0), ([1], [], 1), ([1], [1, 2], 1), ([1, 2, 3], [1, 3], 1), ([], [4, 5], 2)])
def test_edit_distance(reference: list[int], hypothesis: list[int], distance: int) -> None:
    assert edit_distance(reference, hypothesis) == distance
