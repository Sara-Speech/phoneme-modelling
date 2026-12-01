import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from pandas import DataFrame

from phoneme_modelling.evaluation.evaluation_summarizer import AudioEvaluationSummarizer
from phoneme_modelling.evaluation.pipeline import AudioEvaluationPipeline
from phoneme_modelling.schema.phoneme_evaluation import PhonemeEvaluationOutput
from phoneme_modelling.schema.synthetic_phoneme_metadata import SyntheticPhonemeMetadata
from phoneme_modelling.util.loaders import load_csv_metadata


def split_metadata(metadata_path: Path, test_size: float) -> None:
    voice_metadatas: dict[tuple[str, str], list[SyntheticPhonemeMetadata]] = defaultdict(list)
    model_to_voices: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for audio_dict in load_csv_metadata(metadata_path):
        audio_info = SyntheticPhonemeMetadata.model_validate(audio_dict)
        if audio_info.is_invalid:
            continue
        voice_key = (audio_info.model, audio_info.voice)
        if voice_key not in voice_metadatas:
            model_to_voices[audio_info.model].append(voice_key)
        voice_metadatas[voice_key].append(audio_info)
    validate_enough_voices(model_to_voices)
    rng = np.random.default_rng()
    all_voices = list(voice_metadatas.keys())
    rng.shuffle(all_voices)
    voice_idx = {v: i for i, v in enumerate(all_voices)}
    counts = np.array([len(voice_metadatas[v]) for v in all_voices], dtype=float)
    target_test = counts.sum() * test_size
    num_voices = len(all_voices)

    # Variables: [x_0, ..., x_{V-1}, d_plus, d_minus]
    # where sum(counts * x) - d_plus + d_minus = target_test
    # Objective: minimize d_plus + d_minus (i.e. |sum(counts * x) - target_test|)
    c = np.zeros(num_voices + 2)
    c[num_voices:] = 1.0  # Penalize deviation

    integrality = np.zeros(num_voices + 2)
    integrality[:num_voices] = 1  # x_i are binary integers

    lb = np.zeros(num_voices + 2)
    ub = np.ones(num_voices + 2)
    ub[num_voices:] = np.inf  # d_plus, d_minus >= 0

    rows = []
    lower_bounds = []
    upper_bounds = []

    # 1. Target sample count equality: sum(n_v * x_v) - d_plus + d_minus == target_test
    eq_row = np.zeros(num_voices + 2)
    eq_row[:num_voices] = counts
    eq_row[num_voices] = -1.0
    eq_row[num_voices + 1] = 1.0
    rows.append(eq_row)
    lower_bounds.append(target_test)
    upper_bounds.append(target_test)

    # 2. Per-model constraint: 1 <= sum_{v in model} x_v <= len(voices) - 1
    for model, voices in model_to_voices.items():
        row = np.zeros(num_voices + 2)
        for v in voices:
            row[voice_idx[v]] = 1.0
        rows.append(row)
        lower_bounds.append(1.0)
        upper_bounds.append(float(len(voices) - 1))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.array(rows), lower_bounds, upper_bounds),
    )
    if not res.success:
        raise RuntimeError(f"Could not find a valid split: {res.message}")

    train_metadata, test_metadata = [], []
    for i, voice_key in enumerate(all_voices):
        if round(res.x[i]) == 1:
            test_metadata.extend(voice_metadatas[voice_key])
        else:
            train_metadata.extend(voice_metadatas[voice_key])

    train_path = _build_split_path(metadata_path, "train")
    _ensure_empty_parent(train_path)
    test_path = _build_split_path(metadata_path, "test")
    _ensure_empty_parent(test_path)
    train_metadata_dict = [entry.model_dump() for entry in train_metadata]
    DataFrame(train_metadata_dict).to_csv(train_path, index=False)
    test_metadata_dict = [entry.model_dump() for entry in test_metadata]
    DataFrame(test_metadata_dict).to_csv(test_path, index=False)

def validate_enough_voices(model_to_voices: dict[str, list[tuple[str, str]]]):
    for model, voices in model_to_voices.items():
        if len(voices) < 2:
            raise ValueError(
                f"Model '{model}' only has {len(voices)} valid voice(s); "
                "cannot guarantee at least one voice in both train and test."
            )

def _build_split_path(base_path: Path, split_name: str) -> Path:
    return base_path.parent / split_name / base_path.name

def _ensure_empty_parent(target_path: Path):
    if os.path.exists(target_path.parent):
        shutil.rmtree(target_path.parent, ignore_errors=True)
    os.makedirs(target_path.parent, exist_ok=True)

def _load_file_names(metadata_path: Path) -> set[str]:
    names: set[str] = set()
    for row in load_csv_metadata(metadata_path):
        phoneme_info = SyntheticPhonemeMetadata.model_validate(row)
        names.add(phoneme_info.file_name)
    return names

def split_evaluation(
    metadata_path: Path,
    evaluation_output_path: Path,
    evaluation_summary_path: Optional[Path] = None
) -> None:
    splits = ["train", "test"]
    for split in splits:
        split_metadata_path = _build_split_path(metadata_path, split)
        if not os.path.exists(split_metadata_path):
            continue
        split_output = split_evaluation_results_file(split_metadata_path, evaluation_output_path)
        split_output_path = _build_split_path(evaluation_output_path, split)
        if os.path.exists(split_output_path):
            os.remove(split_output_path)
        AudioEvaluationPipeline.write_results(split_output, split_output_path)
        if evaluation_summary_path is not None:
            split_summary_path = _build_split_path(evaluation_summary_path, split)
            if os.path.exists(split_summary_path):
                os.remove(split_summary_path)
            AudioEvaluationSummarizer.run(split_output_path, split_summary_path)

def split_evaluation_results_file(
    split_metadata_path: Path,
    evaluation_output_path: Path
) -> list[PhonemeEvaluationOutput]:
    files_in_split = _load_file_names(split_metadata_path)
    relevant_evaluations: list[PhonemeEvaluationOutput] = []
    for row in load_csv_metadata(evaluation_output_path):
        phoneme_evaluation = PhonemeEvaluationOutput.model_validate(row)
        if phoneme_evaluation.file_name in files_in_split:
            relevant_evaluations.append(phoneme_evaluation)
    return relevant_evaluations
                                                        