"""Make every sound-level distortion (lisps, whistles, nasal s, vowel-like r) on one voice, and a pack to listen to.

Each distortion runs, plain and matched, at every strength on the same take of its sound that the pair pack used (see
``report.pick_take``). The clips go to their own folder with their own metadata file, in the pipeline's format, so the
pair clips and ``metadata.csv`` are left alone. The pack has one folder per distortion, laid out like the pair pack:

    lateral-lisp-on-s_A_correct-s.wav     the take every edit starts from
    lateral-lisp-on-s_B_strength-0.3.wav  a slight version
    lateral-lisp-on-s_C_strength-0.6.wav
    lateral-lisp-on-s_D_strength-1.wav    the full distortion
    lateral-lisp-on-s_E_real-sh-same-voice.wav   only when the distortion moves toward a real sound (palatal lisp)
    matched/                               B to D again, with the length, pitch and level of a correct clip

    uv run python -m phoneme_modelling.tuning.sound_distortion_pack --metadata data/fenrir/metadata.csv \
        --takes data/fenrir/takes.csv --clips phonemes/fenrir_sound_distortions \
        --clip-metadata data/fenrir/sound_distortion_metadata.csv --out-dir ~/Downloads/12-03-2026_Fenrir_Distortions
"""

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

from phoneme_modelling.distortion.pair_distorter import INTENSITIES
from phoneme_modelling.distortion.sound_distorter import SoundDistorter
from phoneme_modelling.distortion.sound_distortion_registry import SOUND_DISTORTERS
from phoneme_modelling.phonemes import TEXT_TO_IPA
from phoneme_modelling.tuning.report import (
    STRENGTH_FILES,
    deliver_clean,
    name_of,
    pick_take,
    slug,
)
from phoneme_modelling.util.audio_inspector import AudioInspector

PLAIN = [cls for cls in SOUND_DISTORTERS if not cls.MATCH_NUISANCE]
MATCHED = {cls.get_name().removesuffix("_matched"): cls for cls in SOUND_DISTORTERS if cls.MATCH_NUISANCE}


def folder_tag(cls: type[SoundDistorter]) -> str:
    """'s_lateral' -> 'lateral-lisp-on-s', from the plain-words mistake before its first ':' or '('."""
    return slug(re.split(r"[:(]", cls.MISTAKE)[0])


def what_it_does(cls: type[SoundDistorter]) -> str:
    text = " ".join((cls.__doc__ or "").split())
    return text.partition(": ")[2] or text


def make_clips(
    metadata: pd.DataFrame, takes: pd.DataFrame, clips: Path
) -> tuple[pd.DataFrame, dict[str, tuple[str | None, bool]]]:
    """Runs every distorter on its sound's take; returns the new rows (pipeline format) and each sound's take."""
    rows = metadata[metadata["distortion_intensity"] == 0].set_index("file_name")
    sources: dict[str, tuple[str | None, bool]] = {}
    made, number = [], 0
    for cls in SOUND_DISTORTERS:
        sound = cls.FROM_PHONEME
        if sound not in sources:
            sources[sound] = pick_take(takes, sound)
        take, _ = sources[sound]
        if take is None:
            continue
        clean = rows.loc[take]
        distorter = cls()
        seed = take.removesuffix(".wav").partition("_")[2]
        for count, intensity in enumerate(INTENSITIES, start=1):
            name = f"{number:04d}_{seed}_{cls.get_name()}_distortion_{count}.wav"
            path = clips / name
            ok, ipa, from_ipa = distorter.distort(Path(clean["file_path"]), sound, TEXT_TO_IPA[sound], intensity, path)
            if not ok:
                print(f"not made: {cls.get_name()} at {intensity:g}")
                continue
            number += 1
            made.append(
                {
                    "file_name": name,
                    "file_path": str(path),
                    "model": clean["model"],
                    "voice": clean["voice"],
                    "target_phoneme_text": sound,
                    "actual_phoneme_text": sound,
                    "actual_phoneme_ipa": ipa,
                    "distortion_intensity": intensity,
                    "distortion_type": distorter.get_type(),
                    "distortion_phoneme_text": sound,
                    "distortion_phoneme_ipa": from_ipa,
                    "duration": AudioInspector.get_info(path).duration,
                    "sound_distortion": cls.get_name().removesuffix("_matched"),
                    "endpoint_error": cls.ENDPOINT_ERROR,
                    "matched": cls.MATCH_NUISANCE,
                    "source_take": take,
                }
            )
    return pd.DataFrame(made), sources


def build_pack(
    made: pd.DataFrame,
    metadata: pd.DataFrame,
    takes: pd.DataFrame,
    sources: dict,
    out_dir: Path,
) -> pd.DataFrame:
    paths = dict(zip(metadata["file_name"], metadata["file_path"], strict=True))
    sheet = []
    for number, cls in enumerate(PLAIN, start=1):
        name, sound = cls.get_name(), cls.FROM_PHONEME
        tag = folder_tag(cls)
        folder = out_dir / f"{number:02d}_{tag}"
        folder.mkdir(parents=True, exist_ok=True)
        take, confirmed = sources[sound]
        missing = []
        if take is None:
            missing.append(f"blocked: no take of {name_of(sound)}")
        else:
            deliver_clean(
                Path(paths[take]),
                folder / f"{tag}_A_correct-{slug(name_of(sound))}.wav",
            )
            for variant, subfolder in (
                (name, folder),
                (MATCHED[name].get_name(), folder / "matched"),
            ):
                of_variant = made[made["file_name"].str.contains(rf"_{re.escape(variant)}_distortion_\d+\.wav$")]
                for strength in INTENSITIES:
                    clip = of_variant[of_variant["distortion_intensity"].round(2) == round(strength, 2)]
                    if clip.empty:
                        missing.append(f"{variant} at {strength:g}")
                        continue
                    subfolder.mkdir(exist_ok=True)
                    suffix = "_matched" if subfolder != folder else ""
                    target = subfolder / f"{tag}{suffix}_{STRENGTH_FILES[strength]}.wav"
                    shutil.copyfile(clip.iloc[0]["file_path"], target)
        real, real_confirmed = (None, False)
        if cls.COMPARE_WITH is not None:
            real, real_confirmed = pick_take(takes, cls.COMPARE_WITH)
            if real is None:
                missing.append(f"no take of {name_of(cls.COMPARE_WITH)} to compare with")
            else:
                deliver_clean(
                    Path(paths[real]),
                    folder / f"{tag}_E_real-{slug(name_of(cls.COMPARE_WITH))}-same-voice.wav",
                )
        sheet.append(
            {
                "number": number,
                "folder": folder.name,
                "distortion": name,
                "mistake": cls.MISTAKE,
                "endpoint_error": cls.ENDPOINT_ERROR,
                "what_the_edit_does": what_it_does(cls),
                "source_take": take or "",
                "source_take_confirmed": confirmed,
                "compare_with": name_of(cls.COMPARE_WITH) if cls.COMPARE_WITH else "",
                "real_take": real or "",
                "real_take_confirmed": real_confirmed,
                "status": "ok" if not missing else "; ".join(missing),
            }
        )
    return pd.DataFrame(sheet)


PACK_README = """# Sound distortions on one voice ({voice}), three strengths each

Each folder is one distortion: the sound is still the same sound, but made wrongly (a lisp, a whistle, air through the
nose, an r that sounds like a vowel). Play its files in order:

| File | What you hear |
|---|---|
| **A** correct | The sound said correctly. Every edit below starts from this recording |
| **B** strength 0.3 | A slight version of the distortion |
| **C** strength 0.6 | A clearer version |
| **D** strength 1 | The full distortion |
| **E** real | Only for the palatal lisp: the same voice really saying sh, the sound the s drifts toward |

`matched/` holds B to D again with the length, pitch and loudness of a correct clip.
`listening_sheet.csv` lists each distortion, the endpoint error type it is meant to train, and what the edit does.
{problems}"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="the voice's metadata (clean takes are read)",
    )
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True, help="folder for the distorted clips")
    parser.add_argument(
        "--clip-metadata",
        type=Path,
        required=True,
        help="metadata file for the distorted clips",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--voice", default="Gemini Fenrir")
    args = parser.parse_args()

    metadata, takes = pd.read_csv(args.metadata), pd.read_csv(args.takes)
    if args.clips.exists():
        shutil.rmtree(args.clips)
    made, sources = make_clips(metadata, takes, args.clips)
    args.clip_metadata.parent.mkdir(parents=True, exist_ok=True)
    made.to_csv(args.clip_metadata, index=False)
    out = args.out_dir.expanduser()
    if out.exists():
        shutil.rmtree(out)
    sheet = build_pack(made, metadata, takes, sources, out)
    sheet.to_csv(out / "listening_sheet.csv", index=False)
    problems = sheet[sheet["status"] != "ok"]
    listed = "".join(f"- **{row.folder}**: {row.status}\n" for row in problems.itertuples())
    note = f"\n## Folders with something missing\n\n{listed}" if listed else ""
    (out / "README.md").write_text(PACK_README.format(voice=args.voice, problems=note), encoding="utf-8")
    print(f"{len(made)} clips in {args.clips}; {len(sheet)} distortions, {len(problems)} with something missing")
    print(f"pack in {out}")


if __name__ == "__main__":
    main()
