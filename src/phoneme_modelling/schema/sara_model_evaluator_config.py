from pathlib import Path
from typing import Optional

from pydantic import BaseModel



class SaraModelEvaluatorConfig(BaseModel):
    local_path: Path = Path("./.hf_cache/sara/wav2vec2-xls-r-300m-timit-phoneme")
    remote_path: Optional[str] = None  # S3 folder to download from when local_path is missing; None = local only


class SaraFinetunedEvaluatorConfig(SaraModelEvaluatorConfig):
    local_path: Path  # required, so a missing path can't fall back to the original model's folder
    prep: str = "raw"  # the audio cleanup the model was trained with (training/audio_prep.py): raw, trim or canon
