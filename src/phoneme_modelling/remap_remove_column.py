import pandas as pd
import numpy as np

from phoneme_modelling.schema.synthetic_phoneme_metadata import SyntheticPhonemeMetadata
# 1. Load the Excel sheet
df = pd.read_excel("data/phonemes_metadata.xlsx", sheet_name="phonemes_metadata")

# 2. Map 'Remove?' to 'is_invalid'
df["is_invalid"] = (
    df["Remove?"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["y", "yes", "true", "1"])
)
df = df.drop(columns=["Remove?"])

# 3. Convert all NaN/NaT values to Python None
df = df.astype(object).where(pd.notna(df), None)

# 4. Validate against SyntheticPhonemeMetadata
models = [SyntheticPhonemeMetadata(**row) for row in df.to_dict(orient="records")]

# 5. Export validated records to CSV and JSONL
validated_df = pd.DataFrame([m.model_dump() for m in models])
validated_df.to_csv("data/phonemes_metadata.csv", index=False)

with open("phonemes_metadata.jsonl", "w", encoding="utf-8") as f:
    for m in models:
        f.write(m.model_dump_json() + "\n")