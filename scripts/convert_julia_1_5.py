"""Converts SupersonicLabs/Julia-1.5 to GGUF, as published in onicai/Julia-1.5-GGUF.

llama.cpp's convert_hf_to_gguf.py reads the calibration temperatures and the head length
of a decision model from julia_config.json. Julia-1.5 keeps them elsewhere: the
temperatures in the `temperature` tensor of model.safetensors, the head length in
models.json. Without them the GGUF has no temperatures, and the default head length of
256 instead of 512. This script adds both to a temporary copy of the config, and runs the
converter on that. The downloaded model is not changed.

Run it with a Python that has the converter's requirements
(src/llama_cpp_onicai_fork/requirements/requirements-convert_hf_to_gguf.txt):

$ hf download SupersonicLabs/Julia-1.5 --local-dir <model_dir>
$ python -m scripts.convert_julia_1_5 <model_dir> <out_dir>
"""

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

ROOT_PATH = Path(__file__).parent.parent
CONVERTER = ROOT_PATH / "src/llama_cpp_onicai_fork/convert_hf_to_gguf.py"
CONFIG = "julia_config.json"
# converter --outtype -> the name in the published file
OUTTYPES = {"f32": "f32", "f16": "f16", "q8_0": "Q8_0"}


def read_temperatures(weights: Path) -> List[float]:
    """The `temperature` tensor: one value for choice, score and noul."""
    with open(weights, "rb") as f:
        (header_size,) = struct.unpack("<Q", f.read(8))
        tensor = json.loads(f.read(header_size))["temperature"]
        if tensor["dtype"] != "F32" or tensor["shape"] != [3]:
            raise ValueError(f"unexpected temperature tensor: {tensor}")
        f.seek(8 + header_size + tensor["data_offsets"][0])
        return list(struct.unpack("<3f", f.read(12)))


def main() -> int:
    """Converts the model to each requested type."""
    parser = argparse.ArgumentParser(description="Convert Julia-1.5 to GGUF")
    parser.add_argument("model_dir", type=Path, help="the downloaded model")
    parser.add_argument("out_dir", type=Path, help="where to write the GGUF files")
    parser.add_argument(
        "--outtype", nargs="+", choices=list(OUTTYPES), default=list(OUTTYPES)
    )
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()

    config = json.loads((model_dir / CONFIG).read_text(encoding="utf-8"))
    models = json.loads((model_dir / "models.json").read_text(encoding="utf-8"))
    config["temperature"] = read_temperatures(model_dir / "model.safetensors")
    config["head_max_len"] = models["models"][models["default"]]["head_length"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for path in model_dir.iterdir():
            if path.name != CONFIG:
                (Path(tmp) / path.name).symlink_to(path)
        (Path(tmp) / CONFIG).write_text(json.dumps(config), encoding="utf-8")

        for outtype in args.outtype:
            outfile = args.out_dir.resolve() / f"Julia-1.5-{OUTTYPES[outtype]}.gguf"
            command = [sys.executable, str(CONVERTER), tmp]
            command += ["--outtype", outtype, "--outfile", str(outfile)]
            subprocess.run([*command, "--model-name", "Julia-1.5"], check=True)
            print(f"Wrote {outfile}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
