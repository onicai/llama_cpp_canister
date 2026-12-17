"""Converts SupersonicLabs/Julia-2 or Julia-2-Flash to the GGUF of the canister.

It holds the text model (a Qwen3.5 trunk) and Julia-2's own readout: 255 outputs at
the last token, one per option code, stored as the model's `cls_out`. The `systemone`
template is Julia-2's prompt (runtime/julia2/prompt.py). The vision and audio towers are
not converted.

llama.cpp does not know the decision type `supersoniclabs-julia-2`: llama-server needs
the other GGUFs of onicai/Julia-2-GGUF, which read 52 options from the LM head.

Run it in an environment of its own, with Python 3.12 or newer:

$ pip install -r scripts/requirements-convert.txt
$ hf download SupersonicLabs/Julia-2 --local-dir <model_dir>
$ python -m scripts.convert_julia_2 <model_dir> <out_dir> --name Julia-2
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Set

# in scripts/requirements-convert.txt, not in the linters' environment
# pylint: disable=import-error
import torch  # type: ignore
from safetensors import safe_open  # type: ignore
from safetensors.torch import save_file  # type: ignore

# pylint: enable=import-error

ROOT_PATH = Path(__file__).parent.parent
LLAMA_CPP = ROOT_PATH / "src/llama_cpp_onicai_fork"
DECISION_TYPE = "supersoniclabs-julia-2"  # src/decision.cpp: JULIA2_TYPE
# --outtype -> the name in the published file, the llama.cpp file type
OUTTYPES = {"f16": ("f16", "MOSTLY_F16"), "q8_0": ("Q8_0", "MOSTLY_Q8_0")}

# runtime/julia2/prompt.py
# pylint: disable=line-too-long
TEMPLATE = (
    "{% set letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' %}"
    "{{ '### State\\n' }}"
    "{% for image in images %}{{ image }}{% endfor %}"
    "{% if images %}{{ '\\n' }}{% endif %}{{ state if state is string else state | tojson }}"
    "{{ '\\n\\n### Question (' }}{{ type }}{{ ')\\n' }}"
    "{% if instructions is mapping %}{% for k, v in instructions.items() %}{{ k }}: {{ v if v is string else v | tojson }}"
    "{% if not loop.last %}{{ '\\n' }}{% endif %}{% endfor %}"
    "{% else %}{{ instructions if instructions is string else instructions | tojson }}{% endif %}"
    "{{ '\\n\\n### Options\\n' }}"
    "{% for o in options %}"
    "{% set i = loop.index0 %}"
    "{% if i < 26 %}{{ letters[i] }}{% else %}{{ letters[(i - 26) // 26] }}{{ letters[(i - 26) % 26] }}{% endif %}"
    "{{ '. ' }}{{ o.key }}"
    "{% if type == 'noul' and not o.description %}{{ ': Yes' if o.key == 'true' else ': No' }}"
    "{% elif o.description %}{% set d = o.description if o.description is string else o.description | tojson %}"
    "{% if d != o.key %}{{ ': ' }}{{ d }}{% endif %}{% endif %}"
    "{{ '\\n' }}{% endfor %}"
    "{{ '\\n### Answer:' }}"
)
# pylint: enable=line-too-long


def dequantize(q: Any, s: Any, meta: Dict[str, Any]) -> Any:
    """Julia-2-Flash's int8/int4/int2 weights (runtime/julia2/quant.py)."""
    if meta["bits"] == 8:
        return q.float() * s.float()[:, None]
    parts = (
        [q & 3, (q >> 2) & 3, (q >> 4) & 3, q >> 6]
        if meta["bits"] == 2
        else [q & 15, q >> 4]
    )
    full = torch.stack(parts, -1).view(q.shape[0], -1, meta["group"]).float()
    s = s.float()
    return ((full - s[:, :, 1:2]) * s[:, :, 0:1]).view(q.shape[0], -1)


def read_weight(f: Any, base: str) -> Any:
    """A quantized tensor and its settings."""
    meta = json.loads(bytes(f.get_tensor(base + ".qcfg").tolist()).decode())
    return dequantize(f.get_tensor(base + ".q"), f.get_tensor(base + ".s"), meta), meta


def read_tensor(f: Any, keys: Set[str], base: str) -> Any:
    """A quantized tensor; the frequent rows of the token table have more bits."""
    tensor, _ = read_weight(f, base)
    if base + ".hot.q" not in keys:
        return tensor
    hot, meta = read_weight(f, base + ".hot")
    if not meta.get("compact"):
        raise ValueError(f"unexpected layout of {base}.hot")
    rows = f.get_tensor(base + ".hot.map").long()
    cold = tensor[(-1 - rows).clamp_min(0)]
    return torch.where((rows >= 0)[:, None], hot[rows.clamp_min(0)], cold)


def load(model_dir: Path, prefix: str) -> Dict[str, Any]:
    """The tensors below `prefix`, dequantized."""
    out = {}
    for name in ("model.safetensors", "text.safetensors"):
        if not (model_dir / name).exists():
            continue
        with safe_open(str(model_dir / name), "pt") as f:
            keys = set(f.keys())
            for key in keys:
                if not key.startswith(prefix) or ".hot." in key:
                    continue
                if key.endswith((".s", ".qcfg")):
                    continue
                if key.endswith(".q"):
                    out[key[:-2] + ".weight"] = read_tensor(f, keys, key[:-2])
                else:
                    out[key] = f.get_tensor(key)
    return out


def text_tensors(model_dir: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    """The trunk, with its layers renumbered, and the readout as the score head."""
    text = config["text_config"]
    trunk = load(model_dir, "trunk.language_model.")
    layers = sorted(
        {int(k.split(".")[3]) for k in trunk if ".layers." in k}
    )  # Flash has 20 of the 24
    tensors = {}
    for key, value in trunk.items():
        parts = key.replace("trunk.language_model.", "model.language_model.").split(".")
        if ".layers." in key:
            parts[3] = str(layers.index(int(parts[3])))
        tensors[".".join(parts)] = value.contiguous()

    readout = load(model_dir, "readout.")
    for part in ("weight", "bias"):
        tensors[f"score.{part}"] = readout[f"readout.{part}"].float().contiguous()

    text.update(
        num_hidden_layers=len(layers),
        layer_types=[text["layer_types"][i] for i in layers],
    )
    text.update(tie_word_embeddings=True, mtp_num_hidden_layers=0)
    config["tie_word_embeddings"] = True
    return tensors


def model_class() -> Any:
    """The converter's Qwen3.5 text model, with Julia-2's readout, prompt and type."""
    sys.path[:0] = [str(LLAMA_CPP), str(LLAMA_CPP / "gguf-py")]
    # pylint: disable=import-error,import-outside-toplevel
    from conversion.base import gguf  # type: ignore
    from conversion.qwen import Qwen3_5TextModel  # type: ignore

    class Julia2Model(Qwen3_5TextModel):  # type: ignore
        """Julia-2's trunk and readout."""

        model_arch = gguf.MODEL_ARCH.QWEN35
        no_mtp = True

        def set_vocab(self) -> None:
            """The tokenizer, and Julia-2's prompt."""
            super().set_vocab()
            self.gguf_writer.add_chat_template(
                [{"name": "systemone", "template": TEMPLATE}]
            )

        def set_gguf_parameters(self) -> None:
            """The parameters of the trunk and the readout."""
            super().set_gguf_parameters()
            n_codes = self.model_tensors["score.weight"]().shape[0]
            self.gguf_writer.add_embedding_length_out(n_codes)
            self.gguf_writer.add_decision_type(DECISION_TYPE)

        def modify_tensors(self, data_torch: Any, name: str, bid: Any) -> Any:
            """score.* is the readout, the rest is the trunk."""
            if name.startswith("score."):
                suffix = "." + name.rsplit(".", maxsplit=1)[-1]
                cls_out = gguf.MODEL_TENSOR.CLS_OUT
                yield self.format_tensor_name(cls_out, suffix=suffix), data_torch
                return
            yield from super().modify_tensors(data_torch, name, bid)

    return Julia2Model, gguf.LlamaFileType


def main() -> int:
    """Converts the model to each requested type."""
    parser = argparse.ArgumentParser(description="Convert Julia-2 to GGUF")
    parser.add_argument("model_dir", type=Path, help="the downloaded model")
    parser.add_argument("out_dir", type=Path, help="where to write the GGUF files")
    parser.add_argument("--name", choices=["Julia-2", "Julia-2-Flash"], required=True)
    parser.add_argument(
        "--outtype", nargs="+", choices=list(OUTTYPES), default=list(OUTTYPES)
    )
    args = parser.parse_args()

    trunk_config = args.model_dir / "trunk/config.json"
    config = json.loads(trunk_config.read_text(encoding="utf-8"))
    tensors = text_tensors(args.model_dir, config)
    converter, file_types = model_class()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp_name:
        tmp = Path(tmp_name)
        for path in (args.model_dir / "tokenizer").iterdir():
            (tmp / path.name).symlink_to(path.resolve())
        save_file(tensors, str(tmp / "model.safetensors"), {"format": "pt"})
        (tmp / "config.json").write_text(json.dumps(config), encoding="utf-8")

        for outtype in args.outtype:
            suffix, file_type = OUTTYPES[outtype]
            outfile = args.out_dir / f"{args.name}-canister-{suffix}.gguf"
            with torch.inference_mode():
                converter(
                    tmp, file_types[file_type], outfile, model_name=args.name
                ).write()
            print(f"Wrote {outfile}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
