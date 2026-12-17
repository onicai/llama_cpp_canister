"""Converts SupersonicLabs/Julia-2 or Julia-2-Flash to GGUF, as published by onicai.

By default it makes the files for llama_cpp_canister, on the Internet Computer. With
`--target llama-server` it makes the files for llama-server.

$ hf download SupersonicLabs/Julia-2 --local-dir <model_dir>
$ python convert_julia_2.py <llama.cpp dir> <model_dir> <out_dir> --name Julia-2

Both targets hold the text model (a Qwen3.5 trunk) and Julia-2's prompt, as the
`systemone` template. They differ in how the answer is read at the last token:
- canister: Julia-2's own readout, 255 outputs, stored as the model's `cls_out`.
- llama-server: a decision model of type `openjev`. The readout rows of the first 52
  options are stored in the output matrix, at the tokens A-Z and a-z that llama.cpp
  reads. The readout bias is dropped: llama.cpp has no place for it. The vision tower
  becomes an mmproj file.
The audio tower is not converted.

Made with llama.cpp b13298. Needs Python 3.12 or newer and the Python packages of
llama.cpp's convert_hf_to_gguf.py, with transformers 5.
"""

import argparse
import json
import string
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Set

# pylint: disable=import-error
import torch  # type: ignore
from safetensors import safe_open  # type: ignore
from safetensors.torch import save_file  # type: ignore
from tokenizers import Tokenizer  # type: ignore[import-not-found,unused-ignore]

# pylint: enable=import-error

CANISTER = "canister"
LLAMA_SERVER = "llama-server"
DECISION_TYPES = {CANISTER: "supersoniclabs-julia-2", LLAMA_SERVER: "openjev"}
LABELS = string.ascii_uppercase + string.ascii_lowercase  # the labels of `openjev`
IMAGE_PIXELS = (65536, 1_638_400)  # runtime/julia2/vision.py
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
    for name in ("model.safetensors", "text.safetensors", "image.safetensors"):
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


def text_tensors(
    model_dir: Path, config: Dict[str, Any], target: str
) -> Dict[str, Any]:
    """The trunk, with its layers renumbered, and the readout."""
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
    if target == CANISTER:
        for part in ("weight", "bias"):
            tensors[f"score.{part}"] = readout[f"readout.{part}"].float().contiguous()
    else:
        weight = readout["readout.weight"].float()
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer/tokenizer.json"))
        head = torch.zeros(text["vocab_size"], weight.shape[1])
        for i, label in enumerate(LABELS):
            (token,) = tokenizer.encode(label, add_special_tokens=False).ids
            head[token] = weight[i]
        tensors["lm_head.weight"] = head

    text.update(
        num_hidden_layers=len(layers),
        layer_types=[text["layer_types"][i] for i in layers],
    )
    text.update(tie_word_embeddings=target == CANISTER, mtp_num_hidden_layers=0)
    config["tie_word_embeddings"] = target == CANISTER
    return tensors


def vision_tensors(model_dir: Path) -> Dict[str, Any]:
    """The vision tower."""
    return {
        key.replace("trunk.visual.", "model.visual."): value.contiguous()
        for key, value in load(model_dir, "trunk.visual.").items()
    }


def model_classes(llama_cpp: Path, target: str) -> Any:
    """llama.cpp's converters of the text model and the vision tower, for Julia-2."""
    sys.path[:0] = [str(llama_cpp), str(llama_cpp / "gguf-py")]
    # pylint: disable=import-error,import-outside-toplevel
    from conversion.base import gguf  # type: ignore
    from conversion.pplx_decider import PplxDeciderVisionModel  # type: ignore
    from conversion.qwen import Qwen3_5TextModel  # type: ignore

    class Julia2TextModel(Qwen3_5TextModel):  # type: ignore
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
            if target == CANISTER:
                n_codes = self.model_tensors["score.weight"]().shape[0]
                self.gguf_writer.add_embedding_length_out(n_codes)
            self.gguf_writer.add_decision_type(DECISION_TYPES[target])

        def modify_tensors(self, data_torch: Any, name: str, bid: Any) -> Any:
            """score.* is the canister's readout, the rest is the trunk."""
            if name.startswith("score."):
                suffix = "." + name.rsplit(".", maxsplit=1)[-1]
                cls_out = gguf.MODEL_TENSOR.CLS_OUT
                yield self.format_tensor_name(cls_out, suffix=suffix), data_torch
                return
            yield from super().modify_tensors(data_torch, name, bid)

    # pylint: disable-next=too-few-public-methods
    class Julia2VisionModel(PplxDeciderVisionModel):  # type: ignore
        """Julia-2's vision tower."""

        _IMAGE_PIXELS = IMAGE_PIXELS

    return Julia2TextModel, Julia2VisionModel, gguf.LlamaFileType


def write(
    args: argparse.Namespace, tensors: Dict[str, Any], config: Any, jobs: Any
) -> None:
    """Writes one GGUF per job: (converter, file type, file name)."""
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp_name:
        tmp = Path(tmp_name)
        for path in (args.model_dir / "tokenizer").iterdir():
            (tmp / path.name).symlink_to(path.resolve())
        save_file(tensors, str(tmp / "model.safetensors"), {"format": "pt"})
        (tmp / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for converter, file_type, name in jobs:
            outfile = args.out_dir / name
            with torch.inference_mode():
                converter(tmp, file_type, outfile, model_name=args.name).write()
            print(f"Wrote {outfile}")


def main() -> int:
    """Converts the model to each requested type."""
    parser = argparse.ArgumentParser(description="Convert Julia-2 to GGUF")
    parser.add_argument("llama_cpp", type=Path, help="the llama.cpp folder")
    parser.add_argument("model_dir", type=Path, help="the downloaded model")
    parser.add_argument("out_dir", type=Path, help="where to write the GGUF files")
    parser.add_argument("--name", choices=["Julia-2", "Julia-2-Flash"], required=True)
    parser.add_argument(
        "--target",
        choices=[CANISTER, LLAMA_SERVER],
        default=CANISTER,
        help="the program that runs the files (default: %(default)s)",
    )
    parser.add_argument(
        "--outtype",
        nargs="+",
        choices=list(OUTTYPES),
        default=list(OUTTYPES),
        help="the types of the text model (default: all)",
    )
    args = parser.parse_args()

    def config() -> Any:
        path = args.model_dir / "trunk/config.json"
        return json.loads(path.read_text(encoding="utf-8"))

    text_model, vision_model, types = model_classes(args.llama_cpp, args.target)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name + ("-canister" if args.target == CANISTER else "")

    text_config = config()
    tensors = text_tensors(args.model_dir, text_config, args.target)
    jobs = [
        (text_model, types[file_type], f"{stem}-{suffix}.gguf")
        for suffix, file_type in (OUTTYPES[outtype] for outtype in args.outtype)
    ]
    write(args, tensors, text_config, jobs)

    if args.target == LLAMA_SERVER:
        jobs = [(vision_model, types["MOSTLY_F16"], f"mmproj-{stem}-f16.gguf")]
        write(args, vision_tensors(args.model_dir), config(), jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
