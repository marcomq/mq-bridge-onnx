#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["huggingface-hub>=1,<2", "jinja2>=3.1", "numpy>=2,<3", "onnx==1.23.2", "transformers==5.24.1"]
# ///
"""Prepares a Hugging Face language model for task `generate`: int4, for any CPU.

    uv run scripts/import_llm.py Qwen/Qwen2.5-0.5B-Instruct

Makes a ready-made ONNX export faster and smaller, which takes little memory. For
models without one, --torch builds it with PyTorch, which uv installs on its own.
That takes a lot of memory.
"""

import argparse
import json
import mmap
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from onnx import TensorProto, helper
from transformers import AutoTokenizer

# Downloads otherwise buffer over 500 MB, and are no faster for it.
for name in ("SIZE", "PERFILE_SIZE"):
    os.environ.setdefault(f"HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_{name}", "64mb")

# Its own environment, so that PyTorch is only installed when it is used. Linux
# takes the CPU build, since PyPI's brings several GB of CUDA.
BUILDER_ENVIRONMENT = """\
requires-python = ">=3.11,<3.14"
dependencies = [
  "onnxruntime-genai==0.20.0", "onnxruntime==1.32.0", "onnx==1.23.2", "onnx-ir==1.1.0",
  "torch==2.15.0", "transformers==5.24.1", "sentencepiece==0.2.3",
]
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
[tool.uv.sources]
torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
"""
BUILDER = """
import runpy
runpy.run_module("onnxruntime_genai.models.builder", run_name="__main__", alter_sys=True)
"""


def build(model, out, work):
    """Exports `model` with onnxruntime-genai's builder."""
    script = work / "builder.py"
    header = ["/// script", *BUILDER_ENVIRONMENT.splitlines(), "///"]
    script.write_text("".join(f"# {line}\n" for line in header) + BUILDER)
    command = [os.environ.get("UV", "uv"), "run", "--script", str(script)]
    command += ["-m", model, "-o", str(out), "-c", str(work / "cache"), "-p", "int4", "-e", "cpu"]
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"The PyTorch export failed: {e}", file=sys.stderr)
        return False
    return (out / "model.onnx").exists()


def ready_made(model):
    """The repository with an int4 ONNX export of `model`, fused ones first."""
    name = model.split("/")[-1]
    candidates = [model, f"{model}-ONNX"]
    candidates += [f"onnx-community/{name}{end}" for end in ("-ONNX-GQA", "-ONNX", "")]
    for repo in candidates:
        try:
            files = HfApi().list_repo_files(repo)
        except HfHubHTTPError:
            continue
        if "onnx/model_q4.onnx" in files:
            return repo, files
    sys.exit(
        f"No ready-made int4 ONNX export found; looked in: {', '.join(candidates)}\n"
        "--torch builds the model with PyTorch instead, which takes a lot of memory."
    )


def tune(model, out, work):
    """Downloads a ready-made export and makes it faster and smaller."""
    repo, files = ready_made(model)
    print(f"Using the ready-made export of {repo}")
    out.mkdir()
    for file in files:
        if file.startswith("onnx/model_q4.onnx"):
            path = Path(hf_hub_download(repo, file, local_dir=work / "download"))
            path.rename(out / path.name)
        elif "/" not in file and file.endswith((".json", ".jinja")):
            path = Path(hf_hub_download(repo, file, local_dir=work / "download"))
            path.rename(out / path.name)
    convert(out / "model_q4.onnx", out)
    for path in out.glob("model_q4.onnx*"):
        path.unlink()


def convert(source, out):
    """Writes `source` as model.onnx with its weights in model.onnx.data, piece by
    piece: they need not fit into memory, and ONNX Runtime can map them."""
    files = {}
    try:
        model, weights = read(source, files)
        graph = model.graph
        for node in graph.node:
            if node.op_type == "MatMulNBits":
                for attribute in [a for a in node.attribute if a.name == "accuracy_level"]:
                    node.attribute.remove(attribute)
                node.attribute.append(helper.make_attribute("accuracy_level", 4))
        tied = share_embedding(graph, weights)
        only_last_logits(graph)
        with open(out / "model.onnx.data", "wb") as file:
            for tensor, data, start, end in weights:
                if tensor.name == tied:
                    quantize(graph, file, tensor, data, start)
                else:
                    step = 1 << 20
                    pieces = (data[i : min(i + step, end)] for i in range(start, end, step))
                    graph.initializer.append(external(tensor, *write(file, pieces)))
        (out / "model.onnx").write_bytes(model.SerializeToString())
    finally:
        for data in files.values():
            data.close()


def read(source, files):
    """The model without its large weights, and for each of those its tensor, the
    mapped file it is in, its start and its end. Adds the files it maps to `files`."""

    def mapped(name):
        if name not in files:
            # Only the name: a model must not point at files elsewhere.
            with open(source.parent / Path(name).name, "rb") as file:
                files[name] = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        return files[name]

    data = mapped(source.name)
    top, graph, weights = bytearray(), bytearray(), []
    for number, start, value, end in fields(data, 0, len(data)):
        if number != 7:  # ModelProto.graph
            top += data[start:end]
            continue
        for number, start, value, end in fields(data, value, end):
            if number != 5:  # GraphProto.initializer
                graph += data[start:end]
                continue
            rest, raw = bytearray(), None
            for number, at, inner, stop in fields(data, value, end):
                if number == 9:  # TensorProto.raw_data
                    raw = (inner, stop)
                else:
                    rest += data[at:stop]
            if raw and raw[1] - raw[0] >= 1024:
                weights.append((TensorProto.FromString(bytes(rest)), data, *raw))
                continue
            tensor = TensorProto.FromString(data[value:end])
            if tensor.data_location != TensorProto.EXTERNAL:
                graph += data[start:end]
                continue
            where = {entry.key: entry.value for entry in tensor.external_data}
            other = mapped(where["location"])
            first = int(where.get("offset", 0))
            size = int(where.get("length", len(other) - first))
            if not 0 <= first <= first + size <= len(other):
                raise ValueError(f"the weights of {tensor.name} are cut off")
            weights.append((tensor, other, first, first + size))
    model = onnx.ModelProto.FromString(bytes(top))
    model.graph.ParseFromString(bytes(graph))
    return model, weights


def fields(data, at, end):
    """Each protobuf field in data[at:end]: its number, start, start of value and end."""

    def varint(at):
        value = shift = 0
        while True:
            byte = data[at]
            value |= (byte & 127) << shift
            at, shift = at + 1, shift + 7
            if byte < 128:
                return value, at

    while at < end:
        start = at
        tag, value = varint(at)
        kind = tag & 7
        if kind == 0:
            _, at = varint(value)
        elif kind == 2:
            size, value = varint(value)
            at = value + size
        elif kind in (1, 5):
            at = value + (8 if kind == 1 else 4)
        else:
            raise ValueError(f"unexpected protobuf field type {kind}")
        if at > end:
            raise ValueError("the model file is cut off")
        yield tag >> 3, start, value, at


def output_layer(graph):
    """The MatMul that computes the logits, which a single number may then scale."""
    made = {output: node for node in graph.node for output in node.output}
    numbers = {t.name for t in graph.initializer if np.prod(t.dims) == 1}
    for node in graph.node:
        single = any(a.name == "value" and np.prod(a.t.dims) == 1 for a in node.attribute)
        if node.op_type == "Constant" and single:
            numbers.add(node.output[0])
    head, uses = made.get("logits"), 0
    if head and head.op_type == "Mul":
        scaled = [name for name in head.input if name not in numbers]
        head, uses = made.get(scaled[0]) if len(scaled) == 1 else None, 1
    if head is None or head.op_type not in ("MatMul", "MatMulNBits"):
        return None
    return head if sum(head.output[0] in n.input for n in graph.node) == uses else None


def share_embedding(graph, weights):
    """Lets the output layer use the embedding table in 8 bits, as both would otherwise
    keep it as floats. Returns the table's name, or None if the model has no such pair."""
    made = {output: node for node in graph.node for output in node.output}
    head = output_layer(graph)
    turn = made.get(head.input[1]) if head and head.op_type == "MatMul" else None
    if turn is None or turn.op_type != "Transpose":
        return None
    table = turn.input[0]
    tensor = next((t for t, *_ in weights if t.name == table), None)
    gathers = [n for n in graph.node if table in n.input and n != turn]
    if (
        tensor is None
        or tensor.data_type != TensorProto.FLOAT
        or len(tensor.dims) != 2
        or tensor.dims[1] % 32
        or sum(turn.output[0] in n.input for n in graph.node) != 1
        or any(n.op_type != "Gather" for n in gathers)
        or any(a.name == "axis" and a.i for n in gathers for a in n.attribute)
    ):
        return None
    rows, columns = tensor.dims
    bits = {"domain": "com.microsoft", "bits": 8, "block_size": 32}
    for node in gathers:
        node.CopyFrom(helper.make_node(
            "GatherBlockQuantized", [f"{table}_rows", node.input[1], f"{table}_scale"],
            list(node.output), gather_axis=0, quantize_axis=1, **bits,
        ))
    head.CopyFrom(helper.make_node(
        "MatMulNBits", [head.input[0], f"{table}_blocks", f"{table}_scale"],
        list(head.output), K=columns, N=rows, accuracy_level=4, **bits,
    ))
    graph.node.remove(turn)
    return table


def only_last_logits(graph):
    """Skips the logits of all tokens but the last, which are large and not used."""
    head = output_layer(graph)
    for index, node in enumerate(graph.node):
        if node == head:
            graph.initializer.append(helper.make_tensor("last_token", TensorProto.INT64, [1], [-1]))
            gather = helper.make_node("Gather", [node.input[0], "last_token"], ["last_hidden"], axis=1)
            node.input[0] = "last_hidden"
            graph.node.insert(index, gather)
            logits = next(o for o in graph.output if o.name == "logits")
            logits.type.tensor_type.shape.dim[1].dim_value = 1
            return


def quantize(graph, file, tensor, data, start):
    """Adds the 8-bit blocks of 32 that `share_embedding` refers to."""
    rows, columns = tensor.dims
    scales = np.empty((rows, columns // 32), "<f4")

    def pieces():
        for row in range(0, rows, 1024):
            part = scales[row : row + 1024]
            at = start + row * columns * 4
            floats = np.frombuffer(data[at : at + part.size * 32 * 4], "<f4").reshape(*part.shape, 32)
            part[:] = np.abs(floats).max(axis=2) / 127
            part[part == 0] = 1
            yield (np.rint(floats / part[..., None]) + 128).astype(np.uint8).tobytes()

    place = write(file, pieces())
    # The same bytes, in the shape that each of the two operators takes.
    for end, dims in (("rows", [rows, columns]), ("blocks", [rows, columns // 32, 32])):
        blocks = TensorProto(name=f"{tensor.name}_{end}", data_type=TensorProto.UINT8, dims=dims)
        graph.initializer.append(external(blocks, *place))
    scale = TensorProto(name=f"{tensor.name}_scale", data_type=TensorProto.FLOAT, dims=scales.shape)
    graph.initializer.append(external(scale, *write(file, [scales.tobytes()])))


def write(file, pieces):
    """Appends `pieces` at the next page, where they can be mapped: offset and length."""
    file.write(bytes(-file.tell() % 4096))
    offset = file.tell()
    for piece in pieces:
        file.write(piece)
    return offset, file.tell() - offset


def external(tensor, offset, length):
    """`tensor` with its data at that place in model.onnx.data."""
    tensor.data_location = TensorProto.EXTERNAL
    del tensor.external_data[:]
    for key, value in (("location", "model.onnx.data"), ("offset", offset), ("length", length)):
        tensor.external_data.add(key=key, value=str(value))
    return tensor


def prompt_of(folder):
    """The model's chat markup around a question, as the `input` template."""
    question = "${payload:question}"
    tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
    if not tokenizer.chat_template:
        return question
    chat = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    # Task `generate` lets the tokenizer add its start token, so it is not repeated here.
    start = tokenizer.bos_token
    if start and tokenizer("").input_ids[:1] == [tokenizer.bos_token_id]:
        prompt = prompt.removeprefix(start)
    return prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("model", help="Hugging Face model, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("out", nargs="?", type=Path, help="new folder (default: the model's name)")
    parser.add_argument("--torch", action="store_true", help="build the model with PyTorch")
    args = parser.parse_args()
    out = (args.out or Path(args.model.split("/")[-1])).resolve()
    if out.exists():
        sys.exit(f"{out} already exists")
    try:
        hf_hub_download(args.model, "config.json", dry_run=True)
    except HfHubHTTPError as e:
        sys.exit(f"Cannot read {args.model} (gated models need `hf auth login`): {e}")

    out.parent.mkdir(parents=True, exist_ok=True)
    # Next to `out`, so that a failed import leaves nothing behind.
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".import_llm_") as folder:
        work = Path(folder)
        result = work / "built"
        if not args.torch:
            tune(args.model, result, work)
        elif not build(args.model, result, work):
            sys.exit("Without --torch, a ready-made export is used if there is one.")
        prompt = prompt_of(result)
        result.rename(out)

    print("\nReady. Use it with:\n")
    print("output:\n  custom:\n    name: onnx\n    config:\n      task: generate")
    print(f"      model: {json.dumps(str(out / 'model.onnx'))}")
    print(f"      input: {json.dumps(prompt, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
