#!/usr/bin/env python3
# Writes tiny_decoder/; run with:
# uvx --python 3.12 --with onnx==1.23.2,numpy,huggingface-hub,transformers python make_tiny_decoder.py
import json
import math
import runpy
import struct
import sys
import tempfile
from pathlib import Path
from onnx import TensorProto, helper, save_model

here = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent) / "tiny_decoder"
here.mkdir(exist_ok=True)
vocab = 8

# Shaped like an optimum decoder export with its KV cache: present = past ++ position_ids.
# The logits pick each row's real length, (sum(mask) + max(position) + 1) / 2 + (P+S - T),
# so a wrong mask, position or cache picks another token. From 8 on they are all
# zeros, which picks token 0 (eos).
nodes = [
    helper.make_node("Cast", ["position_ids"], ["positions"], to=TensorProto.FLOAT),
    helper.make_node("Unsqueeze", ["positions", "axes_1_3"], ["positions_4d"]),
    helper.make_node("Mul", ["positions_4d", "ones_kv"], ["new_kv"]),
    helper.make_node("Concat", ["past_key_values.0.key", "new_kv"], ["present.0.key"], axis=2),
    helper.make_node("Concat", ["past_key_values.0.value", "new_kv"], ["present.0.value"], axis=2),
    helper.make_node("Shape", ["present.0.key"], ["kv_shape"]),
    helper.make_node("Gather", ["kv_shape", "at_2"], ["kv_len"]),
    helper.make_node("Shape", ["attention_mask"], ["mask_shape"]),
    helper.make_node("Gather", ["mask_shape", "at_1"], ["mask_len"]),
    helper.make_node("Sub", ["kv_len", "mask_len"], ["offset"]),
    helper.make_node("ReduceSum", ["attention_mask", "at_1"], ["mask_sum"], keepdims=0),
    helper.make_node("ReduceMax", ["position_ids"], ["last_position"], axes=[1], keepdims=0),
    helper.make_node("Add", ["last_position", "one"], ["position_len"]),
    helper.make_node("Add", ["mask_sum", "position_len"], ["both"]),
    helper.make_node("Div", ["both", "two"], ["length"]),
    helper.make_node("Add", ["length", "offset"], ["total"]),
    helper.make_node("OneHot", ["total", "depth", "off_on"], ["onehot"]),
    helper.make_node("Unsqueeze", ["onehot", "at_1"], ["onehot_3d"]),
    helper.make_node("Shape", ["input_ids"], ["ids_shape"]),
    helper.make_node("Concat", ["ids_shape", "depth"], ["logits_shape"], axis=0),
    helper.make_node("Expand", ["onehot_3d", "logits_shape"], ["logits"]),
]
kv = lambda name, seq: helper.make_tensor_value_info(name, TensorProto.FLOAT, ["B", 1, seq, 2])
graph = helper.make_graph(
    nodes,
    "tiny_decoder",
    [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["B", "T"]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["B", "S"]),
        kv("past_key_values.0.key", "P"),
        kv("past_key_values.0.value", "P"),
    ],
    [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "S", vocab]),
        kv("present.0.key", "T"),
        kv("present.0.value", "T"),
    ],
    [
        helper.make_tensor("axes_1_3", TensorProto.INT64, [2], [1, 3]),
        helper.make_tensor("ones_kv", TensorProto.FLOAT, [1, 1, 1, 2], [1, 1]),
        helper.make_tensor("at_1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("at_2", TensorProto.INT64, [1], [2]),
        helper.make_tensor("one", TensorProto.INT64, [], [1]),
        helper.make_tensor("two", TensorProto.INT64, [], [2]),
        helper.make_tensor("depth", TensorProto.INT64, [1], [vocab]),
        helper.make_tensor("off_on", TensorProto.FLOAT, [2], [0, 1]),
    ],
)


def save(name, dropped=None, replaced={}, open_dim=False):
    """Writes the graph without input `dropped`; `replaced` maps a node's output
    to the nodes that take its place."""
    variant = helper.make_graph(
        [n for node in nodes for n in replaced.get(node.output[0], [node])],
        graph.name,
        [i for i in graph.input if i.name != dropped],
        graph.output,
        graph.initializer,
    )
    for value in variant.input:
        if open_dim and value.name.startswith("past_key_values"):
            value.type.tensor_type.shape.dim[3].dim_param = "D"
    model = helper.make_model(variant, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    save_model(model, here / name)


save("model.onnx")
# Like a model of onnxruntime-genai's builder.
save("open_dim.onnx", open_dim=True)
# Takes the mask and positions, but counts padding all the same.
save(
    "ignores_mask.onnx",
    replaced={"mask_sum": [helper.make_node("Identity", ["kv_len"], ["mask_sum"])]},
)
# These two lack an input, so they count padding as tokens.
save(
    "no_mask.onnx",
    "attention_mask",
    {
        "mask_shape": [],
        "mask_len": [helper.make_node("Identity", ["kv_len"], ["mask_len"])],
        "mask_sum": [helper.make_node("Identity", ["kv_len"], ["mask_sum"])],
    },
)
save(
    "no_positions.onnx",
    "position_ids",
    {
        "positions": [
            helper.make_node("Shape", ["input_ids"], ["step_shape"]),
            helper.make_node("Shape", ["past_key_values.0.key"], ["past_shape"]),
            helper.make_node("Gather", ["past_shape", "two"], ["past_len"]),
            helper.make_node("Gather", ["step_shape", "one"], ["step_len"]),
            helper.make_node("Add", ["past_len", "step_len"], ["seen"]),
            helper.make_node("Range", ["past_len", "seen", "one"], ["range"]),
            helper.make_node("Expand", ["range", "step_shape"], ["derived"]),
            helper.make_node("Cast", ["derived"], ["positions"], to=TensorProto.FLOAT),
        ],
        "last_position": [
            helper.make_node("ReduceMax", ["derived"], ["last_position"], axes=[1], keepdims=0)
        ],
    },
)


def constant(name, value, kind=TensorProto.INT64, shape=()):
    return helper.make_node("Constant", [], [name], value=helper.make_tensor(name, kind, shape, value))


# Counts padding only once the cache is in use.
save(
    "ignores_mask_later.onnx",
    replaced={
        "mask_sum": [
            helper.make_node("ReduceSum", ["attention_mask", "at_1"], ["real_sum"], keepdims=0),
            helper.make_node("Shape", ["past_key_values.0.key"], ["past_shape"]),
            helper.make_node("Gather", ["past_shape", "at_2"], ["past_len"]),
            constant("none", [0]),
            helper.make_node("Equal", ["past_len", "none"], ["first"]),
            helper.make_node("Where", ["first", "real_sum", "kv_len"], ["mask_sum"]),
        ]
    },
)
# Returns the logits of the last token only.
save(
    "last_logits.onnx",
    replaced={"logits": [helper.make_node("Identity", ["onehot_3d"], ["logits"])]},
)
# Looks its positions up in a table of 80, and fails past it.
save(
    "position_table.onnx",
    replaced={
        "positions": [
            constant("table", list(range(80)), shape=[80]),
            helper.make_node("Gather", ["table", "position_ids"], ["looked_up"]),
            helper.make_node("Cast", ["looked_up"], ["positions"], to=TensorProto.FLOAT),
        ]
    },
)
# Divides by zero in the rows of length 5, which gives NaN.
save(
    "nan_at_5.onnx",
    replaced={
        "onehot": [
            helper.make_node("OneHot", ["total", "depth", "off_on"], ["picked"]),
            constant("five", [5], shape=[1]),
            constant("one_float", [1.0], TensorProto.FLOAT),
            helper.make_node("Gather", ["picked", "five"], ["is_five"], axis=1),
            helper.make_node("Sub", ["one_float", "is_five"], ["divisor"]),
            helper.make_node("Div", ["picked", "divisor"], ["onehot"]),
        ]
    },
)


def int4(name, rows, scale):
    """Initializers for MatMulNBits weights in blocks of 32, the values given in `scale`s."""
    packed = bytearray()
    for row in rows:
        row = [v + 8 for v in row]
        packed += bytes(low | high << 4 for low, high in zip(row[::2], row[1::2]))
    return [
        helper.make_tensor(name, TensorProto.UINT8, [len(rows), 1, 16], bytes(packed), raw=True),
        helper.make_tensor(f"{name}_scale", TensorProto.FLOAT, [len(rows), 1], [scale] * len(rows)),
    ]


def matmul(data, weight, out, rows, columns):
    return helper.make_node(
        "MatMulNBits", [data, weight, f"{weight}_scale"], [out], domain="com.microsoft",
        K=columns, N=rows, bits=4, block_size=32, accuracy_level=4,
    )


# int4.onnx has the operators of the builder's int4 export, which the others lack,
# and shares its first and last weights. Its attention finds the token two before,
# by its rotary position, and picks the token after that one, so t1 t5 t3 goes on
# with t2 t6 t4.

# A token's hidden state has ones at four of 32 places. Keys are the same for every
# token, so that only the rotation tells them apart; queries are turned back by two.
angles = [math.pi / 2, math.pi / 4, math.pi / 8, math.pi] * 2
turned = [f(-2 * a) for f in (math.cos, math.sin) for a in angles]
embedding = [[int(i // 4 == token) for i in range(32)] for token in range(vocab)]
next_token = [embedding[token - 1] for token in range(vocab)] + [[0] * 32] * 8
int4_graph = helper.make_graph(
    [
        helper.make_node("Reshape", ["embed", "flat"], ["embed_flat"]),
        helper.make_node(
            "GatherBlockQuantized", ["embed_flat", "input_ids", "embed_scale"], ["hidden"],
            domain="com.microsoft", bits=4, block_size=32, gather_axis=0, quantize_axis=1,
        ),
        matmul("hidden", "q", "query", 32, 32),
        matmul("hidden", "k", "key", 16, 32),
        matmul("hidden", "v", "value", 16, 32),
        helper.make_node("ReduceSum", ["attention_mask", "at_1"], ["mask_sum"], keepdims=0),
        helper.make_node("Sub", ["mask_sum", "one"], ["last"]),
        helper.make_node("Cast", ["last"], ["seqlens_k"], to=TensorProto.INT32),
        helper.make_node("Shape", ["attention_mask"], ["mask_shape"]),
        helper.make_node("Gather", ["mask_shape", "one"], ["mask_len"]),
        helper.make_node("Cast", ["mask_len"], ["total_length"], to=TensorProto.INT32),
        helper.make_node(
            "GroupQueryAttention",
            ["query", "key", "value", "past_key_values.0.key", "past_key_values.0.value",
             "seqlens_k", "total_length", "cos", "sin"],
            ["attended", "present.0.key", "present.0.value"],
            domain="com.microsoft", num_heads=2, kv_num_heads=1, do_rotary=1,
        ),
        matmul("attended", "o", "found", 32, 32),
        matmul("found", "embed", "logits", vocab, 32),
    ],
    "tiny_int4",
    [i for i in graph.input if i.name in ("input_ids", "attention_mask")]
    + [helper.make_tensor_value_info(f"past_key_values.0.{n}", TensorProto.FLOAT, ["B", 1, "P", 16])
       for n in ("key", "value")],
    [graph.output[0]]
    + [helper.make_tensor_value_info(f"present.0.{n}", TensorProto.FLOAT, ["B", 1, "T", 16])
       for n in ("key", "value")],
    [
        *int4("embed", embedding, 1.0),
        *int4("q", [[round(7 * t)] * 32 for t in turned * 2], 0.25),
        *int4("k", [[7 * (i < 8)] * 32 for i in range(16)], 0.25),
        *int4("v", next_token, 0.25),
        *int4("o", [[int(i % 16 == row // 4) for i in range(32)] for row in range(32)], 0.5),
        helper.make_tensor("flat", TensorProto.INT64, [2], [vocab, 16]),
        helper.make_tensor("at_1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("one", TensorProto.INT64, [], [1]),
        *(
            helper.make_tensor(
                n, TensorProto.FLOAT, [128, 8], [f(p * a) for p in range(128) for a in angles]
            )
            for n, f in (("cos", math.cos), ("sin", math.sin))
        ),
    ],
)
int4_model = helper.make_model(
    int4_graph,
    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
)
int4_model.ir_version = 8
save_model(int4_model, here / "int4.onnx")

# The same as scripts/import_llm.py converts it, from a float embedding that the
# output layer shares: 8 bits, weights in a file of their own, the last logits only.
floats = struct.pack("<256f", *(float(x) for row in embedding for x in row))
nodes = [n for n in int4_graph.node if n.op_type not in ("Reshape", "GatherBlockQuantized")]
tied_graph = helper.make_graph(
    [
        helper.make_node("Gather", ["table", "input_ids"], ["hidden"]),
        *nodes[:-1],
        helper.make_node("Transpose", ["table"], ["turned_table"], perm=[1, 0]),
        helper.make_node("MatMul", ["found", "turned_table"], ["logits"]),
    ],
    "tiny_imported",
    int4_graph.input,
    int4_graph.output,
    [t for t in int4_graph.initializer if t.name not in ("embed", "embed_scale", "flat")]
    + [helper.make_tensor("table", TensorProto.FLOAT, [vocab, 32], floats, raw=True)],
)
tied_model = helper.make_model(tied_graph, opset_imports=int4_model.opset_import)
tied_model.ir_version = 8
script = Path(__file__).parents[2] / "scripts" / "import_llm.py"
(here / "imported").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as folder:
    save_model(tied_model, Path(folder) / "tied.onnx")
    convert = runpy.run_path(str(script), run_name="import_llm")["convert"]
    convert(Path(folder) / "tied.onnx", here / "imported")

tokens = {"<eos>": 0, **{f"t{i}": i for i in range(1, vocab)}}
tokenizer = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {"id": 0, "content": "<eos>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
    ],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": tokens, "unk_token": "<eos>"},
}
(here / "tokenizer.json").write_text(json.dumps(tokenizer, indent=1) + "\n")
(here / "generation_config.json").write_text(json.dumps({"eos_token_id": [0]}) + "\n")
