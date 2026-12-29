from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import Tensor

from .base import MmprojModel, ModelBase, gguf
from .llama import LlamaModel
from .s3d8 import index_sqt, s3d8_names, write_s3d8


def _has_gptq_checkpoint(path: Path) -> bool:
    if not (path / "gptq-s3d8.safetensors").is_file():
        return False
    if (path / "model.sqt").is_file():
        raise ValueError("Provide either model.sqt or gptq-s3d8.safetensors")
    return True


@ModelBase.register("MllamaForConditionalGeneration")
@ModelBase.example("unsloth/Llama-3.2-11B-Vision-Instruct")
class MllamaModel(LlamaModel):
    model_arch = gguf.MODEL_ARCH.MLLAMA
    undo_permute = False

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        if remote_hf_model_id is None and _has_gptq_checkpoint(self.dir_model):
            return self.index_local_tensors("gptq-s3d8")
        return super().index_tensors(remote_hf_model_id)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        # Quantization metadata uses the original checkpoint names.
        return item if super().filter_tensors(item) else None

    def set_vocab(self):
        # The image token is input-only. mtmd inserts it outside the output vocabulary.
        size = self.hparams["vocab_size"]
        if self.hparams["image_token_index"] != size:
            raise ValueError("Mllama expects the image token immediately after the text vocabulary")
        self.hparams["vocab_size"] = size + 1
        tokens, types, pre = self.get_vocab_base()
        self.hparams["vocab_size"] = size
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(pre)
        self.gguf_writer.add_token_list(tokens[:size])
        self.gguf_writer.add_token_types(types[:size])

        vocab = gguf.SpecialVocab(self.dir_model, load_merges=True, n_vocab=size)
        # The server passes the media marker inside a text message.
        if isinstance(vocab.chat_template, str):
            vocab.chat_template = vocab.chat_template.replace(
                "namespace(has_images=false)", "namespace(has_images=('__media_' in (messages | tojson)))")
        vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        key = gguf.Keys.Attention.CROSS_ATTENTION_LAYERS.format(arch=self.gguf_writer.arch)
        self.gguf_writer.add_key_value(key, self.hparams["cross_attention_layers"], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        name = name.replace("language_model.", "").replace(".cross_attn.", ".self_attn.")
        if name.endswith(".cross_attn_attn_gate"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_GATE, bid), data_torch.tanh()
        elif name.endswith(".cross_attn_mlp_gate"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_INP, bid), data_torch.tanh()
        else:
            yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("MllamaForConditionalGeneration")
@ModelBase.example("unsloth/Llama-3.2-11B-Vision-Instruct")
class MllamaVisionModel(MmprojModel):
    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        self.mobile = remote_hf_model_id is None and (self.dir_model / "model.sqt").is_file()
        if remote_hf_model_id is None and _has_gptq_checkpoint(self.dir_model):
            return self.index_local_tensors("gptq-s3d8")
        if self.mobile:
            return index_sqt(self.dir_model / "model.sqt", self.model_arch)
        return super().index_tensors(remote_hf_model_id)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        return item if "vision_model." in name or "multi_modal_projector." in name or name == "_quantisation_meta" else None

    def get_vision_config(self):
        config = self.global_config["vision_config"].copy()
        self.n_local = config["num_hidden_layers"]
        config["num_hidden_layers"] += config["num_global_layers"]
        config["num_attention_heads"] = config["attention_heads"]
        return config

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.MLLAMA)
        self.gguf_writer.add_vision_attention_layernorm_eps(self.hparams["norm_eps"])
        self.gguf_writer.add_vision_use_gelu(True)
        taps = self.hparams["intermediate_layers_indices"]
        # Transformers 5 records block outputs. The graph collects the inputs of the next blocks.
        if not self.mobile and (self.global_config.get("transformers_version") or "").startswith("5."):
            taps = [i + 1 for i in taps]
        self.gguf_writer.add_vision_feature_layers(taps)
        self.gguf_writer.add_vision_preproc_max_tiles(1 if self.mobile else self.hparams["max_num_tiles"])
        self.gguf_writer.add_uint32(gguf.Keys.ClipVision.NUM_GLOBAL_LAYERS, self.hparams["num_global_layers"])

    def prepare_tensors(self):
        names = s3d8_names(self.model_tensors)
        if names:
            write_s3d8(self, names)
        super().prepare_tensors()
        if names:
            self.ftype = gguf.LlamaFileType.MOSTLY_S3D8

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if self.ftype == gguf.LlamaFileType.MOSTLY_BF16 and (self.mobile or name.endswith(".patch_embedding.weight")):
            return gguf.GGMLQuantizationType.BF16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        source = name
        name = name.removeprefix("model.")
        if name.startswith("vision_model.global_transformer.layers."):
            assert bid is not None
            name = name.replace(f"global_transformer.layers.{bid}.", f"transformer.layers.{bid + self.n_local}.")
            bid += self.n_local

        if name.startswith("multi_modal_projector."):
            suffix = ".bias" if name.endswith(".bias") else ".weight"
            if suffix == ".weight":
                # Put the tapped layers in separate blocks, followed by the global output.
                if self.mobile:
                    data_torch = data_torch.transpose(0, 1).flatten(1)
                else:
                    d = self.hparams["hidden_size"]
                    taps = data_torch[:, d:].reshape(data_torch.shape[0], d, -1).transpose(1, 2).flatten(1)
                    data_torch = torch.cat((taps, data_torch[:, :d]), dim=1)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_MMPROJ, 0, suffix), data_torch
        elif name.endswith(".gate_attn"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_LAYER_SCALE_1, bid), data_torch.tanh()
        elif name.endswith(".gate_ffn"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_LAYER_SCALE_2, bid), data_torch.tanh()
        elif name.endswith(".patch_embedding.weight"):
            yield self.map_tensor_name(name), data_torch.flatten(1)
        elif name in ("vision_model.class_embedding", "vision_model.class_embedding.weight"):
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_ENC_EMBD_CLS, suffix=""), data_torch
        elif name == "vision_model.positional_embedding.weight":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_ENC_EMBD_POS), data_torch
        elif name == "vision_model.tile_embedding_post.weight":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_TILE_POST), data_torch
        elif name == "vision_model.gated_positional_embedding.embedding":
            gate = self.model_tensors[source.removesuffix("embedding") + "gate"]().float().tanh()
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_ENC_EMBD_POS), data_torch * (1 - gate)
        elif "_positional_embedding." in name:
            key = {
                "gated_positional_embedding": gguf.MODEL_TENSOR.V_TILE_POS,
                "pre_tile_positional_embedding": gguf.MODEL_TENSOR.V_TILE_PRE,
                "post_tile_positional_embedding": gguf.MODEL_TENSOR.V_TILE_POST,
            }[name.split(".")[1]]
            if name.endswith(".gate"):
                yield self.format_tensor_name(key, suffix=".scale"), data_torch.tanh()
            else:
                yield self.format_tensor_name(key), data_torch
        else:
            yield from super().modify_tensors(data_torch, name, bid)
