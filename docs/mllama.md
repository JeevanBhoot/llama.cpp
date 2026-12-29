# Llama 3.2 11B Vision Instruct

Use the full `MllamaForConditionalGeneration` checkpoint. The decoder has 32 causal self-attention layers and eight gated cross-attention layers. A text-only prompt skips the eight cross-attention layers. A text-only Llama GGUF exported from the 32 layers cannot use this image encoder.

## Convert

Install the [converter requirements](../requirements/requirements-convert_hf_to_gguf.txt). Use an authorized local copy of [Meta's model](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) with its tokenizer, chat template and preprocessing files. Run from the repository root.

```sh
hf_dir="$PWD/build-mllama/hf"
out="$PWD/build-mllama/data"
mkdir -p "$out"
python3 convert_hf_to_gguf.py "$hf_dir" --outtype bf16 --outfile "$out/bf16.gguf"
python3 convert_hf_to_gguf.py "$hf_dir" --outtype bf16 --mmproj --outfile "$out/mmproj-bf16.gguf"
```

For [Llama-Mobile](https://github.com/graphcore-research/llama-mobile-vlm), keep the original 40-layer configuration. Put one checkpoint in a separate directory with the same metadata. The following example uses the released QAT file.

```sh
src="$PWD/build-mllama/qat"
mkdir -p "$src"
for f in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json chat_template.json
do
    ln -s "$hf_dir/$f" "$src/$f"
done
ln -s "$PWD/build-s3d8/study/release.sqt" "$src/model.sqt"
python3 convert_hf_to_gguf.py "$src" --outtype bf16 --outfile "$out/qat.gguf"
python3 convert_hf_to_gguf.py "$src" --outtype bf16 --mmproj --outfile "$out/mmproj-qat.gguf"
```

For the original Graphcore GPTQ checkpoint, keep `gptq-s3d8.safetensors` alongside its own configuration, tokenizer and processor files.

```sh
src="$PWD/models/gptq-s3d8-11b"
python3 convert_hf_to_gguf.py "$src" --outtype bf16 --outfile "$out/gptq.gguf"
python3 convert_hf_to_gguf.py "$src" --outtype bf16 --mmproj --outfile "$out/mmproj-gptq.gguf"
```

The GPTQ file contains master weights, fitted scales and centroids. The dense evaluation export lacks the fitted parameters. For the separate Graphcore packed release, link the packed file as `model.safetensors` in a fresh directory with the Meta metadata. Both conversions keep S3D8 tensors packed. The output type selects the precision for the remaining dense weights. Use the decoder and projector from the same conversion.

| Checkpoint | Vision input | Weight handling |
| --- | --- | --- |
| Meta BF16 | Up to four 560 x 560 tiles | Explicit gates, with tanh applied during conversion |
| Graphcore packed or training safetensors | Same tiling as Meta | Preserve packed triplets or pack master weights with the checkpoint's centroids and scales |
| Graphcore version 3 `.sqt` | One 560 x 560 tile | Keep the folded gates and positional embeddings |

The [S3D8 kernels](s3d8.html) use INT8 activations and packed weights. The HF projector input columns are reordered along with their codes to match the order of the five selected vision features and the global output. GPTQ master tensors with parameter scales have no saved padding lanes. For the last incomplete triplet the converter matches just the live lanes.

The converter reads `transformers_version` from the checkpoint configuration. Transformers 4.50.3 and the mobile engine select the inputs of vision blocks 3, 7, 15, 23 and 30. Transformers 5.12.1 in the GPTQ directory selects their outputs. For Transformers 5 checkpoints, the converter stores the corresponding input indices 4, 8, 16, 24 and 31 in the projector GGUF.

## Run on CPU

```sh
cmake -S . -B build-mllama -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF -DLLAMA_BUILD_UI=ON -DLLAMA_CONNECT=OFF
cmake --build build-mllama -j 8 --target llama-cli llama-server llama-mtmd-cli
bin=build-mllama/bin
model=qat
"$bin/llama-cli" -m "$out/$model.gguf" --mmproj "$out/mmproj-$model.gguf" \
    --image tools/mtmd/test-1.jpeg -p "Describe this image." \
    -c 1024 -t 8 --no-repack --temp 0 -n 32 -st --no-warmup
"$bin/llama-server" -m "$out/$model.gguf" --mmproj "$out/mmproj-$model.gguf" \
    -c 4096 -np 2 -t 8 --no-repack --temp 0 --host 127.0.0.1 --port 18491 --no-warmup
```

Set `model=gptq` for the GPTQ files or `model=bf16` for the Meta files. To run text only, omit the image and projector and pass `--no-mmproj`. For the Web UI, open [the local server](http://127.0.0.1:18491/), attach `tools/mtmd/test-1.jpeg` and ask "What is the main headline in this image?" Then ask "Which newspaper is it?" in the same conversation.

On Apple silicon, the BF16 encoder benefits from Accelerate. Use a separate build and select BLAS for the projector. Keep the S3D8 build on the CPU kernels.

```sh
cmake -S . -B build-mllama/blas -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=ON -DGGML_ACCELERATE=ON
cmake --build build-mllama/blas -j 8 --target llama-cli
build-mllama/blas/bin/llama-cli -m "$out/bf16.gguf" --mmproj "$out/mmproj-bf16.gguf" \
    --mmproj-device BLAS --flash-attn on --image tools/mtmd/test-1.jpeg -p "Describe this image." \
    -c 1024 -t 8 --no-repack --temp 0 -n 32 -st --no-warmup
```

## Decoder and cache

- The image marker occupies one position. Its ID is 128256, just beyond the output vocabulary. The input embedding table has 128264 rows.
- The encoder produces 1601 rows per tile. The [Transformers 4.50.3 reference](https://github.com/huggingface/transformers/blob/v4.50.3/src/transformers/models/mllama/modeling_mllama.py) pads to four tiles. Before the marker, completely masked rows attend to all tiles and skip the cross-attention MLP. From the marker onward, only valid tiles are visible. The prefix and image therefore share one cache entry.
- Each cross-attention layer projects its own image keys and values once. They are stored in FP16 on the CPU, separately from text KV, and reused on subsequent turns. At 1024 KV channels the eight layers use about 50 MiB for one tile and 200 MiB for four.
- Use one image per conversation and text follow-ups. Start a fresh conversation for another image. Context shifting is disabled. The server requires a text token after the image, which the assistant chat template supplies. Video, multi-image prompts and GPU execution have not been validated.
