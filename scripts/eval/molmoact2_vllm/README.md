# MolmoAct2 image QA

The image benchmark launcher serves `allenai/MolmoAct2` in BF16 using its native chat template, tokenizer, image processor and text-generation mask. The mask excludes the checkpoint's 2,051 action tokens. The pinned revision is `e432d85f6e039edca44afb93c262f3084ab72a9c`.

From the root of the Ora checkout, install the evaluator and the MolmoAct2 runtime and score the 16-image ERQA question.

```sh
bash scripts/playground_setup.sh --lmms --molmoact2
CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval/run_ora_lmms_eval.sh \
  --backend vllm --tasks erqa --offset 167 --limit 1
```

Setup installs the plugin and its pinned vLLM 0.17.1, Transformers 4.57.6 and CUDA 12.9 PyTorch wheels into `scripts/eval/molmoact2_vllm/.venv`. The runtime targets x86-64 Linux, Python 3.12 and NVIDIA GPUs. The launcher defaults to two visible GPUs for tensor parallelism.

Model setup downloads the files in `checkpoint.json` to `${MODELS_DIR:-.cache/models}/.hub`, verifies every SHA-256 digest and installs a serving view at `${MODELS_DIR:-.cache/models}/molmoact2`. The view links the original weights and model code, and converts the release's Transformers 5 processor and tokenizer metadata for Transformers 4.57.6. Keep the Hub cache alongside the view. To build an equivalent view from an existing copy of the pinned checkpoint, run the following command.

```sh
scripts/eval/molmoact2_vllm/.venv/bin/python scripts/eval/molmoact2_vllm/prepare.py \
  /path/to/original /path/to/serving-view
```

The adapter uses one 378×378 view per image and adds its visual features to the image patch embeddings. The release model permits bidirectional attention across all images in one prompt. The launcher uses eager execution, full prefill and disabled prefix caching so the adapter can apply that attention mask at every decoder layer. Its serving options are shown below for direct comparisons.

```sh
source serving/loopback.sh
enable_loopback
VLLM_HOST_IP=127.0.0.1 VLLM_PLUGINS=molmoact2_lmms CUDA_VISIBLE_DEVICES=0,1 \
  scripts/eval/molmoact2_vllm/.venv/bin/python -m vllm.entrypoints.openai.api_server \
    --host 127.0.0.1 --port 18254 --model "${MODELS_DIR:-.cache/models}/molmoact2" \
    --served-model-name molmoact2 --trust-remote-code --dtype bfloat16 \
    --tensor-parallel-size 2 --max-model-len 16384 --max-num-seqs 32 \
    --max-num-batched-tokens 16384 --gpu-memory-utilization 0.65 --seed 42 \
    --generation-config vllm --chat-template-content-format openai \
    --limit-mm-per-prompt '{"image":16}' --enforce-eager \
    --no-enable-prefix-caching --no-enable-chunked-prefill --mm-processor-cache-gb 0
```
