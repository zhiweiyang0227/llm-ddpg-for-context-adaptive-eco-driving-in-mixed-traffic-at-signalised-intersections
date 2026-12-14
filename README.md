# LLM-DDPG

Code for *Context-adaptive eco-driving in mixed traffic at signalised intersections* by Zhiwei Yang and Man-On Pun.

The repository includes the replay datasets in `data/`, the DDPG checkpoint and the Qwen LoRA adapter. Run the commands below from the repository root.

## Serve Qwen

Use Python 3.10 and a CUDA-capable GPU. The commands download the pinned [Qwen3.5-9B checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) and merge the included adapter.

```bash
python3.10 -m venv .venv/qwen
source .venv/qwen/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==5.4.0 peft==0.18.1 huggingface-hub==1.9.0 \
  'git+https://github.com/modelscope/ms-swift.git@b6af05674945e6fae3cca8fc02698bbd97cef6d9'

BASE_MODEL="$PWD/runs/qwen/base"
MERGED_MODEL="$PWD/runs/qwen/merged"
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir "$BASE_MODEL"

swift export --model "$BASE_MODEL" --model_type qwen3_5 --template qwen3_5 \
  --adapters models/qwen_lora --merge_lora true --torch_dtype float16 \
  --device_map cpu --output_dir "$MERGED_MODEL"
swift deploy --model "$MERGED_MODEL" --model_type qwen3_5 --template qwen3_5 \
  --infer_backend transformers --enable_thinking false --seed 4 --max_new_tokens 1024 \
  --served_model_name qwen-local-ft --host 127.0.0.1 --port 7008
```

## Run the controller

Leave Qwen running and open a second terminal in the repository root.

```bash
python3.10 -m venv .venv/controller
source .venv/controller/bin/activate
python -m pip install -r requirements.txt
python run.py train --out runs/train
python run.py test --out runs/test
python run.py generalisation --out runs/generalisation
```

Use a fresh output directory for each run. Test and generalisation load the included episode-600 checkpoint by default. Pass another checkpoint prefix with `--checkpoint` to evaluate it. Use `--device 0` to run the controller on a GPU.

The processed replay data derive from [pNEUMA](https://doi.org/10.5281/zenodo.10491409) (Barmpounakis and Geroliminis, [2020](https://doi.org/10.1016/j.trc.2019.11.023)). Data source: pNEUMA – open-traffic.epfl.ch.

The [Qwen base model license](models/qwen_lora/LICENSE-Qwen3.5-9B.txt) is included.
