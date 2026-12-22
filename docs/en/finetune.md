[简体中文](../zh/finetune.md)｜English

# Fine-tuned Clone

Fine-tune an open model on your chat history to get a clone that carries your speaking style. This route needs a GPU and the [fine-tuning dependencies](installation.md#fine-tuning-dependencies).

> [!IMPORTANT]
> - Results depend heavily on model size and on the amount and quality of your chat data. 7B models give average results. Models with 14B or more parameters do better.
> - WeClone is still iterating quickly, and current results do not represent final performance.

## Hardware

By default WeClone fine-tunes Qwen2.5-7B-Instruct with LoRA in the SFT stage, which needs about 16GB of VRAM. 4-bit QLoRA needs about 6GB. Other models and methods supported by [LLaMA Factory](https://github.com/hiyouga/LLaMA-Factory/tree/main#supported-models) also work. See [Hardware Requirements](https://docs.weclone.love/en/docs/deploy/hardware) on the docs site for VRAM estimates at other sizes.

## Download a model

Download from [Hugging Face](https://huggingface.co/docs/hub/models-downloading):

```bash
hf download Qwen/Qwen2.5-7B-Instruct --local-dir models/Qwen2.5-7B-Instruct
```

To use another model, change `model_name_or_path`, `template` and `lora_target` in `settings.jsonc`.

To fine-tune a multimodal model:

- set `model_name_or_path` to a vision-language model such as `./models/Qwen2.5-VL-7B-Instruct`
- set `template` to `qwen2_vl`
- add `"image"` to `include_type`
- append `,visual.merger.mlp.0,visual.merger.mlp.2` to `lora_target`

For chats mainly in English, also translate `default_system` and set `test_model_args.test_data_path` to `dataset/eval/test_data-en.json`.

## Build the training data

```bash
weclone-cli make-dataset
```

Personal information is filtered out while the training data is built:

- By default, Microsoft Presidio removes phone numbers, email addresses, credit card numbers, IP addresses, geographic location names, international bank account numbers, cryptocurrency wallet addresses, age information and generic ID numbers, but it cannot guarantee 100% detection.
- Add words or phrases to filter to `make_dataset_args.blocked_words`. Any sentence containing one is removed.

> [!IMPORTANT]
> The fine-tuned model may reveal personal information from its training data in its replies. Before deploying it for others, check the training data and test the model's replies.

### Privacy controls

`make-dataset` writes `privacy_report.json` next to the training data. The report lists how many messages were checked and removed, which kinds of personal information were found, and which chats were skipped. It never contains the removed text.

To check the data before anything is written, and without calling a model:

```bash
weclone-cli make-dataset --preview
```

To train only on chats you have consent for, list their folders in a JSON manifest and point `make_dataset_args.privacy_args.consent_file` at it:

```json
{"allowed_chats": ["Alice", "Bob"]}
```

Chats not in the manifest are skipped and named in the report. Set `make_dataset_args.privacy_args.require_confirmation` to `true` to be asked before training data is built; an unattended run then has to pass `--yes`. Set `privacy_args.report` to `false` to stop writing the report.

You can tune the time windows and other `make_dataset_args` settings to your chat habits. See [Data Preprocessing](https://docs.weclone.love/en/docs/deploy/data_preprocessing#related-parameters) on the docs site.

## Train

- Adjust `per_device_train_batch_size` and `gradient_accumulation_steps` to control VRAM usage.
- Adjust `num_train_epochs`, `lora_rank`, `lora_dropout` and other `train_sft_args` to the amount and quality of your data.

Single GPU:

```bash
weclone-cli train-sft
```

Multiple GPUs: uncomment the `deepspeed` line in `settings.jsonc`, then run:

```bash
uv pip install "deepspeed<=0.16.9"
deepspeed --num_gpus=<number_of_gpus> weclone/train/train_sft.py
```

Encrypted mode does not support distributed training yet.

## Inference and testing

Run this command to chat with your local model in a browser. No API key is required.

```bash
weclone-cli webchat-demo
```

In encrypted mode, enter your WeClone password in the terminal. On the chat page, sign in as `weclone` with the same password. Once you find suitable `temperature` and `top_p` values, save them under `infer_args` in `settings.jsonc`.

To run the preset questions, stop the chat demo with Ctrl+C and start the local inference server.

```bash
weclone-cli server --inference --port 8005
```

Keep the server running. Run this command in another terminal and enter your WeClone password when prompted.

```bash
weclone-cli test-model
```

In plaintext mode, results go to `test_result-my.txt`. In encrypted mode, use this command to export a readable copy.

```bash
weclone-cli decrypt --input test_result-my.txt.enc --output test_result-readable.txt
```

To connect a bot to the `/v1` API, see [Chat bots](chatbot.md).
