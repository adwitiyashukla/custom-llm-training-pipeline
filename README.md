# custom-llm-training-pipeline

Give it a client spec, get back a trained, evaluated and hosted language model.

Live demo: https://huggingface.co/spaces/adwitiyashukla/custom-llm-training-pipeline

Everything in the pipeline is written from scratch in PyTorch: the byte level BPE tokenizer, the transformer, the pretraining loop, SFT, DPO, the eval, the int8 export and the OpenAI compatible server. There is no transformers or tokenizers library anywhere in the repo. The point was to take a requirement from a client and turn it into a model that is scored against that requirement, not against a generic benchmark.

## Two clients, one pipeline

| client | what they asked for | data | what the eval checks |
|---|---|---|---|
| storyteller | a bedtime story model for kids aged 4 to 8 that runs on the device, uses the words a parent picks, never uses words from their banned list and ends properly | TinyStories, 4.96M stories | required words present, dialogue when asked for, banned words, 50 to 300 words, story ends on a full sentence |
| sqlbot | a small text to SQL model that runs on a CPU box next to the warehouse and answers with one SQL statement | gretel synthetic text to SQL, 100k pairs | runs the model's query and the gold query on sqlite and compares the rows |

Both specs live in clients/. The spec is the whole contract: data sources, model size, training budget, generation settings, the metrics, and the floors the build has to clear. Same code, two very different models.

## Results

Both models were trained on Kaggle on two T4 GPUs, fp16 mixed precision, DDP across the two cards. Every stage is scored on the same 1000 held out prompts, so the tables show what each stage added.

storyteller: 27.8M parameters, 500M tokens of pretraining in 179 minutes, then SFT on 100k examples (25 minutes) and DPO on 4000 mined pairs (2 minutes).

| stage | pass rate | word coverage | dialogue | banned rate | ended | mean words | perplexity |
|---|---|---|---|---|---|---|---|
| pretrain | 0.000 | 0.061 | 0.594 | 0.001 | 0.978 | 47 | 3.21 |
| sft | 0.248 | 0.645 | 0.970 | 0.014 | 1.000 | 145 | 3.47 |
| dpo | 0.899 | 0.988 | 0.999 | 0.021 | 0.987 | 205 | 3.65 |
| export (int8) | 0.887 | 0.983 | 0.998 | 0.024 | 0.989 | 205 | 3.65 |

sqlbot: 12.6M parameters, 80M tokens of pretraining in 19 minutes, then SFT for two epochs over 100k pairs (20 minutes) and DPO on 4000 mined pairs (1 minute).

| stage | execution accuracy | valid SQL | exact match | perplexity |
|---|---|---|---|---|
| pretrain | 0.000 | 0.000 | 0.000 | 2.23 |
| sft | 0.583 | 0.693 | 0.269 | 4.03 |
| dpo | 0.493 | 0.663 | 0.166 | 4.17 |
| export (int8) | 0.585 | 0.696 | 0.273 | 4.03 |

Pass rate means every part of the contract held at once. Execution accuracy is measured on the 77.9 percent of test queries whose gold SQL runs on sqlite, the rest use Postgres syntax the eval cannot execute. Valid SQL counts every prompt, so its ceiling is about 0.78 for the same reason. Perplexity is measured on the raw validation shards, so it goes up after SFT and DPO as the model moves toward the chat format. It is there to catch a broken checkpoint, not as a target.

What the numbers say. The pretrained model knows the language but not the job. SFT teaches the format: dialogue jumps to 97 percent and the stories reach a proper length. DPO is where the storyteller contract gets enforced. The pairs come from the model's own samples. For each prompt the rejected side is one of its failing stories, and the chosen side is one of its passing stories when it has one (55 percent of the pairs) or the dataset story otherwise, so the model learns exactly the mistakes it makes. Word coverage goes from 0.65 to 0.99 and the pass rate from 0.25 to 0.90.

DPO did the opposite for sqlbot. Execution accuracy fell from 0.583 to 0.493 and exact match from 0.269 to 0.166. The pairs were weak there: 44 percent of the SFT samples already passed, and over the last tenth of DPO training the model preferred the chosen side in only 61 percent of pairs, against 81 percent for storyteller. Because of this the export does not assume the last stage is the best one. It reads the eval reports and keeps the checkpoint with the best value of the first gate in the spec, which is why sqlbot ships the SFT checkpoint. The int8 export costs nothing measurable on either model.

Gates. sqlbot clears both of its floors (execution accuracy 0.4, valid SQL 0.6). The valid SQL floor started at 0.8, which sat above the 0.78 ceiling of the dataset, so I corrected it to 0.6 after the first run. storyteller clears the pass rate floor of 0.5 but not the banned words floor of 0.01: 2.4 percent of the exported model's stories contain a word from the list, and the rate grew with post training as the stories got longer (the training data itself contains words like hate and died). The build reports the failure and exits with code 1. On the serving side the server watches the stream and stops a story with finish_reason content_filter the moment a banned word appears, which is what the demo does.

## How a build runs

python -m llmpipe build runs these stages in order and skips the ones that are already done, so a crashed run picks up where it stopped.

| stage | what happens |
|---|---|
| data | download the sources, parse them into records, drop exact and near duplicates (MinHash), split train and val |
| tokenizer | train a byte level BPE on the client corpus, vocabulary size from the spec |
| tokenize | pack the corpus into uint16 token shards |
| pretrain | Llama style decoder (RoPE, RMSNorm, SwiGLU, grouped query attention), AdamW, cosine schedule, fp16 or bf16 depending on the GPU, DDP when more than one GPU is visible, checkpoint and resume |
| sft | chat format with the system prompt from the spec, loss only on the answer tokens |
| mine | sample a few answers per prompt from the SFT model, score them against the contract, pair a passing answer with a failing one |
| dpo | direct preference optimization on those pairs, reference model frozen |
| eval | perplexity on the val shards plus the client's metrics on held out prompts, then the gates |
| export | int8 weight only quantization of the best stage, safetensors, the tokenizer, the spec and a generated model card |

Every stage from pretrain on is evaluated right after it finishes, and the export is evaluated once more, so the numbers above are the same reports the build prints. If a gate is not met the build exits with code 1 after the export, so the model is still there to look at.

For storyteller the MinHash pass dropped 196,688 near duplicate stories out of 4.96M before training.

## Serving

python -m llmpipe serve loads any number of exports into one process and exposes them as OpenAI compatible endpoints: /v1/models, /v1/chat/completions and /v1/completions, with streaming. Requests that arrive together are batched into one generation pass. A KV cache makes each step cheap and left padding lets different prompt lengths share a batch. The root page is a small chat UI over the same API, which is what the Space runs. On the free CPU tier of the Space a 200 word story streams in about 3 seconds.

```
curl https://adwitiyashukla-custom-llm-training-pipeline.hf.space/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"sqlbot\", \"messages\": [{\"role\": \"user\", \"content\": \"Schema:\\nCREATE TABLE orders (id INT, customer TEXT, amount DECIMAL(10,2));\\n\\nQuestion: What is the total amount per customer?\"}]}"
```

## Run it

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
```

The tests build both clients end to end on tiny synthetic data, so they run on a laptop in about a minute.

A real build needs a GPU and internet access for the datasets:

```
python -m llmpipe build --spec clients/storyteller/spec.toml
python -m llmpipe build --spec clients/sqlbot/spec.toml
python -m llmpipe serve --export runs/storyteller/export runs/sqlbot/export
```

python -m llmpipe chat --export runs/sqlbot/export gives a terminal chat with one model. python -m llmpipe inspect prints the first parsed records of a spec's sources, which is how I checked the parsers before spending GPU hours.

## Layout

```
clients/              one spec.toml per client
llmpipe/spec.py       loads and validates a spec
llmpipe/data.py       download, parse, dedup, split, shard
llmpipe/tokenizer.py  byte level BPE
llmpipe/model.py      transformer, KV cache, batched sampling
llmpipe/train.py      pretraining loop, DDP, checkpoints
llmpipe/posttrain.py  SFT, pair mining, DPO
llmpipe/tasks/        the two task types: story and sql
llmpipe/evaluate.py   metrics, gates, reports
llmpipe/export.py     best stage selection, int8 export, model card
llmpipe/serve.py      FastAPI server and the chat page
llmpipe/cli.py        build, eval, serve, chat, inspect
tests/                synthetic replicas of both datasets and the tests
Dockerfile            the image the Space runs
```
