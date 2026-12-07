# LLM model ids (Groq)

Checked on **7 Dec 2026** with `python -m eval.list_models` (Groq list-models endpoint).

The three ids below returned **HTTP 404 `model_not_found`** (they no longer exist on our Groq account) and were removed
from `llm_models.json`:

| Removed id | Family / size |
|---|---|
| `llama-3.3-70b-versatile` | Llama, 70B |
| `llama-3.1-8b-instant` | Llama, 8B |
| `qwen/qwen3-32b` | Qwen, 32B |

Models used now (all on Groq; 4 models, 3 families, 7B to 120B):

| Config id | Groq model id | Family | Size |
|---|---|---|---|
| `gpt-oss-20b` | `openai/gpt-oss-20b` | GPT-OSS (OpenAI open-weight) | 20B |
| `gpt-oss-120b` | `openai/gpt-oss-120b` | GPT-OSS (OpenAI open-weight) | 120B |
| `qwen3.8-27b` | `qwen/qwen3.8-27b` | Qwen (Alibaba) | 27B |
| `allam-2-7b` | `allam-2-7b` | ALLaM (SDAIA, Arabic-focused) | 7B |

No Llama chat model is available on the account any more (only prompt-guard classifiers). Limitation: `allam-2-7b` has a
4096-token context, so long few-shot prompts may not fit; the two GPT-OSS models are one family at two sizes.
