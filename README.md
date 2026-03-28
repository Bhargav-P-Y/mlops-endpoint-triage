---
title: MLOps Endpoint Triage
emoji: 🛠️
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
tags:
  - openenv
---

# 🛠️ OpenEnv: MLOps Endpoint Triage

## Environment Description & Motivation (Real-World Utility)
Deploying Large Language Models to inference endpoints is notoriously fragile. Engineers frequently encounter Out-Of-Memory (OOM) CUDA crashes, missing Jinja2 chat templates, dependency version mismatches, and Safetensor dictionary key errors. 

This environment simulates the **genuine, real-world task** of an MLOps engineer triaging a broken model deployment. Agents are dropped into a secure, sandboxed container with a broken workspace and must use SWE-Agent-style bash commands to read configurations, modify Python/JSON files, and re-run deployment tests until the endpoint boots successfully.

**Infrastructure Note:** To strictly adhere to the `2 vCPU` and `8GB Memory` constraints, this environment avoids loading massive PyTorch weights. Instead, it utilizes lightweight mock parsers in `test_deploy.py` that realistically simulate heavy tracebacks using less than 150MB of RAM, allowing the evaluation script to complete well under the 20-minute limit.

## Action & Observation Spaces (Spec Compliance)

This environment fully implements the OpenEnv Pydantic Quad-Spec (`Action`, `Observation`, `Reward`, `State`).

### Action Space (`MLOpsAction`)
A highly constrained, SWE-Agent-style toolset designed to prevent zero-shot open-weights models from hallucinating unparseable bash commands.
* `command` (Literal): `["read_file", "list_directory", "search_and_replace", "write_file", "test_deploy", "submit"]`
* `filepath` (Optional[str]): Target file.
* `old_text_block` (Optional[str]): Exact text to replace.
* `new_text_block` (Optional[str]): Text to insert.

### Observation Space (`MLOpsObservation`)
* `task_objective` (str): The current bug to fix.
* `system_instructions` (str): Formatting rules injected specifically to keep open LLMs (like Nemotron 3 Super) on track.
* `terminal_output` (str): The `stdout`/`stderr` from the last command or full Python tracebacks.
* `last_command_status` (str): `Success`, `Error`, or `Corrupted`.

## Task Descriptions & Difficulty
Tasks feature a programmatic, deterministic artifact grader that parses the final file structure to award scores between `0.0` and `1.0`. 

**Dense Reward Shaping:** The environment utilizes a dense reward function, granting partial progress (+0.2) for successful file modifications and penalizing clearly undesirable behavior (-0.1) like failed deployment tests or infinite loops.

1. **The JSON Typo (Difficulty: easy):** `config.json` contains a typo (`vocal_size` instead of `vocab_size`). The agent must read the file and fix the JSON.
2. **The Dependency Clash (Difficulty: medium):** `requirements.txt` requests a library version incompatible with the server. The agent must parse the traceback and update the version.
3. **The Hardcoded CUDA (Difficulty: medium):** The model loader script has hardcoded `.cuda()` types, but the HF Space has only CPUs. The agent must rewrite the script to use CPU device mapping.
4. **The Safetensors Mismatch (Difficulty: hard):** The model config expects `attention.q_proj`, but the `.safetensors` index has `attention.wq`. The agent must mutate the index keys.
5. **The Missing Chat Template (Difficulty: hard):** The inference server crashes because `tokenizer_config.json` lacks a Jinja2 `chat_template`. The agent must inject a valid template.

## Setup and Usage Instructions

### 1. Environment Variables
The environment relies on the standard OpenAI Python client and is agnostic to the inference provider. To run the baseline inference script, ensure the following API credentials are set in your environment. 

For the most reliable free-tier reproduction without rate limits, we default to Groq's API hosting Llama 3.1:
```bash
export API_BASE_URL="[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)"
export MODEL_NAME="llama-3.1-8b-instant"
export HF_TOKEN="your_groq_api_key_here"
```

### 2. Baseline Evaluation
The baseline script (`inference.py`) evaluates the environment using the configuration above. 

Because zero-shot code modification and MLOps debugging are highly complex tasks, the 8B parameter structural baseline successfully navigates the environment, utilizes the action schema (e.g., `read_file`, `write_file`), and receives partial rewards for incremental progress. However, it safely terminates with a `0.0` final score on these hard tasks. This validates the environment's mechanical stability, proves the dense reward function works over the full trajectory, and ensures the tasks will genuinely challenge frontier models (like Nemotron 3 Super) in Phase 2.

**Reproducible Baseline Scores:**
```json
{
  "task_1": 0.0,
  "task_2": 0.0,
  "task_3": 0.0,
  "task_4": 0.0,
  "task_5": 0.0
}
```
