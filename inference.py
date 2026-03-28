import os
import json
import asyncio
from openai import OpenAI
from models import MLOpsAction
from server.env import MLOpsEnvironment

async def run_eval_loop(env=None):
    """
    Runs the baseline agent against all tasks.
    Can be called by FastAPI (/baseline) or run natively via CLI.
    """
    # If not called from the FastAPI server, instantiate a local environment
    if env is None:
        env = MLOpsEnvironment()

    # STRICT COMPLIANCE: Using OpenAI client with specific competition Env Vars
    client = OpenAI(
        base_url=os.getenv("API_BASE_URL", "https://api.openai.com/v1"), 
        api_key=os.getenv("HF_TOKEN", os.getenv("OPENAI_API_KEY")) # HF_TOKEN is primary, fallback for local dev
    )
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")

    action_schema = json.dumps(MLOpsAction.model_json_schema(), indent=2)

    results = {}
    total_tasks = 5
    max_steps = 15 # Hard cap to guarantee < 20 min runtime

    print(f"Starting Baseline Evaluation using model: {model_name}")

    for task_id in range(1, total_tasks + 1):
        print(f"\n--- Starting Task {task_id} ---")
        obs = env.reset(task_id=task_id)

        # System prompt injected with our strict Pydantic schema
        messages = [
            {"role": "system", "content": f"You are an expert MLOps debugging agent. You must output raw JSON only, matching this schema perfectly:\n{action_schema}"}
        ]

        step_count = 0
        done = False

        while not done and step_count < max_steps:
            step_count += 1

            # Append the current observation to the agent's context
            messages.append({
                "role": "user", 
                "content": f"Objective: {obs.task_objective}\nTerminal Output: {obs.terminal_output}\nLast Status: {obs.last_command_status}\n\nWhat is your next action?"
            })

            try:
                # STRICT COMPLIANCE: Reproducibility via seed and temperature
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0.0,
                    seed=42,
                    response_format={"type": "json_object"}
                )

                raw_action = response.choices[0].message.content
                action_dict = json.loads(raw_action)

                # Parse into our Pydantic model
                action = MLOpsAction(**action_dict)

                # Step the environment
                obs, reward, done, info = env.step(action)

                # Record the agent's action for its own context memory
                messages.append({"role": "assistant", "content": raw_action})
                print(f"Step {step_count}: Action={action.command} | Reward={reward.value} | Status={obs.last_command_status}")

            except Exception as e:
                print(f"Step {step_count} failed: {e}")
                break

        final_score = env.state().current_score
        results[f"task_{task_id}"] = final_score
        print(f"Task {task_id} Complete. Final Score: {final_score}")

    print("\n=== FINAL BASELINE SCORES ===")
    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    # STRICT COMPLIANCE: "The inference script must be named inference.py and placed in the root directory"
    asyncio.run(run_eval_loop())
