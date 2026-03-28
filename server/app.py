from fastapi import FastAPI
from models import MLOpsAction
from server.env import MLOpsEnvironment
import asyncio
import uvicorn
import traceback

# Initialize the core app and our global environment state
app = FastAPI(title="MLOps Triage Environment")
global_env = MLOpsEnvironment()

# --- MANDATORY COMPETITION ENDPOINTS ---

@app.get("/")
def ping_root():
    """Phase 1 Automated Ping Test Gatekeeper."""
    return {"status": "200 OK", "environment": "mlops-endpoint-triage"}

@app.get("/tasks")
def get_tasks():
    """Returns the task list AND the Pydantic schema to satisfy spec compliance."""
    return {
        "tasks": [
            {"id": 1, "difficulty": "easy", "description": "Fix the JSON config typo (vocal_size vs vocab_size)."},
            {"id": 2, "difficulty": "medium", "description": "Resolve the requirements.txt version clash."},
            {"id": 3, "difficulty": "medium", "description": "Fix the hardcoded PyTorch .cuda() call to map to CPU."},
            {"id": 4, "difficulty": "hard", "description": "Fix the safetensors key mismatch via Python script."},
            {"id": 5, "difficulty": "hard", "description": "Inject the missing Hugging Face Jinja2 chat_template."}
        ],
        "action_schema": MLOpsAction.model_json_schema()
    }

@app.get("/grader")
def get_grader():
    """Returns the deterministic float score of the last completed episode."""
    return {"score": global_env.state().current_score}

@app.get("/baseline")
async def trigger_baseline():
    """Triggers the in-memory OpenAI script, bypassing HTTP timeouts."""
    try:
        from inference import run_eval_loop
        results = await run_eval_loop(global_env)
        return {"status": "success", "scores": results}
    except ImportError:
        return {"status": "pending", "message": "inference.py not yet implemented (Phase 5)."}
    except Exception as e:
        # SURGICAL FIX: Capture the exact API crash and show it in the browser
        return {
            "status": "error", 
            "error_type": type(e).__name__,
            "message": str(e),
            "traceback": traceback.format_exc()
        }

# --- OPENENV VALIDATOR REQUIREMENT ---
def main():
    """Entrypoint required by the openenv CLI linter."""
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
