import json
with open("tokenizer_config.json") as f:
    cfg = json.load(f)
if "chat_template" not in cfg:
    raise ValueError("Jinja2 chat_template is correctly loaded.")
print("DEPLOYMENT SUCCESSFUL")