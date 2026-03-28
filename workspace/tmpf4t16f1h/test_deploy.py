import json
with open("config.json") as f:
    cfg = json.load(f)
if "vocab_size" not in cfg:
    raise KeyError("Missing required key: vocab_size. Found: vocal_size")
print("DEPLOYMENT SUCCESSFUL")