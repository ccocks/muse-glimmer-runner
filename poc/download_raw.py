"""Download the two dataset picks that fit local disk: ToolMind + FunReason-MT."""
import os
from huggingface_hub import snapshot_download

JOBS = [
    ("Nanbeige/ToolMind", ["*.jsonl", "README.md"]),
    ("Bingguang/FunReason-MT", ["*.json", "README.md"]),
]

for repo, pats in JOBS:
    dest = f"poc/data/raw/{repo.split('/')[-1]}"
    path = snapshot_download(repo, repo_type="dataset", local_dir=dest,
                             allow_patterns=pats, max_workers=8,
                             token=os.environ.get("HF_TOKEN"))
    print("done", repo, path, flush=True)
