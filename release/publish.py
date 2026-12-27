"""Publish the model, test set and demo on Hugging Face (steps 33 and 34). Needs `hf auth login`.

    python release/publish.py --model-file <model>.gguf            # lists what would be uploaded
    python release/publish.py --model-file <model>.gguf --publish  # uploads it, publicly

Hugging Face only hosts Gradio demos for PRO accounts (27 December 2026), so the demo is left out unless you add --space.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from demo.app import MODEL_NAME, MODEL_REPO  # noqa: E402

DATABASES = {f"{db}/{db}.sqlite": ROOT / "fresh_eval" / "database" / db / f"{db}.sqlite" for db in ("ipl_cricket", "train_bookings")}
SPACE_REQUIREMENTS = (
    "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu\n"  # ready-made builds, so nothing is compiled
    "llama-cpp-python==0.3.38\n"
)


def uploads(model_file: Path) -> dict[tuple[str, str], dict[str, Path | bytes]]:
    """(repo, type) -> {path in the repo: local file or content}. Only files named here are ever uploaded."""
    release = ROOT / "release"
    return {
        (MODEL_REPO, "model"): {"README.md": release / "model_card.md", "prompts.py": ROOT / "src" / "prompts.py", MODEL_NAME: model_file},
        ("clarkfern/text2sql-hinglish-eval", "dataset"): {
            "README.md": release / "dataset_card.md",
            "english.json": ROOT / "fresh_eval" / "questions.json",
            "hinglish.json": ROOT / "hinglish_eval" / "fresh.json",
            **{f"database/{name}": path for name, path in DATABASES.items()},
        },
        ("clarkfern/text2sql-demo", "space"): {
            "README.md": release / "space_card.md",
            "requirements.txt": SPACE_REQUIREMENTS.encode(),
            **{name: ROOT / name for name in ("demo/app.py", "src/prompts.py", "src/rewards.py", "src/sql_runner.py")},
            **{f"fresh_eval/database/{name}": path for name, path in DATABASES.items()},
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Publish on Hugging Face")
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--publish", action="store_true", help="really upload; everything becomes public")
    parser.add_argument("--space", action="store_true", help="also the Gradio demo; needs a PRO account")
    args = parser.parse_args()

    plan = {key: files for key, files in uploads(args.model_file).items() if args.space or key[1] != "space"}
    for (repo, kind), files in plan.items():
        print(f"{kind} {repo}")
        for name, source in files.items():
            print(f"  {name}: {len(source) if isinstance(source, bytes) else source.stat().st_size:,} bytes")
    if not args.publish:
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    for (repo, kind), files in plan.items():
        if kind == "space":   # the free machine has 2 cores, but reports more
            api.create_repo(repo, repo_type=kind, space_sdk="gradio", private=False, exist_ok=True)
            api.add_space_variable(repo, "THREADS", "2")
        else:
            api.create_repo(repo, repo_type=kind, private=False, exist_ok=True)
        operations = [CommitOperationAdd(name, source if isinstance(source, bytes) else str(source)) for name, source in files.items()]
        api.create_commit(repo, operations, repo_type=kind, commit_message="Publish")
        print("published", repo)


if __name__ == "__main__":
    main()
