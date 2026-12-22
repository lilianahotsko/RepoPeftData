"""Report existing assertion-family and repeated-training evidence without GPU work."""
import json
from pathlib import Path

SCRATCH = Path("/scratch/lhotsko")
PROJECT = Path("/project/6095632/lhotsko")
REV = PROJECT / "C2L_REVISION_20261219"


def family(name):
    if name.startswith("self.assert"):
        return "self.assert*"
    if name.startswith("pytest."):
        return "pytest.*"
    return name


def by_family(split):
    repos = json.loads((SCRATCH / f"REPO_DATASET/{split}.json").read_text())["repositories"]
    items = [(repo, p["target"].split("#")[0].strip(), family(p["assertion_type"]))
             for repo in sorted(repos) for p in repos[repo]["qna_pairs"]
             if p.get("prefix") and p.get("target") and not p["target"].lstrip().startswith(",")]
    paths = {"Backbone": SCRATCH / f"BASELINES/pretrained_{split}.json",
             "Static": SCRATCH / f"BASELINES/hypernet_no_oracle_{split}.json",
             "Swapped": PROJECT / f"ADAPTER_SWAP_STATIC/swap_{split}.json"}
    optional = {"Fixed": REV / f"train_mean_{split}.json",
                "LoRA 8k": REV / f"static8k/results/single_lora_r16_tuned_eos_{split}.json",
                "FFT 8k": REV / f"static8k/results/fft_eos_{split}.json",
                "FFT+RAG 8k": REV / f"static8k/results/fft_rag256_k5_{split}_fim_ban.json"}
    paths.update({k: v for k, v in optional.items() if v.exists()})
    scores = {}
    for name, path in paths.items():
        data = json.loads(path.read_text())
        entries = data["entries"]
        if [(e["repo"], e["expected"]) for e in entries] != [(r, t) for r, t, _ in items]:
            raise ValueError(f"Incomplete or misaligned predictions in {path}")
        scores[name] = [str(e["exact_match"]).lower() == "true" for e in entries]
    print(f"\n### {split}\n")
    print("| Family | Items | " + " | ".join(scores) + " |")
    print("|---|---:|" + "---:|" * len(scores))
    for tag in sorted({f for _, _, f in items}) + ["All"]:
        ids = [i for i, (_, _, f) in enumerate(items) if tag in (f, "All")]
        values = [f"{100 * sum(s[i] for i in ids) / len(ids):.2f}" for s in scores.values()]
        print(f"| `{tag}` | {len(ids)} | " + " | ".join(values) + " |")


def em(directory, prefix, split):
    data = [json.loads((directory / f"{prefix}_v2_{split}_test_shard{i}of4.json").read_text())
            for i in range(4)]
    n = sum(d["summary"]["n"] for d in data)
    if not all(d["finalized"] for d in data) or n != {"cr": 44732, "ir": 42061}[split]:
        raise ValueError(directory)
    return 100 * sum(d["summary"]["n"] * d["summary"]["exact_match"] for d in data) / n


if __name__ == "__main__":
    print("# Reviewer breakdowns\n\n## Static-track exact match (%)")
    print("\nFamilies use dataset labels. The paper's older prefix heuristic groups some "
          "helper calls with bare assertions. Recompute composition using the same labels. "
          "Predictions are aligned by repository and target in stored order.")
    for split in ("cr_test", "ir_test"):
        by_family(split)
    print("\n## Evolution-track reruns\n")
    print("Historical runs only. Static used snapshot training and its epoch 3 endpoint. "
          "Evo used its best CR validation checkpoint. Exposure differs and seed 3407 repeats. "
          "These are descriptive runs, not a controlled three-seed estimate.\n")
    print("| Run | Seed | Static CR | Static IR | Evo repos seen | Evo CR | Evo IR |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    root = SCRATCH / "TRAINING_CHECKPOINTS"
    for i, seed in enumerate([3407, 3407, 1234, 5678], 1):
        tag = f"rerun{i}_seed{seed}"
        run = f"h100_v2_gru_3ep_{tag}"
        evo = root / "CODE2LORA_GRU_EVAL_V2" / (run + "_best")
        static = root / "CODE2LORA_STATIC_EVAL_V2" / f"h100_v2_static_3ep_{tag}_ep2"
        metrics = (root / "CODE2LORA_GRU" / run / "metrics.jsonl").read_text().splitlines()
        seen = min(map(json.loads, metrics), key=lambda m: m["eval_loss"])["repos_done"]
        print(f"| {i} | {seed} | {em(static, 'static', 'cr'):.2f} | {em(static, 'static', 'ir'):.2f} "
              f"| {seen} | {em(evo, 'gru', 'cr'):.2f} | {em(evo, 'gru', 'ir'):.2f} |")
