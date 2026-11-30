"""Run or merge the two independently resumable experiment shards."""
import argparse
import json
import os
import traceback
from pathlib import Path
from statistics import mean, stdev
from time import sleep

from result_store import ResultStore
from review_plan import MODERN, MODERN_REVISION, SEEDS, make_plan, job_key

GPU_POLL_SECONDS = 60


def numeric_leaves(value, prefix=()):
    if isinstance(value, dict):
        for key, member in value.items():
            yield from numeric_leaves(member, (*prefix, key))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield "/".join(prefix), value


def summarize(jobs):
    groups = {}
    for entry in jobs.values():
        job = entry["job"]
        group = tuple(job[name] for name in ("reviewer", "kind", "dataset", "model"))
        for metric, value in numeric_leaves(entry["result"]):
            if not metric.endswith(("auc", "accuracy", "f1", "tpr@5%fpr", "fpr",
                                    "success_rate", "ms_per_image", "coverage")):
                continue
            groups.setdefault((*group, metric), []).append((job["seed"], value))
    return {
        "/".join(group): {
            "mean": mean(value for _, value in observations),
            "sample_std": stdev(value for _, value in observations) if len(observations) > 1 else None,
            "n": len(observations),
            "seeds": sorted(seed for seed, _ in observations),
        }
        for group, observations in sorted(groups.items())
    }


def archive_legacy_modern_jobs(jobs, archive):
    outdated = [key for key, entry in jobs.items()
                if entry["job"]["model"] == MODERN
                and entry["result"].get("model_revision") != MODERN_REVISION]
    for key in outdated:
        archive[key] = {
            **jobs.pop(key),
            "reason": "Pretrained Meta CLIP 2 checkpoint expects QuickGELU",
        }
    return len(outdated)


def reclassify_memory_deferrals(failures, deferred):
    for key, entry in list(failures.items()):
        prefix = "InsufficientGpuMemory: "
        message = entry.get("error", "")
        if message.startswith(prefix):
            deferred[key] = {"job": entry["job"], "reason": message.removeprefix(prefix)}
            del failures[key]


def merge(paths, output):
    expected = {job_key(job): job for job in make_plan()}
    merged = {}
    blocked = {}
    failures = {}
    deferred = {}
    archive = {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        archive.update(data.get("superseded_jobs", {}))
        for key, entry in data["jobs"].items():
            if key in merged or entry["job"] != expected.get(key):
                raise ValueError(f"Duplicate or unexpected job in {path}: {key}")
            merged[key] = entry
        for state, records in (("blocked", blocked), ("failures", failures),
                               ("deferred", deferred)):
            for key, entry in data.get(state, {}).items():
                if entry.get("job") != expected.get(key):
                    raise ValueError(f"Unexpected {state} job in {path}: {key}")
                records[key] = entry
    reclassify_memory_deferrals(failures, deferred)
    archive_legacy_modern_jobs(merged, archive)
    store = ResultStore(output)
    store.data.update(plan=list(expected.values()), jobs=merged, superseded_jobs=archive,
                      blocked={key: value for key, value in blocked.items() if key not in merged},
                      failures={key: value for key, value in failures.items() if key not in merged},
                      deferred={key: value for key, value in deferred.items() if key not in merged},
                      completed_jobs=len(merged), summary=summarize(merged),
                      status="complete" if len(merged) == len(expected) else "partial")
    store.save()
    print(f"Merged {len(merged)}/{len(expected)} jobs into {output}")


def run(options, output):
    from Utils import InsufficientGpuMemory, release_memory, set_global_seed
    from review_studies import InputsMissing, run_job

    jobs = make_plan(options.shard)
    store = ResultStore(output)
    if store.data.get("plan") not in (None, jobs):
        raise ValueError("Output already belongs to a different shard or protocol")
    store.data.update(plan=jobs, status="running")
    blocked = store.data.setdefault("blocked", {})
    failures = store.data.setdefault("failures", {})
    deferred = store.data.setdefault("deferred", {})
    reclassify_memory_deferrals(failures, deferred)
    completed = store.data["jobs"]
    archived = archive_legacy_modern_jobs(completed, store.data.setdefault("superseded_jobs", {}))
    if archived:
        print(f"Archived {archived} older Meta CLIP 2 result(s); rerunning with QuickGELU")
        store.data["completed_jobs"] = len(completed)
        store.data["summary"] = summarize(completed)
        store.save()
    pending = []
    for index, job in enumerate(jobs, 1):
        key = job_key(job)
        if key in completed:
            print(f"[{index}/{len(jobs)}] Already complete: {key}")
        else:
            pending.append((index, job))
    try:
        while pending:
            store.data["status"] = "running"
            retry = []
            for index, job in pending:
                key = job_key(job)
                print(f"[{index}/{len(jobs)}] {key}", flush=True)
                store.data["current_job"] = job
                store.save()
                try:
                    set_global_seed(job["seed"])
                    result = run_job(job, output.parent / "work", options.inputs)
                except InputsMissing as error:
                    records, payload = blocked, {"reason": str(error)}
                    print(f"Waiting for inputs: {error}", flush=True)
                except InsufficientGpuMemory as error:
                    records, payload = deferred, {"reason": str(error)}
                    retry.append((index, job))
                    print(f"Deferred for GPU memory: {error}", flush=True)
                except Exception as error:
                    records = failures
                    payload = {"error": f"{type(error).__name__}: {error}"}
                    traceback.print_exc()
                else:
                    records, payload = completed, {"result": result}
                records[key] = {"job": job, **payload}
                for inactive in (blocked, failures, deferred):
                    if inactive is not records:
                        inactive.pop(key, None)
                store.data["completed_jobs"] = len(completed)
                store.save()
                release_memory()
            if not (options.wait_for_gpu and retry):
                break
            store.data.update(status="waiting_for_gpu", summary=summarize(completed))
            store.data.pop("current_job", None)
            store.save()
            print(f"{len(retry)} jobs waiting for GPU memory. "
                  f"Rechecking in {GPU_POLL_SECONDS} seconds.", flush=True)
            sleep(GPU_POLL_SECONDS)
            pending = retry
    except KeyboardInterrupt:
        store.data["status"] = "interrupted"
        raise
    except Exception:
        store.data["status"] = "failed"
        raise
    else:
        store.data["status"] = "partial" if blocked or failures or deferred else "complete"
        store.data.pop("current_job", None)
    finally:
        store.data["completed_jobs"] = len(completed)
        store.data["summary"] = summarize(completed)
        store.save()
    if failures:
        print(f"{len(failures)} jobs failed and can be retried. See the log for errors.", flush=True)
        return 3
    if deferred:
        print(f"{len(deferred)} jobs are waiting for GPU memory. Resume to retry.", flush=True)
        return 4
    if blocked:
        print(f"Finished available jobs. {len(blocked)} jobs need external inputs.", flush=True)
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", choices=("all", "tsai", "cic"), default="all")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wait-for-gpu", action="store_true",
                        help="Keep retrying jobs deferred for insufficient free VRAM")
    parser.add_argument("--inputs", type=Path,
                        default=Path(os.environ.get("REVIEW_INPUT_DIR", "benchmark_inputs")))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--plan", action="store_true")
    actions.add_argument("--export-splits", type=Path, metavar="JSON")
    actions.add_argument("--merge", nargs=2, metavar=("TSAI_JSON", "CIC_JSON"))
    options = parser.parse_args()
    if options.plan:
        jobs = make_plan(options.shard)
        for index, job in enumerate(jobs, 1):
            print(f"{index:3} {job['shard']:4} {job_key(job)}")
        return 0
    if options.export_splits:
        import torch
        from Loader import sample_indices

        indices = {
            dataset: {seed: sample_indices(size, seed) for seed in SEEDS}
            for dataset, size in (("cifar_10", 60000), ("stl_10", 13000), ("tiny_imagenet", 110000))
        }
        indices["vizwiz"] = {
            seed: {"test": torch.randperm(4319, generator=torch.Generator().manual_seed(
                seed + 10000))[:431].tolist()}
            for seed in SEEDS
        }
        options.export_splits.parent.mkdir(parents=True, exist_ok=True)
        options.export_splits.write_text(json.dumps(indices, indent=2), encoding="utf-8")
        return 0
    if options.merge:
        merge(options.merge, options.output or Path("outputs/merged/results.json"))
        return 0
    output = options.output or Path("outputs") / options.shard / "results.json"
    return run(options, output)


if __name__ == "__main__":
    raise SystemExit(main())
