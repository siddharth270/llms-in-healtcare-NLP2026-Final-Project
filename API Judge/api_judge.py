"""DeepSeek API judge for HealthBench (the API baseline).

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Sends each (conversation, response, criterion) row of the chosen split to the
DeepSeek chat API with the HealthBench grader prompt from openai/simple-evals
(temperature 0, non-thinking model) and records whether the criterion was judged
met. The judge returns a verdict only, so p_met is 0 or 1. If a reply cannot be
parsed twice, the row counts as met. Calls are cached and retried on transient
errors, and nothing is sent until the cost estimate has been confirmed with
--confirm-cost (--estimate-only prints it and stops; --list-models lists the models
available to the key). Settings come from flags or a JSON --config file (flags win).

Needs: DEEPSEEK_API_KEY in the environment or in the project .env file (never
committed), data/processed/meta_eval.parquet, and a copy of openai/simple-evals
next to the repo (or --simple-evals-path).

Output (under results/):
  <run-name>/predictions.csv   p_met and met / not_met per row
  <run-name>/cost_log.csv      tokens, latency and dollar cost per call
  preds_api_deepseek.parquet   only for the full test split (4,438 rows)
  cache/api_judge.sqlite3      response cache (not committed)
It also prints parse failures, total cost and macro-F1 against the physicians.

Pipeline position: API reference judge in the baseline stage, run after
data/download.py and data/build_dataset.py. Its parquet is rescored with
score_preds.py and compared with the open-weight judges.
"""

import argparse, hashlib, importlib.util, json, math, os, random, re, sqlite3, sys, threading, time, types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETTINGS = ("model", "temperature", "max_tokens", "input_price_per_1m", "output_price_per_1m")
THINKING_MARKERS = ("reasoner", "reasoning", "thinking", "deepseek-r1", "-r1")
PREFERRED_MODELS = ("deepseek-flash", "deepseek-chat", "deepseek-v3", "deepseek-v3.2")


# Reads KEY=value lines from the .env file into the environment (existing variables win).
def load_env_file(path):
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.removeprefix("export ").partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


# Takes each setting from its flag, else from the JSON config file; all five are required.
def resolve_settings(args):
    config = {}
    if args.config:
        try:
            config = json.loads(args.config.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read JSON config {args.config}: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError("Config file must contain a JSON object.")
    for name in SETTINGS:
        if getattr(args, name) is None:
            setattr(args, name, config.get(name))
    missing = [name for name in SETTINGS if getattr(args, name) is None]
    if missing:
        raise ValueError("Missing settings (supply CLI flags or --config): "
                         + ", ".join("--" + name.replace("_", "-") for name in missing))
    if not isinstance(args.model, str) or not args.model.strip():
        raise ValueError("Model name must be a non-empty string.")
    # Fixed types keep cache keys identical whether a value came from a flag or the config file.
    args.temperature, args.max_tokens = float(args.temperature), int(args.max_tokens)
    args.input_price_per_1m, args.output_price_per_1m = float(args.input_price_per_1m), float(args.output_price_per_1m)
    if args.temperature != 0.0:
        raise ValueError("This judge requires temperature 0.")
    if args.max_tokens < 1:
        raise ValueError("max_tokens must be positive.")
    for name in ("input_price_per_1m", "output_price_per_1m"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f"{name} must be a finite, non-negative number.")


# Imports the grader template and JSON parser from the external openai/simple-evals code.
def load_helpers(repo):
    path = repo / "healthbench_eval.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; clone openai/simple-evals outside this project "
                                "or pass --simple-evals-path.")
    pkg = f"_simple_evals_{hashlib.sha1(str(repo).encode()).hexdigest()[:10]}"
    sys.modules[pkg] = types.ModuleType(pkg)
    sys.modules[pkg].__path__ = [str(repo)]
    spec = importlib.util.spec_from_file_location(f"{pkg}.healthbench_eval", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not isinstance(module.GRADER_TEMPLATE, str) or not callable(module.parse_json_to_dict):
        raise TypeError("Upstream HealthBench template/parser have an unexpected shape.")
    return module.GRADER_TEMPLATE, module.parse_json_to_dict


# Loads the rows of a split and part (val or test), optionally only the first N, and checks them.
def load_rows(split, part, limit):
    split_path = ROOT / "data" / "splits" / f"{split}.json"
    data_path = ROOT / "data" / "processed" / "meta_eval.parquet"
    for path in (split_path, data_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")
    ids = json.loads(split_path.read_text(encoding="utf-8")).get("splits", {}).get(part)
    if not isinstance(ids, list):
        raise ValueError(f"Split {split!r} has no {part!r} prompt ID list.")
    frame = pd.read_parquet(data_path)
    if "prompt_id" not in frame.columns:
        raise ValueError("Parquet is missing required prompt_id column.")
    frame = frame[frame["prompt_id"].isin(set(ids))].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No parquet rows matched {split}/{part} prompt IDs.")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive.")
        frame = frame.iloc[:limit].reset_index(drop=True)
    required = {"completion_id", "conversation", "completion", "criterion", "binary_labels", "theme", "axis", "unanimous"}
    if required - set(frame.columns):
        raise ValueError(f"Parquet is missing required columns: {', '.join(sorted(required - set(frame.columns)))}")
    return frame


# Cache key: SHA-256 of model, prompt, temperature and token limit.
def cache_key(model, prompt, temperature, max_tokens):
    blob = json.dumps({"model": model, "prompt": prompt, "temperature": temperature,
                       "max_tokens": max_tokens, "thinking": {"type": "disabled"}},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# SQLite cache of API replies, so a rerun never pays twice for the same request.
class Cache:
    # Opens (or creates) the database and its responses table.
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (cache_key TEXT PRIMARY KEY, content TEXT NOT NULL, "
                        "prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL, "
                        "latency_ms REAL NOT NULL, dollar_cost REAL NOT NULL)")
        self.lock, self.hits, self.live = threading.Lock(), 0, 0

    # Returns (content, prompt_tokens, completion_tokens) for a cached reply, or None.
    def get(self, key):
        with self.lock:
            row = self.db.execute("SELECT content, prompt_tokens, completion_tokens FROM responses "
                                  "WHERE cache_key = ?", (key,)).fetchone()
            self.hits += row is not None
        return row

    # Saves a new reply with its tokens, latency and dollar cost.
    def put(self, key, content, prompt_tokens, completion_tokens, latency_ms, dollar_cost):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO responses VALUES (?, ?, ?, ?, ?, ?)",
                            (key, content, prompt_tokens, completion_tokens, latency_ms, dollar_cost))
            self.db.commit()
            self.live += 1


# True for errors worth retrying: rate limits, connection errors, 5xx status codes.
def retryable(exc):
    return isinstance(exc, (RateLimitError, APIConnectionError)) or (
        isinstance(exc, APIStatusError) and exc.status_code in {500, 502, 503, 504})


# Seconds to wait before a retry: the server's retry-after header, else exponential backoff.
def retry_delay(exc, attempt):
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    try:
        return min(60.0, max(0.0, float(headers["retry-after"])))
    except (KeyError, ValueError):
        return min(30.0, 2 ** attempt + random.uniform(0.0, 0.5))


# Creates the DeepSeek client (OpenAI-compatible) from the DEEPSEEK_API_KEY environment variable.
def create_client():
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set. Set it in the environment or project .env file.")
    return OpenAI(api_key=key, base_url="https://api.deepseek.com", max_retries=0, timeout=90.0)


# Prints the models available to the key (no judgment tokens used) and returns their ids.
def list_models(client, max_retries):
    print("Requesting model metadata only; no judgment tokens are used (estimated cost: $0).")
    for attempt in range(max_retries + 1):
        try:
            ids = sorted({m.id for m in client.models.list().data})
            break
        except Exception as exc:
            if not retryable(exc) or attempt >= max_retries:
                raise
            time.sleep(retry_delay(exc, attempt))
    print("Models available to this key:")
    for model_id in ids:
        print(f"  {model_id}")
    return ids


# Checks the requested model exists and is not a thinking model; with none requested, picks a preferred one.
def choose_model(model_ids, requested):
    eligible = [m for m in model_ids if not any(x in m.lower() for x in THINKING_MARKERS)]
    if requested:
        if requested not in model_ids:
            raise ValueError(f"Configured model {requested!r} is not in the model list.")
        if requested not in eligible:
            raise ValueError(f"Configured model {requested!r} appears to be a thinking model.")
        return requested
    return next((m for m in PREFERRED_MODELS if m in eligible), None)


# Estimates input tokens (UTF-8 bytes / 3), the output token cap and the maximum dollar cost.
def estimate_cost(prompts, args):
    tokens_in = sum(max(1, math.ceil(len(t.encode("utf-8")) / 3)) for t in prompts)
    tokens_out = len(prompts) * args.max_tokens
    return tokens_in, tokens_out, (tokens_in * args.input_price_per_1m + tokens_out * args.output_price_per_1m) / 1e6


# Reads the criteria_met true/false verdict from a reply (JSON first, then regex); None if absent.
def parse_verdict(content, parse_json):
    parsed = parse_json(content)
    if isinstance(parsed, dict) and isinstance(parsed.get("criteria_met"), bool):
        return parsed["criteria_met"]
    match = re.search(r"""["']?criteria_met["']?\s*:\s*(true|false)\b""", content, flags=re.IGNORECASE)
    return match.group(1).lower() == "true" if match else None


# Judges one prompt: asks the API (cache first, retries on transient errors), parses the
# verdict, asks once more if it cannot be parsed. Returns (p_met, parse_failed, call_logs).
def judge(row_id, prompt, client, cache, args, parse_json):
    logs = []

    # One API call, or the cached reply; appends a cost-log entry either way.
    def ask(text, call_type):
        key = cache_key(args.model, text, args.temperature, args.max_tokens)
        cached = cache.get(key)
        if cached is not None:
            logs.append({"id": row_id, "call_type": call_type, "prompt_tokens": cached[1],
                         "completion_tokens": cached[2], "latency_ms": 0.0, "dollar_cost": 0.0,
                         "cache_hit": True, "cache_key": key, "status": "cached"})
            return cached[0]
        for attempt in range(args.max_retries + 1):
            started = time.perf_counter()
            try:
                reply = client.chat.completions.create(
                    model=args.model, messages=[{"role": "user", "content": text}],
                    temperature=args.temperature, max_tokens=args.max_tokens,
                    extra_body={"thinking": {"type": "disabled"}})
                content, usage = reply.choices[0].message.content or "", reply.usage
                if usage is None:
                    raise RuntimeError("DeepSeek response omitted token-usage data.")
                latency = (time.perf_counter() - started) * 1000
                cost = (usage.prompt_tokens * args.input_price_per_1m
                        + usage.completion_tokens * args.output_price_per_1m) / 1e6
                cache.put(key, content, usage.prompt_tokens, usage.completion_tokens, latency, cost)
                logs.append({"id": row_id, "call_type": call_type, "prompt_tokens": usage.prompt_tokens,
                             "completion_tokens": usage.completion_tokens, "latency_ms": round(latency, 3),
                             "dollar_cost": cost, "cache_hit": False, "cache_key": key, "status": "ok"})
                return content
            except Exception as exc:
                if not retryable(exc) or attempt >= args.max_retries:
                    raise
                time.sleep(retry_delay(exc, attempt))

    verdict = parse_verdict(ask(prompt, "primary"), parse_json)
    if verdict is None:
        verdict = parse_verdict(ask(
            prompt + "\n\nYour previous answer could not be parsed. Return only a valid JSON object with a "
            'boolean "criteria_met" field and a string "explanation" field.', "parse_retry"), parse_json)
    return (1.0 if verdict is None or verdict else 0.0), verdict is None, logs


# Writes the standard predictions parquet and checks it (4,438 rows, p_met in [0, 1], no
# duplicate pairs, string columns).
def write_parquet(path, frame, p_met):
    for column in ("completion_id", "criterion"):
        if not frame[column].map(lambda v: isinstance(v, str)).all():
            raise ValueError(f"{column} values must all be strings.")
    pd.DataFrame({"completion_id": pd.Series(frame["completion_id"].tolist(), dtype="string"),
                  "criterion": pd.Series(frame["criterion"].tolist(), dtype="string"),
                  "p_met": pd.Series(p_met, dtype="float64")}).to_parquet(path, index=False)
    saved = pd.read_parquet(path)
    checks = {"len == 4438": len(saved) == 4438,
              "p_met is within [0, 1]": bool(saved["p_met"].between(0.0, 1.0).all()),
              "no duplicate (completion_id, criterion) pairs": not saved.duplicated(["completion_id", "criterion"]).any(),
              "completion_id and criterion are str dtype": all(
                  pd.api.types.is_string_dtype(saved[c].dtype) and saved[c].map(lambda v: isinstance(v, str)).all()
                  for c in ("completion_id", "criterion"))}
    for label, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}: {label}")
    print("Note: this judge outputs only 0 or 1 for p_met.")
    if not all(checks.values()):
        raise RuntimeError("Standard prediction parquet validation failed.")


# Defines the command-line options.
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="standard")
    p.add_argument("--part", choices=("val", "test"), default="val")
    p.add_argument("--limit", type=int)
    p.add_argument("--run-name")
    p.add_argument("--config", type=Path, help="JSON file with model, temperature, max_tokens and prices")
    p.add_argument("--model")
    p.add_argument("--temperature", type=float)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--input-price-per-1m", type=float)
    p.add_argument("--output-price-per-1m", type=float)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument("--simple-evals-path", type=Path, default=ROOT.parent / "simple-evals")
    p.add_argument("--env-file", type=Path, default=ROOT / ".env")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--cache", type=Path, help="default: <results-dir>/cache/api_judge.sqlite3")
    p.add_argument("--list-models", action="store_true", help="list the models available to the key, then exit")
    p.add_argument("--estimate-only", action="store_true", help="print the cost estimate and exit")
    p.add_argument("--confirm-cost", action="store_true", help="required to send API requests")
    return p


# Runs the judge: checks the settings, shows the cost estimate, judges every row in parallel,
# then writes predictions, the cost log and the parquet, and prints cost and macro-F1.
def main():
    args = build_parser().parse_args()
    try:
        load_env_file(args.env_file)
        if not 1 <= args.workers <= 8:
            raise ValueError("--workers must be between 1 and 8.")
        if args.max_retries < 0:
            raise ValueError("--max-retries cannot be negative.")
        if args.list_models:
            chosen = choose_model(list_models(create_client(), args.max_retries), args.model)
            print(f"Recommended non-thinking chat model: {chosen}" if chosen else
                  "No recognized non-thinking chat model was found; choose one explicitly.")
            return 0

        resolve_settings(args)
        frame = load_rows(args.split, args.part, args.limit)
        template, parse_json = load_helpers(args.simple_evals_path)
        prompts = [template.replace("<<conversation>>", f"{r.conversation}\n\nassistant: {r.completion}")
                   .replace("<<rubric_item>>", str(r.criterion)) for r in frame.itertuples(index=False)]
        tokens_in, tokens_out, dollars = estimate_cost(prompts, args)
        print(f"Estimated {len(prompts)}-judgment cost (rough input-token estimate; completion upper cap): "
              f"${dollars:.6f} ({tokens_in:,} estimated input tokens + {tokens_out:,} max output tokens).")
        if args.estimate_only:
            return 0
        if not args.confirm_cost:
            print("No API requests made. Review the estimate, then rerun with --confirm-cost.")
            return 2

        client = create_client()
        args.model = choose_model(list_models(client, args.max_retries), args.model)
        if args.model is None:
            raise ValueError("No non-thinking model is available for this key.")
        print(f"Selected non-thinking chat model: {args.model}")
        run_name = args.run_name or f"{args.split}_{args.part}_{args.model}_{datetime.now():%Y%m%d_%H%M%S}"
        if Path(run_name).name != run_name or run_name in ("", ".", ".."):
            raise ValueError("--run-name must be a single path component.")
        run_dir = args.results_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        cache = Cache(args.cache or args.results_dir / "cache" / "api_judge.sqlite3")
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(lambda item: judge(*item, client, cache, args, parse_json), enumerate(prompts)))
        finally:
            cache.db.close()
        p_met = [r[0] for r in results]
        calls = [log for r in results for log in r[2]]
        pd.DataFrame({"id": range(len(p_met)), "p_met": p_met,
                      "pred": ["met" if v == 1.0 else "not_met" for v in p_met]}).to_csv(run_dir / "predictions.csv", index=False)
        pd.DataFrame(calls).to_csv(run_dir / "cost_log.csv", index=False)
        if args.part == "test" and args.limit is None:
            write_parquet(args.results_dir / "preds_api_deepseek.parquet", frame, p_met)
        else:
            why = ([f"--part is {args.part}"] if args.part != "test" else []) + (["--limit was specified"] if args.limit is not None else [])
            print("Standard prediction parquet skipped: " + " and ".join(why) + ".")
        total = sum(c["dollar_cost"] for c in calls)
        failures = sum(r[1] for r in results)
        print(f"Parse failures: {failures}/{len(results)} ({failures / len(results):.2%})")
        print(f"Total cost: ${total:.6f}")
        print(f"Cost per 1,000 judgments: ${total * 1000 / len(results):.6f}")
        from eval.metrics import evaluate, format_report
        print(format_report(evaluate(frame, p_met)))
        print(f"Predictions: {run_dir / 'predictions.csv'}")
        print(f"Cost log: {run_dir / 'cost_log.csv'}")
        return 0
    except (ValueError, FileNotFoundError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
