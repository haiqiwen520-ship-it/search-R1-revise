"""Inference-only adapter using the repository's original search interaction loop.

vLLM serves one inference model; no Ray trainer, optimizer, SFT, or RL worker is
created. All search/action processing is delegated to LLMGenerationManager.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import requests
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from verl import DataProto
from search_r1.llm_agent.generation import GenerationConfig, LLMGenerationManager


QUESTION = "What does TraceCredit compare to assign local credit, and which tokens receive that credit?"
INSTRUCTION = (
    "Answer using the small local document collection. Before answering, you MUST search at least once. "
    "To search, output <search>short English keyword query</search> and STOP. "
    "The environment will append documents inside <information>...</information>. "
    "After reading sufficient information, output <answer>your concise answer</answer> and STOP. "
    "Do not invent search results or information blocks. Do not write a whole simulated conversation. "
    "For example, a final answer uses this format: <answer>Beijing</answer>. "
)


class Trace:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.events = []

    def record(self, kind, **data):
        event = {"event": kind, **data}
        self.events.append(event)
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")


class HTTPRollout:
    def __init__(self, tokenizer, url, model, trace, max_tokens=384, timeout=180):
        self.tokenizer, self.url, self.model, self.trace = tokenizer, url.rstrip("/"), model, trace
        self.max_tokens, self.timeout = max_tokens, timeout

    def generate_sequences(self, batch):
        texts = []
        for ids, mask in zip(batch.batch["input_ids"], batch.batch["attention_mask"]):
            prompt_ids = ids[mask.bool()].tolist()
            payload = {
                "model": self.model, "prompt": prompt_ids, "max_tokens": self.max_tokens,
                "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 42,
                "stop": ["</search>", "</answer>"],
                "include_stop_str_in_output": True, "add_special_tokens": False,
            }
            started = time.monotonic()
            response = requests.post(self.url + "/completions", json=payload, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()
            if not result.get("choices") or not isinstance(result["choices"][0].get("text"), str):
                raise ValueError("completion endpoint returned no text choice")
            choice = result["choices"][0]
            self.trace.record("model_output", model=self.model, prompt_token_count=len(prompt_ids),
                              prompt=self.tokenizer.decode(prompt_ids, skip_special_tokens=False),
                              text=choice["text"], finish_reason=choice.get("finish_reason"),
                              seconds=round(time.monotonic() - started, 3), usage=result.get("usage"))
            texts.append(choice["text"])
        tensor = self.tokenizer(texts, add_special_tokens=False, return_tensors="pt", padding="longest")["input_ids"]
        return DataProto.from_dict({"responses": tensor})


class RecordedManager(LLMGenerationManager):
    def __init__(self, *args, trace, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = trace

    def _batch_search(self, queries):
        if not queries:
            return {"result": []}
        payload = {"queries": queries, "topk": self.config.topk, "return_scores": True}
        response = requests.post(self.config.search_url, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        if len(result.get("result", [])) != len(queries):
            raise ValueError("retriever did not return one result list per query")
        self.trace.record("retrieval", request=payload, response=result)
        return result

    def execute_predictions(self, predictions, pad_token, active_mask=None, do_search=True):
        result = super().execute_predictions(predictions, pad_token, active_mask, do_search)
        actions, contents = self.postprocess_predictions(predictions)
        self.trace.record("environment_step", actions=actions, contents=contents,
                          observations=result[0], done=result[1], search_allowed=do_search)
        return result


def run_agent(tokenizer, rollout, retriever_url, question, trace, max_turns=3):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    messages = [{"role": "user", "content": INSTRUCTION + "Question: " + question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    if inputs["input_ids"].shape[1] > 3072:
        raise ValueError("initial prompt exceeds the prepared context budget")
    positions = (inputs["attention_mask"].cumsum(-1) - 1) * inputs["attention_mask"]
    batch = DataProto.from_dict({"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"],
                                "position_ids": positions})
    config = GenerationConfig(max_turns=max_turns, max_start_length=3072, max_prompt_length=3072,
                              max_response_length=rollout.max_tokens, max_obs_length=512,
                              num_gpus=1, search_url=retriever_url, topk=2)
    manager = RecordedManager(tokenizer, rollout, config, is_validation=True, trace=trace)
    output = manager.run_llm_loop(batch, inputs["input_ids"].clone())
    ids = output.batch["responses"][0]
    valid = ids != tokenizer.pad_token_id
    response = tokenizer.decode(ids[valid].tolist(), skip_special_tokens=False)
    answers = []
    for event in trace.events:
        if event["event"] == "environment_step":
            answers.extend(content for action, content in zip(event["actions"], event["contents"]) if action == "answer")
    search_count = sum(len(e["request"]["queries"]) for e in trace.events if e["event"] == "retrieval")
    summary = {
        "question": question, "final_answer": answers[-1] if answers else None,
        "search_count": search_count, "completed_with_search": bool(answers and search_count),
        "model_calls": sum(e["event"] == "model_output" for e in trace.events),
        "generation_length_stops": sum(e.get("finish_reason") == "length" for e in trace.events),
        "response_token_count": int(valid.sum()),
        "observation_tokens_excluded_from_policy_mask": int((output.batch["attention_mask"] - output.batch["info_mask"]).sum()),
        "training_updates": 0, "answer_correctness": "not automatically scored; inspect against documents",
    }
    (trace.output / "response.txt").write_text(response, encoding="utf-8")
    readable = ["# Baseline trajectory", "", "Question: " + question, ""]
    for number, event in enumerate(trace.events, 1):
        readable.extend([f"## Event {number}: {event['event']}", "", "```json",
                         json.dumps(event, ensure_ascii=False, indent=2), "```", ""])
    (trace.output / "trajectory.md").write_text("\n".join(readable), encoding="utf-8")
    (trace.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--model-name", default="tracecredit-baseline")
    parser.add_argument("--api-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--retriever-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.model_path.is_dir():
        parser.error("--model-path must be an existing model directory; no automatic model download is performed")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory to avoid mixing trajectories")
    trace = Trace(args.output)
    try:
        from transformers import AutoTokenizer
        response = requests.get(args.api_url.rstrip("/") + "/models", timeout=15)
        response.raise_for_status()
        if args.model_name not in {item["id"] for item in response.json().get("data", [])}:
            raise ValueError("the requested served model is not listed at the vLLM endpoint")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        provenance = args.model_path / "tracecredit_model_source.json"
        trace.record("run", timestamp_utc=datetime.now(timezone.utc).isoformat(),
                     implementation="repository LLMGenerationManager + inference-only HTTP rollout",
                     model_path=str(args.model_path),
                     model_source=json.loads(provenance.read_text()) if provenance.exists() else None)
        rollout = HTTPRollout(tokenizer, args.api_url, args.model_name, trace)
        summary = run_agent(tokenizer, rollout, args.retriever_url, args.question, trace)
    except Exception as error:
        trace.record("error", error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Trajectory:", trace.output / "trajectory.md")
    return 0 if summary["completed_with_search"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
