"""CPU integration check with deterministic fake text generation, no model download.

This tests HTTP transport, the actual repository loop, observations, and saved
trajectories. A passing result does NOT mean Qwen or vLLM has run.
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_retrieval_server import load_corpus, retrieve
from baseline_agent import HTTPRollout, Trace, run_agent, PROJECT


class CharacterTokenizer:
    pad_token_id, eos_token_id, pad_token, eos_token = 0, 1, "<pad>", "<eos>"

    def apply_chat_template(self, messages, **kwargs):
        return "USER: " + messages[0]["content"] + "\nASSISTANT: "

    def __call__(self, texts, return_tensors=None, **kwargs):
        single = isinstance(texts, str)
        rows = [[ord(character) + 2 for character in text] for text in ([texts] if single else texts)]
        if return_tensors == "pt":
            return self.pad({"input_ids": rows})
        return {"input_ids": rows[0] if single else rows}

    def pad(self, batch, **kwargs):
        rows = batch["input_ids"]
        width = max(map(len, rows), default=0)
        result = torch.tensor([row + [0] * (width - len(row)) for row in rows], dtype=torch.long)
        return {"input_ids": result, "attention_mask": (result != 0).long()}

    def decode(self, ids, **kwargs):
        return "".join(chr(int(value) - 2) for value in ids if int(value) > 1)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row, **kwargs) for row in rows]


def check_case(output, replies, expected_search):
    tokenizer = CharacterTokenizer()
    prompts = []
    corpus = load_corpus(PROJECT / "data/retrieval_demo/corpus.jsonl")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/completions":
                assert payload["include_stop_str_in_output"] is True
                prompts.append(tokenizer.decode(payload["prompt"]))
                answer = replies[min(len(prompts) - 1, len(replies) - 1)]
                result = {"choices": [{"text": answer, "finish_reason": "stop"}]}
            elif self.path == "/retrieve":
                result = {"result": [retrieve(corpus, query, payload["topk"]) for query in payload["queries"]]}
            else:
                raise AssertionError(self.path)
            encoded = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        trace = Trace(output)
        rollout = HTTPRollout(tokenizer, url + "/v1", "fake-test-only", trace)
        summary = run_agent(tokenizer, rollout, url + "/retrieve", "Explain branch credit.", trace, max_turns=1)
        assert summary["completed_with_search"] == expected_search, summary
        assert summary["training_updates"] == 0
        assert (trace.output / "trajectory.md").is_file()
        assert (trace.output / "summary.json").is_file()
        if expected_search:
            assert summary["search_count"] == 1 and summary["model_calls"] == 2, summary
            assert summary["observation_tokens_excluded_from_policy_mask"] > 0
            assert "<information>" in prompts[1] and "TraceCredit compares" in prompts[1]
            assert summary["final_answer"] == "Sibling branches; decision tokens."
        else:
            assert summary["search_count"] == 0
        return summary
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def main():
    output = PROJECT / "output/baseline_adapter_test"
    good = check_case(output / "search_then_answer",
                      ["<search>branch credit sibling</search>",
                       "<answer>Sibling branches; decision tokens.</answer>"], True)
    check_case(output / "answer_without_search", ["<answer>unsupported answer</answer>"], False)
    check_case(output / "invalid_output", ["No action tags here."], False)
    print(json.dumps(good, indent=2))
    print("PASS: native search loop + HTTP adapter + saved trajectory (fake generation only)")


if __name__ == "__main__":
    main()
