"""Educational CPU walkthrough using TraceCredit's real tree-credit code.

The tree, rewards and token IDs are hand-written. The optional update trains a
three-state categorical toy policy, not a language model or the Ray trainer.
Run from the repository root: python scripts/cpu_walkthrough.py --stage all
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search_r1.llm_agent.tensor_helper import TensorConfig, TensorHelper
from search_r1.llm_agent.tree_node import TreeNode


def build_tree():
    helper = TensorHelper(TensorConfig(0, 16, 16, 16))
    root = TreeNode("demo", "root", is_root=True, tensor_fn=helper)
    leaves = []
    # Both A continuations succeed; B has one failure and one success.
    for branch, query, rewards in (("A", [11, 12], [1.0, 1.0]),
                                   ("B", [21, 22], [0.0, 1.0])):
        observation = [91, 92]
        node = TreeNode("demo", branch, parent_node=root, depth=1,
                        responses=torch.tensor(query + observation),
                        tensor_fn=helper)
        root.add_child(node)
        for choice, reward in enumerate(rewards):
            answer = [31 + choice * 2, 32 + choice * 2]
            leaf = TreeNode(
                "demo", f"{branch}{choice}", parent_node=node,
                depth=2, is_leaf=True, tensor_fn=helper,
                responses=torch.tensor(query + observation + answer + [0]),
                responses_with_info_mask=torch.tensor(query + [0, 0] + answer + [0]),
            )
            leaf.original_score = reward
            node.add_child(leaf)
            leaves.append(leaf)
    return root, leaves


def credit_demo(output):
    root, leaves = build_tree()
    stats = root.calculate_branch_credit_from_root()
    local_rows = []
    masks = []
    rows = []
    print("\n[1] Fixed toy tree; rewards are supplied, not model predictions.")
    print("root -> A -> A0:1, A1:1; root -> B -> B0:0, B1:1")
    print("\n[2] Real TreeNode credit calculation (default sibling_std).")
    for node in root.get_subtree_nodes():
        print(f"{node.node_uid:>2}: value={node.node_value:.3f} "
              f"sibling_baseline={node.sibling_baseline:.3f} "
              f"raw={node.edge_credit_raw:+.3f} "
              f"normalized={node.edge_credit_normalized:+.3f}")
    print("\n[3] Real token alignment: query, query, info, info, answer, answer, pad")
    for leaf in leaves:
        local, mask = leaf.get_branch_credit_from_leaf()
        local_rows.append(local)
        masks.append(mask)
        print(f"{leaf.node_uid}: {[round(x, 3) for x in local.tolist()]}")
        rows.append({
            "leaf": leaf.node_uid, "reward": leaf.original_score,
            "token_ids": leaf.responses.tolist(),
            "policy_mask": mask.tolist(), "local_advantages": local.tolist(),
        })
    local = torch.stack(local_rows)
    policy_mask = torch.stack(masks)
    # This small example has one question/group. Match the repository's GRPO
    # outcome standardization, then add the real local credit with coef=1.
    rewards = torch.tensor([leaf.original_score for leaf in leaves])
    global_scalar = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
    global_adv = global_scalar[:, None] * policy_mask
    advantages = global_adv + local
    print("\n[4] Toy batch: final advantage = global GRPO advantage + local credit.")
    print("Global per leaf:", [round(x, 3) for x in global_scalar.tolist()])
    # These semantic checks catch wrong credit signs and supervision of
    # observations/padding, the main failure modes this example illustrates.
    assert root.child_node[0].edge_credit_normalized > 0
    assert root.child_node[1].edge_credit_normalized < 0
    assert leaves[0].edge_credit_normalized == 0  # equal successful siblings
    assert leaves[2].edge_credit_normalized < 0
    assert leaves[3].edge_credit_normalized > 0
    assert torch.all(local[:, [2, 3, 6]] == 0)
    assert not policy_mask[:, [2, 3, 6]].any()
    for row, global_value, final in zip(rows, global_scalar, advantages):
        row["global_advantage"] = global_value.item()
        row["combined_advantages"] = final.tolist()
    record = {
        "kind": "hand_written_tree_not_llm_rollout",
        "torch_version": str(torch.__version__), "device": "cpu",
        "token_roles": ["query", "query", "observation", "observation",
                        "answer", "answer", "padding"],
        "branch_credit_coef": 1.0, "edge_stats": stats, "trajectories": rows,
    }
    (output / "trace.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return advantages.detach(), policy_mask


def token_log_probs(logits):
    """Expand two decisions into the toy sequence's seven token positions."""
    log_probs = logits.log_softmax(-1)
    rows = []
    for branch, answer in ((0, 0), (0, 1), (1, 0), (1, 1)):
        query_lp = log_probs[0, branch]
        answer_lp = log_probs[branch + 1, answer]
        zero = query_lp * 0
        rows.append(torch.stack([query_lp, query_lp, zero, zero,
                                 answer_lp, answer_lp, zero]))
    return torch.stack(rows)


def update_demo(output, advantages, policy_mask):
    print("\n[5] Toy policy: 3 states x 2 actions; clipped policy loss on CPU.")
    torch.manual_seed(42)
    logits = torch.nn.Parameter(torch.zeros(3, 2))
    optimizer = torch.optim.SGD([logits], lr=0.1)
    before = logits.detach().softmax(-1).clone()
    old_log_probs = token_log_probs(logits).detach()
    # Only the demonstration's sampling depends on this RNG. All four
    # trajectories above are enumerated to keep the credit example readable.
    sample = torch.distributions.Categorical(logits=logits[0]).sample().item()
    print("Sampled initial root action (0=A, 1=B):", sample)
    new_log_probs = token_log_probs(logits)
    ratios = (new_log_probs - old_log_probs).exp()
    objective = torch.minimum(ratios * advantages,
                              ratios.clamp(0.8, 1.2) * advantages)
    loss = -(objective * policy_mask).sum() / policy_mask.sum()
    optimizer.zero_grad()
    loss.backward()
    grad_norm = logits.grad.norm().item()
    optimizer.step()
    after = logits.detach().softmax(-1)
    assert grad_norm > 0 and torch.isfinite(logits).all()
    assert after[0, 0] > before[0, 0]  # favor the better query branch
    assert after[2, 1] > before[2, 1]  # favor B's successful continuation
    print(f"Loss={loss.item():.6f}; gradient norm={grad_norm:.6f}")
    print(f"P(A): {before[0, 0]:.6f} -> {after[0, 0]:.6f}")
    print(f"P(correct answer | B): {before[2, 1]:.6f} -> {after[2, 1]:.6f}")
    checkpoint_path = output / "toy_checkpoint.pt"
    torch.save({"step": 1, "logits": logits.detach(),
                "optimizer": optimizer.state_dict()}, checkpoint_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    reloaded = torch.nn.Parameter(torch.zeros_like(logits))
    with torch.no_grad():
        reloaded.copy_(saved["logits"])
    restored_optimizer = torch.optim.SGD([reloaded], lr=0.1)
    restored_optimizer.load_state_dict(saved["optimizer"])
    assert torch.equal(token_log_probs(reloaded), token_log_probs(logits))
    record = {
        "kind": "categorical_toy_policy_not_language_model_training",
        "loss": loss.item(), "gradient_norm": grad_norm,
        "probabilities_before": before.tolist(),
        "probabilities_after": after.tolist(),
        "checkpoint_reloaded": True,
    }
    (output / "update.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("[6] Checkpoint saved; parameter/optimizer reload verified.")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("credit", "all"), default="all")
    parser.add_argument("--output", default="output/cpu_walkthrough")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    advantages, policy_mask = credit_demo(output)
    if args.stage == "all":
        update_demo(output, advantages, policy_mask)
    print("\nPASS:", args.stage, "walkthrough; output:", output)


if __name__ == "__main__":
    main()
