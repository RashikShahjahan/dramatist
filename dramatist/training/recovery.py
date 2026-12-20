"""Rolling Modal recovery state, separate from the merged inference exports."""

import torch


def settings(args):
    return {
        key: value
        for key, value in vars(args).items()
        if key not in {"data", "output", "resume", "plan_only", "model"}
    }


def save(args, master, optimizer, step, checks):
    state = {
        "settings": settings(args),
        "step": step,
        "checks": checks,
        "master": master,
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if master[0].is_cuda else None,
    }
    temporary = args.output / "recovery.tmp"
    torch.save(state, temporary)
    temporary.replace(args.output / "recovery.pt")


def restore(args, weights, master, optimizer):
    state = torch.load(args.output / "recovery.pt", map_location="cpu", weights_only=True)
    if state["settings"] != settings(args):
        raise ValueError("Dataset or training settings differ from the recovery checkpoint")
    with torch.no_grad():
        for target, value in zip(master, state["master"], strict=True):
            target.copy_(value)
        torch._foreach_copy_(weights, master)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if master[0].is_cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    print(f"Restored step {state['step']}", flush=True)
    return state["step"], state["checks"]
