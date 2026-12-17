"""Unrolled size, peak VRAM and step time of Rondo-ES 196M: add vs attnres on the local GPU."""
import importlib, json, sys, time
import torch
importlib.import_module("fla.layers.gated_deltanet")
from rondo.factory import build_production_model

config = json.load(open("configs/rondo-es-196m.json"))
batch = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for mode in ("add", "attnres"):
    torch.manual_seed(0)
    model = build_production_model({**config, "loop_mode": mode}).cuda()
    core = sum(p.numel() for p in model.core.parameters())
    total = sum(p.numel() for p in model.parameters())
    if mode == "attnres":
        core += sum(p.numel() for p in model.core_reads.parameters()) * 0  # reads are per pass, already unique
    unrolled = total + core * (model.loops - 1)
    ids = torch.randint(0, config["vocab_size"], (batch, config["context_length"]), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(4):
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(ids[:, :-1]).flatten(0, 1).float(), ids[:, 1:].flatten())
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    print(json.dumps({"mode": mode, "params": total, "unrolled_params": unrolled,
                      "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "step_s": round(min(times[1:]), 3), "tok_s": round(batch * 511 / min(times[1:]))}))
    del model, loss
    torch.cuda.empty_cache()
print(torch.cuda.get_device_name(), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
