"""Regenerate the compact v3 golden trace with python3 -B tests/reference.py."""
import importlib.util
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
source = here.parents[1] / "fluxlease/src/fluxlease/policies.py"
spec = importlib.util.spec_from_file_location("policies", source)
policies = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = policies
spec.loader.exec_module(policies)

with (here / "reference.tsv").open("w") as out:
    for mode in ("ttft", "api_usage"):
        p = policies.FluxLeasePolicy(3, seed=42, feedback_mode=mode)
        for batch in range(50):
            ids = []
            for j in range(1 + batch % 6):
                i = batch * 10 + j
                ids.append(i)
                sid = (7 * i + batch // 2) % 13
                h = 0 if batch < 5 or i % 8 == 0 else 128 if batch < 9 else 2048
                m = policies.RequestMeta(i, sid, sid % 3, 2304 + (i % 4) * 160, h, 64, batch * 120 + j)
                w = p.route(m)
                q = p.pending[i]
                print(mode, "r", i, sid, m.prompt_tokens, h, m.arrival_ms, w, q.hit, q.age, p.predicted_alive, file=out, sep="\t")
            for i in reversed(ids):
                t = 9 if i % 3 else 34
                p.on_first_token(i, t)
                q = p.pending[i]
                print(mode, "t", i, t, q.worker, p.free[q.worker], p.C_hat[q.worker], q.posterior, q.censored, file=out, sep="\t")
            for i in ids:
                cached = [0, None, 1024, 2048][i % 4]
                w = p.pending[i].worker
                p.on_request_finish(i, 32, cached)
                print(mode, "f", i, cached, w, p.C_hat[w], p.V[w], p.updates[w], p.skipped[w], p.censored_confounded[w], file=out, sep="\t")
