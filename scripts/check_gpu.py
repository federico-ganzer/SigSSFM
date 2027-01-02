"""Check that JAX finds a GPU and runs float32 and float64 on it. Exit code 1 if not.

    uv run --extra cuda13 python scripts/check_gpu.py
"""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import sigssfm  # noqa: F401  (enables float64)
    import jax
    import jax.numpy as jnp

    buf = io.StringIO()
    with redirect_stdout(buf):
        jax.print_environment_info()
    devs = jax.devices()
    gpus = [d for d in devs if d.platform == "gpu"]
    lines = [buf.getvalue(), f"devices: {devs}"]
    ok = bool(gpus)
    if gpus:
        g = gpus[0]
        a32 = jax.device_put(jnp.ones((2048, 2048), jnp.float32), g)
        m = (a32 @ a32).block_until_ready()
        a64 = jax.device_put(jnp.arange(10**6, dtype=jnp.float64), g)
        s = jnp.sum(a64).block_until_ready()
        on32, on64 = list(m.devices())[0], list(s.devices())[0]
        lines += [f"float32 matmul on {on32}, dtype {m.dtype}, value {float(m[0, 0])}",
                  f"float64 sum on {on64}, dtype {s.dtype}, value {float(s)} (expect {10**6 * (10**6 - 1) / 2})"]
        ok = on32.platform == "gpu" and on64.platform == "gpu" and s.dtype == jnp.float64
    lines.append("GPU check PASS" if ok else "GPU check FAIL")
    text = "\n".join(lines)
    print(text)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
