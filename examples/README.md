# PixelForge examples

- `optimization.yaml` — the full optimization request with its defaults (needs PyYAML: `pip install -e ".[yaml]"`).
- `optimization.json` — the same request as JSON (no extra dependency).

Try them on the synthetic swordsman:

```bash
pixel-forge demo ./swordsman
pixel-forge optimize ./swordsman --config examples/optimization.yaml --out ./pf --export
```

See [docs/pixel-forge.md](../docs/pixel-forge.md).
