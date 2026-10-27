"""
Remove the redundant full KV-cache copy in LingBot-Map's PyTorch (SDPA) attention path.

lingbot_map/layers/attention.py, keyframe branch:
    k_cached = kv_cache[f"k_{global_idx}"].clone()
    v_cached = kv_cache[f"v_{global_idx}"].clone()
torch.cat / eviction already create new tensors and nothing modifies the cache in place
afterwards, so the clone only adds one full copy of the cache per layer per frame.
Results are mathematically identical.

Run from the lingbot-map folder:   python patch_attn.py
Undo:                              python patch_attn.py --undo
"""
import shutil
import sys
from pathlib import Path

path = Path("lingbot_map") / "layers" / "attention.py"
backup = path.with_suffix(".py.orig")

if "--undo" in sys.argv:
    if not backup.exists():
        sys.exit("No backup found, nothing to undo.")
    shutil.copy(backup, path)
    print(f"Restored {path} from {backup}")
    sys.exit(0)

src = path.read_text(encoding="utf-8")
old_k = 'k_cached = kv_cache[f"k_{global_idx}"].clone()'
old_v = 'v_cached = kv_cache[f"v_{global_idx}"].clone()'
new_k = 'k_cached = kv_cache[f"k_{global_idx}"]  # patched: no clone'
new_v = 'v_cached = kv_cache[f"v_{global_idx}"]  # patched: no clone'

if new_k in src and new_v in src:
    sys.exit("Already patched.")
if src.count(old_k) != 1 or src.count(old_v) != 1:
    sys.exit(f"Expected exactly one occurrence of each line, found {src.count(old_k)} and "
             f"{src.count(old_v)}. Not patching; send me the file.")

if not backup.exists():
    shutil.copy(path, backup)
path.write_text(src.replace(old_k, new_k).replace(old_v, new_v), encoding="utf-8")
print(f"Patched {path} (backup: {backup})")
