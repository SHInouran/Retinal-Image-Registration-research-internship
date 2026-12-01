"""Patch retinareg_lib.py in place: chunk the correlation step (same output, lower peak GPU memory).
Usage:  python patch_lib.py path/to/retinareg_lib.py
"""
import re, sys, py_compile
path = sys.argv[1]
src = open(path, encoding="utf-8").read()
start = src.index("    def compute_correlation_map_max_locations(")
end = src.index("    def feature_upsampling(")
new = '''    def compute_correlation_map_max_locations(self, pts_list, feature_map1, feature_map2, chunk=250):
        """Same result as the original, but processes the query points in chunks so the
        (points x H*W) correlation matrix never exceeds chunk*H*W elements."""
        f1 = self.compute_pooled_and_combining_feature_maps(feature_map1, hierarchy_range=1).half()
        f2 = self.compute_pooled_and_combining_feature_maps(feature_map2, hierarchy_range=1).half()
        locs, vals = [], []
        for s in range(0, len(pts_list), chunk):
            part = pts_list[s:s + chunk]
            maps = self.compute_batched_2d_correlation_maps(part, f1, f2)
            M, H2, W2 = maps.shape
            v, idx = torch.max(maps.view(M, -1), dim=-1)
            # identical to unravel_index(idx, (H2, W2)): (idx // W2, idx % W2)
            locs.append(torch.stack((idx // W2, idx % W2), dim=1))
            vals.append(v)
            del maps
        return (torch.cat(locs, dim=0), torch.cat(vals, dim=0))

'''
if "chunk=250" in src[start:end]:
    print("already patched"); sys.exit(0)
open(path, "w", encoding="utf-8").write(src[:start] + new + src[end:])
py_compile.compile(path, doraise=True)
print("patched OK:", path)
