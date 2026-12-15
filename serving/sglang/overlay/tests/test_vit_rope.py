import sys, torch
sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
import vit_rope
from sglang.srt.layers.attention import vision as V
ref = V.apply_rotary_pos_emb
torch.manual_seed(0); dev = "cuda"; H, D = 16, 72
ok = True
for T in (1, 7, 300, 1036, 4096, 16000, 40000):
    qkv = torch.randn(T, 3 * H * D, device=dev, dtype=torch.bfloat16) * 4
    q, k, v = qkv.view(T, 3 * H, D).split([H, H, H], dim=1)  # strided views, heads contiguous
    half = torch.randn(T, D // 2, device=dev) * 2
    for strided in (True, False):
        qq, kk = (q, k) if strided else (q.contiguous(), k.contiguous())
        cos, sin = torch.cos(half), torch.sin(half)
        cf, sf = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
        r = ref(qq, kk, cf, sf)
        for cs in ((cf, sf), (cos, sin)):
            o = vit_rope.rope(qq, kk, *cs)
            eq = torch.equal(o[0], r[0]) and torch.equal(o[1], r[1]); ok &= eq
            if not eq: print("MISMATCH", T, strided, cs[0].shape, (o[0].float() - r[0].float()).abs().max().item())
print("bitwise", ok); assert ok
