"""Pasa los pesos originales de TripoSG a MLX comprimidos, en tres archivos que el iPhone carga de uno en uno."""
import sys, os, hashlib
import numpy as np, torch, mlx.core as mx
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
import glob
def lee(d): r = {}; [r.update(load_file(f)) for f in sorted(glob.glob(d+'/*.safetensors'))]; return r
def pasa(sd, bits, fuera=()):
    o = {}
    for k, v in sd.items():
        a = mx.array(v.float().numpy())
        if bits and k.endswith('.weight') and a.ndim == 2 and a.shape[1] % 64 == 0 and not any(f in k for f in fuera):
            w, s, b = mx.quantize(a, group_size=64, bits=bits); b0 = k[:-7]; o[k] = w; o[b0+'.scales'] = s.astype(mx.float16); o[b0+'.biases'] = b.astype(mx.float16)
        else: o[k] = a.astype(mx.float16)
        mx.eval(list(o.values())[-1])
    return o
def convertir(sal, bits=4):
    d = snapshot_download('VAST-AI/TripoSG'); os.makedirs(sal, exist_ok=True)
    t = lee(d+'/transformer'); mx.save_safetensors(sal+'/red.safetensors', pasa(t, bits, ('proj_in', 'proj_out', 'time_proj'))); del t
    v = lee(d+'/vae'); v = {k.replace('decoder.', '', 1).replace('attn2.norm_cross', 'attn2.norm_cross'): x for k, x in v.items() if k.startswith('decoder.') or k.startswith('post_quant')}
    mx.save_safetensors(sal+'/forma.safetensors', pasa(v, 8, ('proj_out', 'proj_query', 'post_quant'))); print('claves forma', [k for k in v if '16' in k or 'proj' in k or 'norm_out' in k or 'quant' in k])
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained(d+'/image_encoder_dinov2', torch_dtype=torch.float32); s = m.state_dict(); n = {}
    pos = m.embeddings.interpolate_pos_encoding(torch.zeros(1, 257, 1024), 224, 224).detach()
    n['pos'] = pos; n['cls'] = s['embeddings.cls_token']; n['parche.weight'] = s['embeddings.patch_embeddings.projection.weight'].permute(0, 2, 3, 1); n['parche.bias'] = s['embeddings.patch_embeddings.projection.bias']
    for i in range(24):
        a = f'encoder.layer.{i}.'; b = f'capa.{i}.'
        for x, y in (('norm1', 'norm1'), ('norm2', 'norm2'), ('attention.attention.query', 'q'), ('attention.attention.key', 'k'), ('attention.attention.value', 'v'), ('attention.output.dense', 'o'), ('mlp.fc1', 'fc1'), ('mlp.fc2', 'fc2')):
            for c in ('weight', 'bias'): n[b+y+'.'+c] = s[a+x+'.'+c]
        n[b+'e1'] = s[a+'layer_scale1.lambda1']; n[b+'e2'] = s[a+'layer_scale2.lambda1']
    n['norma.weight'] = s['layernorm.weight']; n['norma.bias'] = s['layernorm.bias']
    mx.save_safetensors(sal+'/imagen.safetensors', pasa(n, 8))
    for f in ('imagen', 'red', 'forma'): p = f'{sal}/{f}.safetensors'; print('ARCHIVO', f, os.path.getsize(p), hashlib.sha256(open(p, 'rb').read()).hexdigest())
if __name__ == '__main__': convertir(sys.argv[1], int(sys.argv[2]))
