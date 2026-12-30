"""Ensayo de calidad de TripoSG en CPU, con opciones de compresión como las del iPhone."""
import sys, os, time, json, argparse
import numpy as np, torch
from PIL import Image
sys.path[:0] = ['TripoSG', 'pruebas']
from huggingface_hub import snapshot_download
P = argparse.ArgumentParser(); P.add_argument('--caso'); P.add_argument('--tokens', type=int, default=2048); P.add_argument('--pasos', type=int, default=25)
P.add_argument('--bits', type=int, default=0); P.add_argument('--guia', type=float, default=7.0); P.add_argument('--guia_hasta', type=float, default=1.0); P.add_argument('--semilla', type=int, default=42); P.add_argument('--nombre')
A = P.parse_args(); torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())

def figura(caso):
    import probar as q
    if caso.endswith('.png'): return None, None
    nm, br, g = {'michelle': ('Michelle', 45, 0), 'soldier': ('Soldier', -45, 1), 'xbot': ('Xbot', 45, 0)}[caso]
    m, h = q.prueba(f'{nm}.glb', br, g, (120, 150, 120)); _, v, p = q.partir(h); return v[p.index(0)], m

def entrada(rgba, ratio=0.1):   # como prepare_image del original: recorte, cuadrado, 10 % de margen, blanco
    a = rgba[..., 3:] / 255.; ys, xs = np.where(rgba[..., 3] > 0); y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
    c = (rgba[..., :3]*a + 255*(1-a))[y0:y1, x0:x1]; h, w = c.shape[:2]; L = max(h, w); S = int(L*(1+2*ratio)); o = np.full((S, S, 3), 255.); o[(S-h)//2:(S-h)//2+h, (S-w)//2:(S-w)//2+w] = c
    return Image.fromarray(o.astype(np.uint8))

if A.caso.endswith('.png'):
    im = Image.open('TripoSG/assets/example_data/'+A.caso).convert('RGBA'); arr = np.array(im)
    if arr[..., 3].min() > 250:
        q = __import__('probar'); arr = np.ascontiguousarray(arr); q.L.molde_quitar_fondo(q.ptr(arr), arr.shape[1], arr.shape[0])
    rgba = arr
else: rgba, _ = figura(A.caso)
os.makedirs('salida', exist_ok=True); im = entrada(rgba); im.save(f'salida/{A.nombre}_entrada.png')

d = snapshot_download('VAST-AI/TripoSG')
from transformers import Dinov2Model, BitImageProcessor
from triposg.models.transformers import TripoSGDiTModel
from triposg.models.autoencoders import TripoSGVAEModel
fe = BitImageProcessor.from_pretrained(d+'/feature_extractor_dinov2'); din = Dinov2Model.from_pretrained(d+'/image_encoder_dinov2', torch_dtype=torch.float32)
px = fe(im, return_tensors='pt').pixel_values; emb = din(px).last_hidden_state; print('imagen', px.shape, emb.shape); del din
t0 = time.time(); red = TripoSGDiTModel.from_pretrained(d+'/transformer', torch_dtype=torch.float32).eval(); print('pesos', sum(p.numel() for p in red.parameters())/1e9, 'G en', time.time()-t0)
for f in ('transformer/config.json', 'vae/config.json', 'scheduler/scheduler_config.json', 'feature_extractor_dinov2/preprocessor_config.json', 'image_encoder_dinov2/config.json'): print(f, json.dumps(json.load(open(d+'/'+f))))
def cuantiza(m, bits, g=64):
    n = 0
    for k, l in m.named_modules():
        if isinstance(l, torch.nn.Linear) and l.weight.shape[1] % g == 0 and 'proj_out' not in k and 'time' not in k:
            w = l.weight.data; s = w.reshape(w.shape[0], -1, g); lo = s.amin(-1, True); hi = s.amax(-1, True); e = (hi-lo).clamp_min(1e-8)/(2**bits-1); l.weight.data = ((torch.round((s-lo)/e)*e)+lo).reshape(w.shape); n += w.numel()
    print('cuantizados', n/1e9, 'G a', bits, 'bits')
if A.bits: cuantiza(red, A.bits)
sch = json.load(open(d+'/scheduler/scheduler_config.json')); sh = sch.get('shift', 1.0)
s = np.array([1-i/A.pasos for i in range(A.pasos)]); s = sh*s/(1+(sh-1)*s); s = np.append(s, 0)
x = torch.randn((1, A.tokens, 64), generator=torch.Generator().manual_seed(A.semilla)); nulo = torch.zeros_like(emb); t0 = time.time()
for i in range(A.pasos):
    guia = A.guia > 1 and (i+1)/A.pasos <= A.guia_hasta + 1e-6
    t = torch.tensor([s[i]*1000], dtype=torch.float32)
    if guia:
        v = red(torch.cat([x, x]), t.expand(2), encoder_hidden_states=torch.cat([nulo, emb]), return_dict=False)[0]; v = v[:1] + A.guia*(v[1:]-v[:1])
    else: v = red(x, t, encoder_hidden_states=emb, return_dict=False)[0]
    x = x + float(s[i]-s[i+1])*v
    if i % 5 == 0: print('paso', i, round(time.time()-t0), 's', flush=True)
del red; print('muestreo', time.time()-t0)
vae = TripoSGVAEModel.from_pretrained(d+'/vae', torch_dtype=torch.float32).eval()
z = vae.post_quant(x); kv = z
for b in vae.decoder.blocks[:-1]: kv = b(kv)
def campo(p):
    r = []
    for i in range(0, len(p), 60000):
        q = vae.decoder.proj_query(vae.embedder(torch.from_numpy(p[i:i+60000])[None].float())); q = vae.decoder.blocks[-1](q, encoder_hidden_states=kv); r.append(-vae.decoder.proj_out(vae.decoder.norm_out(q))[0, :, 0].numpy())
    return np.concatenate(r)
from scipy.ndimage import zoom, maximum_filter
n = 96; g = np.linspace(-1.005, 1.005, n+1, dtype=np.float32); G = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); V = campo(G).reshape((n+1,)*3); print('campo', V.min(), V.max(), time.time()-t0)
for _ in range(2):
    m = 2*n; F = zoom(V, (m+1)/(n+1), order=1, grid_mode=False); sg = V > 0; b = maximum_filter(sg, 3) != -maximum_filter((~sg).astype(int)*1, 3)+1
    b = maximum_filter(sg.astype(np.uint8), 3) - (1-maximum_filter((~sg).astype(np.uint8), 3)) > 0
    B = np.repeat(np.repeat(np.repeat(b, 2, 0), 2, 1), 2, 2)[:m+1, :m+1, :m+1]; B = maximum_filter(B, 3); g = np.linspace(-1.005, 1.005, m+1, dtype=np.float32); I = np.argwhere(B); F[B] = campo(g[I]); V = F; n = m; print('nivel', n, len(I), time.time()-t0, flush=True)
    if n >= 256: break
from skimage.measure import marching_cubes
v, f, *_ = marching_cubes(V, 0); v = v/n*2.01-1.005
np.savez_compressed(f'salida/{A.nombre}.npz', v=v.astype(np.float32), f=f.astype(np.int32), lat=x.numpy().astype(np.float32), emb=emb.numpy().astype(np.float16)); print('malla', len(v), len(f), v.min(0), v.max(0))
