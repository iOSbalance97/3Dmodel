"""Compara la versión MLX con la original y mide la calidad frente al personaje verdadero."""
import sys, os, json, time
import numpy as np, torch, mlx.core as mx
sys.path[:0] = ['TripoSG', 'pruebas', 'herramientas']; torch.set_grad_enabled(False)
import triposg_mlx as T
from convertir import convertir
from huggingface_hub import snapshot_download
bits = int(sys.argv[1]); convertir('pesos', bits); d = snapshot_download('VAST-AI/TripoSG')
W = {f: T.Pesos({k: (v.astype(mx.float32) if v.dtype == mx.float16 else v) for k, v in mx.load(f'pesos/{f}.safetensors').items()}) for f in ('imagen', 'red', 'forma')}
def cmp(n, a, b): a, b = np.array(a, np.float32), np.array(b, np.float32); print('PARIDAD', n, a.shape, b.shape, 'error rel %.5f corr %.6f' % (np.linalg.norm(a-b)/np.linalg.norm(b), np.corrcoef(a.ravel(), b.ravel())[0, 1]), flush=True)
import probar as q
m, h = q.prueba('Michelle.glb', 45, 0, (120, 150, 120)); _, v, p = q.partir(h)
sys.argv = ['x']; from PIL import Image
def entrada(rgba, ratio=0.1):
    a = rgba[..., 3:]/255.; ys, xs = np.where(rgba[..., 3] > 0); y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1; c = (rgba[..., :3]*a+255*(1-a))[y0:y1, x0:x1]; h, w = c.shape[:2]; L = max(h, w); S = int(L*(1+2*ratio)); o = np.full((S, S, 3), 255.); o[(S-h)//2:(S-h)//2+h, (S-w)//2:(S-w)//2+w] = c; return Image.fromarray(o.astype(np.uint8))
from transformers import Dinov2Model, BitImageProcessor
px = BitImageProcessor.from_pretrained(d+'/feature_extractor_dinov2')(entrada(v[p.index(0)]), return_tensors='pt').pixel_values
e0 = Dinov2Model.from_pretrained(d+'/image_encoder_dinov2', torch_dtype=torch.float32)(px).last_hidden_state; e1 = T.imagen(W['imagen'], mx.array(px.permute(0, 2, 3, 1).numpy())); cmp('imagen', e1, e0)
x = torch.randn((1, 1024, 64), generator=torch.Generator().manual_seed(42))
from triposg.models.transformers import TripoSGDiTModel
r = TripoSGDiTModel.from_pretrained(d+'/transformer', torch_dtype=torch.float32).eval()
for t in (1000., 500.): cmp(f'red t={t}', T.red(W['red'], mx.array(x.numpy()), t, mx.array(e0.numpy())), r(x, torch.tensor([t]), encoder_hidden_states=e0, return_dict=False)[0])
del r
from triposg.models.autoencoders import TripoSGVAEModel
vae = TripoSGVAEModel.from_pretrained(d+'/vae', torch_dtype=torch.float32).eval(); pts = (torch.rand(1, 4000, 3, generator=torch.Generator().manual_seed(1))*2-1)*torch.tensor([.6, .9, .2])
cmp('forma', T.campo(W['forma'], T.forma(W['forma'], mx.array(x.numpy())), mx.array(pts[0].numpy())), vae.decode(x, pts).sample[0, :, 0]); del vae
# --- muestreo completo con la versión comprimida
def genera(img, tokens, pasos, guia_hasta, semilla=42, n=192):
    e = T.imagen(W['imagen'], mx.array(img.permute(0, 2, 3, 1).numpy())); nulo = mx.zeros_like(e); x = mx.array(torch.randn((1, tokens, 64), generator=torch.Generator().manual_seed(semilla)).numpy()); t0 = time.time()
    for i in range(pasos):
        s = 1-i/pasos
        if (i+1)/pasos <= guia_hasta+1e-6: w = T.red(W['red'], mx.concatenate([x, x]), s*1000, mx.concatenate([nulo, e])); w = w[:1]+7*(w[1:]-w[:1])
        else: w = T.red(W['red'], x, s*1000, e)
        x = x + w/pasos; mx.eval(x)
    kv = T.forma(W['forma'], x); g = np.linspace(-1.005, 1.005, n, dtype=np.float32); G = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); V = np.concatenate([np.array(T.campo(W['forma'], kv, mx.array(G[i:i+60000]))) for i in range(0, len(G), 60000)]).reshape(n, n, n)
    from skimage.measure import marching_cubes
    a, f, *_ = marching_cubes(V, 0); print('tiempo', round(time.time()-t0), flush=True); return a/(n-1)*2.01-1.005, f
def norma(v, f):
    h = np.ptp(v[:, 1]); v = ((v-[(v[:, 0].min()+v[:, 0].max())/2, v[:, 1].min(), (v[:, 2].min()+v[:, 2].max())/2])/h).astype(np.float32); f = f.astype(np.uint32); c = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]]); n = np.zeros_like(v); [np.add.at(n, f[:, k], c) for k in range(3)]; n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-9
    if (n*(v-v.mean(0))).sum(1).mean() < 0: n = -n
    return dict(p=v, n=n, uv=np.zeros((len(v), 2), np.float32), i=f.ravel(), tex=np.full((4, 4, 4), 200, np.uint8))
def zona(m, y0, y1, x1=9): t = m['i'].reshape(-1, 3); c = m['p'][t].mean(1); r = dict(m); r['i'] = t[(c[:, 1] > y0) & (c[:, 1] < y1) & (np.abs(c[:, 0]) < x1)].ravel(); return r
def detalle(a, b):   # diferencia de orientación de la superficie, en grados: lo que se ve como falta de relieve
    from scipy.spatial import cKDTree
    d, i = cKDTree(a['p']).query(b['p'][::3]); na = a['n'][i]; nb = b['n'][::3]; na = na/(np.linalg.norm(na, axis=1, keepdims=True)+1e-9); nb = nb/(np.linalg.norm(nb, axis=1, keepdims=True)+1e-9); return float(np.degrees(np.arccos(np.clip((na*nb).sum(1), -1, 1))).mean())
def recorta(m): k = m['p'][:, 1] > .84; return dict(p=m['p'][k], n=m['n'][k])
def pinta(m, h=620): o = np.concatenate([q.dibuja(m, g, int(h*.86), int(h*1.04), h, luz=2)[0] for g in (0, 35, 90, 145, 180)], 1).astype(float); a = o[..., 3:]/255; return (o[..., :3]*a+30*(1-a)).astype(np.uint8)
from PIL import ImageDraw
os.makedirs('salida', exist_ok=True)
for nm, br, g in (('Michelle', 45, 0), ('Soldier', -45, 1)):
    m, h = q.prueba(nm+'.glb', br, g, (120, 150, 120)); _, v, _ = q.partir(h); ni = np.zeros_like(m['p']); t = m['i'].reshape(-1, 3).astype(int); c = np.cross(m['p'][t[:, 1]]-m['p'][t[:, 0]], m['p'][t[:, 2]]-m['p'][t[:, 0]]); [np.add.at(ni, t[:, k], c) for k in range(3)]; m['n'] = (ni/(np.linalg.norm(ni, axis=1, keepdims=True)+1e-12)).astype(np.float32)
    actual = q.crear(v, [0, 2, 1, 3], res=288); img = BitImageProcessor.from_pretrained(d+'/feature_extractor_dinov2')(entrada(v[0]), return_tensors='pt').pixel_values; L = [('verdadero', m), ('siluetas (motor actual sin IA)', actual)]
    for et, k in (('TripoSG 1024 / 16 pasos', (1024, 16, .6)), ('TripoSG 2048 / 25 pasos', (2048, 25, 1.0))): L.append((f'{et} / {bits} bits', norma(*genera(img, *k))))
    fs = []
    for et, a in L:
        if et != 'verdadero': print('CALIDAD', nm, et, 'cuerpo %.2f%% cabeza %.2f%% normales %.1f normales_cabeza %.1f' % (q.error(m, a), q.error(zona(m, .84, 2), zona(a, .84, 2)), detalle(m, a), detalle(recorta(m), recorta(a))), flush=True)
        i = Image.fromarray(pinta(a)); ImageDraw.Draw(i).text((10, 10), et, fill=(255, 200, 0)); fs.append(np.array(i))
    Image.fromarray(np.concatenate(fs)).save(f'salida/comparativa_{nm}_{bits}bits.png')
