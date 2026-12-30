"""Mide los modelos ya generados frente al personaje verdadero y dibuja una comparativa."""
import sys, os, glob
import numpy as np
sys.path[:0] = ['pruebas']; import probar as q
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
def norma(v, f):
    h = np.ptp(v[:, 1]); v = ((v-[(v[:, 0].min()+v[:, 0].max())/2, v[:, 1].min(), (v[:, 2].min()+v[:, 2].max())/2])/h).astype(np.float32); return con_n(dict(p=v, uv=np.zeros((len(v), 2), np.float32), i=f.astype(np.uint32).ravel(), tex=np.full((4, 4, 4), 200, np.uint8)))
def con_n(m):
    p = m['p']; t = m['i'].reshape(-1, 3).astype(int); c = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]); _, w = np.unique(np.round(p, 5), axis=0, return_inverse=True); w = w.ravel(); n = np.zeros((w.max()+1, 3)); [np.add.at(n, w[t[:, k]], c) for k in range(3)]; n = n[w]; n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12
    vol = np.einsum('ij,ij->i', p[t[:, 0]].astype(float), np.cross(p[t[:, 1]], p[t[:, 2]])).sum(); m['n'] = (n*(1 if vol > 0 else -1)).astype(np.float32); return m
def gira(m): r = dict(m); s = np.array([-1, 1, -1], np.float32); r['p'] = m['p']*s; r['n'] = m['n']*s; return r
def ang(a, b, y=0):
    A, B = a['p'][:, 1] > y, b['p'][:, 1] > y; d, i = cKDTree(a['p'][A]).query(b['p'][B][::3]); return float(np.degrees(np.arccos(np.abs((a['n'][A][i]*b['n'][B][::3]).sum(1)).clip(0, 1))).mean())
def cab(m): t = m['i'].reshape(-1, 3); c = m['p'][t].mean(1); r = dict(m); r['i'] = t[c[:, 1] > .84].ravel(); return r
def pinta(m, h=620): o = np.concatenate([q.dibuja(m, g, int(h*.86), int(h*1.04), h, luz=2)[0] for g in (0, 35, 90, 145, 180)], 1).astype(float); a = o[..., 3:]/255; return (o[..., :3]*a+30*(1-a)).astype(np.uint8)
def campo(m, n=257):   # malla cerrada -> volumen, por paridad de cortes a lo largo de Z
    import trimesh
    t = trimesh.Trimesh(m['p'].astype(float), m['i'].reshape(-1, 3), process=True); paso = 1/(n*.93); vx = t.voxelized(paso).fill(); M = vx.matrix; o = np.zeros((n, n, n), np.float32); d = [(n-k)//2 for k in M.shape]; o[d[0]:d[0]+M.shape[0], d[1]:d[1]+M.shape[1], d[2]:d[2]+M.shape[2]] = M
    from scipy.ndimage import gaussian_filter; return np.ascontiguousarray((gaussian_filter(o, .9)*8-4.6).astype(np.float32))
os.makedirs('salida', exist_ok=True)
for nm, br, g in (('Michelle', 45, 0), ('Soldier', -45, 1)):
    m, h = q.prueba(nm+'.glb', br, g, (120, 150, 120)); _, v, _ = q.partir(h); m = con_n(m); L = [('verdadero', m), ('siluetas (motor de la app, sin IA)', q.crear(v, [0, 2, 1, 3], res=288))]
    for f in sorted(glob.glob(f'gen/{nm.lower()}_*/*.npz')): z = np.load(f); L.append(('TripoSG '+os.path.basename(f)[:-4], norma(z['v'], z['f'])))
    for et, a in list(L)[2:]:
        if 'ref' in et or 'q4' in et: r = q.crear(v, [0, 2, 1, 3], res=384, campo=campo(a), tri=60000); L.append((et+' + hoja (resultado final)', r))
    final = [r for et, r in L if 'final' in et]; Image.fromarray(q.tira([m, L[1][1]]+final, h=560)).save(f'salida/color_{nm}.png')
    fs = []
    for et, a in L:
        if et != 'verdadero':
            e, eg = q.error(m, a), q.error(m, gira(a)); print('CALIDAD', nm, et, 'cuerpo %.2f (girado %.2f) cabeza %.2f relieve %.1f relieve_cabeza %.1f' % (e, eg, q.error(cab(m), cab(a)), ang(a, m), ang(a, m, .84)), flush=True)
        i = Image.fromarray(pinta(a)); ImageDraw.Draw(i).text((10, 10), et, fill=(255, 200, 0)); fs.append(np.array(i))
    Image.fromarray(np.concatenate(fs)).save(f'salida/comparativa_{nm}.png')
# Segunda medición: con ajuste a contornos.
