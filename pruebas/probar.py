"""Prueba el núcleo con personajes 3D conocidos: dibuja su hoja de vistas, reconstruye y mide."""
import ctypes as C, json, struct, sys, io, os, time
import numpy as np
from PIL import Image
AQ = os.path.dirname(os.path.abspath(__file__))
L = C.CDLL(os.path.join(AQ, 'libmolde.so'))
class Vista(C.Structure): _fields_ = [('rgba', C.c_void_p), ('w', C.c_int32), ('h', C.c_int32), ('papel', C.c_int32)]
class Caja(C.Structure): _fields_ = [(k, C.c_int32) for k in 'xywh']
class Rel(C.Structure): _fields_ = [('d', C.c_void_p), ('n', C.c_int32), ('u', C.c_float), ('papel', C.c_int32)]
class Op(C.Structure): _fields_ = [('res', C.c_int32), ('tri', C.c_int32), ('atlas', C.c_int32), ('esq', C.c_int32), ('alt', C.c_float)]
class Malla(C.Structure): _fields_ = [('nv', C.c_int32), ('ni', C.c_int32), ('p', C.c_void_p), ('n', C.c_void_p), ('uv', C.c_void_p), ('i', C.c_void_p), ('A', C.c_int32), ('at', C.c_void_p), ('nh', C.c_int32), ('h', C.c_void_p), ('pa', C.c_void_p), ('jv', C.c_void_p), ('pv', C.c_void_p)]
L.molde_crear.restype = C.c_void_p; L.molde_malla.restype = Malla; L.molde_malla.argtypes = [C.c_void_p]
L.molde_crear.argtypes = [C.POINTER(Vista), C.c_int32, C.c_void_p, C.c_void_p, C.c_int32, Op]
class Campo(C.Structure): _fields_ = [('v', C.c_void_p), ('n', C.c_int32)]
L.molde_crear_con_campo.restype = C.c_void_p; L.molde_crear_con_campo.argtypes = [C.POINTER(Vista), C.c_int32, C.c_void_p, Campo, Op]
L.molde_guardar_glb.argtypes = [C.c_void_p, C.c_char_p]; L.molde_liberar.argtypes = [C.c_void_p]
L.molde_proponer_puntos.argtypes = [Vista, C.c_void_p]
L.molde_extraer.argtypes = [C.c_void_p, C.c_int32, C.c_int32, Caja, C.c_void_p]
L.molde_separar_hoja.argtypes = [C.c_void_p, C.c_int32, C.c_int32, C.POINTER(Caja), C.c_int32]
L.molde_quitar_fondo.argtypes = [C.c_void_p, C.c_int32, C.c_int32]
L.dibujar.argtypes = [C.c_void_p] * 4 + [C.c_int32, C.c_int32] + [C.c_void_p, C.c_int32, C.c_int32, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float, C.c_int32, C.c_int32, C.c_int32, C.c_void_p, C.c_void_p]
ptr = lambda a: a.ctypes.data_as(C.c_void_p)

def mat(n):
    if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
    M = np.eye(4); x, y, z, w = n.get('rotation', [0, 0, 0, 1]); s = n.get('scale', [1, 1, 1])
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    M[:3, :3] = R * s; M[:3, 3] = n.get('translation', [0, 0, 0]); return M

def cargar(ruta, brazos=0.0):
    """GLB con piel. brazos = grados que bajan los brazos (para pasar de T a A)."""
    d = open(ruta, 'rb').read(); nj = struct.unpack('<I', d[12:16])[0]; j = json.loads(d[20:20+nj]); b = d[28+nj:]
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a['componentType']]
        k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride', 0) or k*np.dtype(t).itemsize
        r = np.lib.stride_tricks.as_strided(np.frombuffer(b, np.uint8)[o:], (a['count'], k*np.dtype(t).itemsize), (st, 1)).copy()
        return r.view(t).reshape(a['count'], k)
    N = j['nodes']; pad = {c: i for i, n in enumerate(N) for c in n.get('children', [])}; Loc = [mat(n) for n in N]
    def glob():
        G = {}
        def g(i):
            if i not in G: G[i] = (g(pad[i]) if i in pad else np.eye(4)) @ Loc[i]
            return G[i]
        return [g(i) for i in range(len(N))]
    if brazos:
        for i, n in enumerate(N):
            nm = n.get('name', '')
            for lado, s in (('LeftArm', -1), ('RightArm', 1)):
                if nm.endswith(lado):
                    G = glob(); a = np.radians(brazos) * s; R = np.eye(4); R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
                    p = G[i][:3, 3].copy(); T = np.eye(4); T[:3, 3] = p; Ti = np.eye(4); Ti[:3, 3] = -p
                    Loc[i] = np.linalg.inv(G[pad[i]]) @ T @ R @ Ti @ G[i]
    G = glob(); P, U, I, Tx, k = [], [], [], [], 0
    for i, n in enumerate(N):
        if 'mesh' not in n: continue
        for p in j['meshes'][n['mesh']]['primitives']:
            a = p['attributes']; v = np.c_[acc(a['POSITION']), np.ones(j['accessors'][a['POSITION']]['count'])]
            if 'skin' in n:
                sk = j['skins'][n['skin']]; ib = acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1); M = np.array([G[q] @ m for q, m in zip(sk['joints'], ib)])
                w = acc(a['WEIGHTS_0']).astype(float); w /= w.sum(1, keepdims=True); jv = acc(a['JOINTS_0']); v = sum((w[:, c, None] * np.einsum('nij,nj->ni', M[jv[:, c]], v)) for c in range(4))
            else: v = v @ G[i].T
            m = j['materials'][p['material']].get('pbrMetallicRoughness', {});
            P.append(v[:, :3]); I.append(acc(p['indices']).ravel().astype(np.uint32) + k); k += len(v)
            if 'baseColorTexture' in m:
                im = j['images'][j['textures'][m['baseColorTexture']['index']]['source']]; bv = j['bufferViews'][im['bufferView']]; Tx.append(Image.open(io.BytesIO(b[bv.get('byteOffset', 0):bv.get('byteOffset', 0)+bv['byteLength']])).convert('RGBA'))
            else: Tx.append(Image.new('RGBA', (8, 8), tuple(int(255*c**.45) for c in m.get('baseColorFactor', [.8]*3)[:3]) + (255,)))
            U.append(acc(a['TEXCOORD_0']))
    alto = max(t.height for t in Tx); ancho = sum(t.width for t in Tx); A = Image.new('RGBA', (ancho, alto)); x = 0
    for t, u in zip(Tx, U): A.paste(t, (x, 0)); u[:, 0] = (np.mod(u[:, 0], 1)*t.width*.998 + x + .5)/ancho; u[:, 1] = np.mod(u[:, 1], 1)*t.height/alto; x += t.width
    P = np.concatenate(P); h = np.ptp(P[:, 1]); lo, hi = P.min(0), P.max(0); P = (P - [(lo[0]+hi[0])/2, lo[1], (lo[2]+hi[2])/2]) / h
    return dict(p=P.astype(np.float32), uv=np.concatenate(U).astype(np.float32), i=np.concatenate(I), tex=np.array(A))

def dibuja(m, giro, W, H, esc, cy=.5, luz=False, cx=0, incl=0):
    o = np.zeros((H, W, 4), np.uint8); z = np.zeros((H, W), np.float32); p, uv, i, t = [np.ascontiguousarray(m[k]) for k in ('p', 'uv', 'i', 'tex')]
    n = m.get('n'); n = np.ascontiguousarray(n) if n is not None else None
    L.dibujar(ptr(p), ptr(uv), ptr(n) if n is not None else None, ptr(i), len(p), len(i), ptr(t), t.shape[1], t.shape[0], giro, incl, esc, cx, cy, W, H, int(luz), ptr(o), ptr(z)); return o, z

def hoja(m, giros, h=900, sep=60, fondo=(236, 236, 238), extra=None):
    fs = []
    for g in giros:
        o, _ = dibuja(m, g, int(h*1.3), int(h*1.06), h); xs = np.where(o[..., 3].any(0))[0]; fs.append(o[:, max(0, xs[0]-sep//2):xs[-1]+sep//2])
    o = np.concatenate(fs, 1); f = np.zeros_like(o); f[...] = (*fondo, 255); a = o[..., 3:]/255.; r = (o*a + f*(1-a)).astype(np.uint8); r[..., 3] = 255; return np.ascontiguousarray(r)

def partir(im):
    im = np.ascontiguousarray(im.copy()); H, W = im.shape[:2]; liso = L.molde_quitar_fondo(ptr(im), W, H); cj = (Caja*12)(); n = L.molde_separar_hoja(ptr(im), W, H, cj, 12); r = []
    for c in cj[:n]: o = np.zeros((c.h, c.w, 4), np.uint8); L.molde_extraer(ptr(im), W, H, c, ptr(o)); r.append(o)
    vs = (Vista*max(n, 1))(*[Vista(ptr(o), o.shape[1], o.shape[0], 0) for o in r]); pp = (C.c_int32*max(n, 1))()
    if n: L.molde_proponer_papeles(vs, n, pp)
    return liso, r, list(pp)[:n]

def crear(vistas, papeles, rel=(), res=256, tri=30000, atlas=2048, glb=None, puntos=None, campo=None):
    vs = (Vista*len(vistas))(*[Vista(ptr(o), o.shape[1], o.shape[0], p) for o, p in zip(vistas, papeles)]); rr = (Rel*max(1, len(rel)))(*[Rel(ptr(d), d.shape[0], u, p) for d, u, p in rel])
    t = time.time(); m = L.molde_crear_con_campo(vs, len(vistas), ptr(puntos) if puntos is not None else None, Campo(ptr(campo), campo.shape[0]), Op(res, tri, atlas, 1, 1.0)) if campo is not None else L.molde_crear(vs, len(vistas), ptr(puntos) if puntos is not None else None, rr, len(rel), Op(res, tri, atlas, 1, 1.0)); dt = time.time()-t
    if not m: return None
    q = L.molde_malla(m); A = lambda p, n, t: np.ctypeslib.as_array(C.cast(p, C.POINTER(t)), (n,)).copy()
    r = dict(p=A(q.p, q.nv*3, C.c_float).reshape(-1, 3), n=A(q.n, q.nv*3, C.c_float).reshape(-1, 3), uv=A(q.uv, q.nv*2, C.c_float).reshape(-1, 2), i=A(q.i, q.ni, C.c_uint32), tex=A(q.at, q.A*q.A*4, C.c_uint8).reshape(q.A, q.A, 4), h=A(q.h, q.nh*3, C.c_float).reshape(-1, 3), jv=A(q.jv, q.nv*4, C.c_uint16).reshape(-1, 4), pv=A(q.pv, q.nv*4, C.c_float).reshape(-1, 4), pa=A(q.pa, q.nh, C.c_int32), t=dt)
    if glb: assert L.molde_guardar_glb(m, glb.encode())
    L.molde_liberar(m); return r

def puntos(v):
    x = np.zeros(28, np.float32); L.molde_proponer_puntos(Vista(ptr(v), v.shape[1], v.shape[0], 0), ptr(x)); return x.reshape(-1, 2)

def error(a, b):
    """Distancia media de superficie en % de la altura."""
    from scipy.spatial import cKDTree
    def mu(m, n=60000):
        t = m['p'][m['i'].reshape(-1, 3)]; ar = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1); g = np.random.default_rng(0); k = g.choice(len(t), n, p=ar/ar.sum()); u = g.random((n, 2)); f = u.sum(1) > 1; u[f] = 1-u[f]; t = t[k]; return t[:, 0]+u[:, :1]*(t[:, 1]-t[:, 0])+u[:, 1:]*(t[:, 2]-t[:, 0])
    A, B = mu(a), mu(b); return 50*(cKDTree(A).query(B)[0].mean()+cKDTree(B).query(A)[0].mean())

def posar(m, giros):
    """Mueve los huesos (índice -> matriz 3x3) para ver si los pesos deforman bien."""
    M = []
    for k, p in enumerate(m['pa']):
        T = np.eye(4); R = giros.get(k, np.eye(3)); c = m['h'][k]; T[:3, :3] = R; T[:3, 3] = c - R@c; M.append(T if p < 0 else M[p]@T)
    M = np.array(M); v = np.c_[m['p'], np.ones(len(m['p']))]; r = dict(m); r['p'] = sum(m['pv'][:, c, None]*np.einsum('nij,nj->ni', M[m['jv'][:, c]], v) for c in range(4))[:, :3].astype(np.float32)
    nn = np.c_[m['n'], np.zeros(len(v))]; r['n'] = sum(m['pv'][:, c, None]*np.einsum('nij,nj->ni', M[m['jv'][:, c]], nn) for c in range(4))[:, :3].astype(np.float32); return r

def tira(ms, giros=(0, 35, 90, 145, 180), h=520, luz=True):
    fs = []
    for m in ms:
        f = [dibuja(m, g, int(h*.95) , int(h*1.08), h, luz=luz)[0] for g in giros]; o = np.concatenate(f, 1).astype(float); a = o[..., 3:]/255; fs.append((o[..., :3]*a + 245*(1-a)).astype(np.uint8))
    return np.concatenate(fs, 0)

def prueba(nombre, brazos, girar=False, fondo=(236, 236, 238)):
    m = cargar(nombre, brazos)
    if girar: m['p'] = m['p']*np.array([-1, 1, -1], np.float32)
    return m, hoja(m, (0, 90, 180, -90), fondo=fondo)
