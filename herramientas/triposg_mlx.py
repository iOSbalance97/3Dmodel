"""TripoSG en MLX (referencia de la versión Swift). Solo inferencia. MIT / Apache 2.0, ver LICENCIAS.md."""
import math
import mlx.core as mx
G = 64

class Pesos:
    def __init__(s, d): s.d = d
    def lin(s, k, x):
        w = s.d[k+'.weight']
        if k+'.scales' in s.d:
            sc = s.d[k+'.scales']; bits = w.shape[1]*32//(sc.shape[1]*G)
            y = mx.quantized_matmul(x, w, sc, s.d[k+'.biases'], transpose=True, group_size=G, bits=bits)
        else: y = x @ w.T
        b = s.d.get(k+'.bias'); return y if b is None else y + b
    def ln(s, k, x, eps=1e-5): return mx.fast.layer_norm(x, s.d.get(k+'.weight'), s.d.get(k+'.bias'), eps)

def atencion(p, k, x, c, H, norma):
    B, N, _ = x.shape; M = c.shape[1]
    q, kk, v = p.lin(k+'.to_q', x), p.lin(k+'.to_k', c), p.lin(k+'.to_v', c); D = q.shape[-1]//H
    if x is c:   # el modelo se entrenó con q, k y v intercaladas por cabeza
        t = mx.concatenate([q, kk, v], -1).reshape(B, N, H, 3*D); q, kk, v = t[..., :D], t[..., D:2*D], t[..., 2*D:]
    else:
        q = q.reshape(B, N, H, D); t = mx.concatenate([kk, v], -1).reshape(B, M, H, 2*D); kk, v = t[..., :D], t[..., D:]
    q, kk, v = [a.transpose(0, 2, 1, 3) for a in (q, kk, v)]
    if norma: q = mx.fast.rms_norm(q, p.d[k+'.norm_q.weight'], 1e-6); kk = mx.fast.rms_norm(kk, p.d[k+'.norm_k.weight'], 1e-6)
    o = mx.fast.scaled_dot_product_attention(q, kk, v, scale=D**-0.5).transpose(0, 2, 1, 3).reshape(B, N, H*D)
    return p.lin(k+'.to_out.0', o)

gelu = lambda x: x*0.5*(1+mx.erf(x/math.sqrt(2)))
def ff(p, k, x): return p.lin(k+'.net.2', gelu(p.lin(k+'.net.0.proj', x)))

def red(p, x, t, cond, capas=21, H=16):
    """x [B,N,64], t de 0 a 1000, cond [B,M,1024] -> velocidad."""
    f = mx.exp(-math.log(10000)*mx.arange(1024)/1024)*t; te = mx.concatenate([mx.sin(f), mx.cos(f)])[None].astype(x.dtype)
    te = p.lin('time_proj.linear_2', gelu(p.lin('time_proj.linear_1', te)))
    h = p.lin('proj_in', x); h = mx.concatenate([mx.broadcast_to(te[:, None], (h.shape[0], 1, h.shape[2])), h], 1); atras = []
    for i in range(capas):
        k = f'blocks.{i}'
        if i > capas//2: h = p.ln(k+'.skip_norm', p.lin(k+'.skip_linear', mx.concatenate([atras.pop(), h], -1)))
        n = p.ln(k+'.norm1', h); h = h + atencion(p, k+'.attn1', n, n, H, True)
        h = h + atencion(p, k+'.attn2', p.ln(k+'.norm2', h), cond, H, True)
        h = h + ff(p, k+'.ff', p.ln(k+'.norm3', h))
        if i < capas//2: atras.append(h)
        mx.eval(h)
    return p.lin('proj_out', p.ln('norm_out', h)[:, 1:])

def imagen(p, px):
    """px [1,224,224,3] normalizada -> [1,257,1024]."""
    h = mx.conv2d(px, p.d['parche.weight'], stride=14) + p.d['parche.bias']; h = h.reshape(1, -1, 1024)
    h = mx.concatenate([p.d['cls'], h], 1) + p.d['pos']
    for i in range(24):
        k = f'capa.{i}'; n = p.ln(k+'.norm1', h, 1e-6); q, kk, v = [p.lin(f'{k}.{c}', n).reshape(1, -1, 16, 64).transpose(0, 2, 1, 3) for c in 'qkv']
        o = mx.fast.scaled_dot_product_attention(q, kk, v, scale=1/8).transpose(0, 2, 1, 3).reshape(1, -1, 1024)
        h = h + p.lin(k+'.o', o)*p.d[k+'.e1']; h = h + p.lin(k+'.fc2', gelu(p.lin(k+'.fc1', p.ln(k+'.norm2', h, 1e-6))))*p.d[k+'.e2']; mx.eval(h)
    return p.ln('norma', h, 1e-6)

def forma(p, z, H=8):
    h = p.lin('post_quant', z)
    for i in range(16): k = f'blocks.{i}'; n = p.ln(k+'.norm1', h); h = h + atencion(p, k+'.attn1', n, n, H, False); h = h + ff(p, k+'.ff', p.ln(k+'.norm3', h)); mx.eval(h)
    k = 'blocks.16.attn2'; c = p.ln(k+'.norm_cross', h); D = 1024//H
    t = mx.concatenate([p.lin(k+'.to_k', c), p.lin(k+'.to_v', c)], -1).reshape(1, -1, H, 2*D).transpose(0, 2, 1, 3); return t[..., :D], t[..., D:]

def campo(p, kv, pts, H=8):
    """pts [N,3] -> valor (>0 dentro)."""
    f = 2.0**mx.arange(8); e = (pts[..., None]*f).reshape(-1, 24); e = mx.concatenate([pts, mx.sin(e), mx.cos(e)], -1)[None].astype(kv[0].dtype)
    h = p.lin('proj_query', e); k = 'blocks.16'
    q = p.lin(k+'.attn2.to_q', p.ln(k+'.norm2', h)).reshape(1, -1, H, 1024//H).transpose(0, 2, 1, 3)
    o = mx.fast.scaled_dot_product_attention(q, kv[0], kv[1], scale=(1024//H)**-0.5).transpose(0, 2, 1, 3).reshape(1, -1, 1024); h = h + p.lin(k+'.attn2.to_out.0', o)
    h = h + ff(p, k+'.ff', p.ln(k+'.norm3', h)); return -p.lin('proj_out', p.ln('norm_out', h))[0, :, 0]
