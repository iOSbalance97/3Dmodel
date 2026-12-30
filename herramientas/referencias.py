"""Valores del modelo original para comprobar la versión Swift."""
import sys, os, torch
sys.path[:0] = ['TripoSG', 'herramientas']; torch.set_grad_enabled(False)
from convertir import convertir
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
for b in (4, 8): convertir(f'pesos{b}', b)
d = snapshot_download('VAST-AI/TripoSG'); g = lambda s: torch.Generator().manual_seed(s)
from PIL import Image; import glob
from transformers import Dinov2Model, BitImageProcessor
from triposg.models.transformers import TripoSGDiTModel
from triposg.models.autoencoders import TripoSGVAEModel
im = Image.open(sorted(glob.glob('TripoSG/assets/example_data/*.png'))[0]).convert('RGB'); px = BitImageProcessor.from_pretrained(d+'/feature_extractor_dinov2')(im, return_tensors='pt').pixel_values
r = {'px': px.permute(0, 2, 3, 1).contiguous()}; m = Dinov2Model.from_pretrained(d+'/image_encoder_dinov2', torch_dtype=torch.float32); r['imagen'] = m(px).last_hidden_state; del m
r['x'] = torch.randn((1, 512, 64), generator=g(42)); m = TripoSGDiTModel.from_pretrained(d+'/transformer', torch_dtype=torch.float32).eval(); r['red'] = m(r['x'], torch.tensor([500.]), encoder_hidden_states=r['imagen'], return_dict=False)[0]; del m
m = TripoSGVAEModel.from_pretrained(d+'/vae', torch_dtype=torch.float32).eval(); p = (torch.rand(1, 4000, 3, generator=g(1))*2-1); r['pts'] = p[0]; r['forma'] = m.decode(r['x'], p).sample[0, :, 0]
os.makedirs('ref', exist_ok=True); save_file({k: v.clone().contiguous() for k, v in r.items()}, 'ref/ref.safetensors')
