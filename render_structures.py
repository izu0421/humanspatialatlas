"""Ray-traced cartoon renders of the worked example pair, for Figure 3.

Both models are superposed on the TRAV12-3 chain and drawn from one stored view, so
the two panels differ only in what the alignment changed. Run in the `alphaairr`
environment, which carries PyMOL:

    micromamba run -n alphaairr python render_structures.py
"""
from pathlib import Path

from pymol import cmd

SM = Path('/data/yzy21/yy/space_agent/structural_modelling')
OUT = Path('/data/yzy21/yy/space_agent/manuscript/renders')
PAIR = 'A0A0B4J271_P22492'
BLUE, RED = [0.129, 0.400, 0.675], [0.698, 0.094, 0.169]

cmd.reinitialize()
cmd.load(str(SM / f'results/armB_out/{PAIR}/{PAIR}_model.cif'), 'armB')
cmd.load(str(SM / f'results/armA_out/{PAIR}/{PAIR}_model.cif'), 'armA')

# superpose arm A on arm B using the receptor chain only, so the partner's
# placement is what differs between the two pictures
cmd.super('armA and chain A and name CA', 'armB and chain A and name CA')

cmd.set_color('hsa_blue', BLUE)
cmd.set_color('hsa_red', RED)
cmd.hide('everything')
cmd.show('cartoon')
cmd.color('hsa_blue', 'chain A')
cmd.color('hsa_red', 'chain B')

cmd.bg_color('white')
cmd.set('ray_opaque_background', 0)
cmd.set('cartoon_fancy_helices', 1)
cmd.set('cartoon_transparency', 0)
cmd.set('ray_trace_mode', 1)          # black outline, the standard publication look
cmd.set('ray_trace_gain', 0.05)
cmd.set('antialias', 2)
cmd.set('ambient', 0.45)
cmd.set('specular', 0.15)
cmd.set('ray_shadows', 0)
cmd.set('orthoscopic', 1)

# AlphaFold3 writes per-atom pLDDT into the B-factor column. Residues below 50 are
# disordered tails with no defined position; drawn in full they fill the frame and
# reduce the folded interface to a speck, so they are hidden and the legend says so.
cmd.hide('cartoon', 'b < 50')
cmd.set('cartoon_loop_radius', 0.32)
cmd.set('cartoon_oval_length', 1.25)

core = '(armB or armA) and b > 50 and name CA'
cmd.orient(f'armB and b > 50')
cmd.zoom(core, buffer=3)
view = cmd.get_view()

for name in ('armB', 'armA'):
    cmd.disable('all')
    cmd.enable(name)
    cmd.set_view(view)
    cmd.png(str(OUT / f'{PAIR}_{name}.png'), width=2400, height=1800, dpi=400, ray=1)

# Crop both renders to ONE shared bounding box. Cropping each to its own content would
# rescale the two panels differently and undo the superposition they were drawn in.
from PIL import Image

images = {n: Image.open(OUT / f'{PAIR}_{n}.png').convert('RGBA') for n in ('armB', 'armA')}
boxes = [im.getchannel('A').getbbox() for im in images.values()]
pad = 30
box = (max(min(b[0] for b in boxes) - pad, 0), max(min(b[1] for b in boxes) - pad, 0),
       max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad)
for n, im in images.items():
    im.crop(box).save(OUT / f'{PAIR}_{n}.png')
    print('wrote', OUT / f'{PAIR}_{n}.png', im.crop(box).size)
