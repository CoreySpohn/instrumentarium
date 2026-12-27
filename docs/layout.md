---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Follow light through NIRCam A

Four telescope mirrors send light to the pick-off mirror. The telescope
forms an image about 51 mm farther on. A fold mirror and three lenses
then send the light to the dichroic, which lets long wavelengths through
and reflects short ones. Each arm has a pupil wheel, a filter, three
camera lenses and a final fold toward the detector.

Install `instrumentarium[viz]` for the figures. The table follows
[Burke (2017), Tables 3, 4 and 7 through 10](https://fenrir.as.arizona.edu/phosim/docs/phosim-nircam.pdf).
The two stars lie at the sky positions of MASK335R and MASK430R.

```{code-cell} python
import eyepiece as ep
import hwostyle
import matplotlib.pyplot as plt
from instrumentarium import viz
from instrumentarium.layout import MASKS
from instrumentarium.nircam_layout import nircam_layout

hwostyle.use("light")
styles = ep.style.SourceStyles(MASKS)
long = nircam_layout("long")
viz.plot_side(long, styles=styles, title="Long arm at 4.4 microns")
plt.show()
```

The side view keeps the projected distances to scale. The heights of
the optical symbols are schematic. Unfold the mirrors to see the two
stars separate at the masks and overlap at the pupil stop. Each gray
line marks one face. The black line marks where the rays come together.

```{code-cell} python
viz.plot_unfolded(long, styles=styles)
plt.show()
```

Read each row from left to right. Each patch has its own scale. Width
is the diameter of a circle with the same area as the first beam's fitted
ellipse. The shared fraction estimates how much of that ellipse the
second beam covers. The stage names show where `nircam_optics` combines
many surfaces into one wavefront map. Blank spaces mark the filter
response and detector, handled separately.

```{code-cell} python
viz.plot_footprints(long, styles=styles)
plt.show()
```

Look up a surface by name. The gap follows the mean central ray from
the previous face. COM1 and COM2 are clear references near the masks.

```{code-cell} python
for row in viz.component_rows(long):
    print(f"{row['name']:6} {row['label']:26} {row['gap_mm']:8.2f} mm")
```

The short arm adds a second fold after the camera lenses.

```{code-cell} python
short = nircam_layout("short")
viz.plot_side(short, styles=styles, title="Short arm at 2 microns")
plt.show()
```

The published list omits the prism on the coronagraph stop that shifts
the images on the detector. We draw the masks at the ray crossings.
These rays ignore clipping, diffraction and the higher powers of radius
on the last lens. At the short-arm detector the two bundles span about
0.60 and 0.57 mm. Use the drawings to locate surfaces and compare beams.
Image sharpness needs a more complete model.
