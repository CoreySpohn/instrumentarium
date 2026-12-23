"""Write the STPSF references of ``test_nircam_stpsf.py``.

This is the only file here that calls STPSF. It needs stpsf 2.2.0 (with poppy
1.1.2, pysiaf 0.25.0 and synphot 1.7.0) and the public STPSF data bundle 2.2.0 in
``STPSF_PATH``, and about 16 GB of memory::

    STPSF_PATH=/path/to/stpsf-data python make_stpsf_references.py --out DIR

It writes one ``<case>.fits`` per case, with the ``OVERSAMP`` and ``DET_SAMP``
images, and ``manifest.json`` with their hashes, the settings and the nodes of
the F335M band. Point ``INSTRUMENTARIUM_NIRCAM_REFERENCE`` at DIR.

The settings are those of the exported prescription bundle that the test reads:
MASK335R and CIRCLYOT at NRCA5_FULL_MASK335R, F335M, no jitter, no distortion,
no field dependence of the telescope, and the telescope's example map of
2022-07-30.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

STPSF_VERSION = "2.2.0"
APERTURE = "NRCA5_FULL_MASK335R"
OTE_OPD_FILE = "JWST_OTE_OPD_cycle1_example_2022-07-30.fits"
WAVELENGTH_NM = 3350.0
OVERSAMPLE = 4
FOV_PIXELS = 81
BAND_NODES = 9

# stage: (masked, telescope's path, instrument's path)
STAGES = {
    "a-pupil": (False, False, False),
    "b-pupil-ote": (False, True, False),
    "c-mask335r": (True, False, False),
    "c-mask335r-ote": (True, True, False),
    "c-mask335r-si": (True, False, True),
    "c-mask335r-ote-si": (True, True, True),
}
CENTER, FAR, DX, DY = (0.0, 0.0), (1.0, 0.5), (0.01, 0.0), (0.0, 0.01)
MONO_CASES = (
    [("a-pupil", p) for p in (CENTER, FAR, DX, DY)]
    + [("b-pupil-ote", CENTER)]
    + [("c-mask335r", p) for p in (CENTER, FAR, DX, DY)]
    + [(s, CENTER) for s in ("c-mask335r-ote", "c-mask335r-si", "c-mask335r-ote-si")]
)
BAND_CASES = [("a-pupil", CENTER), ("c-mask335r", CENTER), ("c-mask335r", FAR)]


def case_id(stage, source):
    """Name of a case, as the test spells it."""
    return f"{stage}_x{source[0]:+.3f}_y{source[1]:+.3f}"


def array_sha256(array):
    """Hash of the type, shape and bytes of an array."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    for part in (str(array.dtype), str(array.shape)):
        digest.update(part.encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def instrument(stpsf, stage, source):
    """An STPSF NIRCam in the state of one case."""
    masked, ote, si = STAGES[stage]
    nircam = stpsf.NIRCam()
    nircam.filter = "F335M"
    nircam.image_mask = "MASK335R" if masked else None
    nircam.pupil_mask = "CIRCLYOT" if masked else None
    nircam.aperturename = APERTURE
    nircam.pupilopd = OTE_OPD_FILE if ote else None
    nircam.include_ote_field_dependence = False
    nircam.include_si_wfe = si
    nircam.options["jitter"] = None
    nircam.options["source_offset_x"] = float(source[0])
    nircam.options["source_offset_y"] = float(source[1])
    if nircam.aperturename != APERTURE or nircam.detector != "NRCA5":
        raise RuntimeError(f"unexpected aperture {nircam.aperturename}")
    return nircam


def write(out, name, psf, wavelengths_nm, weights):
    """Write one case and return its record."""
    path = out / f"{name}.fits"
    psf.writeto(path, overwrite=True)
    over = np.asarray(psf["OVERSAMP"].data, dtype=np.float64)
    det = np.asarray(psf["DET_SAMP"].data, dtype=np.float64)
    print(name, over.sum(), det.max(), flush=True)
    return {
        "path": path.name,
        "array_sha256": f"{array_sha256(over)}:{array_sha256(det)}",
        "oversamp_sum": float(over.sum()),
        "det_samp_peak": float(det.max()),
        "wavelengths_nm": [float(w) for w in wavelengths_nm],
        "weights": [float(w) for w in weights],
    }


def main():
    """Compute every case and write the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    data = Path(os.environ["STPSF_PATH"])
    if (data / "version.txt").read_text().strip() != STPSF_VERSION:
        raise RuntimeError(f"the STPSF data is not version {STPSF_VERSION}")

    import poppy
    import stpsf

    if stpsf.__version__ != STPSF_VERSION:
        raise RuntimeError(f"stpsf {stpsf.__version__}, not {STPSF_VERSION}")
    common = {
        "oversample": OVERSAMPLE,
        "fov_pixels": FOV_PIXELS,
        "add_distortion": False,
        "normalize": "first",
    }
    cases = {}
    for stage, source in MONO_CASES:
        name = case_id(stage, source)
        psf = instrument(stpsf, stage, source).calc_psf(
            monochromatic=WAVELENGTH_NM * 1e-9, **common
        )
        cases[name] = write(out, name, psf, [WAVELENGTH_NM], [1.0])
    # STPSF's own nodes and weights for its default source, a 5700 K blackbody.
    nodes, weights = instrument(stpsf, "c-mask335r", CENTER)._get_weights(
        source=None, nlambda=BAND_NODES
    )
    for stage, source in BAND_CASES:
        name = f"{case_id(stage, source)}_f335m_n{BAND_NODES}"
        psf = instrument(stpsf, stage, source).calc_psf(
            source={"wavelengths": np.asarray(nodes), "weights": np.asarray(weights)},
            nlambda=len(nodes),
            **common,
        )
        cases[name] = write(out, name, psf, np.asarray(nodes) * 1e9, weights)
    manifest = {
        "stpsf": stpsf.__version__,
        "poppy": poppy.__version__,
        "data": STPSF_VERSION,
        "pixelscale_arcsec": float(
            instrument(stpsf, "a-pupil", CENTER).pixelscale
        ),
        "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("references written", len(cases), flush=True)


if __name__ == "__main__":
    main()
