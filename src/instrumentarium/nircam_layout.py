"""NIRCam module A, in millimeters in the telescope frame.

C. Burke (2017), Implementation of the James Webb Space Telescope Near-Infrared
Camera (NIRCam) in PhoSim, Tables 3, 4 and 7-10:
https://fenrir.as.arizona.edu/phosim/docs/phosim-nircam.pdf

Use one common path through the collimator. Take its first ZnSe face from
Table 7 and the shared coordinates at Table 10 precision. Keep the two
clear COM reference surfaces from Table 9 in both paths. Neither changes
the medium. The dichroic reflects short wavelengths at the same face that
admits long wavelengths. Detector roll does not change the surface normal.
Only the conic terms of the final camera surfaces are included.
"""

import numpy as np
from hwoutils.constants import nm2um
from physicaloptix.coatings import sellmeier

# Table 3, Zemax glass catalog. Each resonance is a (B, C in um^2) pair.
# fmt: off
_GLASS = {
    "BaF2": ((0.4792460446, 1.945485193e-3),
              (0.6798570853, 1.069046281e-2),
              (3.868534430, 2160.578579)),
    "LiF": ((-9.252453221e-3, 7.415406159e-3),
              (0.9419588365, 5.189131445e-3),
              (5.197440041, 797.7281530)),
    "ZnSe": ((4.490689574, 4.059550473e-2),
              (0.3672737223, 0.1546597938),
              (2.041649826, 1582.728449)),
    "silica": ((0.6961663000, 4.679148000e-3),
              (0.4079426000, 1.351206300e-2),
              (0.8974794000, 97.93400250)),
}
# fmt: on


def glass_indices(wavelength_nm):
    """Evaluate Burke's Tables 3 and 4 for the lenses and filter substrates.

    Args:
        wavelength_nm: One vacuum wavelength in nanometers.

    Returns:
        Real indices by material. The lens glasses are at 37 K, silicon
        at 30 K. Table 3 gives no temperature for fused silica.
    """
    w = wavelength_nm * nm2um
    indices = {"vacuum": 1.0}
    for name, pairs in _GLASS.items():
        indices[name] = float(sellmeier([wavelength_nm], *zip(*pairs, strict=True))[0])
    # Table 4, Schott equation (2).
    indices["Si"] = float(
        np.sqrt(
            11.45433421
            + 9.722579803e-9 * w**2
            + 0.9086905708 / w**2
            - 2.828149436e-4 / w**4
            + 8.322888739e-4 / w**6
            - 6.958764296e-4 / w**8
        )
    )
    return indices


_COL = (3.14158850968, 5.75589249333)
_DBS = (8.05395133621e-05, 6.19913753355)
_LW = (3.14097440425, 5.75603959334)
_LWF = (3.00342416494, 5.74974659872)
_SW = (7.63488254694e-05, 5.58795465925)
_SWF = (6.17484792051, 5.58294919421)

# Name, group, kind, vertex (mm), (phi, theta), radius (mm), conic, glass.
# A zero radius is a plane. Each tuple describes one face.
# fmt: off
_COMMON = (
    ("PM", "primary", "mirror", (0, 0, 0), (0, 0), 15879.722, -0.9966605, "vacuum"),
    ("SM", "secondary", "mirror", (0, 0, 7169.041556),
     (0, 0), 1778.91267, -1.65981, "vacuum"),
    ("TM", "tertiary", "mirror", (0, -0.186, -796.2719229),
     (0, 0), 3016.227, -0.6595364, "vacuum"),
    ("FSM", "steering", "mirror", (0, -2.356548, 1047.8479), (0, 0), 0, 0, "vacuum"),
    ("POM", "pick-off", "mirror", (-54.763138, -306.8260525, -1889.002471),
     (0.16477716547, 5.98158192792), 1555, 0, "vacuum"),
    ("COM1", "clear", "reference", (-60.44363216, -278.5587445, -1836.947849),
     (0.232653289929, 5.81099613362), 1106.5, 0, "vacuum"),
    ("COM2", "clear", "reference", (-60.60510071, -277.7323020, -1835.447814),
     (0.250289891876, 5.84387276753), 0, 0, "vacuum"),
    ("FFF", "first fold", "mirror", (-112.4997852, -68.06801797, -1445.119442),
     (1.84950606131, 6.21522201243), 475281.9972, 0, "vacuum"),
    ("col11", "collimator", "lens", (-112.4997609, -15.39201909, -1535.583489),
     _COL, 122.90109, 0, "ZnSe"),
    ("col12", "collimator", "lens", (-112.4997342, -8.951113973, -1546.644896),
     _COL, 136.60418, 0, "vacuum"),
    ("col21", "collimator", "lens", (-112.4997300, -7.944722549, -1548.373241),
     _COL, -184.24841, 0, "BaF2"),
    ("col22", "collimator", "lens", (-112.4996935, 0.8612024152, -1563.496260),
     _COL, 0, 0, "vacuum"),
    ("col31", "collimator", "lens", (-112.4996852, 2.873985264, -1566.952950),
     _COL, 0, 0, "LiF"),
    ("col32", "collimator", "lens", (-112.4996620, 8.459457670, -1576.545264),
     _COL, -1096.18202, 0, "vacuum"),
)
_SPLIT = (-112.4993949, 72.91882841, -1687.245759)
_LONG = (
    ("DBS1", "dichroic", "splitter", _SPLIT, _DBS, 0, 0, "Si"),
    ("DBS2", "dichroic", "splitter", (-112.4992935, 71.65959557, -1702.192810),
     _DBS, 0, 0, "vacuum"),
    ("LWP1", "stop", "pupil", (-112.4999297, 123.7925201, -1787.555472),
     _LW, 0, 0, "vacuum"),
    ("LWP2", "stop", "pupil", (-112.4983746, 126.3078625, -1791.876704),
     _LW, 0, 0, "vacuum"),
    ("LWF1", "filter", "filter", (-112.4941727, 133.1043178, -1803.552674),
     _LWF, 0, 0, "Si"),
    ("LWF2", "filter", "filter", (-112.1439979, 135.6225741, -1807.857992),
     _LWF, 0, 0, "vacuum"),
    ("LW11", "camera", "lens", (-112.2190553, 157.1706992, -1844.908291),
     _LW, 42.2748, 0, "LiF"),
    ("LW12", "camera", "lens", (-112.2167226, 160.9437129, -1851.390139),
     _LW, 57.0259, 0, "vacuum"),
    ("LW21", "camera", "lens", (-112.2149908, 163.7449286, -1856.202488),
     _LW, 454.62902, 0, "BaF2"),
    ("LW22", "camera", "lens", (-112.2095012, 172.6240874, -1871.456438),
     _LW, 59.90059, 0, "vacuum"),
    ("LW31", "camera", "lens", (-112.2082572, 174.6363614, -1874.913424),
     _LW, 57.0856, 0, "ZnSe"),
    ("LW32", "camera", "lens", (-112.2052091, 179.5664326, -1883.383040),
     _LW, 66.3934, -0.017627939, "vacuum"),
    ("LWFPM", "last fold", "mirror", (-112.1332923, 295.8898027, -2083.220768),
     (2.03660358779, 5.36957399386), 0, 0, "vacuum"),
    ("LWFPA", "detector", "detector", (-198.1410122, 295.9836497, -2083.298528),
     (1.55435694024, 4.7151199699), 0, 0, "vacuum"),
)
_SHORT = (
    ("DBS", "dichroic", "mirror", _SPLIT, _DBS, 0, 0, "vacuum"),
    ("SWP1", "stop", "pupil", (-112.5008108, 140.8320901, -1605.857587),
     _SW, 0, 0, "vacuum"),
    ("SWP2", "stop", "pupil", (-112.5010553, 144.0349029, -1602.018058),
     _SW, 0, 0, "vacuum"),
    ("SWF1", "filter", "filter", (-112.501716, 152.6889032, -1591.643648),
     _SWF, 0, 0, "silica"),
    ("SWF2", "filter", "filter", (-112.1533363, 155.8920048, -1587.820198),
     _SWF, 0, 0, "vacuum"),
    ("SW11", "camera", "lens", (-112.3993282, 192.0069524, -1544.533083),
     _SW, -64.89168, 0, "LiF"),
    ("SW12", "camera", "lens", (-112.3997195, 197.1314529, -1538.389835),
     _SW, -92.92725, 0, "vacuum"),
    ("SW21", "camera", "lens", (-112.4019717, 226.6306891, -1503.02617),
     _SW, -309.96435, 0, "BaF2"),
    ("SW22", "camera", "lens", (-112.4029449, 239.3778843, -1487.744841),
     _SW, -81.07964, 0, "vacuum"),
    ("SW31", "camera", "lens", (-112.4032403, 243.2460507, -1483.107686),
     _SW, -68.8794, 0, "ZnSe"),
    ("SW32", "camera", "lens", (-112.4038271, 250.9328016, -1473.892814),
     _SW, -80.5481, 4.236517e-3, "vacuum"),
    ("SFF", "second fold", "mirror", (-112.4088339, 316.5102378, -1395.278628),
     (7.79148113408e-05, 6.06986291776), 0, 0, "vacuum"),
    ("SWFPM", "last fold", "mirror", (-112.417206, 437.3926173, -1834.473555),
     (1.83028704458, 5.46249559392), 0, 0, "vacuum"),
    ("SWFPA", "detector", "detector", (-237.3791782, 437.4607357, -1834.434876),
     (1.53840832903, 4.710597624), 0, 0, "vacuum"),
)
# fmt: on


def nircam_layout(arm="long", *, wavelength_nm=None):
    """Return one row per surface in the order met by light in module A.

    Args:
        arm: "long" (transmitted) or "short" (reflected).
        wavelength_nm: Vacuum wavelength, default 4400 or 2000 nm respectively.

    Returns:
        List of dictionaries. Vertex positions and radii are in mm. The
        center lies one signed radius along the unit axis. The index is for
        the medium after transmission, or None for reflection. Stage names
        refer to the optional stages of ``nircam_optics``. The COM pair
        marks the focal_mask region. Its position is found from ray crossings.
        Filter throughput and the detector live outside the wavefront path.
    """
    if arm not in ("long", "short"):
        raise ValueError("arm must be 'long' or 'short'")
    if wavelength_nm is None:
        wavelength_nm = 4400 if arm == "long" else 2000
    indices = glass_indices(wavelength_nm)
    rows = []
    for name, group, kind, vertex, angles, radius, conic, glass in _COMMON + (
        _LONG if arm == "long" else _SHORT
    ):
        phi, theta = angles
        axis = (
            np.sin(phi) * np.sin(theta),
            -np.cos(phi) * np.sin(theta),
            np.cos(theta),
        )
        stage = "si_opd"
        if name in ("PM", "SM", "TM", "FSM"):
            stage = "ote_opd"
        elif kind == "pupil":
            stage = "lyot_stop"
        elif kind == "reference":
            stage = "focal_mask"
        elif kind in ("filter", "detector"):
            stage = None
        label = group
        if kind == "mirror":
            label += " mirror"
        elif kind == "lens":
            label += f" lens {name[-2]}"
        if kind not in ("mirror", "detector"):
            label += " front" if name.endswith("1") else " back"
        rows.append(
            dict(
                name=name,
                label=label,
                group=group,
                kind=kind,
                vertex_mm=vertex,
                axis=axis,
                radius_mm=radius,
                conic=conic,
                glass=glass,
                light="both" if len(rows) < len(_COMMON) else arm,
                stage=stage,
                index_after=None if kind == "mirror" else indices[glass],
            )
        )
    rows[0]["outer_radius_mm"] = 3302.6  # Table 7, entrance pupil
    return rows
