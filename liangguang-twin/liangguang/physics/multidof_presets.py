"""Ideal, editable multi-degree-of-freedom landmark optical circuits."""

from functools import partial

import numpy as np

from liangguang.core.types import BenchState, ComponentSpec


def optic(kind, x, y=4, id=None, z=0, **p):
    return ComponentSpec(
        id=id or f"{kind}-{x}-{y}-{z}", type=kind, x=x, y=y, z=z, params=p
    )


def source(x=0, y=4, **p):
    c = optic("PPKTP", x, y, id="s", **p)
    c.hidden_params["werner_visibility"] = 1.0
    return c


def pbs(x, y, id=None, orientation="/"):
    return optic(
        "PBS", x, y, id, orientation=orientation, t_h=1.0, t_v=0.0, transmission=1.0
    )


def hologram(x, y, labels, weights):
    return optic(
        "SLM",
        x,
        y,
        mode="superposition",
        superposition_weights={
            str(k): [float(w.real), float(w.imag)] for k, w in zip(labels, weights)
        },
        diffraction_efficiency=1,
        transmission=1,
    )


def franson(a=0, b=0, gate=None):
    cs = [
        source(
            3,
            3,
            spdc_mode="entangled",
            entangled_state="separable",
            time_bin_state="franson_pair",
        )
    ]
    for i, theta in enumerate((a, b)):

        def put(kind, n, **p):
            return optic(kind, 3 + (1 - i) * n, 3 + i * n, **p)

        if i:
            cs.append(put("HWP", 1, angle_deg=45, transmission=1))
        cs.extend(
            [
                put("EOM", 2, mode="time_pol", angle_deg=22.5, transmission=1),
                put(
                    "DELAY_LINE", 3, pol_selective="V", phase_deg=theta, transmission=1
                ),
                put("HWP", 4, angle_deg=22.5, transmission=1),
                pbs(3 + (1 - i) * 5, 3 + i * 5),
                put("APD", 6, id=f"{i}+", time_gate_bin=gate),
                optic(
                    "APD",
                    8 if i == 0 else 2,
                    2 if i == 0 else 8,
                    id=f"{i}-",
                    time_gate_bin=gate,
                ),
            ]
        )
    return cs


def qfp_bench(paired=False, depth=0.8288, full_step=True):
    cs = [
        source(
            4,
            4,
            spdc_mode="entangled" if paired else "heralded",
            freq_bin_state="bell_psi_plus" if paired else "single",
        )
    ]
    phases = {str(k): 180 for k in (range(1, 11) if full_step else [1])}
    for arm in range(1 + paired):

        def put(kind, n, **p):
            return optic(kind, 4 + n * (1 - arm), 4 + n * arm, **p)

        eom = dict(
            mode="rf_freq", rf_mod_depth_rad=depth, freq_cutoff=10, transmission=1
        )
        cs.extend(
            [
                put("EOM", 1, rf_phase_deg=90, **eom),
                put("PULSE_SHAPER", 2, spectral_phases_deg=phases, transmission=1),
                put("EOM", 3, rf_phase_deg=-90, **eom),
                put("WDM", 4, pass_bin=0, transmission=1),
                put("APD", 5, id=f"{arm}zero"),
                optic(
                    "APD", 8 if arm == 0 else 3, 3 if arm == 0 else 8, id=f"{arm}rest"
                ),
            ]
        )
    return cs


def hyper_bsm(bell="phi_plus"):
    cs = [
        source(
            16,
            12,
            spdc_mode="entangled",
            entangled_state=bell,
            idler_dir="W",
            time_bin_state="early_late_plus",
        )
    ]
    for sign, arm in [(1, "a"), (-1, "b")]:
        # Two local spin/time Bell analysers. The first PBS reads spin/time
        # parity. A time-controlled flip and delay erase the early/late label.
        orient = "/" if sign == 1 else chr(92)

        def put(kind, n, y, id=None, **p):
            return optic(kind, 16 + sign * n, y, id=id, **p)

        switch = dict(mode="time_pol", bin_angles_deg={"1": 45}, transmission=1)
        cs.extend(
            [put("EOM", 1, 12, **switch), pbs(16 + sign * 2, 12, orientation=orient)]
        )
        for path in range(2):

            def station(kind, step, id=None, **p):
                return put(kind, 2 + (1 - path) * step, 12 - path * step, id, **p)

            cs.extend(
                [
                    station("EOM", 1, **switch),
                    station(
                        "DELAY_LINE",
                        2,
                        pol_selective="V" if path else "H",
                        transmission=1,
                    ),
                    station("HWP", 3, angle_deg=22.5, transmission=1),
                ]
            )
            x, y = 16 + sign * (2 + (1 - path) * 4), 12 - path * 4
            cs.extend(
                [
                    pbs(x, y, orientation=orient),
                    station("APD", 5, arm + str(path) + "t"),
                    optic(
                        "APD", x + sign * path, y - (1 - path), arm + str(path) + "r"
                    ),
                ]
            )
    return cs


def spatial_walk(steps=2):
    cs = [source(y=0)]
    col = 1
    for stage in range(steps):
        for axis in ("H", "V"):
            for y in range(stage + 1 + (axis == "V")):
                cs.extend(
                    [
                        optic(
                            "HWP", col, y, angle_deg=22.5, span_z=True, transmission=1
                        ),
                        optic(
                            "BD",
                            col + 1,
                            y,
                            walkoff_axis=axis,
                            span_z=True,
                            transmission=1,
                        ),
                    ]
                )
            col += 2
    # Read out planes at staggered longitudinal positions (individual mounts).
    cs.extend(
        optic("APD", col + z, y, z=z) for y, z in np.ndindex(steps + 1, steps + 1)
    )
    return cs


def parity_sorter(ell=0):
    return [
        source(y=6, initial_l=ell),
        optic("QPLATE", 1, 6, q=0.5, delta_deg=180, transmission=1),
        optic("BS", 2, 6, transmission_loss=0),
        optic("DOVE", 4, 6, angle_deg=0, transmission=1),
        optic("MIRROR", 6, 6, reflectivity=1),
        optic("DOVE", 2, 4, angle_deg=90, transmission=1),
        optic("MIRROR", 2, 2, reflectivity=1),
        optic("BS", 6, 2, transmission_loss=0),
        optic("APD", 7, 2, id="even"),
        optic("APD", 6, 1, id="odd"),
    ]


def cglmp(a=0, b=0, k=0, m=0):
    j = np.arange(3)
    left = np.exp(2j * np.pi * j * (k + a / 2) / 3) / np.sqrt(3)
    right = np.exp(2j * np.pi * j * (-m + (1 - 2 * b) / 4) / 3) / np.sqrt(3)
    return [
        source(4, 4, spdc_mode="entangled", oam_entangled_d=3),
        hologram(5, 4, [-1, 0, 1], left),
        optic("SMF", 6, 4, transmission=1),
        optic("APD", 7, 4),
        hologram(4, 5, [1, 0, -1], right),
        optic("SMF", 4, 6, transmission=1),
        optic("APD", 4, 7),
    ]


def time_walk():
    return [
        source(),
        optic("EOM", 1, mode="time_pol", angle_deg=22.5, transmission=1),
        optic("DELAY_LINE", 2, pol_selective="V", loop_steps=6, transmission=1),
        optic("APD", 3),
    ]


def epr_bench():
    return [
        optic("SQUEEZER", 2, 2, squeeze_mode="two_mode", squeezing_db=6),
        optic(
            "HOMODYNE", 4, 2, id="alice", quantum_efficiency=1, electronic_noise_db=-120
        ),
        optic(
            "HOMODYNE", 2, 4, id="bob", quantum_efficiency=1, electronic_noise_db=-120
        ),
    ]


def landmark(circuit, title):
    cs = circuit()
    ids = [c.id for c in cs]
    protocol = dict(
        schema_version=1,
        modules=[
            dict(id="preparation", label="态制备", members=ids[:1], order=0),
            dict(id="analysis", label=title, members=ids[1:], order=1),
        ],
        hardware_roles={key: "fixed" for key in ids},
        settings=[dict(id="reference", label=title, overrides={})],
    )

    def setting(key, label, devices):
        return dict(id=key, label=label, overrides={}, device_params=devices)

    if circuit is franson:
        delays = [c.id for c in cs if c.type.value == "DELAY_LINE"]
        for a, b in ((0, -45), (0, 45), (90, -45), (90, 45)):
            devices = {d: dict(phase_deg=theta) for d, theta in zip(delays, (a, b))}
            devices.update(
                {c.id: dict(time_gate_bin=1) for c in cs if c.type.value == "APD"}
            )
            protocol["settings"].append(
                setting(f"chsh_{a}_{b}", f"双端中央时隙 · {a}° / {b}°", devices)
            )
    elif circuit is cglmp:
        protocol["settings"] = []
        for a, b, k, m in np.ndindex(2, 2, 3, 3):
            devices = {
                c.id: dict(superposition_weights=c.params["superposition_weights"])
                for c in cglmp(a, b, k, m)
                if c.type.value == "SLM"
            }
            protocol["settings"].append(
                setting(f"a{a}_b{b}_k{k}_m{m}", f"A{a} B{b} · {k},{m}", devices)
            )
    elif circuit is hyper_bsm:
        protocol["settings"] = [
            setting(state, state, {"s": dict(entangled_state=state)})
            for state in ("phi_plus", "phi_minus", "psi_plus", "psi_minus")
        ]
    elif circuit is epr_bench:
        protocol["settings"] = [
            setting(
                f"lo_{phase}",
                f"本振 {phase}°",
                {k: dict(lo_phase_deg=phase) for k in ("alice", "bob")},
            )
            for phase in (0, 45, 90, 135)
        ]
    return BenchState(
        width=max(16, max(c.x for c in cs) + 2),
        height=max(9, max(c.y for c in cs) + 2),
        components=cs,
        graph_metadata=dict(protocol=protocol),
    )


MULTIDOF_PRESETS = {}
for key, title, en, builder in (
    (
        "3d_2d_walk",
        "三维光路中的二维量子行走",
        "Two-dimensional spatial quantum walk",
        spatial_walk,
    ),
    (
        "oam_parity_sorter",
        "自旋轨道转换与道威棱镜奇偶分选",
        "Spin-orbit parity sorter",
        parity_sorter,
    ),
    (
        "oam_entanglement_cglmp",
        "三维轨道角动量纠缠与 CGLMP 投影",
        "Qutrit OAM CGLMP analyzers",
        cglmp,
    ),
    (
        "franson_time_bin",
        "Franson 时间箱纠缠干涉",
        "Franson time-bin interferometer",
        franson,
    ),
    (
        "time_multiplexed_walk",
        "六步时间复用量子行走",
        "Time-multiplexed quantum walk",
        time_walk,
    ),
    ("qfp_freq_hadamard", "频率箱 Hadamard 门", "Frequency-bin Hadamard", qfp_bench),
    (
        "hyperentangled_bsm",
        "偏振与时间箱超纠缠 Bell 态分析",
        "Hyperentangled Bell analyzer",
        hyper_bsm,
    ),
    (
        "cv_epr_squeezed",
        "双模压缩 EPR 与零拍测量",
        "Gaussian EPR homodyne tomography",
        epr_bench,
    ),
):
    key = "dof_" + key
    MULTIDOF_PRESETS[key] = dict(
        id=key,
        name=title,
        name_en=en,
        description=title,
        builder=partial(landmark, builder, title),
    )
