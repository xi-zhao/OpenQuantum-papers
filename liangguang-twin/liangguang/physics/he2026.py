"""He, Zhang & Chen, arXiv:2612.00049v1, Fig. 3 and Eqs. 25–30.

The stock source implements the proposed BBO source's Schmidt amplitudes.
All Bob crystals walk V towards increasing row. This changes the reference
rail after BD3 and gives interfering paths equal numbers of o/e traversals.
"""

import math

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T


def _angle(c, s):
    return math.degrees(math.atan2(s, c)) / 2 % 180


def _analyzer(j):
    phi = 4 * math.pi * j / 5
    c, s = math.cos(phi), math.sin(phi)
    z = math.sqrt(math.cos(math.pi / 5))
    return c, s, 1 / math.hypot(1, z), z / math.hypot(1, z)


def build_he2026(ideal=False):
    comps, modules, roles = [], [], {}
    titles = [
        "State Preparation",
        "B_j measurement",
        "State restoration",
        "B_{j+1} measurement",
        "A_i measurement",
    ]
    for order, title in enumerate(titles):
        modules.append(dict(id=f"m{order}", label=title, order=order, members=[]))

    def add(module, name, kind, x, y, **params):
        comps.append(ComponentSpec(id=name, type=kind, label=name, x=x, y=y, params=params))
        modules[module]["members"].append(name)

    def wave(module, number, x, y, angle=0, adjustable=False):
        name = f"WB{number}" if isinstance(number, int) else number
        roles[name] = "adjustable" if adjustable else "fixed"
        add(module, name, T.HWP, x, y, angle_deg=angle, transmission=1 if ideal else 0.992)

    def bd(module, number, x, rails, pol="V"):
        for i, y in enumerate(rails):
            name = f"BD{number}"
            add(
                module,
                name if i == 0 else f"{name}_r{i}",
                T.BD,
                x,
                y,
                physical_id=name,
                displaced_pol=pol,
                displacement_dir=1,
                transmission=1 if ideal else 0.985,
            )

    def mirror(module, name, x, y):
        add(module, name, T.MIRROR, x, y, orientation="\\", reflectivity=1 if ideal else 0.995)

    def detector(module, name, x, y):
        add(module, name, T.APD, x, y, arm="idler" if name.startswith("DA") else "signal")

    add(
        0,
        "PPKTP",
        T.PPKTP,
        0,
        1,
        spdc_mode="entangled",
        emit_dir="E",
        idler_dir="S",
        initial_coherence=1 if ideal else 0.74,
        entangled_state="phi_minus",
        nonmax_angle_deg=math.degrees(math.atan2(0.3303, 0.9439)),
    )
    if ideal:
        comps[0].hidden_params["werner_visibility"] = 1
    add(0, "FB", T.IF, 1, 1, fwhm_nm=3, peak_transmission=1 if ideal else 0.96)
    add(4, "FA", T.IF, 2, 16, fwhm_nm=3, peak_transmission=1 if ideal else 0.96)
    mirror(4, "MA", 0, 16)
    wave(4, "WA1", 4, 16, _angle(0.4885, 0.8726), True)
    wave(4, "WA2", 11, 16, adjustable=True)
    bd(4, 1, 13, [16], "H")
    detector(4, "DA1", 15, 16)
    detector(4, "DA2", 15, 17)
    wave(0, 1, 2, 1, _angle(-0.2467, -0.9691), True)
    bd(0, 2, 4, [1])
    wave(0, 2, 6, 1, 45)
    wave(0, 3, 6, 2, 0, True)
    bd(0, 3, 8, [1, 2])
    wave(0, 4, 10, 2, _angle(-0.1450, -0.1996), True)
    wave(0, 5, 10, 3, 135)

    def measure(module, first_wave, first_bd, x, y, final=False):
        wave(module, first_wave, x, y, adjustable=True)
        wave(module, first_wave + 1, x, y + 1)
        bd(module, first_bd, x + 2, [y, y + 1, y + 2] if final else [y, y + 1])
        wave(module, first_wave + 2, x + 4, y)
        wave(module, first_wave + 3, x + 4, y + 1, adjustable=True)
        # The wide exit crystal also spans the third geometrical incidence,
        # dark after the fixed 0° plate. Its o/e exits have distinct owners.
        bd(module, first_bd + 1, x + 6, [y, y + 1, y + 2])

    measure(1, 6, 4, 12, 2)
    mirror(2, "MB1", 20, 4)
    mirror(2, "MB2", 20, 10)
    wave(2, 10, 22, 2, 135)
    wave(2, 11, 22, 3, adjustable=True)
    bd(2, 6, 24, [2, 3])
    wave(2, 12, 26, 3, adjustable=True)
    wave(2, 13, 26, 4, 45)
    wave(2, 18, 22, 10, adjustable=True)
    bd(2, 9, 24, [10])
    wave(2, 19, 26, 10, adjustable=True)
    wave(2, 20, 26, 11, 45)
    for first_wave, first_bd, y, first_detector in [(14, 7, 3, 1), (21, 10, 10, 4)]:
        measure(3, first_wave, first_bd, 28, y, final=y == 3)
        for k in range(3):
            detector(3, f"DB{first_detector + k}", 36, y + k)

    settings = []
    for i, alpha in enumerate((-4.4317, 2.5637), 1):
        for j in range(1, 6):
            c, s, r, z = _analyzer(j)
            cn, sn, rn, zn = _analyzer(j % 5 + 1)
            angles = {
                "WA2": _angle(math.sin(alpha), math.cos(alpha)),
                "WB6": _angle(-s, c),
                "WB9": _angle(-r, z),
                "WB11": _angle(z, -r),
                "WB12": _angle(c, s),
                "WB18": _angle(-z, r),
                "WB19": _angle(c, s),
            }
            for k in (14, 21):
                angles[f"WB{k}"] = _angle(-sn, cn)
                angles[f"WB{k + 3}"] = _angle(-rn, zn)
            settings.append(
                dict(
                    id=f"A{i}-C{j}",
                    label=f"A{i} · C{j} {{B{j}, B{j % 5 + 1}}}",
                    overrides={n: {"angle_deg": v} for n, v in angles.items()},
                )
            )
    for comp in comps:
        comp.params.update(settings[0]["overrides"].get(comp.id, {}))
    arms = {c.id: c.params["arm"] for c in comps if c.type == T.APD}
    pairs = [[b, a] for b in arms if b.startswith("DB") for a in ("DA1", "DA2")]

    def term(i, j, bob, alice=(1, 2), weight=1):
        return dict(
            setting_id=f"A{i}-C{j}", weight=weight, pairs=[[f"DB{b}", f"DA{a}"] for b in bob for a in alice]
        )

    same, opposite = [1, 2, 6], [3, 4, 5]
    ph = term(2, 3, same, [2])
    zeros = [term(1, 1, [4, 5, 6], [2]), term(1, 3, same, [1]), term(2, 1, [1, 2, 3], [2])]
    observables = dict(
        K=[
            term(i, j, channels, weight=w)
            for i in (1, 2)
            for j in range(1, 6)
            for channels, w in [(same, -0.5), (opposite, 0.5)]
        ],
        P_H=[ph],
        z1=zeros[:1],
        z2=zeros[1:2],
        z3=zeros[2:],
        hardy_margin=[ph, *[dict(t, weight=-1) for t in zeros]],
    )
    checks = [
        (0, "光源准直", "H / V", "在前后两站测束心", "束高", "100 mm"),
        (0, "BD 走离", "D", "测量相邻束心", "中心距", "4 mm"),
        (1, "端口映射", "各测量本征态", "依次遮挡输出", "探测端", "端口与结果分组一致"),
        (2, "相干恢复", "相干叠加态", "扫描相位", "条纹能见度", "按现场标定"),
        (3, "全通道符合", "纠缠光子对", "积分并记录各对", "真符合与偶然符合", "逐组预期表"),
    ]
    protocol = dict(
        schema_version=1,
        modules=modules,
        hardware_roles=roles,
        settings=settings,
        board_size_mm=[1500, 900],
        readouts=dict(
            arm_labels={"signal": "Bob", "idler": "Alice"},
            port_labels={"WB10": "Bⱼ = −1", "WB18": "Bⱼ = +1"},
            detector_arms=arms,
            dark_port_targets={"DB6": "相邻 KCBS 向量正交，双正结果的名义光学概率为零。"},
            coincidence_pairs=pairs,
            groups={
                "(-1,-1)": ["DB1", "DB2"],
                "(-1,+1)": ["DB3"],
                "(+1,-1)": ["DB4", "DB5"],
                "(+1,+1)": ["DB6"],
            },
            observables=observables,
            targets=["K = -Σ⟨Bj Bj+1⟩", "P_H - z1 - z2 - z3"],
        ),
        checkpoints=[
            dict(
                order=k + 1,
                module_id=f"m{m}",
                title=t,
                injected_state=inj,
                action=a,
                observable=o,
                target=g,
                tolerance="待现场标定",
                tolerance_basis="实验室校准记录",
            )
            for k, (m, t, inj, a, o, g) in enumerate(checks)
        ],
    )
    return BenchState(
        width=38,
        height=19,
        components=comps,
        graph_metadata=dict(
            protocol=protocol,
            detector_arms=arms,
            node_annotations={
                n: {"tunable_params": ["angle_deg"]} for n, v in roles.items() if v == "adjustable"
            },
        ),
    )
