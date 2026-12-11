"""Site-resolved benchmarks against the publisher's numerical source tables."""

from __future__ import annotations

import json
import math

import numpy as np
from lmfit import Minimizer, Parameters

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as C
from liangguang.paths import published_source_dir
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.optical_path import parallel_walkoff_layout

NP2020 = "xue2020_np_nhse_fig3"
NC2022 = "xue2022_nc_tai"
# Published Fig. 3 caption and Eq. (1). |0>, |1> are H, V at x=-1.
CASES = (
    ("fig3a", "fig3b", "H", 0.0),
    ("fig3c", "fig3d", "V", 0.0),
    ("fig3e", "fig3f", "H", 0.2746),
    ("fig3g", "fig3h", "V", 0.2746),
)
SITES = np.arange(-8, 7)
TRAIN = (1, 2, 3, 4, 5)
HOLDOUT = (6, 7)


def _read(name):
    return json.loads((published_source_dir() / f"{name}.json").read_text())


def list_published_source_datasets():
    datasets = []
    for name in (NP2020, NC2022):
        data = _read(name)
        books = []
        for book in data.pop("workbooks"):
            figures = {}
            for panel, table in book["panels"].items():
                columns = table["columns"]
                figures[panel] = dict(rows=len(table["rows"]), columns=columns)
                if columns["A"] == "Position":
                    figures[panel]["site_count"] = len(
                        {
                            row[1]
                            for row in table["rows"]
                            if any(value is not None for value in row[2:])
                        }
                    )
            books.append(
                {**{k: v for k, v in book.items() if k != "panels"}, "figures": figures}
            )
        datasets.append(
            dict(
                **data,
                workbooks=books,
                distribution_steps=list(range(1, 8)) if name == NP2020 else [10],
            )
        )
    return datasets


def _angles(x, coin):
    if coin == 1:
        return np.where(x < 0, 0.5625 * np.pi, 0.0667 * np.pi)
    return np.where(x < 0, np.pi, 0.0)


def _bench(steps, pol, gamma):
    """Compile the two partial shifts, four half coins and central PPBS of Eq. (1)."""
    col = 0
    parts = []
    sites = {-1}

    def layer(kind, params, detector=False):
        nonlocal col
        for x in sorted(sites):
            parts.append(
                ComponentSpec(
                    type=kind,
                    id=f"apd_{x}" if detector else f"{col}_{x}",
                    x=col,
                    y=x + steps + 2,
                    params=params(x),
                )
            )
        col += 1

    def half_coin(coin, sign):
        # HWP(a) = R(2a) Z. Z commutes through each shift/loss, hence the
        # alternating signs implement four rotations with four HWPs per step.
        layer(
            C.HWP,
            lambda x: dict(
                angle_deg=sign * math.degrees(_angles(x, coin)) / 4, transmission=1.0
            ),
        )

    def shift(pol, dx):
        layer(
            C.BD,
            lambda x: dict(displaced_pol=pol, displacement_dir=dx, transmission=1.0),
        )
        sites.update([x + dx for x in sites])

    layer(C.PPKTP, lambda x: dict(initial_pol=pol, emit_dir="E"))
    layer(C.DM, lambda x: dict(transmission_810=1.0))
    layer(C.IF, lambda x: dict(peak_transmission=1.0))
    for _ in range(steps):
        half_coin(1, -1)
        shift("V", 1)
        half_coin(2, 1)
        layer(
            C.PBS,
            lambda x: dict(
                t_h=1.0,
                t_v=math.exp(-4 * gamma),
                transmission=1.0,
                beam_dump_reflected=True,
            ),
        )
        half_coin(2, -1)
        shift("H", -1)
        half_coin(1, 1)
    layer(C.APD, lambda x: {}, detector=True)
    return parallel_walkoff_layout(
        BenchState(width=col + 1, height=2 * steps + 4, components=parts)
    )


def _engine_curve(engine, step, pol, gamma):
    result = engine.simulate(
        _bench(step, pol, gamma), seed=0, deterministic_counts=True
    )
    scaled = {
        int(d.detector_id[4:]): d.exact_prob * math.exp(2 * gamma * step)
        for d in result.apds
    }
    return np.array([scaled.get(x, 0.0) for x in SITES])


def _rotate(state, angle):
    h, v = state
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * h - s * v, s * h + c * v])


def _model(pol, gamma, last_step, delta_theta1=0.0, delta_theta2=0.0, delta_gamma=0.0):
    """Equivalent two-component transfer calculation for the fit, on the reachable lattice."""
    state = np.zeros((2, len(SITES)))
    state[int(pol == "V"), 7] = 1.0
    curves = {}
    a1 = (_angles(SITES, 1) + delta_theta1) / 2
    a2 = (_angles(SITES, 2) + delta_theta2) / 2
    # Hardware offset on installed loss elements; readout correction uses nominal gamma.
    loss = math.exp(-2 * (gamma + delta_gamma)) if gamma else 1.0
    for step in range(1, last_step + 1):
        state = _rotate(state, a1)
        state[1] = np.roll(state[1], 1)
        state = _rotate(state, a2)
        state[1] *= loss
        state = _rotate(state, a2)
        state[0] = np.roll(state[0], -1)
        state = _rotate(state, a1)
        curves[step] = (state**2).sum(axis=0) * math.exp(2 * gamma * step)
    return curves


def _observations(tables, steps):
    obs = []
    for panel, last, pol, gamma in CASES:
        for step in steps:
            # The final panel covers all 15 sites, including x < -4 omitted in the heatmap.
            if step == 7:
                rows = [
                    (int(x), y, err, sim) for _, x, sim, y, err in tables[last]["rows"]
                ]
            else:
                rows = [
                    (int(x), ys[step - 1], None, None)
                    for _, x, *ys in tables[panel]["rows"]
                    if ys[step - 1] is not None
                ]
            obs.append((last if step == 7 else panel, step, pol, gamma, rows))
    return obs


def _score(observation, curve):
    panel, step, _, _, rows = observation
    idx = [x + 8 for x, *_ in rows]
    pred = curve[idx]
    exp = np.array([y for _, y, *_ in rows])
    p, q = pred / pred.sum(), exp / exp.sum()
    chisq = sum(
        ((pred[i] - y) / err) ** 2
        for i, (_, y, err, _) in enumerate(rows)
        if err and err > 0
    )
    dof = sum(bool(err and err > 0) for _, _, err, _ in rows)
    sim_tvd = None
    if rows[0][-1] is not None:
        sim = np.array([s for _, _, _, s in rows])
        sim_tvd = float(0.5 * abs(p - sim / sim.sum()).sum())
    return dict(
        prediction_vs_sim_tvd=sim_tvd,
        panel=panel,
        step=step,
        tvd=float(0.5 * abs(p - q).sum()),
        bhattacharyya=float(np.sqrt(p * q).sum()),
        chi2=float(chisq) if dof else None,
        dof=dof,
        chi2_per_dof=float(chisq / dof) if dof else None,
        points=[
            dict(
                position=x,
                experiment=y,
                errorbar=err,
                simulation=sim,
                prediction=float(v),
            )
            for (x, y, err, sim), v in zip(rows, pred)
        ],
    )


def _tables():
    return _read(NP2020)["workbooks"][0]["panels"]


def evaluate_xue2020_source_data(engine=None):
    engine = engine or QuantumOpticsEngine(max_hops=256)
    tables = _tables()
    panels = {}
    for panel, last, pol, gamma in CASES:
        final = next(o for o in _observations(tables, [7]) if o[0] == last)
        reference = {x: (err, sim) for x, _, err, sim in final[-1]}
        scores = []
        for step in range(1, 8):
            curve = _engine_curve(engine, step, pol, gamma)
            obs = [
                (int(x), ys[step - 1], *(reference[x] if step == 7 else (None, None)))
                for _, x, *ys in tables[panel]["rows"]
                if ys[step - 1] is not None
            ]
            scores.append(_score((panel, step, pol, gamma, obs), curve))
        panels[panel] = dict(
            reference_panel=last,
            reference_step=7,
            engine_vs_paper_sim_tvd=scores[-1]["prediction_vs_sim_tvd"],
            chi2_per_dof=scores[-1]["chi2_per_dof"],
            uncalibrated_vs_exp_tvd=float(np.mean([r["tvd"] for r in scores])),
            bhattacharyya=float(np.mean([r["bhattacharyya"] for r in scores])),
            steps=scores,
        )
        score = _score(final, curve)
        panels[last] = dict(
            **score,
            uncalibrated_vs_exp_tvd=score["tvd"],
            engine_vs_paper_sim_tvd=score["prediction_vs_sim_tvd"],
            max_abs_sim_error=max(
                abs(p["prediction"] - p["simulation"]) for p in score["points"]
            ),
        )
    return dict(panels=panels, doi=_read(NP2020)["doi"])


def _fit(training):
    params = Parameters()
    for name in ("delta_theta1", "delta_theta2", "delta_gamma"):
        params.add(name, value=0.0, min=-0.1, max=0.1)

    def residual(values):
        curves = {
            (pol, g): _model(pol, g, max(TRAIN), **values.valuesdict())
            for _, _, pol, g in CASES
        }
        return np.array(
            [
                curves[pol, g][step][x + 8] - y
                for _, step, pol, g, rows in training
                for x, y, _, _ in rows
            ]
        )

    return Minimizer(residual, params).minimize(method="least_squares")


def _split_report(observations, params):
    groups = []
    for obs in observations:
        _, step, pol, gamma, _ = obs
        before = _score(obs, _model(pol, gamma, step)[step])
        after = _score(obs, _model(pol, gamma, step, **params)[step])
        points = before.pop("points")
        for p, fitted in zip(points, after.pop("points")):
            p["calibrated"] = fitted["prediction"]
        groups.append(
            dict(
                panel=obs[0],
                step=step,
                uncalibrated=before,
                calibrated=after,
                points=points,
            )
        )
    dof = sum(r["uncalibrated"]["dof"] for r in groups)
    summary = dict(dof=dof, curves=groups)
    for key in ("uncalibrated", "calibrated"):
        summary[key + "_tvd"] = float(np.mean([r[key]["tvd"] for r in groups]))
        summary[key + "_chi2_per_dof"] = (
            sum(r[key]["chi2"] or 0.0 for r in groups) / dof if dof else None
        )
    return summary


def calibrate_against_xue2020_published_exp():
    tables = _tables()
    train = _observations(tables, TRAIN)
    fit = _fit(train)
    values = fit.params.valuesdict()
    identifiable = fit.covar is not None and np.linalg.matrix_rank(fit.jac) == len(
        values
    )
    holdout = _split_report(_observations(tables, HOLDOUT), values)
    source = list_published_source_datasets()[0]
    return dict(
        doi=source["doi"],
        url=source["workbooks"][0]["url"],
        sha256=source["workbooks"][0]["sha256"],
        train_steps=list(TRAIN),
        holdout_steps=list(HOLDOUT),
        converged=bool(fit.success),
        parameters={
            n: dict(
                value=p.value,
                stderr=float(p.stderr)
                if identifiable
                and p.stderr is not None
                and np.isfinite(p.stderr)
                and p.min + 1e-7 < p.value < p.max - 1e-7
                else None,
            )
            for n, p in fit.params.items()
        },
        aic=fit.aic,
        bic=fit.bic,
        train=_split_report(train, values),
        holdout=holdout,
        uncalibrated_holdout_tvd=holdout["uncalibrated_tvd"],
        calibrated_holdout_tvd=holdout["calibrated_tvd"],
        metric_note="TVD conditions each distribution on reported sites; unweighted fit uses raw corrected "
        "intensities. Chi-square is diagonal on positive published errors (step 7 only), "
        "with one degree per scored site and no holdout parameters fitted.",
    )


def _tai_reference(gamma):
    """Lin et al., Eq. (1), Fig. 2c,d: V -> V and the sum of V -> V and H -> H."""
    channels = []
    for coin in (0, 1):
        state = np.zeros((2, 41))
        state[coin, 20] = 1.0
        for _ in range(10):
            state = _rotate(state, 2.175)
            for angle in (4.3, 2.175):
                state[0] = np.roll(state[0], -1) * math.exp(gamma)
                state[1] = np.roll(state[1], 1) * math.exp(-gamma)
                state = _rotate(state, angle)
        channels.append(state[coin] ** 2)
    return channels[1], channels[0] + channels[1]


def evaluate_xue2022_tai_source_data():
    data = _read(NC2022)
    panels = {}
    for panel, tab in data["workbooks"][0]["panels"].items():
        labels = list(tab["columns"].values())
        if labels[0] != "Position":
            continue
        ref = (
            _tai_reference({"fig2c": 0.0, "fig2d": 0.1}[panel])
            if panel in ("fig2c", "fig2d")
            else None
        )
        points = []
        for row, x, *values in tab["rows"]:
            for i in range(0, len(values), 2):
                exp, err = values[i : i + 2]
                if exp is None:
                    continue
                predicted = float(ref[i // 2][20 + int(x)]) if ref else None
                points.append(
                    dict(
                        row=row,
                        position=int(x),
                        series=labels[1 + i],
                        experiment=exp,
                        errorbar=err,
                        prediction=predicted,
                        residual=predicted - exp if ref else None,
                    )
                )
        panels[panel] = dict(
            points=points,
            mean_errorbar=float(np.mean([p["errorbar"] for p in points])),
            mean_absolute_error=float(np.mean([abs(p["residual"]) for p in points]))
            if ref
            else None,
        )
    return dict(
        doi=data["doi"],
        panels=panels,
        reference="Eq. (1) for disorder-free Fig. 2c,d; "
        "other panels report source measurements and uncertainties only.",
    )
