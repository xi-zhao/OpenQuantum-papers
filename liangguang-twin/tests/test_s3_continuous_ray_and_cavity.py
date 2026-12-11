"""Independent monochromatic, pulsed and spatial-mode checks of the 2D tracer."""

import json
import math
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.mcp_server.server import simulate_continuous_2d_ray
from liangguang.physics.continuous_ray import (
    ContinuousBench,
    ContinuousOptic,
    ContinuousRayEngine,
    bowtie_ring_cavity,
    fabry_perot_cavity,
    render_continuous_ray_svg,
    triangular_sagnac_60deg,
)

simulate = ContinuousRayEngine.simulate


@pytest.mark.parametrize("phase", range(0, 361, 20))
def test_fabry_perot_airy(phase):
    r = 0.64
    result = simulate(fabry_perot_cavity(r, 50, phase))
    transmission = (1 - r) ** 2 / (
        (1 - r) ** 2 + 4 * r * math.sin(math.radians(phase / 2)) ** 2
    )
    assert result["detectors"] == pytest.approx(
        dict(T=transmission, R=1 - transmission), abs=1e-6
    )
    assert result["total_power"] == pytest.approx(1, abs=1e-8)


@pytest.mark.parametrize("lc", [50.0, 160000.0])
def test_pulse_train_and_intermediate_coherence(lc):
    r = 0.64
    phase = 35
    bench = fabry_perot_cavity(r, 50, phase)
    bench.coherence_length_um = lc
    # Pairwise sums by lag for a uniform round-trip pulse train.
    incoherent = (1 - r) / (1 + r)
    expected = incoherent * (
        1
        + 2
        * sum(
            r**k
            * math.cos(k * math.radians(phase))
            * math.exp(-4 * math.log(2) * (100000 * k / lc) ** 2)
            for k in range(1, 100)
        )
    )
    result = simulate(bench)
    assert result["detectors"]["T"] == pytest.approx(expected, abs=1e-8)
    assert result["total_power"] == pytest.approx(1, abs=1e-8)


@pytest.mark.parametrize(
    "theta,phase", [(0, 0), (11.25, 45), (22.5, 90), (45, 0), (45, 180)]
)
def test_sagnac_loop(theta, phase):
    result = simulate(triangular_sagnac_60deg(theta, phase))
    paths = [p for p in result["arrivals"] if p["optic_id"] == "T"]
    assert len(paths) == 2
    assert all(p["path_history"].count("BS") == 2 for p in paths)
    assert paths[0]["path_history"][2:-2] == paths[1]["path_history"][2:-2][::-1]
    assert abs(paths[0]["group_opl_mm"] - paths[1]["group_opl_mm"]) < 1e-6
    t = 0.5 * (1 + math.cos(math.radians(4 * theta)) * math.cos(math.radians(phase)))
    assert result["detectors"] == pytest.approx(dict(T=t, R=1 - t), abs=1e-8)


def test_bowtie_round_trip_and_free_spectral_range():
    for phase in [0, 30, 180, 360, 390]:
        bench = bowtie_ring_cavity(0.7, 240, phase)
        result = simulate(bench)
        expected = 0.3**2 / (0.3**2 + 2.8 * math.sin(math.radians(phase / 2)) ** 2)
        assert result["detectors"]["T"] == pytest.approx(expected, abs=1e-7)
        assert result["total_power"] == pytest.approx(1, abs=1e-8)
        assert any(a["round_trip_mm"] == pytest.approx(240) for a in result["arrivals"])


def test_oblique_displacer_svg_and_finite_aperture():
    angle = 32
    d = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    origin = np.array([50.0, 50.0])

    def optic(name, kind, dist, **params):
        x, y = origin + dist * d
        return ContinuousOptic(
            id=name, type=kind, x_mm=x, y_mm=y, normal_deg=angle, params=params
        )

    bench = ContinuousBench(
        optics=[
            optic("s", "PPKTP", 0, emit_deg=angle, polarization="D"),
            optic("BD", "BD", 35),
            optic("APD<&", "APD", 100),
        ]
    )
    result = simulate(bench)
    diff = np.diff([a["point_mm"] for a in result["arrivals"]], axis=0)[0]
    assert np.linalg.norm(diff) == pytest.approx(4)
    assert abs(diff @ d) < 1e-9
    assert result["total_power"] == pytest.approx(1)
    for theme in ("print", "dark"):
        svg = ET.fromstring(render_continuous_ray_svg(bench, result, theme))
        assert (svg.get("width"), svg.get("height")) == ("900mm", "600mm")
        assert "APD<&" in "".join(svg.itertext())
    bench.optics[-1].aperture_mm = 2
    result = simulate(bench)
    assert result["escaped_power"] == pytest.approx(0.5)
    assert len(result["dangling_rays"]) == 1


def test_continuous_ray_entrypoints(tmp_path):
    client = TestClient(create_app(trajectory_dir=tmp_path / "trajs"))
    route = "/api/physics/continuous-ray"
    body = dict(preset="bowtie_ring", params=dict(phase_detune_deg=180))
    resp = client.post(route, json=body)
    assert resp.status_code == 200, resp.text
    assert resp.json() == json.loads(simulate_continuous_2d_ray(**body))
    assert resp.json()["phase_scan"][0]["detectors"]["T"] == pytest.approx(1)
    custom = fabry_perot_cavity().model_dump()
    assert client.post(route, json=custom).json()["detectors"]["T"] == pytest.approx(1)
    assert json.loads(simulate_continuous_2d_ray(bench=custom))[
        "total_power"
    ] == pytest.approx(1)
    assert client.post(route, json={**body, "bench": custom}).status_code == 422
    assert (
        client.post(
            route, json={"preset": "fabry_perot", "params": {"reflectivity": 1.1}}
        ).status_code
        == 422
    )
    out = tmp_path / "ring.svg"
    invoked = CliRunner().invoke(
        app, ["ray2d", "--preset", "bowtie_ring", "--svg-out", str(out)]
    )
    assert invoked.exit_code == 0, invoked.output
    assert json.loads(invoked.stdout)["detectors"]["T"] == pytest.approx(1)
    assert ET.parse(out).getroot().get("width").endswith("mm")


def test_strict_models():
    for update in [
        dict(wavelength_nm=float("inf")),
        dict(unknown=True),
        dict(coherence_length_um=0),
    ]:
        with pytest.raises(ValidationError):
            ContinuousBench.model_validate(
                {**fabry_perot_cavity().model_dump(), **update}
            )


@pytest.mark.parametrize(
    "factory,period", [(fabry_perot_cavity, 100), (bowtie_ring_cavity, 240)]
)
def test_frequency_scan_fixed_coatings(factory, period):
    bench = factory()
    for mode, peak in [(0, True), (0.5, False), (1, True)]:
        bench.wavelength_nm = 1 / (1 / 810 + mode * 1e-6 / period)
        result = simulate(bench)
        assert result["fsr_hz"] == pytest.approx(299792458000 / period)
        assert (result["detectors"]["T"] > 0.999999) == peak


def test_narrow_pulses_high_finesse():
    r = 0.99999
    bench = fabry_perot_cavity(r)
    bench.coherence_length_um = 10
    assert simulate(bench)["detectors"]["T"] == pytest.approx(
        (1 - r) / (1 + r), rel=1e-8
    )


def test_quarter_waveplate_pbs_and_filter():
    bench = fabry_perot_cavity()
    for optic in bench.optics:
        if optic.id == "M1":
            optic.type = "QWP"
            optic.params = {"angle_deg": 45}
        if optic.id == "M2":
            optic.type = "PBS"
            optic.normal_deg = 45
            optic.params = {}
    result = simulate(bench)
    assert result["detectors"]["T"] == pytest.approx(0.5)
    assert result["escaped_power"] == pytest.approx(0.5)
    bench = fabry_perot_cavity()
    bench.optics.append(
        ContinuousOptic(
            id="IF",
            type="IF",
            x_mm=85,
            y_mm=45,
            normal_deg=0,
            params={"bandwidth_nm": 3},
        )
    )
    assert simulate(bench)["detectors"]["T"] == pytest.approx(0.36 / 1.64)


@pytest.mark.asyncio
async def test_registered_mcp_over_stdio():
    import sys
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    command = StdioServerParameters(
        command=sys.executable, args=["-m", "liangguang.cli", "mcp"]
    )
    async with (
        stdio_client(command) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = await session.list_tools()
        assert "simulate_continuous_2d_ray" in [tool.name for tool in tools.tools]
        result = await session.call_tool(
            "simulate_continuous_2d_ray", {"preset": "fabry_perot"}
        )
        assert not result.model_dump(by_alias=True)["isError"]
        assert json.loads(result.content[0].text)["detectors"]["T"] == pytest.approx(1)


def test_cavity_leakage_through_waveplate_to_open_boundary():
    bench = fabry_perot_cavity(0.91, 50, 74)
    bench.optics[-1].type = "HWP"
    result = simulate(bench)
    assert result["total_power"] == pytest.approx(1, abs=1e-8)
    assert result["folded_loops"] == 1
    assert result["escaped_power"] > 0
    assert result["dangling_rays"]
