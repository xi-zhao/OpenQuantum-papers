"""3D Astigmatic Gaussian Beam ABCD Propagation, Seidel Aberrations, Thick-Crystal Thermal Drift & SMF Mode Overlap.

Implements exact Kogelnik-Li complex q-parameter propagation in tangential (x) and sagittal (y) planes:
  - 2x2 ABCD propagation through free space, tilted/decentered lenses (Coddington astigmatism & spherical
    aberration Strehl penalty), thick dielectric/birefringent crystals (Calcite, YVO4, PPKTP, BK7) with
    thermo-optic dn/dT phase drift and o/e longitudinal astigmatic shift, and 2-axis kinematic mirrors.
  - Off-center circular finite-aperture beam clipping via Gauss-Legendre radial quadrature.
  - Exact closed-form 2D complex Gaussian mode-overlap integral into a 780HP single-mode fiber
    (MFD = 5.0 um @ 810 nm, f_col = 11 mm aspheric coupler) including waist mismatch, defocus/curvature,
    astigmatism, transverse offset, angular tilt, and spherical aberration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import raytracing as rt
from raytracing import thorlabs as rt_thorlabs

from liangguang.core.types import BenchState, ComponentSpec, ComponentType, Direction

LAMBDA_810_MM = 810e-6  # 810 nm in millimeters
K_810_INV_MM = 2.0 * math.pi / LAMBDA_810_MM

# Real commercial Thorlabs 650–1050 nm NIR B-coated achromatic doublets sourced directly from `raytracing.thorlabs`
THORLABS_NIR_PART_IDS: tuple[str, ...] = (
    "AC127_030_B",
    "AC254_050_B",
    "AC254_075_B",
    "AC254_100_B",
    "AC254_125_B",
    "AC254_150_B",
    "AC254_200_B",
)


def list_thorlabs_nir_lenses() -> list[dict[str, Any]]:
    """Return real commercial Thorlabs NIR B-coated thick-doublet specs from `raytracing.thorlabs`."""
    out: list[dict[str, Any]] = []
    for part in THORLABS_NIR_PART_IDS:
        cls = getattr(rt_thorlabs, part, None)
        if cls is None:
            continue
        lens = cls()
        f_eff = float(lens.focalDistances()[0])
        out.append(
            {
                "part_id": part,
                "label": part.replace("_", "-"),
                "focal_mm": round(f_eff, 2),
                "thickness_mm": round(float(lens.L), 2),
                "diameter_mm": round(float(lens.apertureDiameter), 1),
                "abcd": [round(float(lens.A), 5), round(float(lens.B), 4), round(float(lens.C), 6), round(float(lens.D), 5)],
            }
        )
    return out


def match_thorlabs_nir_lens(focal_mm: float, explicit_part: str | None = None) -> dict[str, Any]:
    """Resolve an explicit Thorlabs part ID or auto-match the closest NIR B-coated achromatic doublet."""
    catalog = list_thorlabs_nir_lenses()
    if explicit_part:
        norm = explicit_part.replace("-", "_").upper()
        for item in catalog:
            if item["part_id"] == norm:
                return item
    return min(catalog, key=lambda item: abs(item["focal_mm"] - focal_mm))

# Real optical crystal physical constants at 810 nm
CRYSTAL_DB: dict[str, dict[str, float]] = {
    "Calcite": {
        "n_o": 1.6484,
        "n_e": 1.4817,
        "dn_o_dT": 2.1e-6,
        "dn_e_dT": 1.19e-5,
        "walkoff_rad": 0.106,  # ~6.07 deg at 45 deg cut -> 4.0 mm per 37.7 mm
        "aperture_radius_mm": 5.0,
    },
    "YVO4": {
        "n_o": 1.972,
        "n_e": 2.186,
        "dn_o_dT": 8.5e-6,
        "dn_e_dT": 3.0e-6,
        "walkoff_rad": 0.101,  # ~5.78 deg -> 4.0 mm per 39.6 mm
        "aperture_radius_mm": 5.0,
    },
    "PPKTP": {
        "n_o": 1.758,
        "n_e": 1.843,
        "dn_o_dT": 1.1e-5,
        "dn_e_dT": 1.6e-5,
        "thermal_cond_w_mk": 3.3,
        "abs_coeff_inv_cm": 5e-4,
        "aperture_radius_mm": 2.0,
    },
    "BK7": {
        "n_o": 1.5106,
        "n_e": 1.5106,
        "dn_o_dT": 3.0e-6,
        "dn_e_dT": 3.0e-6,
        "aperture_radius_mm": 12.7,
    },
}

# Precomputed 16-point Gauss-Legendre nodes for fast off-center aperture clipping integration
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_GL_PHI = 0.5 * math.pi * (_GL_X + 1.0)  # [0, pi] (by symmetry double to [0, 2pi])
_GL_PHI_W = 0.5 * math.pi * _GL_W


@dataclass
class GaussianBeam3D:
    """Complete 3D astigmatic Gaussian beam + optical-axis ray state."""

    qx: complex  # Tangential (horizontal) complex beam parameter [mm]
    qy: complex  # Sagittal (vertical) complex beam parameter [mm]
    x_mm: float = 0.0  # Horizontal ray offset from nominal optical axis [mm]
    theta_x_rad: float = 0.0  # Horizontal angular misalignment [rad]
    y_mm: float = 0.0  # Vertical ray offset from nominal beam height Z [mm]
    theta_y_rad: float = 0.0  # Vertical angular misalignment [rad]
    wavelength_mm: float = LAMBDA_810_MM
    n_medium: float = 1.0
    power_fraction: float = 1.0  # Cumulative transmission after clipping & aberration
    strehl_sa: float = 1.0  # Cumulative spherical aberration Strehl ratio
    thermal_phase_deg: float = 0.0  # Cumulative thermal dn/dT birefringent phase drift
    z_mm: float = 0.0  # Cumulative physical propagation distance [mm]

    @classmethod
    def from_waist(
        cls,
        w0_x_mm: float,
        w0_y_mm: float | None = None,
        wavelength_mm: float = LAMBDA_810_MM,
        n_medium: float = 1.0,
        z0_x_mm: float = 0.0,
        z0_y_mm: float = 0.0,
    ) -> GaussianBeam3D:
        wy = w0_x_mm if w0_y_mm is None else w0_y_mm
        zr_x = math.pi * n_medium * (w0_x_mm**2) / wavelength_mm
        zr_y = math.pi * n_medium * (wy**2) / wavelength_mm
        return cls(
            qx=complex(z0_x_mm, zr_x),
            qy=complex(z0_y_mm, zr_y),
            wavelength_mm=wavelength_mm,
            n_medium=n_medium,
        )

    def wx_mm(self) -> float:
        inv_q = 1.0 / self.qx
        val = -self.wavelength_mm / (math.pi * self.n_medium * min(-1e-18, inv_q.imag))
        return math.sqrt(max(1e-12, val))

    def wy_mm(self) -> float:
        inv_q = 1.0 / self.qy
        val = -self.wavelength_mm / (math.pi * self.n_medium * min(-1e-18, inv_q.imag))
        return math.sqrt(max(1e-12, val))

    def rx_mm(self) -> float:
        re = (1.0 / self.qx).real
        return (1.0 / re) if abs(re) > 1e-12 else 1e9

    def ry_mm(self) -> float:
        re = (1.0 / self.qy).real
        return (1.0 / re) if abs(re) > 1e-12 else 1e9

    def rayleigh_x_mm(self) -> float:
        return float(self.qx.imag)

    def astigmatism_ratio(self) -> float:
        wx, wy = self.wx_mm(), self.wy_mm()
        return max(wx, wy) / max(min(wx, wy), 1e-9)

    def copy(self) -> GaussianBeam3D:
        return GaussianBeam3D(
            qx=self.qx,
            qy=self.qy,
            x_mm=self.x_mm,
            theta_x_rad=self.theta_x_rad,
            y_mm=self.y_mm,
            theta_y_rad=self.theta_y_rad,
            wavelength_mm=self.wavelength_mm,
            n_medium=self.n_medium,
            power_fraction=self.power_fraction,
            strehl_sa=self.strehl_sa,
            thermal_phase_deg=self.thermal_phase_deg,
            z_mm=self.z_mm,
        )

    def propagate_free_space(self, length_mm: float) -> None:
        self.qx = self.qx + length_mm
        self.qy = self.qy + length_mm
        self.x_mm += length_mm * self.theta_x_rad
        self.y_mm += length_mm * self.theta_y_rad
        self.z_mm += length_mm

    def apply_abcd(
        self,
        abcd_x: tuple[float, float, float, float],
        abcd_y: tuple[float, float, float, float] | None = None,
    ) -> None:
        ax, bx, cx, dx = abcd_x
        ay, by, cy, dy = abcd_x if abcd_y is None else abcd_y
        self.qx = (ax * self.qx + bx) / (cx * self.qx + dx)
        self.qy = (ay * self.qy + by) / (cy * self.qy + dy)
        nx = ax * self.x_mm + bx * self.theta_x_rad
        ntx = cx * self.x_mm + dx * self.theta_x_rad
        ny = ay * self.y_mm + by * self.theta_y_rad
        nty = cy * self.y_mm + dy * self.theta_y_rad
        self.x_mm, self.theta_x_rad, self.y_mm, self.theta_y_rad = nx, ntx, ny, nty

    def apply_lens(
        self,
        focal_mm: float,
        tilt_deg: float = 0.0,
        decenter_x_um: float = 0.0,
        decenter_y_um: float = 0.0,
        aperture_radius_mm: float = 12.7,
        achromatic: bool = True,
    ) -> dict[str, float]:
        """Thin/astigmatic lens with Coddington tilt astigmatism, decenter deflection, Seidel SA & clipping."""
        f = max(5.0, float(focal_mm))
        cos_a = max(0.5, math.cos(math.radians(tilt_deg)))
        # Exact Coddington equations for tilted thin lens in tangential vs sagittal planes
        f_t = f * cos_a
        f_s = f / cos_a

        wx = self.wx_mm()
        wy = self.wy_mm()
        w_eff = math.sqrt(0.5 * (wx**2 + wy**2))

        # Finite circular aperture clipping (accounting for ray offset relative to lens center)
        dx_mm = decenter_x_um * 1e-3
        dy_mm = decenter_y_um * 1e-3
        t_clip = circular_aperture_transmission(wx, wy, self.x_mm - dx_mm, self.y_mm - dy_mm, aperture_radius_mm)

        # Third-order Seidel spherical aberration W_040 (achromatic doublet reduces K_SA by ~6x vs singlet)
        k_sa = 0.16 if achromatic else 1.0
        # RMS wavefront error in waves for Gaussian aperture-weighted beam of radius w_eff
        sigma_w_waves = (k_sa / (32.0 * math.sqrt(5.0))) * ((w_eff**4) / ((f**3) * self.wavelength_mm))
        eta_sa = math.exp(-((2.0 * math.pi * sigma_w_waves) ** 2))

        # Apply lens ABCD on q_x, q_y and decentered ray deflection
        self.qx = self.qx / (-self.qx / f_t + 1.0)
        self.qy = self.qy / (-self.qy / f_s + 1.0)
        self.theta_x_rad -= (self.x_mm - dx_mm) / f_t
        self.theta_y_rad -= (self.y_mm - dy_mm) / f_s

        self.power_fraction *= t_clip
        self.strehl_sa *= eta_sa
        return {
            "f_tangential_mm": round(f_t, 3),
            "f_sagittal_mm": round(f_s, 3),
            "clipping_transmission": round(t_clip, 6),
            "spherical_aberration_strehl": round(eta_sa, 6),
            "sigma_w_waves": round(sigma_w_waves, 6),
        }

    def apply_thorlabs_lens(
        self,
        part_id: str = "AC254_100_B",
        tilt_deg: float = 0.0,
        decenter_x_um: float = 0.0,
        decenter_y_um: float = 0.0,
    ) -> dict[str, Any]:
        """Propagate through a real commercial Thorlabs NIR thick achromatic doublet from `raytracing.thorlabs`."""
        lens_cls = getattr(rt_thorlabs, part_id.replace("-", "_").upper(), rt_thorlabs.AC254_100_B)
        lens = lens_cls()
        a_m, b_m, c_m, d_m = float(lens.A), float(lens.B), float(lens.C), float(lens.D)
        f_eff = float(lens.focalDistances()[0])
        ap_r = 0.5 * float(lens.apertureDiameter)
        cos_a = max(0.5, math.cos(math.radians(tilt_deg)))

        wx = self.wx_mm()
        wy = self.wy_mm()
        w_eff = math.sqrt(0.5 * (wx**2 + wy**2))
        dx_mm = decenter_x_um * 1e-3
        dy_mm = decenter_y_um * 1e-3
        t_clip = circular_aperture_transmission(wx, wy, self.x_mm - dx_mm, self.y_mm - dy_mm, ap_r)

        # Achromatic doublet residual Seidel spherical aberration (K_SA ≈ 0.16)
        sigma_w_waves = (0.16 / (32.0 * math.sqrt(5.0))) * ((w_eff**4) / ((max(5.0, f_eff) ** 3) * self.wavelength_mm))
        eta_sa = math.exp(-((2.0 * math.pi * sigma_w_waves) ** 2))

        # Apply exact thick-lens ABCD with Coddington tilt scaling on optical power C = -1/f
        # Enforce strict symplectic unimodularity (A*D - B*C = 1) in both tangential and sagittal planes
        c_t = c_m / cos_a
        c_s = c_m * cos_a
        d_t = (1.0 + b_m * c_t) / a_m if abs(a_m) > 1e-9 else d_m
        d_s = (1.0 + b_m * c_s) / a_m if abs(a_m) > 1e-9 else d_m
        self.qx = (a_m * self.qx + b_m) / (c_t * self.qx + d_t)
        self.qy = (a_m * self.qy + b_m) / (c_s * self.qy + d_s)
        nx = a_m * (self.x_mm - dx_mm) + b_m * self.theta_x_rad + dx_mm
        ntx = c_t * (self.x_mm - dx_mm) + d_t * self.theta_x_rad
        ny = a_m * (self.y_mm - dy_mm) + b_m * self.theta_y_rad + dy_mm
        nty = c_s * (self.y_mm - dy_mm) + d_s * self.theta_y_rad
        self.x_mm, self.theta_x_rad, self.y_mm, self.theta_y_rad = nx, ntx, ny, nty
        self.z_mm += float(lens.L)
        self.power_fraction *= t_clip
        self.strehl_sa *= eta_sa

        return {
            "part_id": part_id.replace("-", "_").upper(),
            "label": part_id.replace("_", "-"),
            "focal_mm": round(f_eff, 2),
            "thickness_mm": round(float(lens.L), 2),
            "aperture_mm": round(ap_r, 2),
            "clipping_transmission": round(t_clip, 6),
            "spherical_aberration_strehl": round(eta_sa, 6),
        }

    def apply_thick_crystal(
        self,
        length_mm: float,
        material: str = "Calcite",
        delta_temp_c: float = 0.0,
        polarization: str = "e",
        aperture_radius_mm: float | None = None,
    ) -> dict[str, float]:
        """Propagate through a thick dielectric/birefringent crystal with dn/dT thermal drift & clipping."""
        spec = CRYSTAL_DB.get(material, CRYSTAL_DB["BK7"])
        n_o = spec["n_o"]
        n_e = spec["n_e"]
        n_eff = n_e if polarization == "e" else n_o
        a_rad = spec["aperture_radius_mm"] if aperture_radius_mm is None else aperture_radius_mm

        # Clip at entry and exit faces
        t_in = circular_aperture_transmission(self.wx_mm(), self.wy_mm(), self.x_mm, self.y_mm, a_rad)

        # Effective optical path length inside crystal of index n_eff: ABCD = [[1, L/n], [0, 1]]
        # In birefringent crystal, e-ray vs o-ray also gets slight longitudinal astigmatism dz = L*(1/n_e - 1/n_o)
        eff_l_x = length_mm / n_eff
        eff_l_y = length_mm / n_o
        self.qx += eff_l_x
        self.qy += eff_l_y
        self.x_mm += eff_l_x * self.theta_x_rad
        self.y_mm += eff_l_y * self.theta_y_rad
        self.z_mm += length_mm

        t_out = circular_aperture_transmission(self.wx_mm(), self.wy_mm(), self.x_mm, self.y_mm, a_rad)
        t_clip = min(t_in, t_out)
        self.power_fraction *= t_clip

        # Thermo-optic birefringent phase drift: dphi = (2*pi*L/lambda) * (dn_e/dT - dn_o/dT) * dT
        dn_diff = spec["dn_e_dT"] - spec["dn_o_dT"]
        dphi_deg = math.degrees((2.0 * math.pi * length_mm / self.wavelength_mm) * dn_diff * delta_temp_c)
        self.thermal_phase_deg += dphi_deg

        return {
            "length_mm": round(length_mm, 2),
            "n_eff": round(n_eff, 4),
            "longitudinal_astigmatism_mm": round(abs(eff_l_x - eff_l_y), 3),
            "thermal_phase_drift_deg": round(dphi_deg, 3),
            "clipping_transmission": round(t_clip, 6),
        }

    def apply_mirror_tilt(
        self,
        pitch_mrad: float = 0.0,
        yaw_mrad: float = 0.0,
        aperture_radius_mm: float = 12.7,
    ) -> dict[str, float]:
        """Kinematic mirror reflection: ray deflects by 2x mirror angle; elliptical projected aperture at 45 deg."""
        # At 45 deg incidence, effective horizontal aperture shrinks by cos(45 deg) = 0.7071
        t_clip = circular_aperture_transmission(self.wx_mm(), self.wy_mm(), self.x_mm, self.y_mm, aperture_radius_mm * 0.7071)
        self.theta_x_rad += 2.0 * yaw_mrad * 1e-3
        self.theta_y_rad += 2.0 * pitch_mrad * 1e-3
        self.power_fraction *= t_clip
        return {"clipping_transmission": round(t_clip, 6)}


def circular_aperture_transmission(
    wx_mm: float,
    wy_mm: float,
    x0_mm: float,
    y0_mm: float,
    aperture_radius_mm: float,
) -> float:
    """Exact Gaussian power fraction transmitted through a circular aperture of radius a (supports off-center & elliptical beams)."""
    wx = max(1e-6, wx_mm)
    wy = max(1e-6, wy_mm)
    a = max(1e-6, aperture_radius_mm)

    # Fast exact closed form for centered circular beam
    if abs(x0_mm) < 1e-9 and abs(y0_mm) < 1e-9 and abs(wx - wy) / max(wx, wy) < 1e-6:
        return float(1.0 - math.exp(-2.0 * (a / wx) ** 2))

    # If the entire beam (up to 6 sigma) sits comfortably inside the aperture, transmission is 1.0
    r_offset = math.hypot(x0_mm, y0_mm)
    w_max = max(wx, wy)
    if r_offset + 6.0 * w_max <= a:
        return 1.0

    # Integrate in beam-centered coordinates (u, v) over [-5w, 5w] clamped by aperture disk (u+x0)^2+(v+y0)^2 <= a^2
    # Wait: polar integration around beam center r_b in [0, 4.5*w_max] resolves narrow beams cleanly!
    r_lim = min(a + r_offset, 4.5 * w_max)
    r_nodes = 0.5 * r_lim * (_GL_X + 1.0)
    r_weights = 0.5 * r_lim * _GL_W
    phi_nodes = math.pi * (_GL_X + 1.0)
    phi_weights = math.pi * _GL_W
    rr, pp = np.meshgrid(r_nodes, phi_nodes, indexing="ij")
    wr, wp = np.meshgrid(r_weights, phi_weights, indexing="ij")
    ux = rr * np.cos(pp)
    uy = rr * np.sin(pp)
    inside = ((ux + x0_mm) ** 2 + (uy + y0_mm) ** 2) <= (a * a)
    exponent = -2.0 * ((ux / wx) ** 2 + (uy / wy) ** 2)
    integrand = np.where(inside, np.exp(np.maximum(exponent, -700.0)) * rr, 0.0)
    power = (2.0 / (math.pi * wx * wy)) * float(np.sum(integrand * wr * wp))
    return float(max(0.0, min(1.0, power)))


def _overlap_1d_gaussian_smf(
    q1: complex,
    w_fiber_mm: float,
    x0_mm: float,
    theta0_rad: float,
    wavelength_mm: float = LAMBDA_810_MM,
) -> float:
    """Exact closed-form 1D complex overlap |<E_fiber | E_beam>|^2 for curved, offset, tilted Gaussian mode."""
    k = 2.0 * math.pi / wavelength_mm
    inv_q1 = 1.0 / q1
    w1_sq = -wavelength_mm / (math.pi * min(-1e-18, inv_q1.imag))
    w1 = math.sqrt(max(1e-14, w1_sq))
    # Complex quadratic coefficient alpha1 = +i*k / (2*q1) = 1/w1^2 + i*k/(2*R1), Re(alpha1) = 1/w1^2 > 0
    alpha1 = 0.5j * k * inv_q1
    alpha2 = 1.0 / (w_fiber_mm**2)
    a_sum = alpha1 + alpha2

    # Exact integral of normalized 1D Gaussians:
    #   E1(x) = (2/(pi*w1^2))^(1/4) * exp(-alpha1*(x - x0)^2 + i*k*theta0*x)
    #   E2(x) = (2/(pi*w2^2))^(1/4) * exp(-alpha2*x^2)
    #   I = sqrt(2/(w1*w2)) * (1/sqrt(a_sum)) * exp( (2*alpha1*x0 + i*k*theta0)^2 / (4*a_sum) - alpha1*x0^2 )
    b_lin = 2.0 * alpha1 * x0_mm + 1j * k * theta0_rad
    expo = (b_lin * b_lin) / (4.0 * a_sum) - alpha1 * (x0_mm * x0_mm)
    prefactor = 2.0 / (w1 * w_fiber_mm * abs(a_sum))
    eta_1d = prefactor * math.exp(max(-700.0, min(0.0, 2.0 * expo.real)))
    return float(max(0.0, min(1.0, eta_1d)))


def compute_smf_coupling_3d(
    beam: GaussianBeam3D,
    f_col_mm: float = 11.0,
    mfd_um: float = 5.0,
    align_x_um: float = 0.0,
    align_y_um: float = 0.0,
    align_tilt_mrad: float = 0.0,
    coupler_aperture_mm: float = 4.0,
) -> dict[str, float]:
    """Focus the 3D incident beam through an aspheric coupler (f_col) onto a 780HP SMF core (MFD=5.0 um)
    and evaluate the exact 2D complex mode-overlap coupling efficiency."""
    w_fiber_mm = (mfd_um * 0.5) * 1e-3  # MFD = 2 * w_fiber
    b = beam.copy()
    # Clip at coupler clear aperture
    t_clip = circular_aperture_transmission(b.wx_mm(), b.wy_mm(), b.x_mm, b.y_mm, coupler_aperture_mm)
    # Focus through aspheric collimating lens of focal length f_col_mm onto fiber endface at z = f_col_mm
    b.apply_lens(
        focal_mm=f_col_mm,
        tilt_deg=0.0,
        decenter_x_um=0.0,
        decenter_y_um=0.0,
        aperture_radius_mm=coupler_aperture_mm,
        achromatic=True,
    )
    b.propagate_free_space(f_col_mm)

    # Fiber core transverse & angular misalignment
    dx_mm = b.x_mm - align_x_um * 1e-3
    dy_mm = b.y_mm - align_y_um * 1e-3
    dtx_rad = b.theta_x_rad - align_tilt_mrad * 1e-3
    dty_rad = b.theta_y_rad

    eta_x = _overlap_1d_gaussian_smf(b.qx, w_fiber_mm, dx_mm, dtx_rad, b.wavelength_mm)
    eta_y = _overlap_1d_gaussian_smf(b.qy, w_fiber_mm, dy_mm, dty_rad, b.wavelength_mm)
    eta_mode = eta_x * eta_y
    eta_total = eta_mode * b.strehl_sa * t_clip

    return {
        "eta_total": round(eta_total, 6),
        "eta_mode_overlap": round(eta_mode, 6),
        "eta_x": round(eta_x, 6),
        "eta_y": round(eta_y, 6),
        "eta_clipping": round(t_clip, 6),
        "eta_spherical_aberration": round(b.strehl_sa, 6),
        "focused_wx_um": round(b.wx_mm() * 1000.0, 3),
        "focused_wy_um": round(b.wy_mm() * 1000.0, 3),
        "target_fiber_w0_um": round(w_fiber_mm * 1000.0, 3),
        "spot_offset_um": round(math.hypot(dx_mm, dy_mm) * 1000.0, 3),
    }


def trace_3d_gaussian_bench(
    bench: BenchState,
    initial_waist_um: float = 25.0,
    ambient_delta_temp_c: float = 0.0,
    thorlabs_lens_part: str | None = None,
) -> dict[str, Any]:
    """Trace the primary optical path of a BenchState in full 3D astigmatic Gaussian ABCD space.

    Uses real commercial Thorlabs NIR B-coated thick achromatic doublets from `raytracing.thorlabs`
    for collimation lenses, thick birefringent crystal dn/dT propagation, off-center aperture clipping,
    and exact 5.0 um SMF coupling breakdown at every Fiber Coupler (FC) along the beam.
    """
    pitch = float(bench.grid_pitch_mm)
    grid: dict[tuple[int, int], ComponentSpec] = {(c.x, c.y): c for c in bench.components}
    sources = [c for c in bench.components if c.type == ComponentType.PPKTP]
    if not sources:
        return {"error": "No PPKTP source on bench.", "profile": [], "couplings": []}

    src = sources[0]
    emit_dir = Direction(str(src.params.get("emit_dir", "E")))
    # Typical 810 nm SPDC beam waist inside 15 mm PPKTP crystal is ~85 um (collimated by f=100 mm lens to ~0.3-1.0 mm)
    w0_mm = float(src.params.get("waist_um", initial_waist_um)) * 1e-3
    beam = GaussianBeam3D.from_waist(w0_x_mm=w0_mm, w0_y_mm=w0_mm)

    # Crystal thermal drift from ambient + PPKTP temperature detuning
    dt_ppktp = float(src.params.get("crystal_temp_c", 25.0)) - float(src.params.get("target_temp_c", 25.0)) + ambient_delta_temp_c
    beam.apply_thick_crystal(length_mm=7.5, material="PPKTP", delta_temp_c=dt_ppktp, polarization="e")

    profile: list[dict[str, Any]] = [
        {
            "component_id": src.id,
            "type": "PPKTP",
            "z_mm": round(beam.z_mm, 2),
            "wx_mm": round(beam.wx_mm(), 4),
            "wy_mm": round(beam.wy_mm(), 4),
            "aperture_mm": 2.0,
            "x_axis_um": round(beam.x_mm * 1000.0, 2),
            "y_axis_um": round(beam.y_mm * 1000.0, 2),
            "clipping_transmission": round(beam.power_fraction, 6),
            "strehl_sa": round(beam.strehl_sa, 6),
            "thermal_phase_deg": round(beam.thermal_phase_deg, 3),
        }
    ]
    couplings: list[dict[str, Any]] = []
    lenses_used: list[dict[str, Any]] = []

    cx, cy = src.x, src.y
    cdir = emit_dir
    visited = 0
    while visited < 80:
        visited += 1
        dx, dy = cdir.delta()
        cx += dx
        cy += dy
        if not (0 <= cx < bench.width and 0 <= cy < bench.height):
            break

        # Propagate across one M6 grid cell pitch
        beam.propagate_free_space(pitch)
        comp = grid.get((cx, cy))
        if comp is None:
            # Record intermediate free-space beam envelope for smooth caustic visualization
            profile.append(
                {
                    "component_id": f"air_{cx}_{cy}",
                    "type": "FREE_SPACE",
                    "z_mm": round(beam.z_mm, 2),
                    "wx_mm": round(beam.wx_mm(), 4),
                    "wy_mm": round(beam.wy_mm(), 4),
                    "aperture_mm": 12.7,
                    "x_axis_um": round(beam.x_mm * 1000.0, 2),
                    "y_axis_um": round(beam.y_mm * 1000.0, 2),
                    "clipping_transmission": round(beam.power_fraction, 6),
                    "strehl_sa": round(beam.strehl_sa, 6),
                    "thermal_phase_deg": round(beam.thermal_phase_deg, 3),
                }
            )
            continue

        ap_r = 12.7
        if comp.type == ComponentType.LENS:
            f_mm = float(comp.params.get("focal_length_mm", 100.0))
            off_mm = float(comp.params.get("axial_offset_mm", 0.0)) + float(comp.hidden_params.get("defocus_fault_mm", 0.0))
            dec_um = float(comp.params.get("decenter_um", 0.0)) + float(comp.hidden_params.get("decenter_fault_um", 0.0))
            matched = match_thorlabs_nir_lens(f_mm, explicit_part=thorlabs_lens_part or comp.params.get("thorlabs_part"))
            if abs(off_mm) > 1e-6:
                beam.propagate_free_space(off_mm)
            l_info = beam.apply_thorlabs_lens(
                part_id=matched["part_id"],
                tilt_deg=float(comp.params.get("tilt_deg", 0.0)),
                decenter_x_um=dec_um,
            )
            ap_r = float(l_info["aperture_mm"])
            lenses_used.append({"component_id": comp.id, **l_info})
            if abs(off_mm) > 1e-6:
                beam.propagate_free_space(-off_mm)
        elif comp.type == ComponentType.BD:
            wo = float(comp.params.get("walkoff_mm", 4.0))
            mat = str(comp.params.get("material", "Calcite"))
            l_c = wo * (9.42 if mat.lower() == "calcite" else 9.90)
            ap_r = CRYSTAL_DB.get(mat, CRYSTAL_DB["Calcite"])["aperture_radius_mm"]
            beam.apply_thick_crystal(length_mm=l_c, material=mat, delta_temp_c=ambient_delta_temp_c, polarization="e", aperture_radius_mm=ap_r)
        elif comp.type in (ComponentType.PBS, ComponentType.BS):
            beam.apply_thick_crystal(length_mm=25.4, material="BK7", delta_temp_c=ambient_delta_temp_c, polarization="o", aperture_radius_mm=12.7)
        elif comp.type == ComponentType.MIRROR:
            pitch_m = float(comp.params.get("tip_tilt_mrad", 0.0)) + float(comp.hidden_params.get("tilt_fault_mrad", 0.0))
            yaw_m = float(comp.params.get("yaw_tilt_mrad", 0.0)) + float(comp.hidden_params.get("yaw_fault_mrad", 0.0))
            beam.apply_mirror_tilt(pitch_mrad=pitch_m, yaw_mrad=yaw_m, aperture_radius_mm=12.7)
            orient = str(comp.params.get("orientation", "/"))
            refl_map = {
                (Direction.E, "/"): Direction.N,
                (Direction.N, "/"): Direction.E,
                (Direction.W, "/"): Direction.S,
                (Direction.S, "/"): Direction.W,
                (Direction.E, "\\"): Direction.S,
                (Direction.S, "\\"): Direction.E,
                (Direction.W, "\\"): Direction.N,
                (Direction.N, "\\"): Direction.W,
            }
            cdir = refl_map.get((cdir, orient), cdir)
        elif comp.type in (ComponentType.HWP, ComponentType.QWP, ComponentType.DM, ComponentType.IF):
            # 1-inch optic clear aperture clipping
            t_c = circular_aperture_transmission(beam.wx_mm(), beam.wy_mm(), beam.x_mm, beam.y_mm, 12.7)
            beam.power_fraction *= t_c
        elif comp.type == ComponentType.FC:
            ap_r = 4.0
            ax = float(comp.params.get("align_x_um", comp.params.get("offset_um", 0.0))) + float(comp.hidden_params.get("offset_x_um", 0.0))
            ay = float(comp.params.get("align_y_um", 0.0)) + float(comp.hidden_params.get("offset_y_um", 0.0))
            at = float(comp.params.get("align_tilt_mrad", 0.0)) + float(comp.hidden_params.get("offset_tilt_mrad", 0.0))
            f_col = float(comp.params.get("collimator_f_mm", comp.params.get("coupler_f_mm", 11.0)))
            c_res = compute_smf_coupling_3d(beam, f_col_mm=f_col, mfd_um=5.0, align_x_um=ax, align_y_um=ay, align_tilt_mrad=at)
            couplings.append({"component_id": comp.id, "z_mm": round(beam.z_mm, 2), **c_res})
        elif comp.type == ComponentType.APD:
            profile.append(
                {
                    "component_id": comp.id,
                    "type": "APD",
                    "z_mm": round(beam.z_mm, 2),
                    "wx_mm": round(beam.wx_mm(), 4),
                    "wy_mm": round(beam.wy_mm(), 4),
                    "aperture_mm": 4.0,
                    "x_axis_um": round(beam.x_mm * 1000.0, 2),
                    "y_axis_um": round(beam.y_mm * 1000.0, 2),
                    "clipping_transmission": round(beam.power_fraction, 6),
                    "strehl_sa": round(beam.strehl_sa, 6),
                    "thermal_phase_deg": round(beam.thermal_phase_deg, 3),
                }
            )
            break

        profile.append(
            {
                "component_id": comp.id,
                "type": comp.type.value,
                "z_mm": round(beam.z_mm, 2),
                "wx_mm": round(beam.wx_mm(), 4),
                "wy_mm": round(beam.wy_mm(), 4),
                "aperture_mm": ap_r,
                "x_axis_um": round(beam.x_mm * 1000.0, 2),
                "y_axis_um": round(beam.y_mm * 1000.0, 2),
                "clipping_transmission": round(beam.power_fraction, 6),
                "strehl_sa": round(beam.strehl_sa, 6),
                "thermal_phase_deg": round(beam.thermal_phase_deg, 3),
            }
        )

    # Compute actionable mode-matching recommendation for the lab experimentalist
    w_end_mm = 0.5 * (beam.wx_mm() + beam.wy_mm())
    # Ideal coupler focal length f_opt = (pi * w_beam * w_fiber) / lambda
    f_col_opt_mm = (math.pi * w_end_mm * 2.5e-3) / LAMBDA_810_MM
    first_eta = couplings[0]["eta_total"] if couplings else 0.0
    mode_advice = (
        f"末端光斑半径 w≈{w_end_mm:.2f} mm（像散比 {beam.astigmatism_ratio():.3f}）："
        f"匹配 780HP 单模光纤 (MFD=5.0 μm) 的最优非球面耦合透镜焦距为 f_col ≈ {f_col_opt_mm:.1f} mm；"
        + (
            f"当前耦合效率 {first_eta*100:.1f}% 偏低，建议检查准直透镜距 PPKTP 晶体距离是否等于其焦距 f 并微调耦合器 Z 轴。"
            if couplings and first_eta < 0.70
            else "当前模式匹配良好。"
            if couplings
            else "当前光路末端未放置光纤耦合器 (FC)。"
        )
    )

    return {
        "backend": f"raytracing {rt.__version__} (Thorlabs Thick-Doublet ABCD) + Exact 2D SMF Overlap",
        "wavelength_nm": 810.0,
        "initial_waist_um": round(w0_mm * 1000.0, 1),
        "ambient_delta_temp_c": ambient_delta_temp_c,
        "total_length_mm": round(beam.z_mm, 2),
        "final_wx_mm": round(beam.wx_mm(), 4),
        "final_wy_mm": round(beam.wy_mm(), 4),
        "astigmatism_ratio": round(beam.astigmatism_ratio(), 4),
        "cumulative_clipping": round(beam.power_fraction, 6),
        "cumulative_strehl_sa": round(beam.strehl_sa, 6),
        "cumulative_thermal_phase_deg": round(beam.thermal_phase_deg, 3),
        "recommended_coupler_f_mm": round(f_col_opt_mm, 2),
        "mode_matching_advice": mode_advice,
        "thorlabs_lenses_used": lenses_used,
        "thorlabs_catalog": list_thorlabs_nir_lenses(),
        "couplings": couplings,
        "profile": profile,
    }
