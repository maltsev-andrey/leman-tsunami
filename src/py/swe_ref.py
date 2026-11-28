#!/usr/bin/env python3
"""leman-tsunami, Phase 2: CPU reference solver for the 2D shallow water equations.

Scheme: Kurganov-Petrova central-upwind (2nd order, positivity preserving),
with wet/dry shore treatment:
  - dry cells reconstruct the surface along the bottom (no phantom water)
  - interface bathymetry is clamped to the cell's reconstructed surface
    (Liang/Audusse-type), which keeps "lake at rest" exact also at shores
Time integration: SSP-RK2. Boundaries: reflective walls.

References:
  Kurganov, Petrova, Commun. Math. Sci. 5 (2007)
  Audusse et al., SIAM J. Sci. Comput. 25 (2004)
  Liang, Marche, Adv. Water Resour. 32 (2009)

State: w = h + B (free surface), qx = h*u, qy = h*v.
Bathymetry B at cell centers; interface values are arithmetic means.
This module is the ground truth for the CUDA port (Phase 3): float64,
same discretization, no shortcuts.
"""

import numpy as np

G = 9.81
THETA = 1.3          # generalized minmod parameter
H_DRY = 5e-2         # m; below this velocities are zeroed (thin films on
                     # 50-100 m cells carry no momentum; 1 mm invited
                     # runaway q/h velocities during violent run-up)
U_MAX = 50.0         # m/s; hard safety cap on flow speed
H_EMPTY = 1e-10      # m; below this a cell is EMPTY (bottom-following
                     # reconstruction and thin-wall blocking apply)
CFL = 0.4


def minmod_slope(q, axis):
    """Generalized minmod slope along `axis`; zero at the outermost cells."""
    d = np.diff(q, axis=axis)
    if axis == 0:
        a, b = d[:-1, :], d[1:, :]
    else:
        a, b = d[:, :-1], d[:, 1:]
    s = np.zeros_like(q)
    mm = np.where(
        (a > 0) & (b > 0), np.minimum.reduce([THETA * a, 0.5 * (a + b), THETA * b]),
        np.where((a < 0) & (b < 0),
                 np.maximum.reduce([THETA * a, 0.5 * (a + b), THETA * b]), 0.0))
    if axis == 0:
        s[1:-1, :] = mm
    else:
        s[:, 1:-1] = mm
    return s


def desingularize(q, h):
    """Velocity from momentum, safe at small depth, speed-capped."""
    u = np.zeros_like(q)
    wet = h > H_DRY
    u[wet] = q[wet] / h[wet]
    return np.clip(u, -U_MAX, U_MAX)


class Solver:
    def __init__(self, B, dx, dy, w0=None, qx0=None, qy0=None,
                 n_manning=0.0):
        """B: bathymetry at cell centers (ny, nx); dx, dy in meters.
        n_manning: Manning bottom-friction coefficient (0 = off)."""
        self.n_manning = float(n_manning)
        self.dx, self.dy = float(dx), float(dy)
        self.ny, self.nx = B.shape
        ng = self.ng = 2

        # KP07 geometry: bathymetry at cell CORNERS, interface midpoints are
        # corner averages, cell centers are 4-corner averages. This makes
        # 0.5*(BxL+BxR) == 0.5*(ByB+ByT) == Bc identically, so wet/dry
        # classification is consistent between the x and y sweeps.
        Bp = np.pad(B.astype(np.float64), ng + 1, mode="symmetric")
        Bk = 0.25 * (Bp[:-1, :-1] + Bp[:-1, 1:] + Bp[1:, :-1] + Bp[1:, 1:])
        # Bk: corners, shape (ny+2ng+1, nx+2ng+1)
        self.Bxf = 0.5 * (Bk[:-1, :] + Bk[1:, :])    # x-interfaces (ny_p, nx_p+1)
        self.Byf = 0.5 * (Bk[:, :-1] + Bk[:, 1:])    # y-interfaces (ny_p+1, nx_p)
        self.Bc = 0.5 * (self.Bxf[:, :-1] + self.Bxf[:, 1:])

        Bc_in = self.Bc[ng:-ng, ng:-ng]
        self.w = np.maximum(w0 if w0 is not None else Bc_in, Bc_in).astype(float)
        self.qx = np.zeros_like(self.w) if qx0 is None else qx0.astype(float)
        self.qy = np.zeros_like(self.w) if qy0 is None else qy0.astype(float)
        self.t = 0.0
        self._amax = 0.0

    # -- boundary conditions ----------------------------------------------
    def _pad(self, w, qx, qy):
        """Reflective walls: mirror w and tangential momentum, negate the
        wall-normal momentum. Ghost bathymetry is edge-replicated, so a
        lake at rest stays exactly balanced."""
        ng = self.ng
        # 'symmetric' puts the mirror plane ON the boundary interface, so
        # the wall flux of a mirrored state cancels exactly (no mass leak;
        # numpy 'reflect' would mirror about the edge cell CENTER instead).
        wp = np.pad(w, ng, mode="symmetric")
        qxp = np.pad(qx, ng, mode="symmetric")
        qyp = np.pad(qy, ng, mode="symmetric")
        qxp[:, :ng] *= -1.0
        qxp[:, -ng:] *= -1.0
        qyp[:ng, :] *= -1.0
        qyp[-ng:, :] *= -1.0
        return wp, qxp, qyp

    # -- one directional sweep (along the LAST axis) ------------------------
    def _sweep(self, wp, qn, qt, Bf, Bc_dir, d, dt):
        """Flux divergence + bed source along axis 1.
        qn: momentum normal to the interfaces, qt: transverse momentum.
        Returns (dH0, dHn, dHt) on interior columns (rows kept padded),
        S (full cell grid) and the max wave speed."""
        ng = self.ng
        n = wp.shape[1] - 2 * ng
        BL, BR = Bf[:, :-1], Bf[:, 1:]
        dry = (wp - Bc_dir) <= H_EMPTY

        # surface reconstruction. No KP positivity redistribution here:
        # non-negative interface depths are guaranteed by clamping the
        # interface bottom below (Liang/Audusse style), and redistribution
        # would skew the opposite face of cells pinned against a shore.
        sw = minmod_slope(wp, 1)
        wE = wp + 0.5 * sw
        wW = wp - 0.5 * sw
        # empty cells: surface follows the bottom -> zero interface depth
        wE = np.where(dry, BR, wE)
        wW = np.where(dry, BL, wW)

        # shore fix: interface bottom never above the cell's own surface
        BLc = np.minimum(BL, wW)
        BRc = np.minimum(BR, wE)
        hW = np.maximum(wW - BLc, 0.0)
        hE = np.maximum(wE - BRc, 0.0)

        sqn = minmod_slope(qn, 1)
        sqt = minmod_slope(qt, 1)
        qnE = np.where(dry, 0.0, qn + 0.5 * sqn)
        qnW = np.where(dry, 0.0, qn - 0.5 * sqn)
        qtE = np.where(dry, 0.0, qt + 0.5 * sqt)
        qtW = np.where(dry, 0.0, qt - 0.5 * sqt)

        # interface k: left state = cell k east side, right = cell k+1 west side
        hL, hR = hE[:, :-1], hW[:, 1:]
        uL = desingularize(qnE[:, :-1], hL)
        uR = desingularize(qnW[:, 1:], hR)
        vL = desingularize(qtE[:, :-1], hL)
        vR = desingularize(qtW[:, 1:], hR)
        qnL, qnR = hL * uL, hR * uR
        qtL, qtR = hL * vL, hR * vR

        cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
        ap = np.maximum.reduce([uL + cL, uR + cR, np.zeros_like(uL)])
        am = np.minimum.reduce([uL - cL, uR - cR, np.zeros_like(uL)])
        denom = ap - am
        inv = np.where(denom > 1e-12, 1.0 / np.where(denom > 1e-12, denom, 1.0), 0.0)

        def cuflux(FL, FR, UL, UR):
            return (ap * FL - am * FR + ap * am * (UR - UL)) * inv

        H0 = cuflux(qnL, qnR, hL, hR)
        Hn = cuflux(qnL * uL + 0.5 * G * hL * hL,
                    qnR * uR + 0.5 * G * hR * hR, qnL, qnR)
        Ht = cuflux(qnL * vL, qnR * vR, qtL, qtR)

        # thin-wall blocking: a dry cell whose CENTER is above the wet
        # neighbour's surface acts as a reflective wall (pressure flux only).
        # Keeps "lake at rest" exact at partially submerged shores; the wall
        # opens as soon as the surface rises above the dry cell's center.
        BcL_c, BcR_c = Bc_dir[:, :-1], Bc_dir[:, 1:]
        dryL, dryR = dry[:, :-1], dry[:, 1:]
        block = (dryR & (BcR_c > wE[:, :-1])) | (dryL & (BcL_c > wW[:, 1:]))
        H0 = np.where(block, 0.0, H0)
        Ht = np.where(block, 0.0, Ht)
        # one-sided pressure at a wall: each cell sees only its own water
        Hn_m = np.where(block, 0.5 * G * hL * hL, Hn)   # seen by the left cell
        Hn_p = np.where(block, 0.5 * G * hR * hR, Hn)   # seen by the right cell
        amax = float(max(ap.max(), -am.min())) if ap.size else 0.0

        # donor-cell limiter: a cell may export at most half of its mass
        # per direction per step, so draining shore cells cannot go negative
        # (interface depths on a slope exceed the cell-mean depth).
        if dt > 0.0:
            h_cell = np.maximum(wp - Bc_dir, 0.0)
            cap_L = 0.5 * h_cell[:, :-1] * d / dt      # donor on the left
            cap_R = 0.5 * h_cell[:, 1:] * d / dt       # donor on the right
            scale = np.ones_like(H0)
            out = H0 > 0.0
            scale[out] = np.minimum(1.0, cap_L[out] / H0[out])
            inn = H0 < 0.0
            scale[inn] = np.minimum(1.0, cap_R[inn] / (-H0[inn]))
            H0 = H0 * scale
            Hn_m = Hn_m * scale
            Hn_p = Hn_p * scale
            Ht = Ht * scale

        # well-balanced bed source (uses the clamped interface bottoms)
        S = -G * 0.5 * (hE + hW) * (BRc - BLc) / d

        def div(H):
            return (H[:, ng:ng + n] - H[:, ng - 1:ng - 1 + n]) / d

        # cell j: right interface j (cell is LEFT side -> Hn_m),
        #         left interface j-1 (cell is RIGHT side -> Hn_p)
        dHn = (Hn_m[:, ng:ng + n] - Hn_p[:, ng - 1:ng - 1 + n]) / d
        return div(H0), dHn, div(Ht), S, amax

    # -- semidiscrete RHS ---------------------------------------------------
    def _rhs(self, w, qx, qy, dt=0.0):
        ng = self.ng
        wp, qxp, qyp = self._pad(w, qx, qy)
        d0x, dnx, dtx, Sx, ax = self._sweep(
            wp, qxp, qyp, self.Bxf, self.Bc, self.dx, dt)
        d0y, dny, dty, Sy, ay = self._sweep(
            wp.T, qyp.T, qxp.T, self.Byf.T, self.Bc.T, self.dy, dt)
        self._amax = max(ax, ay)

        ri = slice(ng, ng + self.ny)
        ci = slice(ng, ng + self.nx)
        dw = -(d0x[ri, :] + d0y[ci, :].T)
        dqx = -(dnx[ri, :] + dty[ci, :].T) + Sx[ri, ci]
        dqy = -(dtx[ri, :] + dny[ci, :].T) + Sy.T[ri, ci]
        return dw, dqx, dqy

    def _clamp(self, w, qx, qy, dt=0.0):
        """Positivity clamp + (when dt > 0 and enabled) semi-implicit
        Manning friction:  q /= 1 + dt g n^2 |u| / h^(4/3)."""
        ng = self.ng
        Bc = self.Bc[ng:-ng, ng:-ng]
        h = w - Bc
        w = np.where(h < 0.0, Bc, w)
        h = np.maximum(w - Bc, 0.0)
        dry = h <= H_DRY
        qx = np.where(dry, 0.0, qx)
        qy = np.where(dry, 0.0, qy)
        if self.n_manning > 0.0 and dt > 0.0:
            hs = np.where(dry, 1.0, h)
            u = desingularize(qx, h)
            v = desingularize(qy, h)
            spd = np.sqrt(u * u + v * v)
            fac = 1.0 + dt * G * self.n_manning ** 2 * spd / hs ** (4.0 / 3.0)
            qx = np.where(dry, 0.0, qx / fac)
            qy = np.where(dry, 0.0, qy / fac)
        return w, qx, qy

    def max_dt(self):
        if self._amax <= 0.0:
            return 1e-2
        return CFL * min(self.dx, self.dy) / self._amax

    def step(self, dt=None):
        """One SSP-RK2 step; returns the dt used."""
        if self._amax <= 0.0:
            self._rhs(self.w, self.qx, self.qy)   # bootstrap wave speeds
        if dt is None:
            dt = self.max_dt()
        k1 = self._rhs(self.w, self.qx, self.qy, dt)
        dt = min(dt, self.max_dt())               # never exceed fresh CFL
        w1, qx1, qy1 = self._clamp(self.w + dt * k1[0],
                                   self.qx + dt * k1[1],
                                   self.qy + dt * k1[2], dt)
        k2 = self._rhs(w1, qx1, qy1, dt)
        self.w, self.qx, self.qy = self._clamp(
            0.5 * (self.w + w1 + dt * k2[0]),
            0.5 * (self.qx + qx1 + dt * k2[1]),
            0.5 * (self.qy + qy1 + dt * k2[2]), dt)
        self.t += dt
        return dt

    def run(self, t_end, callback=None, callback_every=0.0):
        next_cb = self.t
        while self.t < t_end - 1e-12:
            if callback is not None and self.t >= next_cb:
                callback(self)
                next_cb += callback_every
            dt = min(self.max_dt(), t_end - self.t) if self._amax > 0 else None
            self.step(dt)
        if callback is not None:
            callback(self)

    @property
    def h(self):
        ng = self.ng
        return np.maximum(self.w - self.Bc[ng:-ng, ng:-ng], 0.0)


def stoker_solution(x, t, x0, hl, hr):
    """Analytical Stoker dam-break solution (wet-wet, flat bottom, u=0)."""
    cl = np.sqrt(G * hl)

    def f(hm):
        um_rar = 2.0 * (cl - np.sqrt(G * hm))
        um_shk = (hm - hr) * np.sqrt(0.5 * G * (hm + hr) / (hm * hr))
        return um_rar - um_shk

    lo, hi = hr * (1 + 1e-12), hl * (1 - 1e-12)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    hm = 0.5 * (lo + hi)
    cm = np.sqrt(G * hm)
    um = 2.0 * (cl - cm)
    S = hm * um / (hm - hr)          # shock speed (right state at rest)

    xi = (x - x0) / max(t, 1e-300)
    h = np.empty_like(x, dtype=float)
    h[xi <= -cl] = hl
    fan = (xi > -cl) & (xi < um - cm)
    c = (2.0 * cl - xi[fan]) / 3.0
    h[fan] = c * c / G
    mid_zone = (xi >= um - cm) & (xi < S)
    h[mid_zone] = hm
    h[xi >= S] = hr
    return h
