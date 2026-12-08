"""Batched torch port of the studio car model (supermimic_paket/motion_studio/backend/car_dynamics.py.simulate), one
car per env on the GPU, stepped once per 50 Hz control frame: same engine / clutch stick-slip / gearbox / two axles /
Pacejka tyres / planar body, same constants. For the high-level controller's reward (speed, yaw rate, stall) inside
the training loop; car_dynamics stays the reference (check: ``python -m myo_core.supermimic.car_torch``).

controls (N, 7) in car_dynamics.KEYS order (eval_car.KEYS): steer, gas, brake, clutch, gear_fore, gear_side, handbrake.
"""
from __future__ import annotations

import math
import shutil

import torch

GEARS = ("1", "2", "3", "4", "5", "6", "R")


def _interp(x, xp, fp):
    i = torch.searchsorted(xp, x.contiguous()).clamp(1, len(xp) - 1)
    x0, x1, f0, f1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    w = ((x - x0) / (x1 - x0)).clamp(0, 1)
    return f0 + w * (f1 - f0)


class Car:
    def __init__(self, n, gears, veh, device, substeps=40, dt=0.02, compile=True):
        V = self.V = veh
        self.n, self.dev, self.sub, self.dt = n, device, substeps, dt / substeps
        tc = torch.tensor(V["torque_curve"], dtype=torch.float32, device=device)
        self.tc_x, self.tc_y = tc[:, 0].contiguous(), tc[:, 1].contiguous()
        # gate positions (side, fore) per gear in GEARS order, ratio per gear (index len(GEARS) = neutral, ratio 0)
        self.g_side = torch.tensor([gears[g][0] for g in GEARS], device=device)
        self.g_fore = torch.tensor([gears[g][1] for g in GEARS], device=device)
        self.ratio = torch.tensor([V["gear_ratios"][g] * V["final_drive"] for g in GEARS] + [0.0], device=device)
        self.C, self.B, self.mu = V["tyre_C"], V["tyre_B"], V["mu"]
        self.sig_peak = math.tan(math.pi / (2 * self.C)) / self.B
        z = lambda: torch.zeros(n, device=device)  # noqa: E731
        self.X, self.Y, self.psi, self.vx, self.vy, self.rr = z(), z(), z(), z(), z(), z()
        self.wf, self.wr, self.we, self.ax_f = z(), z(), z(), z()
        self.running = torch.ones(n, dtype=torch.bool, device=device)
        self.locked = torch.zeros(n, dtype=torch.bool, device=device)
        self.gear = torch.full((n,), len(GEARS), dtype=torch.long, device=device)
        self.eng = z()
        # on the CPU only with a C++ compiler on PATH (inductor; MSVC: run from a vcvars64 shell)
        self._sub_c = torch.compile(self._sub, dynamic=False) if compile and (str(device) != "cpu" or shutil.which("cl")) else self._sub

    def reset(self, ids, v=0.0, rpm=None, running=True, x=0.0, y=0.0, yaw=0.0):
        """ids: env indices; the other arguments scalars or (len(ids),) tensors (as car_dynamics' start dict)."""
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev).expand(len(ids))  # noqa: E731
        v = f(v)
        self.X[ids], self.Y[ids], self.psi[ids], self.vx[ids] = f(x), f(y), f(yaw), v
        self.vy[ids] = 0.0
        self.rr[ids] = 0.0
        self.wf[ids] = self.wr[ids] = v / self.V["wheel_radius"]
        self.we[ids] = f(self.V["idle_rpm"] if rpm is None else rpm) * math.pi / 30
        self.running[ids] = torch.as_tensor(running, device=self.dev).expand(len(ids))
        self.locked[ids] = False
        self.ax_f[ids] = 0.0
        self.gear[ids] = -1  # unknown: no gear-change event on the first frame (car_dynamics: prev_gear None)

    FIELDS = ("X", "Y", "psi", "vx", "vy", "rr", "wf", "wr", "we", "ax_f", "running", "locked", "gear")

    def get(self):
        return {k: getattr(self, k).clone() for k in self.FIELDS}

    def set(self, ids, st):
        """write a state dict (each (len(ids),)) into envs ids."""
        for k in self.FIELDS:
            getattr(self, k)[ids] = st[k]

    @property
    def v(self):
        sp = torch.hypot(self.vx, self.vy)
        return torch.where(sp > 1e-6, torch.copysign(sp, self.vx), torch.zeros_like(sp))

    @property
    def rpm(self):
        return self.we * 30 / math.pi

    def _gear(self, fore, side):
        g = torch.full_like(self.gear, len(GEARS))
        ok = fore.abs() >= 0.85
        for k in range(len(GEARS) - 1, -1, -1):  # first match in GEARS order wins -> assign in reverse
            hit = ok & ((side - self.g_side[k]).abs() < 0.3) & (fore * self.g_fore[k] > 0) & (self.g_fore[k] != 0)
            g = torch.where(hit, k, g)
        return g

    def _tyre(self, s):
        return self.mu * torch.sin(self.C * torch.atan(self.B * s))

    def _axle(self, omega, vl, vlat, fz):
        rw, vmin = self.V["wheel_radius"], self.V["slip_vmin"]
        den = vl.abs().clamp(min=vmin)
        sx, sy = (omega * rw - vl) / den, -vlat / den
        sg = torch.hypot(sx, sy)
        small = sg < 1e-9
        sgs = torch.where(small, torch.ones_like(sg), sg)
        f = self._tyre(sgs) * fz
        fx, fy = f * sx / sgs, f * sy / sgs
        sx2 = sx + 1e-3 * rw / den
        sg2 = torch.hypot(sx2, sy)
        fx2 = self._tyre(sg2) * fz * sx2 / sg2
        dfx = (fx2 - fx) / 1e-3
        k0 = self.mu * self.C * self.B * fz * rw / den
        zero = torch.zeros_like(fx)
        return (torch.where(small, zero, fx), torch.where(small, zero, fy), torch.where(small, k0, dfx),
                torch.where(small, zero, sg))

    def _wheel(self, omega, J, T_ext, fx, dfx, Tb):
        dt, rw = self.dt, self.V["wheel_radius"]
        k = (dfx * rw).clamp(min=0)
        T_free = T_ext - fx * rw
        den = J + dt * k
        free = omega + dt * T_free / den
        rest = omega.abs() < 1e-6
        sgn = lambda x: torch.where(x >= 0, 1.0, -1.0)  # noqa: E731  math.copysign(1, 0.0) = +1
        at_rest = torch.where(T_free.abs() <= Tb, torch.zeros_like(omega), omega + dt * (T_free - sgn(T_free) * Tb) / den)
        om = omega + dt * (T_free - sgn(omega) * Tb) / den
        moving = torch.where(om * omega < 0, torch.zeros_like(om), om)
        return torch.where(Tb > 0, torch.where(rest, at_rest, moving), free)

    def _sub(self, S, F):
        """one substep (torch.compile'd: ~150 tiny kernels otherwise)."""
        V, dt = self.V, self.dt
        m, rw, L = V["mass"], V["wheel_radius"], V["wheelbase"]
        la = L * V["rear_share"]
        lb, h, Iz, Je = L - la, V["cg_height"], V["yaw_inertia"], V["engine_inertia"]
        Jf, Jr, eff = V["axle_inertia_front"], V["axle_inertia_rear"], V["driveline_eff"]
        w_idle, w_stall, w_lim = (V[k] * math.pi / 30 for k in ("idle_rpm", "stall_rpm", "limit_rpm"))
        d0, d1 = V["engine_drag_nm"]
        X, Y, psi, vx, vy, rr, wf, wr, we, ax_f, running, locked, stall, overrev = S
        gas, brake, hb, cd, sd, request, thr, G, Gs, cap_k, cap_s, eng = F
        rpm = we * 30 / math.pi
        full = _interp(rpm, self.tc_x, self.tc_y)
        Te = torch.minimum(request, thr * V["limit_rpm"] / rpm.clamp(min=1.0)) * full
        Te = torch.where(we > w_lim, torch.zeros_like(Te), Te)
        drag = (d0 + d1 * rpm) * (1.0 - gas)
        Te_on = torch.maximum(Te, torch.minimum(full, drag + V["idle_gain"] * (w_idle - we))) - drag
        Te_off = torch.where(we > 0.5, -(d0 + d1 * rpm), torch.zeros_like(rpm))
        Te = torch.where(running, Te_on, Te_off)
        fzf = (m * 9.81 * lb / L - m * ax_f * h / L).clamp(min=0)
        fzr = (m * 9.81 * la / L + m * ax_f * h / L).clamp(min=0)
        vlf = vx * cd + (vy + la * rr) * sd
        vtf = -vx * sd + (vy + la * rr) * cd
        vlr, vtr = vx, vy - lb * rr
        fxf, fyf, dff, _ = self._axle(wf, vlf, vtf, fzf)
        fxr, fyr, dfr, _ = self._axle(wr, vlr, vtr, fzr)
        vmin = V["slip_vmin"]
        kf = (wf * rw - vlf) / vlf.abs().clamp(min=vmin)
        kr = (wr * rw - vlr) / vlr.abs().clamp(min=vmin)
        Tbf = brake * V["brake_torque"] * V["brake_front"]
        Tbr = brake * V["brake_torque"] * (1.0 - V["brake_front"])
        if V["abs"]:
            fast = vx.abs() > 2.0
            Tbf = torch.where(fast & (kf < -1.3 * self.sig_peak), 0.25 * Tbf, Tbf)
            Tbr = torch.where(fast & (kr < -1.3 * self.sig_peak), 0.25 * Tbr, Tbr)
        Tbr = Tbr + hb * V["handbrake_torque"]
        # ---- clutch: locked branch, then the slipping branch for the rest (from the unchanged wr, we)
        locked = locked & (cap_k > 0)
        wr_l = self._wheel(wr, Jr + Je * G * G, Te * G * eff, fxr, dfr, Tbr)
        keep = locked & ((Te - Je * G * (wr_l - wr) / dt).abs() <= cap_s)
        slip = we - G * wr
        Tc = torch.where((cap_k > 0) & (slip.abs() > 1e-9), torch.copysign(cap_k, slip), torch.zeros_like(slip))
        wr_u = self._wheel(wr, torch.full_like(wr, Jr), Tc * G * eff, fxr, dfr, Tbr)
        we_u = torch.where(running | (we > 0), (we + dt * (Te - Tc) / Je).clamp(min=0), we)
        slip_new = we_u - G * wr_u
        Jref = Je * G * G
        wc = (Jref * we_u / Gs + Jr * wr_u) / (Jref + Jr)
        sgn_wc = torch.where(wc >= 0, 1.0, -1.0)
        a_ax = (Te * G * eff - fxr * rw - torch.where(wc.abs() > 1e-6, Tbr, torch.zeros_like(Tbr)) * sgn_wc) / (Jr + Jref)
        lock_now = (cap_k > 0) & ((slip_new * slip <= 0) | (slip_new.abs() < 0.3)) & ((Te - Je * G * a_ax).abs() <= cap_s)
        wr_u = torch.where(lock_now, wc, wr_u)
        we_u = torch.where(lock_now, (G * wc).clamp(min=0), we_u)
        wr = torch.where(keep, wr_l, wr_u)
        we = torch.where(keep, (G * wr_l).clamp(min=0), we_u)
        locked = keep | lock_now
        wf = self._wheel(wf, torch.full_like(wf, Jf), torch.zeros_like(wf), fxf, dff, Tbf)
        st = running & (we < w_stall)
        stall |= st
        running = running & ~st
        overrev |= (G != 0) & (eng > 0.8) & ((G * wr).abs() > w_lim * 1.08)
        Fx = fxf * cd - fyf * sd + fxr
        Fy = fxf * sd + fyf * cd + fyr
        Mz = la * (fxf * sd + fyf * cd) - lb * fyr
        Fx = Fx - 0.5 * V["air_density"] * V["cda"] * vx * vx.abs() - V["roll_coef"] * m * 9.81 * torch.tanh(vx / 0.2)
        ax_b, ay_b = Fx / m, Fy / m
        vx_n = vx + dt * (ax_b + vy * rr)
        vy = vy + dt * (ay_b - vx_n * rr)  # car_dynamics updates vx first and uses the new vx here
        vx = vx_n
        rr = rr + dt * Mz / Iz
        vx = torch.where((vx.abs() < 0.02) & (wf.abs() < 1e-6) & (wr.abs() < 1e-6) & (Fx.abs() < 50), torch.zeros_like(vx), vx)
        ax_f = ax_f + (ax_b - ax_f) * min(1.0, dt / 0.05)
        X = X + dt * (vx * torch.cos(psi) - vy * torch.sin(psi))
        Y = Y + dt * (vx * torch.sin(psi) + vy * torch.cos(psi))
        psi = psi + dt * rr
        return (X, Y, psi, vx, vy, rr, wf, wr, we, ax_f, running, locked, stall, overrev)

    def step(self, c):
        """c (N, 7) controls for the next frame. Returns dict of per-env bool events of this frame."""
        V, dt = self.V, self.dt
        m, rw, L = V["mass"], V["wheel_radius"], V["wheelbase"]
        la = L * V["rear_share"]
        lb, h, Iz, Je = L - la, V["cg_height"], V["yaw_inertia"], V["engine_inertia"]
        Jf, Jr, eff = V["axle_inertia_front"], V["axle_inertia_rear"], V["driveline_eff"]
        w_idle, w_stall, w_lim = (V[k] * math.pi / 30 for k in ("idle_rpm", "stall_rpm", "limit_rpm"))
        d0, d1 = V["engine_drag_nm"]
        steer, gas, brake, clutch, fore, side, hb = c.unbind(-1)
        e = ((V["clutch_free"] - clutch) / max(V["clutch_free"] - V["clutch_full"], 1e-6)).clamp(0, 1)
        eng = self.eng = e * e
        gi = self._gear(fore, side)
        G = self.ratio[gi]
        changed = (gi != self.gear) & (gi != len(GEARS)) & (self.gear >= 0)
        mism = torch.where(self.running, (self.we - self.wr * G).abs(), (self.wr * G).abs()) * 30 / math.pi
        ev = dict(gear_no_clutch=changed & (eng > 0.15) & (mism > 300),
                  wrong_direction=changed & (((gi == GEARS.index("R")) & (self.vx > 1.0)) | ((gi != GEARS.index("R")) & (self.vx < -1.0))))
        self.gear = gi
        delta = steer / V["steering_ratio"]
        cd, sd = torch.cos(delta), torch.sin(delta)
        g = gas.clamp(0, 1)
        request = 1.0 - (1.0 - g) ** 2.2
        thr = g ** 1.3
        cap_k = torch.where(G != 0, V["clutch_max_nm"] * eng, torch.zeros_like(eng))
        cap_s = V["static_factor"] * cap_k
        Gs = torch.where(G != 0, G, torch.ones_like(G))
        stall = torch.zeros_like(self.running)
        overrev = torch.zeros_like(self.running)
        X, Y, psi, vx, vy, rr = self.X, self.Y, self.psi, self.vx, self.vy, self.rr
        wf, wr, we, ax_f, running, locked = self.wf, self.wr, self.we, self.ax_f, self.running, self.locked
        S = (X, Y, psi, vx, vy, rr, wf, wr, we, ax_f, running, locked, stall, overrev)
        F = (gas, brake, hb, cd, sd, request, thr, G, Gs, cap_k, cap_s, eng)
        for _ in range(self.sub):
            S = self._sub_c(S, F)
        X, Y, psi, vx, vy, rr, wf, wr, we, ax_f, running, locked, stall, overrev = S
        self.X, self.Y, self.psi, self.vx, self.vy, self.rr = X, Y, psi, vx, vy, rr
        self.wf, self.wr, self.we, self.ax_f, self.running, self.locked = wf, wr, we, ax_f, running, locked
        ev.update(stall=stall, overrev=overrev)
        return ev


def _check():
    """torch vs car_dynamics on the reference controls of every studio clip."""
    import json
    import sys

    import numpy as np

    from .eval_car import KEYS, STUDIO, drive
    sys.path.insert(0, str(STUDIO / "backend"))
    import car_dynamics as CD  # noqa: PLC0415
    rig = json.load(open(STUDIO / "assets/car/bmw_m3_e92/rig.json"))
    V = dict(CD.DEFAULT_VEHICLE, **(rig.get("vehicle") or {}))
    files = sorted((STUDIO / "exports/driver").glob("*.npz"))
    clips = [np.load(f, allow_pickle=True) for f in files]
    n, T = len(clips), max(len(z["car_controls"]) for z in clips)
    car = Car(n, rig["controls"]["gear"]["gears"], V, "cuda:0")
    C = np.zeros((n, T, 7), np.float32)
    for i, z in enumerate(clips):
        cc = np.asarray(z["car_controls"], np.float32)
        C[i, :len(cc)], C[i, len(cc):] = cc, cc[-1]
    car.reset(torch.arange(n), v=torch.tensor([float(z["car_v"][0]) for z in clips]),
              rpm=torch.tensor([float(z["car_rpm"][0]) for z in clips]),
              running=torch.tensor([bool(z["car_rpm"][0] > 400) for z in clips]))
    Ct = torch.tensor(C, device="cuda:0")
    import time
    vs, rs, st = [car.v.cpu().numpy()], [car.rpm.cpu().numpy()], np.zeros(n, bool)
    t0 = time.time()
    for t in range(1, T):
        ev = car.step(Ct[:, t])
        st |= ev["stall"].cpu().numpy()
        vs.append(car.v.cpu().numpy())
        rs.append(car.rpm.cpu().numpy())
    print(f"torch: {T} Frames x {n} Autos in {time.time() - t0:.1f} s (inkl. Kompilieren)")
    vs, rs = np.stack(vs, 1), np.stack(rs, 1)
    worst = 0.0
    for i, (f, z) in enumerate(zip(files, clips)):
        L = len(z["car_controls"])
        start = {"v": float(z["car_v"][0]), "rpm": float(z["car_rpm"][0]), "running": bool(z["car_rpm"][0] > 400)}
        o = drive(CD, np.asarray(z["car_controls"], float), rig, start)
        dv = 3.6 * np.abs(vs[i, :L] - o["v"]).max()
        dr = np.abs(rs[i, :L] - o["rpm"]).max()
        cpu_st = any(e["code"] == "stall" for e in o["events"])
        worst = max(worst, dv)
        print(f"{f.stem:42s} |dv| max {dv:6.2f} km/h  |drpm| max {dr:7.0f}  stall cpu/torch {cpu_st}/{bool(st[i])}")
    print("worst |dv|", round(worst, 2), "km/h")
    assert KEYS == ("steer", "gas", "brake", "clutch", "gear_fore", "gear_side", "handbrake")


if __name__ == "__main__":
    _check()
