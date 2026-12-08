"""Browser game: drive the Myo driver live with W A S D + space. The real stack runs here (frozen SuperMimic tracker
in MuJoCo Warp, HL drive policy, shift teacher, car_torch car model); the browser only draws the bodies at the poses
it gets and sends the keys.

    .venv/Scripts/python.exe -m myo_core.supermimic.hl_game                       -> http://127.0.0.1:8790/

W / S: target speed +-20 km/h per press (below 0: reverse), A / D steer, R reset, V camera. The sim pauses while no browser
polls. Meshes / three.js / car GLB come from the Motion Studio package (same car frame as the cockpit).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import mujoco
import numpy as np

from .hl_demo import Driver

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIO = os.path.join(HERE, "..", "..", "supermimic_paket", "motion_studio")
STATIC = {"/three/": os.path.join(STUDIO, "node_modules", "three"), "/assets/": os.path.join(STUDIO, "assets"),
          "/game/": os.path.join(HERE, "game")}
TYPES = {".js": "text/javascript", ".html": "text/html; charset=utf-8", ".json": "application/json",
         ".glb": "model/gltf-binary", ".css": "text/css"}
COCKPIT = {"steering_wheel", "clutch_pedal", "brake_pedal", "gas_pedal", "shifter", "shifter_gate", "handbrake"}


class Game:
    def __init__(self, a):
        self.D = Driver(a.hl, a.shift, cmd_rate=a.cmd_rate, vstep=a.vstep, dev=a.dev)
        self.presses = 0
        m = self.m = self.D.m
        self.geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 0]
        self.bodies = sorted({int(m.geom_bodyid[g]) for g in self.geoms})
        self.keys, self.key_t, self.want_reset = "", 0.0, False
        self.lock = threading.Lock()
        self.frame = b""
        self.rt = 1.0
        self.pose()
        threading.Thread(target=self.loop, daemon=True).start()

    def model_json(self):
        m, bi = self.m, {b: k for k, b in enumerate(self.bodies)}
        name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)  # noqa: E731
        return {"bodies": [name(b) for b in self.bodies], "meshes": sorted({int(m.geom_dataid[g]) for g in self.geoms}),
                "geoms": [{"body": bi[int(m.geom_bodyid[g])], "mesh": int(m.geom_dataid[g]), "pos": m.geom_pos[g].tolist(),
                           "quat": m.geom_quat[g].tolist(),
                           "kind": "cockpit" if name(int(m.geom_bodyid[g])) in COCKPIT else "bone"} for g in self.geoms]}

    def mesh(self, i):
        m = self.m
        va, vn, fa, fn = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        return (np.array([vn, fn], np.uint32).tobytes() + m.mesh_vert[va:va + vn].astype(np.float32).tobytes()
                + m.mesh_face[fa:fa + fn].astype(np.uint32).tobytes())

    def pose(self):
        """float32: 24 state values, then [nbodies, 7] (pos, quat wxyz) in the car frame."""
        D, car, st, c = self.D, self.D.car, self.D.st, self.D.c[0].cpu().numpy()
        d = D.kinematics(D.q)
        gear = int(car.gear[0])
        hdr = [st["t"] * D.dt, car.X[0], car.Y[0], car.psi[0], car.v[0], st["v_tgt"][0], st["k_tgt"][0], car.rpm[0],
               gear if 0 <= gear < 7 else 7, int(st["g_tgt"][0]), st["shifting"], st["stalled"], car.running[0],
               *c[:7], c[0] / D.veh["steering_ratio"], car.wf[0], car.wr[0], self.rt]
        body = np.concatenate([d.xpos[self.bodies], d.xquat[self.bodies]], 1)
        out = np.concatenate([np.array([float(x) for x in hdr], np.float32), body.astype(np.float32).ravel()])
        with self.lock:
            self.frame = out.tobytes()

    def loop(self):
        dt, n, t_wall = self.D.dt, 0, time.time()
        while True:
            if time.time() - self.key_t > 1.0:  # no browser: pause, restart the clock on resume
                time.sleep(0.05)
                n, t_wall = 0, time.time()
                continue
            if self.want_reset:
                self.want_reset = False
                self.D.reset()
            pr, self.presses = self.presses, 0
            self.D.step(self.keys, pr)
            n += 1
            if n % 2 == 0:
                self.pose()
            lag = n * dt - (time.time() - t_wall)
            if lag > 0:
                time.sleep(lag)
            if n % 25 == 0:
                self.rt = n * dt / max(time.time() - t_wall, 1e-6)
            if n >= 500:  # rolling real-time window
                n, t_wall = 0, time.time()


def serve(game, port):
    model = json.dumps(game.model_json()).encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            p = u.path
            if p == "/":
                p = "/game/index.html"
            if p == "/api/model":
                return self.send(200, model, "application/json")
            if p.startswith("/api/mesh/"):
                return self.send(200, game.mesh(int(p.rsplit("/", 1)[1])), "application/octet-stream")
            if p == "/api/state":
                qs = parse_qs(u.query)
                game.keys = "".join(k for k in "WSAD_" if k in qs.get("keys", [""])[0])
                game.key_t = time.time()
                game.presses += int(qs.get("press", ["0"])[0])
                if "reset" in qs:
                    game.want_reset = True
                with game.lock:
                    f = game.frame
                return self.send(200, f, "application/octet-stream")
            for pre, root in STATIC.items():
                if p.startswith(pre):
                    f = os.path.realpath(os.path.join(root, p[len(pre):]))
                    if f.startswith(os.path.realpath(root)) and os.path.isfile(f):
                        return self.send(200, open(f, "rb").read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))
            self.send(404, b"not found", "text/plain")

    print(f"http://127.0.0.1:{port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hl", default="logs/supermimic/hl_rl_v9_targets/last.pt")
    p.add_argument("--shift", default="", help="separate shift teacher (v8 setup: logs/supermimic/hl_shift_v7_hard/last.pt)")
    p.add_argument("--vstep", type=float, default=20.0, help="km/h per W / S press (fixed targets); 0 = the old WASD ramps")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--dev", default="cuda:0", help="cpu: plain MuJoCo on the CPU (simenv.CpuSimEnv), no GPU needed")
    p.add_argument("--cmd_rate", type=float, default=3.0, help="W / S / A / D move the targets this many times faster "
                   "than in training (the target stays within V_LEAD of the car)")
    a = p.parse_args()
    serve(Game(a), a.port)


if __name__ == "__main__":
    main()
