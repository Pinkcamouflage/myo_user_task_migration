"""Extract driver controls from the Sketchfab "2010 BMW M3 (E92)" GLB (ilvskf, CC BY 4.0)
and generate MuJoCo include files for a training cockpit.

Run:  .venv/Scripts/python.exe myo_user/simhive/car/extract_cockpit.py

Writes  meshes/*.obj, cockpit_assets.xml, cockpit_body.xml  next to this script.
Car frame (MuJoCo convention): x forward, y left, z up, metres, origin = car centre on
the ground. Every moving part's mesh is stored relative to its joint pivot, so its body
sits at the pivot and nothing is rotated. Include paths assume compiler meshdir =
simhive/uitb_sim/ like the arm models.
"""
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent
GLB = HERE / "2010-bmw-m3-e92_glb" / "source" / "BMW M3 (E92).glb"
OUT = HERE / "meshes"
MESH_PREFIX = "../car/meshes/"  # relative to simhive/uitb_sim/

# Real E92 M3 wheelbase 2.761 m vs 3.08 m in the model; length gives 0.8915. Calibration knob.
SCALE = 0.894
# glTF (x left/driver side, y up, z forward) -> MuJoCo (x forward, y left, z up)
R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)

PARTS = {
    "steering_wheel": ["int_sw_leather", "int_sw_plastic", "int_sw_plastic_smooth", "int_sw_stitch",
                       "int_sw_badge", "int_sw_badge_m", "int_sw_symbols", "int_sw_airbags"],
    "clutch_pedal": ["int_clutch_pedal_metal", "int_clutch_pedal_plastic", "int_clutch_pedal_relief"],
    "brake_pedal": ["int_brake_pedal_metal", "int_brake_pedal_plastic", "int_brake_pedal_relief"],
    "gas_pedal": ["int_gas_pedal_plastic"],
    "shifter": ["int_leather_shifters", "int_leather_shifters_smooth", "int_shifter_badge"],
    "blinker_stalk": ["int_blinker_hand_plastic", "int_blinker_hand_relief", "int_blinker_hand_symbols"],
    "wiper_stalk": ["int_wipers_hand_plastic", "int_wipers_hand_relief", "int_wipers_hand_symbols"],
    "handbrake": ["int_handbrake_leather", "int_handbrake_leather_smooth", "int_handbrake_plastic"],
}
# Visual-only reference of the interior (dash, seats, carpet), for checking the boxes below.
INTERIOR = ["int_plastic_smooth_dash", "int_leather", "int_hard_plastic", "int_carpet", "int_floor_mats", "int_footrest"]

# Coarse collision boxes, car frame: name -> (centre, half sizes, euler). Read off the
# interior height profile; tune against interior_ref in the viewer.
BOXES = {
    "floor":       ((0.15, 0.0, 0.18), (0.95, 0.75, 0.02), (0, 0, 0)),
    "seat":        ((-0.08, 0.36, 0.36), (0.26, 0.26, 0.06), (0, -0.12, 0)),
    "backrest":    ((-0.42, 0.36, 0.76), (0.06, 0.26, 0.32), (0, -0.35, 0)),
    "dashboard":   ((0.75, 0.0, 0.76), (0.2, 0.72, 0.14), (0, 0, 0)),
    "console":     ((0.12, 0.0, 0.36), (0.45, 0.1, 0.16), (0, 0, 0)),
    "door":        ((0.2, 0.76, 0.55), (0.6, 0.03, 0.35), (0, 0, 0)),
    "firewall":    ((1.02, 0.36, 0.42), (0.03, 0.3, 0.24), (0, 0, 0)),
}

# Half-spaces that keep the arms inside the cabin (planes: cheap vs. capsules). Car frame,
# (point, normal into the cabin). Measured on the interior mesh on the driver side: door trim
# y~0.70 (armrest to 0.56), dash x~0.54 (instrument hood to 0.43), headliner z~1.09.
# Collision bit 2: arm capsules have contype 2, hand capsules 3, nothing else sees these.
ARM_PLANES = {
    "door":      ((0.0, 0.66, 0.0), (0, -1, 0)),
    "passenger": ((0.0, -0.40, 0.0), (0, 1, 0)),
    "dash":      ((0.50, 0.0, 0.0), (-1, 0, 0)),
    "roof":      ((0.0, 0.0, 1.08), (0, 0, -1)),
}

# Joints: hinge range (rad), spring stiffness (Nm/rad), damping. Calibration knobs.
STEER_RANGE = 4.7   # ~1.5 turns each way
# Parked car, power steering on: ~3 Nm to turn. Without it the wheel followed palm pressure
# alone; with it, turning pays off only with a firm grip.
STEER_FRICTION = 3.0
# Pedal feel: target pad force [N] at fractions of travel, fitted to MuJoCo's cubic joint
# spring  F = -(k x + a x^2 + b x^3),  x = q - springref  (stiffness="k a b").
# Hanging pedals press with negative q, the floor-hinged gas pedal with positive q.
# springref sits `preload` rad beyond the rest stop, so pedals rest under preload.
# Friction (frictionloss, given as pad force) is the hysteresis of real pedals.
# Calibration knobs, typical passenger-car values.
# Rotor inertia of pedal + linkage (~0.9 kg at the pad). Needed for stability: the brake gets
# ~7000 Nm/rad stiff near the floor, and with 0.001 it blows up at 250 Hz.
PEDAL_ARMATURE = 0.1
PEDALS = {  # name: (range, preload rad, friction N, [(travel fraction, pad force N), ...])
    # diaphragm clutch: rises, drops past the over-centre point, rises again at the floor stop
    "clutch_pedal": ((-0.4, 0.0), 0.05, 5, [(0.0, 40), (0.35, 110), (0.75, 70), (1.0, 90)]),
    # brake: soft free travel (servo), then progressive as the pads bite
    "brake_pedal": ((-0.25, 0.0), 0.05, 3, [(0.0, 15), (0.3, 40), (0.7, 150), (1.0, 500)]),
    # throttle (drive-by-wire): linear 20 -> 45 N; preload = travel * F0 / (F1 - F0) keeps it linear
    "gas_pedal": ((0.0, 0.3), 0.24, 3, [(0.0, 20), (0.5, 32.5), (1.0, 45)]),
}
# Shifter (rad; +select = knob towards the passenger, +gear = knob forward). H pattern
# 1-2 | 3-4 | 5-6 | R, gears forward/back. Gates: a pin under the pivot runs in a slotted plate
# (explicit contact pairs, nothing else collides with them). Feel along the gear axis:
# polynomial spring -(k q + b q^3) with b < 0 = centring force that peaks (synchro) and turns
# into a pull into the gear before the stop (detent). Select: progressive spring (R lockout).
SHIFT_GEAR_RANGE = 0.25            # stop = gear engaged
SHIFT_GATES = {-0.2: (1, -1), 0.0: (1, -1), 0.2: (1, -1), 0.4: (-1,)}   # select angle: gear sides
SHIFT_SELECT_RANGE = (min(SHIFT_GATES), max(SHIFT_GATES))   # neutral channel ends at the outer gates
SHIFT_SLOT = 0.05                  # rad, half width of every slot (gates and neutral channel)
SHIFT_PIN = (0.10, 0.003)          # pin depth below the pivot, radius (m)
SHIFT_GEAR_SPRING = (39.0, -806.0) # k, b: synchro peak ~3 Nm at 0.13 rad, zero at 0.22 rad
SHIFT_SELECT_SPRING = (2.0, 30.0)  # k, b: 0.6 Nm at the 5/6 gate, 2.7 Nm at R
# Reflected inertia of knob + linkage (kgm^2, ~2 kg at the knob): with a bare 0.3 kg lever a few
# Nm of hand torque punch through the gate contacts and the gear stop (solref acts on accelerations).
SHIFT_ARMATURE = 0.03
# Handbrake: pulling lifts the handle = negative rotation about +y. frictionloss holds the
# lever where it is left, standing in for the ratchet (push down to release).
HANDBRAKE_RANGE = (-0.5, 0.0)
HANDBRAKE_FRICTION = 4.0  # Nm

# Driver seat fore/aft adjustment (m, +forward). The model's seat sits far back: with 0 the
# MoBL arm only reaches the rim fully stretched. Moves the seat boxes and the seat mesh.
SEAT_FORWARD = 0.18
SEAT_REGION = ((-0.8, 0.3), (0.08, 0.66), (0.2, 1.25))  # car frame x, y, z: faces of the driver seat
SEAT_SOURCES = ("int_leather", "int_hard_plastic")


def load_world(scene):
    """node name -> mesh in car frame (scaled, rotated, origin at car centre on ground)."""
    meshes = {}
    for node in scene.graph.nodes_geometry:
        T, g = scene.graph[node]
        m = scene.geometry[g].copy()
        m.apply_transform(T)
        m.vertices = (m.vertices @ R.T) * SCALE
        meshes[node] = m
    allv = np.vstack([m.vertices for m in meshes.values()])
    lo, hi = allv.min(0), allv.max(0)
    # lateral centre from the four tyres (mirrors make the bbox asymmetric)
    tyres = np.vstack([m.vertices for n, m in meshes.items() if n.startswith("tyre_") and len(m.faces) == 2592])
    origin = np.array([(lo[0] + hi[0]) / 2, (tyres[:, 1].min() + tyres[:, 1].max()) / 2, lo[2]])
    for m in meshes.values():
        m.vertices -= origin
    return meshes


def pivots(parts, meshes):
    """Joint pivot (car frame) per part, plus the steering column axis, from geometry."""
    out = {}
    rim = meshes["int_sw_leather"].vertices
    c = rim.mean(0)
    axis = np.linalg.svd(rim - c)[2][-1]          # wheel plane normal = column axis
    axis *= -np.sign(axis[0])                     # point toward the driver (-x)
    out["steering_wheel"] = c
    for p in ("clutch_pedal", "brake_pedal"):     # hanging pedals: hinge at the top of the arm
        v = parts[p].vertices
        out[p] = v[v[:, 2] > v[:, 2].max() - 0.01].mean(0)
    for p in ("gas_pedal", "shifter"):            # floor hinge / boot base
        v = parts[p].vertices
        out[p] = v[v[:, 2] < v[:, 2].min() + 0.01].mean(0)
    v = parts["handbrake"].vertices               # lever pivots at its rear end, on the bottom
    rear = v[v[:, 0] < v[:, 0].min() + 0.02]
    out["handbrake"] = np.array([rear[:, 0].mean(), rear[:, 1].mean(), rear[:, 2].min()])
    for p in ("blinker_stalk", "wiper_stalk"):
        out[p] = parts[p].vertices.mean(0)
    return out, axis, rim


FOOT_BALL_DEPTH = 0.03  # m, MTP joint centre above the sole (myoLeg toes body origin)


def grip_points(parts):
    """Where a hand/foot should act on each control, in the part's (pivot-relative) frame."""
    v = {k: parts[k].vertices for k in ("shifter", "handbrake", "clutch_pedal", "brake_pedal", "gas_pedal")}

    def ball(x):  # pedals: where the ball-of-foot joint sits when pressing = plate centre, in front of it
        p = x.mean(0)
        p[0] = x[:, 0].min() - FOOT_BALL_DEPTH
        return p

    pad = lambda x: x[x[:, 2] < x[:, 2].min() + 0.06]          # foot plate of a hanging pedal
    return {
        "shifter": v["shifter"][v["shifter"][:, 2] > v["shifter"][:, 2].max() - 0.03].mean(0),       # knob
        "handbrake": v["handbrake"][v["handbrake"][:, 0] > v["handbrake"][:, 0].max() - 0.06].mean(0),  # handle
        "clutch_pedal": ball(pad(v["clutch_pedal"])),
        "brake_pedal": ball(pad(v["brake_pedal"])),
        "gas_pedal": ball(v["gas_pedal"]),
    }


def rim_capsules(centre, axis, rim, n=16):
    """Steering wheel rim as a ring of capsules (a mesh hull would be a solid disc)."""
    d = rim - centre
    h = d @ axis
    d -= np.outer(h, axis)
    r = np.linalg.norm(d, axis=1)
    r_out = np.percentile(r, 99)
    # tube radius = half the leather's thickness along the column axis, median over 36
    # sectors (the rim is not quite planar; the radial spread also holds the spoke roots and
    # gave a 2.4 cm tube inside the ~3.2 cm visual rim)
    u0 = np.cross(axis, [0, 0, 1.0]); u0 /= np.linalg.norm(u0)
    sector = ((np.arctan2(d @ np.cross(axis, u0), d @ u0) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    thick = [np.ptp(h[sector == k]) for k in range(36) if (sector == k).sum() > 10]
    tube = min(0.02, float(np.median(thick)) / 2)
    rc = r_out - tube
    u = np.cross(axis, [0, 0, 1.0]); u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    a = np.linspace(0, 2 * np.pi, n + 1)
    pts = [rc * (np.cos(t) * u + np.sin(t) * w) for t in a]
    return [(pts[i], pts[i + 1]) for i in range(n)], tube, rc


def fit_pedal_feel(mesh, rng, preload, points):
    """Least-squares fit of (k, a, b) so the restoring pad force follows `points`.

    mesh is relative to the pivot. Returns ((k, a, b), springref, lever arm)."""
    v = mesh.vertices
    hanging = rng[0] < 0
    pad = v[v[:, 2] < v[:, 2].min() + 0.06].mean(0) if hanging else v.mean(0)
    lever = float(np.hypot(pad[0], pad[2]))
    travel = rng[0] if hanging else rng[1]                  # signed full-press angle
    sign = np.sign(travel)
    ref = -sign * preload
    q = np.array([f for f, _ in points]) * travel
    x = q - ref
    torque = -sign * np.array([F for _, F in points]) * lever   # restoring = against the press
    A = -np.stack([x, x ** 2, x ** 3], axis=1)
    coef = np.linalg.lstsq(A, torque, rcond=None)[0]
    assert coef[0] > 0, "linear stiffness must be positive"
    return coef, ref, lever


def shifter_gate_boxes():
    """Blocking boxes of the gate plate, in the shifter pivot frame: (centre, half sizes)."""
    r, rho = SHIFT_PIN
    lo, hi = SHIFT_SELECT_RANGE[0] - 0.1, SHIFT_SELECT_RANGE[1] + 0.1
    boxes = []
    for side in (1, -1):
        cols = sorted(c for c, sides in SHIFT_GATES.items() if side in sides)
        edges = [lo] + [e for c in cols for e in (c - SHIFT_SLOT, c + SHIFT_SLOT)] + [hi]
        x0, x1 = r * np.sin(SHIFT_SLOT) + rho, r * np.sin(SHIFT_GEAR_RANGE + 0.1)   # pin x = -r sin(gear)
        for a, b in zip(edges[::2], edges[1::2]):            # blocked select intervals
            y0, y1 = r * np.sin(a) + (rho if a > lo else 0), r * np.sin(b) - (rho if b < hi else 0)
            boxes.append(((-side * (x0 + x1) / 2, (y0 + y1) / 2, -r), ((x1 - x0) / 2, (y1 - y0) / 2, 0.01)))
    return boxes


def f3(v):
    return " ".join(f"{x:.4f}" for x in v)


def main():
    meshes = load_world(trimesh.load(GLB))
    OUT.mkdir(exist_ok=True)
    parts = {k: trimesh.util.concatenate([meshes[n] for n in names]) for k, names in PARTS.items()}
    piv, axis, rim = pivots(parts, meshes)
    for name, mesh in parts.items():
        mesh.vertices -= piv[name]
        mesh.export(OUT / f"{name}.obj", include_texture=False)
    seat = []
    for n in SEAT_SOURCES:  # split the driver seat out of the interior so it can be adjusted
        m = meshes[n]
        c = m.triangles_center
        sel = np.all([(c[:, i] > lo) & (c[:, i] < hi) for i, (lo, hi) in enumerate(SEAT_REGION)], axis=0)
        seat.append(m.submesh([np.flatnonzero(sel)], append=True))
        meshes[n] = m.submesh([np.flatnonzero(~sel)], append=True)
    trimesh.util.concatenate(seat).export(OUT / "driver_seat.obj", include_texture=False)
    trimesh.util.concatenate([meshes[n] for n in INTERIOR]).export(OUT / "interior_ref.obj", include_texture=False)

    names = list(PARTS) + ["interior_ref", "driver_seat"]
    assets = "\n".join(f'    <mesh name="car_{n}" file="{MESH_PREFIX}{n}.obj" inertia="shell"/>' for n in names)
    gate = shifter_gate_boxes()
    pairs = "\n".join(f'    <pair geom1="shifter_pin" geom2="shifter_gate{i}" condim="1" solref="0.008 1"/>' for i in range(len(gate)))
    (HERE / "cockpit_assets.xml").write_text(
        "<!-- generated by extract_cockpit.py; mesh: 2010 BMW M3 (E92) by ilvskf, CC BY 4.0 -->\n"
        f"<mujocoinclude>\n  <asset>\n{assets}\n  </asset>\n"
        f"  <contact>  <!-- shifter gates; the plate is welded to the car = the shifter's parent -->\n{pairs}\n  </contact>\n"
        "</mujocoinclude>\n")

    caps, tube, rc = rim_capsules(np.zeros(3), axis, rim - piv["steering_wheel"])
    grip = grip_points(parts)
    gsite = lambda n: f'    <site name="grip_{n}" pos="{f3(grip[n])}" size="0.01" group="4" rgba="0 1 0 1"/>'
    # Groups: 0 = seen by vision cameras + viewer, 1 = viewer only, 4 = hidden collision proxies.
    # Arm default is contype=conaffinity=0; hand_skin has contype=1, so proxies need conaffinity=1.
    vis = 'contype="0" conaffinity="0"'
    col = 'contype="0" conaffinity="1" condim="3" group="4"'
    (HERE / "cockpit_interior.xml").write_text(
        "<!-- generated by extract_cockpit.py; visual-only interior for renders, skip for training -->\n"
        f'<mujocoinclude>\n  <geom name="car_interior_ref" type="mesh" mesh="car_interior_ref" {vis} group="1"'
        ' rgba="0.35 0.35 0.37 1"/>\n'
        f'  <geom name="car_driver_seat" type="mesh" mesh="car_driver_seat" pos="{SEAT_FORWARD} 0 0" {vis} group="1"'
        ' rgba="0.35 0.35 0.37 1"/>\n</mujocoinclude>\n')
    L = ["<!-- generated by extract_cockpit.py; include inside a body positioned in the car frame -->",
         "<mujocoinclude>"]
    for n, (c, h, e) in BOXES.items():
        if n in ("seat", "backrest"):
            c = (c[0] + SEAT_FORWARD, c[1], c[2])
        L.append(f'  <geom name="car_{n}" type="box" pos="{f3(c)}" size="{f3(h)}" euler="{f3(e)}" rgba="0.5 0.5 0.55 0.4" {col}/>')
    for n, (pt, nrm) in ARM_PLANES.items():
        L.append(f'  <geom name="arm_plane_{n}" type="plane" size="0 0 0.01" pos="{f3(pt)}" zaxis="{f3(nrm)}"'
                 ' contype="0" conaffinity="2" condim="3" group="4" rgba="0.9 0.5 0.2 0.15"/>')
    for n in ("blinker_stalk", "wiper_stalk"):
        L.append(f'  <geom name="car_{n}" type="mesh" mesh="car_{n}" pos="{f3(piv[n])}" {vis} group="1" rgba="0.1 0.1 0.1 1"/>')
    L += [f'  <body name="steering_wheel" pos="{f3(piv["steering_wheel"])}">',
          '    <inertial pos="0 0 0" mass="1.5" diaginertia="0.03 0.015 0.015"/>',
          f'    <joint name="steering" type="hinge" axis="{f3(axis)}" range="{-STEER_RANGE} {STEER_RANGE}" damping="0.05" armature="0.01" frictionloss="{STEER_FRICTION}"/>',
          f'    <geom name="steering_wheel" type="mesh" mesh="car_steering_wheel" {vis} rgba="0.08 0.08 0.08 1"/>',
          f'    <site name="steering_wheel" size="0.01" rgba="1 0 0 1"/>',
          # rim circle for reach targets: radius = size[0], normal = column axis
          f'    <site name="steering_rim" type="cylinder" size="{rc:.4f} 0.001" zaxis="{f3(axis)}" group="4" rgba="0 1 0 0.3"/>']
    for i, (a, b) in enumerate(caps):
        L.append(f'    <geom name="steering_rim{i}" type="capsule" fromto="{f3(a)} {f3(b)}" size="{tube:.4f}" rgba="0.2 0.2 0.2 0.5" {col}/>')
    L.append("  </body>")
    for n, (rng, preload, fric_n, points) in PEDALS.items():
        (k, a, b), ref, lever = fit_pedal_feel(parts[n], rng, preload, points)
        fric = round(fric_n * lever, 4)
        print(f"{n}: lever {lever:.3f} m, stiffness {k:.1f} {a:.1f} {b:.1f}, springref {ref}")
        L += [f'  <body name="{n}" pos="{f3(piv[n])}">',
              '    <inertial pos="0 0 0" mass="0.5" diaginertia="0.003 0.003 0.001"/>',
              f'    <joint name="{n}" type="hinge" axis="0 1 0" range="{rng[0]} {rng[1]}" stiffness="{k:.4g} {a:.4g} {b:.4g}"'
              f' springref="{ref}" frictionloss="{fric}" damping="0.5" armature="{PEDAL_ARMATURE}"/>',
              f'    <geom name="{n}" type="mesh" mesh="car_{n}" contype="0" conaffinity="1" condim="3" rgba="0.6 0.6 0.62 1"/>',
              gsite(n),
              "  </body>"]
    L += [f'  <body name="shifter" pos="{f3(piv["shifter"])}">',
          '    <inertial pos="0 0 0.08" mass="0.3" diaginertia="0.001 0.001 0.0002"/>',
          f'    <joint name="shifter_select" type="hinge" axis="1 0 0" range="{SHIFT_SELECT_RANGE[0]} {SHIFT_SELECT_RANGE[1]}"'
          f' stiffness="{SHIFT_SELECT_SPRING[0]} 0 {SHIFT_SELECT_SPRING[1]}" solreflimit="0.008 1" damping="0.1" armature="{SHIFT_ARMATURE}"/>',
          f'    <joint name="shifter_gear" type="hinge" axis="0 1 0" range="{-SHIFT_GEAR_RANGE} {SHIFT_GEAR_RANGE}"'
          f' stiffness="{SHIFT_GEAR_SPRING[0]} 0 {SHIFT_GEAR_SPRING[1]}" solreflimit="0.008 1" damping="0.1" armature="{SHIFT_ARMATURE}"/>',
          '    <geom name="shifter" type="mesh" mesh="car_shifter" contype="0" conaffinity="1" condim="3" rgba="0.1 0.1 0.1 1"/>',
          f'    <geom name="shifter_pin" type="capsule" fromto="0 0 {-SHIFT_PIN[0] - 0.008:.4f} 0 0 {-SHIFT_PIN[0] + 0.008:.4f}"'
          f' size="{SHIFT_PIN[1]}" contype="0" conaffinity="0" group="4" rgba="1 0.3 0.3 1"/>',
          gsite("shifter"),
          "  </body>",
          f'  <body name="shifter_gate" pos="{f3(piv["shifter"])}">',
          *(f'    <geom name="shifter_gate{i}" type="box" pos="{f3(c)}" size="{f3(h)}" contype="0" conaffinity="0"'
            ' group="4" rgba="0.3 0.3 1 0.5"/>' for i, (c, h) in enumerate(gate)),
          "  </body>",
          f'  <body name="handbrake" pos="{f3(piv["handbrake"])}" gravcomp="1">',
          '    <inertial pos="0.12 0 0.03" mass="0.4" diaginertia="0.002 0.002 0.0003"/>',
          f'    <joint name="handbrake" type="hinge" axis="0 1 0" range="{HANDBRAKE_RANGE[0]} {HANDBRAKE_RANGE[1]}"'
          f' stiffness="0" frictionloss="{HANDBRAKE_FRICTION}" damping="0.2" armature="0.001"/>',
          '    <geom name="handbrake" type="mesh" mesh="car_handbrake" contype="0" conaffinity="1" condim="3" rgba="0.1 0.1 0.1 1"/>',
          gsite("handbrake"),
          "  </body>",
          "</mujocoinclude>"]
    (HERE / "cockpit_body.xml").write_text("\n".join(L) + "\n")
    print(f"rim radius {rc:.3f} tube {tube:.3f}; pivots:", {k: v.round(3).tolist() for k, v in piv.items()})


if __name__ == "__main__":
    main()
