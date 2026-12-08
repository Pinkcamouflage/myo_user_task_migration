"""Generate the musculoskeletal includes for the seated driver model.

Run:  .venv/Scripts/python.exe myo_user/simhive/driver/build_driver_assets.py

1. Arms: MoBL arm with full hand (uitb_sim/assets/mobl_arms_hand_*.xml, 63 muscles) plus its
   mirror about the thorax's sagittal plane as the left arm
   -> mobl_arms_hand_assets.xml (right), mobl_arms_left_assets.xml, mobl_arms_bimanual_body.xml.
   Mirrored joint axes are a -> -M a, so a joint angle means the same anatomical motion on
   both sides and the shoulder-rhythm polycoefs carry over unchanged.
2. Legs: myoLeg (myo_sim, Apache 2.0) asset file -> myolegs_assets.xml. Chain, tendons,
   muscles and contacts are included straight from the myo_sim checkout.
Mesh paths are rewritten for the arm models' meshdir (simhive/uitb_sim/) and the current
myo_sim layout (meshes moved from myo_sim/meshes/ to myo_sim/myo_sim/models/meshes/).
"""
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).parent
ARM = HERE.parent / "uitb_sim" / "assets"
ARM_SRC = "mobl_arms_hand"
LEG = HERE.parent / "myo_sim" / "myo_sim" / "models" / "leg" / "assets"
MYO_MESHES = "../myo_sim/myo_sim/models/meshes/"   # relative to simhive/uitb_sim/
SUFFIX = "_l"
SHOULDER_ROT_RANGE = "-1.57 2.0944"   # MoBL: -1.57 0.349066


# Thorax-local frame is OpenSim's: x forward, y up, z right. Mirror M = flip z.
def _f(s):
    return [float(x) for x in s.split()]


def _s(v):
    return " ".join(f"{x:.9g}" for x in v)


def m_pos(v):                       # p -> M p
    return [v[0], v[1], -v[2]]


def m_axis(v):                      # rotation axis (pseudovector) -> -M a
    return [-v[0], -v[1], v[2]]


def m_quat(q):                      # M R M  ==  (w, -M v) for the vector part
    return [q[0], -q[1], -q[2], q[3]]


def m_euler(e):                     # xyz intrinsic: Rx(-a) Ry(-b) Rz(c)
    return [-e[0], -e[1], e[2]]


def m_inertia(i):                   # M I M: ixx iyy izz ixy ixz iyz -> flip ixz, iyz
    return [i[0], i[1], i[2], i[3], -i[4], -i[5]]


MIRROR = {"pos": m_pos, "axis": m_axis, "quat": m_quat, "euler": m_euler, "fullinertia": m_inertia,
          "fromto": lambda v: m_pos(v[:3]) + m_pos(v[3:])}
UNSUPPORTED = ("axisangle", "xyaxes", "zaxis")     # would need their own mirror rule


def mirror_subtree(elem, meshes):
    """Mirror elem in place (bodies, joints, geoms, sites, inertials); drop cameras/lights."""
    for parent in list(elem.iter()):
        for child in list(parent):
            if child.tag in ("camera", "light"):
                parent.remove(child)
    for e in elem.iter():
        assert not any(k in e.attrib for k in UNSUPPORTED), (e.tag, e.attrib)
        for key, fn in MIRROR.items():
            if key in e.attrib:
                e.set(key, _s(fn(_f(e.get(key)))))
        if "name" in e.attrib:
            e.set("name", e.get("name") + SUFFIX)
        if "mesh" in e.attrib:
            meshes.add(e.get("mesh"))
            e.set("mesh", e.get("mesh") + SUFFIX)


def fix_mesh_path(mesh):
    f = mesh.get("file")
    if f.startswith("../myo_sim/meshes/"):
        mesh.set("file", MYO_MESHES + f.removeprefix("../myo_sim/meshes/"))


TOUCH_MARGIN = 0.004   # touch sites are the hand's collision shapes grown by this [m]
HAND_BODIES = {"firstmc", "proximal_thumb", "distal_thumb", "secondmc", "thirdmc", "fourthmc", "fifthmc",
               *(f"{p}ph{i}" for p in ("prox", "mid", "dist") for i in (2, 3, 4, 5))}


def add_touch_sites(root):
    """One touch site per hand collision shape (palm = metacarpals, every phalanx, thumb).
    Returns the site names. Several shapes on one body (phalanx + fingertip pad) get _0, _1."""
    names = []
    for b in root.iter("body"):
        if b.get("name") not in HAND_BODIES:
            continue
        shapes = [g for g in b.findall("geom") if g.get("class") == "hand_skin" and g.get("name") != "fingertip_contact"]
        for i, g in enumerate(shapes):
            size = _f(g.get("size"))
            gtype = g.get("type", "capsule")
            size = [s + TOUCH_MARGIN for s in size] if gtype == "ellipsoid" else [size[0] + TOUCH_MARGIN, *size[1:]]
            name = f"touch_{b.get('name')}" + (f"_{i}" if len(shapes) > 1 else "")
            site = ET.Element("site", name=name, type=gtype, size=_s(size), group="4", rgba="0.2 0.9 0.2 0.3")
            for k in ("pos", "euler", "quat", "fromto"):
                if g.get(k):
                    site.set(k, g.get(k))
            b.append(site)
            names.append(name)
    return names


def build_arms():
    body = ET.parse(ARM / f"{ARM_SRC}_body.xml")
    thorax = body.getroot().find(".//body[@name='thorax']")
    touch = add_touch_sites(body.getroot())          # before mirroring: the left hand gets them too
    # shoulder_rot: MoBL stops at +20 deg (Holzbaur's validated range); MyoArm (same muscles) allows +120 deg.
    # Opened to the MyoArm range: the studio clips need up to 0.94 rad. Checked: moment arms of the 18 shoulder
    # muscles stay smooth (no wrapping jumps) up to 2.094, active torque >= 11 Nm both ways over the whole range.
    body.getroot().find(".//joint[@name='shoulder_rot']").set("range", SHOULDER_ROT_RANGE)
    meshes = set()
    left = copy.deepcopy(thorax.find("body[@name='clavicle']"))
    mirror_subtree(left, meshes)
    for site in thorax.findall("site"):          # thorax origins of left muscles (PECM, LAT)
        s = copy.deepcopy(site)
        mirror_subtree(s, meshes)
        thorax.append(s)
    thorax.append(left)
    body.write(HERE / "mobl_arms_bimanual_body.xml", encoding="unicode")

    src = ET.parse(ARM / f"{ARM_SRC}_assets.xml").getroot()
    for m in src.iter("mesh"):
        fix_mesh_path(m)
    # Collision bits: 1 = cockpit (conaffinity 1), 2 = cabin planes (conaffinity 2).
    # Arm capsules only hit the planes, hands hit both. Neither collides with the body itself.
    src.find(".//default[@class='arm_skin']/geom").set("contype", "2")
    src.find(".//default[@class='hand_skin']/geom").set("contype", "3")
    _write(src, HERE / f"{ARM_SRC}_assets.xml", f"{ARM_SRC}_assets.xml with current myo_sim mesh paths")

    out = ET.Element("mujocoinclude")
    asset = ET.SubElement(out, "asset")
    for m in src.find("asset").findall("mesh"):
        if m.get("name") in meshes:
            sx, sy, sz = _f(m.get("scale", "1 1 1"))
            asset.append(ET.Element("mesh", name=m.get("name") + SUFFIX, file=m.get("file"), scale=_s([sx, sy, -sz])))
    contact = ET.SubElement(out, "contact")
    for ex in src.iter("exclude"):
        contact.append(ET.Element("exclude", body1=ex.get("body1") + SUFFIX, body2=ex.get("body2") + SUFFIX))
    eq = ET.SubElement(out, "equality")
    for j in src.find("equality").findall("joint"):
        if j.get("joint1") == "r_z":                # thorax lock, shared
            continue
        j = copy.deepcopy(j)
        for k in ("name", "joint1", "joint2"):
            if k in j.attrib:
                j.set(k, j.get(k) + SUFFIX)
        eq.append(j)
    tendon = ET.SubElement(out, "tendon")
    for sp in src.find("tendon").findall("spatial"):
        sp = copy.deepcopy(sp)
        sp.set("name", sp.get("name") + SUFFIX)
        for s in sp:                                # path points and wrap objects
            for k in ("site", "geom", "sidesite"):
                if k in s.attrib:
                    s.set(k, s.get(k) + SUFFIX)
        tendon.append(sp)
    act = ET.SubElement(out, "actuator")
    for g in src.find("actuator"):
        if "name" not in g.attrib:                  # unnamed entries are defaults, not muscles
            continue
        g = copy.deepcopy(g)
        g.set("name", g.get("name") + SUFFIX)
        g.set("tendon", g.get("tendon") + SUFFIX)
        act.append(g)
    _write(out, HERE / "mobl_arms_left_assets.xml", f"mirror of {ARM_SRC} as the left arm")

    sensors = ET.Element("mujocoinclude")
    sec = ET.SubElement(sensors, "sensor")
    for name in touch + [n + SUFFIX for n in touch]:
        ET.SubElement(sec, "touch", name=name, site=name)
    _write(sensors, HERE / "hand_touch_sensors.xml", "touch sensors on every hand segment, both hands")
    return len(act), len(touch)


def build_legs():
    src = ET.parse(LEG / "myolegs_assets.xml").getroot()
    for tag in ("compiler", "option", "size"):      # keep the arm model's global settings
        for e in src.findall(tag):
            src.remove(e)
    for m in src.iter("mesh"):
        m.set("file", MYO_MESHES.removesuffix("meshes/") + m.get("file"))
    # The arm's top-level default sets joint stiffness=2, which would leak into every leg
    # joint (class myolegs doesn't set it). Pin MuJoCo's own default so legs match myo_sim.
    src.find(".//default[@class='myolegs']/joint").set("stiffness", "0")
    # Knee/patella couplings are soft: under quadriceps load the patella drifts 9 mm (30%
    # activation) to 116 mm (100%) at 250 Hz. MuJoCo clamps the time constant to >= 2*timestep,
    # so 0.002 means "as stiff as stable" at any rate; at 250 Hz this matches myo_sim at 1 kHz.
    for j in src.find("equality").findall("joint"):
        if j.get("name", "").startswith("knee_angle"):
            j.set("solref", "0.002 1")
    _write(src, HERE / "myolegs_assets.xml", "myoLeg assets (myo_sim, Apache 2.0), mesh paths for meshdir simhive/uitb_sim/")


def _write(root, path, what):
    ET.indent(root, "  ")
    path.write_text(f"<!-- generated by build_driver_assets.py: {what} -->\n" + ET.tostring(root, encoding="unicode") + "\n")


if __name__ == "__main__":
    print("muscles per arm, touch sensors per hand:", build_arms())
    build_legs()
