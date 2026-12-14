"""Download Unitree robot, coffee equipment and LeRobot episode 0."""
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from coforobo_h2 import resources as h2_resources

from coforobo.world.equipment import convert

DATA = Path(__file__).resolve().parents[2] / "data"
ROBOT = os.environ.get("COFOROBO_ROBOT", "h2").lower()
if ROBOT not in ("g1", "h2"):
    raise ValueError("COFOROBO_ROBOT must be h2 or g1")
G1 = DATA / "g1"
XML = G1 / "g1_with_hands.xml"
# H2 and its Dex3-1 hand assets live in the shared robot package.
H2 = h2_resources.H2_DIR if ROBOT == "h2" else DATA / "h2"
G1_SOURCE = h2_resources.G1_DIR if ROBOT == "h2" else G1
DONOR_XML = h2_resources.G1_DONOR_XML if ROBOT == "h2" else XML
G1_ASSETS = h2_resources.G1_HAND_ASSETS if ROBOT == "h2" else G1 / "assets"
UNITREE = ("https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/"
           "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d")
EQUIPMENT = DATA / "equipment"
ROS = ("https://raw.githubusercontent.com/unitreerobotics/unitree_ros/"
       "42af0795621533717003885bdcbe1c88266a1ce4")
OBJAVERSE = ("https://huggingface.co/datasets/allenai/objaverse/resolve/"
             "d77892b9b88fbd7967754d6f022fe8fe2bec15a9/glbs")
STATES = DATA / "states.parquet"
VIDEO = DATA / "camera0.prefix.mp4"
MENAGERIE = ("https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
             "526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1")
HF = ("https://huggingface.co/datasets/apaszynska/"
      "portafilter-regrasp-v6-slow-sticker-merged-remapped-clean/resolve/"
      "ae336a838710b81f7bf83c2b2c4e1ce0da8f7fa7")


def fetch(url, path, digest=None, prefix=None):
    if path.exists() and (not digest or sha256(path.read_bytes()).hexdigest() == digest):
        return
    headers = {"Range": f"bytes=0-{prefix - 1}"} if prefix else {}
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        content = response.read(prefix)
    if not content or (digest and sha256(content).hexdigest() != digest):
        raise ValueError(f"Invalid download: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(path)


def fetch_robot():
    print(f"Fetching Unitree {ROBOT.upper()} and articulated hands...")
    fetch(f"{MENAGERIE}/LICENSE", G1_SOURCE / "LICENSE")
    fetch(f"{MENAGERIE}/{DONOR_XML.name}", DONOR_XML)
    meshes = [mesh.attrib["file"] for mesh in ET.parse(DONOR_XML).findall("asset/mesh")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        if ROBOT == "h2":
            meshes = [name for name in meshes if "_hand_" in name]
            fetch(f"{UNITREE}/LICENSE", H2 / "LICENSE")
            url = f"{UNITREE}/unitree_robots/h2"
            source = H2 / "h2_mujoco.xml"
            fetch(f"{url}/{source.name}", source)
            fetch(f"{ROS}/LICENSE", H2 / "LICENSE-ROS")
            bare = f"{ROS}/robots/h2_description"
            fetch(f"{bare}/H2.urdf", H2 / "H2.urdf")
            files = [mesh.attrib["file"] for mesh in ET.parse(source).findall("asset/mesh")]

            def h2_mesh(name):
                # The MuJoCo wrist STLs include static hands; use bare H2 flanges.
                if name.endswith("_wrist_yaw_link.stl"):
                    fetch(f"{bare}/meshes/{name}", H2 / "wrists" / name)
                else:
                    fetch(f"{url}/meshes/{name}", H2 / "meshes" / name)

            list(pool.map(h2_mesh, files))
        list(pool.map(lambda name: fetch(f"{MENAGERIE}/assets/{name}", G1_ASSETS / name), meshes))


def main():
    fetch_robot()
    print("Fetching CC BY 4.0 equipment from Objaverse...")
    fetch(f"{OBJAVERSE}/000-149/4bca5998f061478ab9f0275808babbe2.glb", EQUIPMENT / "grinder.glb",
          "27200e44dfcf7e3216ab7a81d457ddc06e5147e75325eb355a44a5800ebe4095")
    fetch(f"{OBJAVERSE}/000-003/59efee4d73ee415198eba03e0704d3f8.glb", EQUIPMENT / "gs3.glb",
          "457a587f9b824db944fa232f993b28569d5bf8b1a982f6f26a02fcd89ba59b1e")
    convert(EQUIPMENT)
    print("Fetching gripper states and camera 0 (first 30 MB)...")
    fetch(f"{HF}/data/chunk-000/file-000.parquet", STATES,
          "03ab25ee11a45042ea5aa3f7eb43373a67acc06d55fa1ba606117a5dd9f2738f")
    fetch(f"{HF}/videos/observation.images.camera_0/chunk-000/file-000.mp4", VIDEO,
          "d44990c4469949af09ded611ab033cf1a41df4b3bf97f9510803af16dd02335c", 30_000_000)


if __name__ == "__main__":
    main()
