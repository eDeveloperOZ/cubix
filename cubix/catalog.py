"""Split the existing calibrated MJCF into independently placeable editor assets."""

import xml.etree.ElementTree as ET


def prepare(scene, output):
    (output / "assets").symlink_to(
        scene.resolve().parent / "assets", target_is_directory=True
    )
    for name, z in (("base", 0), ("bowl", 0.0002)):
        doc = ET.parse(scene)
        world = doc.find("worldbody")
        part = world.find(f"body[@name='{name}']")
        part.set("pos", f"0 0 {z}")
        world[:] = [part]
        if name != "base":
            doc.getroot().remove(doc.find("actuator"))
        assets = doc.find("asset")
        meshes = {g.get("mesh") for g in part.iter("geom")}
        assets[:] = [a for a in assets if a.tag != "mesh" or a.get("name") in meshes]
        doc.write(output / f"{name}.xml", encoding="utf-8", xml_declaration=True)
