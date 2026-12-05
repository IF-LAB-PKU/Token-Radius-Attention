"""Read calibration arrays without executing the supplied Python file."""

import ast


def load_calibration(path):
    names = {
        "ENTROPY_EDGES",
        "ENTROPY_RADII",
        "ENTROPY_KRATIO",
        "KRATIO_EDGES",
        "KRATIO_RADII",
    }
    values = {}
    for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in names:
                values[target.id] = ast.literal_eval(node.value)
    for name in ("ENTROPY_EDGES", "ENTROPY_RADII"):
        if not values.get(name):
            raise ValueError(f"{path} requires a nonempty {name} array")
    if ("KRATIO_EDGES" in values) != ("KRATIO_RADII" in values):
        raise ValueError("Supply both KRATIO_EDGES and KRATIO_RADII")
    return values
