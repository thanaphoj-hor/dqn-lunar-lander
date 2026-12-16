from hashlib import sha256
from pathlib import Path

from .validator import ProjectConfig


def checksums(run: Path) -> str:
    lines = []
    for name in ProjectConfig.model_fields:
        relative = f"configs/{name}.yaml"
        if (
            not ProjectConfig.model_fields[name].is_required()
            and not (run / relative).exists()
        ):
            continue
        digest = sha256((run / relative).read_bytes()).hexdigest()
        lines.append(f"{digest}  {relative}\n")
    return "".join(lines)
