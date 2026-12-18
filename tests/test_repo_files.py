"""Documentation and notebook stay consistent with the code (cheap guards against stale instructions)."""
import json
import re
from pathlib import Path

from src.utils import PROJECT_ROOT

SCRIPTS = {p.stem for p in (PROJECT_ROOT / "scripts").glob("*.py") if p.stem != "__init__"}


def _notebook():
    return json.loads((PROJECT_ROOT / "notebooks" / "colab_runner.ipynb").read_text(encoding="utf-8"))


def test_notebook_is_valid_and_calls_existing_scripts():
    nb = _notebook()
    assert nb["nbformat"] == 4 and len(nb["cells"]) > 5
    assert all("id" in c for c in nb["cells"])
    source = "\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"])
    called = set(re.findall(r"scripts\.([a-z_]+)", source))
    assert called and called <= SCRIPTS
    assert "{EXPERIMENT}" in source or "run_main_comparison" in source
    assert "YOUR_USER" in source  # placeholder must not silently hide a real URL


def test_readme_mentions_every_script():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    for name in SCRIPTS:
        assert f"scripts.{name}" in readme, f"README does not mention scripts.{name}"


def test_colab_requirements_match_local_pins():
    def pins(name):
        return dict(re.findall(r"^([A-Za-z_\-]+)==(\S+)", (PROJECT_ROOT / name).read_text(encoding="utf-8"), re.M))

    local = {**pins("requirements.txt"), **pins("requirements-gnn.txt")}
    for pkg, version in pins("requirements-colab.txt").items():
        assert local[pkg] == version, f"{pkg}: Colab pin differs from the local pin"
