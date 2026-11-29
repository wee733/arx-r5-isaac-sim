"""Discover optional Isaac USD schemas before the first Stage freezes the registry."""
from pathlib import Path
import os
import sysconfig


def pytest_configure(config):
    config.addinivalue_line("markers", "isaac: requires installed simulation assets or Isaac schemas")
    sim_root = Path(os.environ.get("ISAAC_PATH", Path(sysconfig.get_path("purelib")) / "isaacsim"))
    plugins = sorted((sim_root / "extscache").glob(
        "omni.usd.schema.physx-*/plugins/PhysxSchema/resources"))
    if plugins:
        search = [str(plugins[-1])]
        if "PXR_PLUGINPATH_NAME" in os.environ:
            search.append(os.environ["PXR_PLUGINPATH_NAME"])
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(search)
