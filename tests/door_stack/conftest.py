"""Discover optional Isaac USD schemas before the first Stage freezes the registry."""
from pathlib import Path
import os
import sysconfig


def pytest_configure(config):
    config.addinivalue_line("markers", "isaac: requires installed simulation assets or Isaac schemas")
    plugins = sorted((Path(sysconfig.get_path("purelib")) / "isaacsim/extscache").glob(
        "omni.usd.schema.physx-*/plugins/PhysxSchema/resources"))
    if plugins:
        search = [str(plugins[-1])]
        if "PXR_PLUGINPATH_NAME" in os.environ:
            search.append(os.environ["PXR_PLUGINPATH_NAME"])
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(search)
