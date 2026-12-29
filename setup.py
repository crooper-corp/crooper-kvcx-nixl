"""Build a platform wheel containing the matching precompiled ctypes library."""
from pathlib import Path
import sysconfig

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py


BINARIES = {
    "win_amd64": ("win-x64", "kvcx_core.dll"),
    "linux_x86_64": ("linux-x64", "libkvcx_core.so"),
}


def platform_name(value):
    name = (value or sysconfig.get_platform()).lower().replace("-", "_")
    if name not in BINARIES:
        raise RuntimeError(f"No bundled KVCX core for {name}")
    return name


class NativeWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        # The library is accessed through ctypes, independent of CPython ABI.
        return "py3", "none", platform_name(self.plat_name)


class NativeBuild(build_py):
    def run(self):
        super().run()
        wheel = self.get_finalized_command("bdist_wheel")
        directory, filename = BINARIES[platform_name(wheel.plat_name)]
        source = Path(__file__).resolve().parent / "bin" / directory / filename
        target = Path(self.build_lib) / "crooper_kvcx" / "_native"
        target.mkdir(parents=True, exist_ok=True)
        # Avoid including a different platform's binary in incremental builds.
        for _, other in BINARIES.values():
            if other != filename and (target / other).is_file():
                (target / other).unlink()
        self.copy_file(str(source), str(target / filename))


setup(cmdclass={"bdist_wheel": NativeWheel, "build_py": NativeBuild})
