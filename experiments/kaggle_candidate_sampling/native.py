"""Build the archived packed WTA and the official KITTI scorer."""

import ctypes
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from paper_unified.protocol import file_hash, read_json
from native_tools import compiler_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def source_files():
    packed = HERE / "packed_wta.cpp"
    official = HERE / "official"
    if not packed.exists():
        packed = ROOT / "census_baselines/packed_wta.cpp"
        official = ROOT / "kaggle_objective_study/official"
    return packed, official


class Native:
    def __init__(self, work, kitti):
        packed, official = source_files()
        self.libraries = []
        windows = os.name == "nt"
        compiler = compiler_path()
        if windows:
            self.dll_dir = os.add_dll_directory(str(Path(compiler).resolve().parent))
        work.mkdir(parents=True, exist_ok=True)
        # MinGW may use the system code page when opening source paths.
        local_source = work / "packed_wta.cpp"
        shutil.copyfile(packed, local_source)
        ext = ".dll" if windows else ".so"
        flags = [compiler, "-O3", "-march=native", "-shared"]
        if not windows:
            flags.append("-fPIC")
        export_flag = [] if windows else ["-D__declspec(x)="]
        self.wta = self.compile(work / ("packed" + ext),
                                flags + ["-std=c++17", *export_flag, str(local_source)]).packed_census_wta
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        self.wta.argtypes = [pointer, pointer, pointer, integer, integer, pointer]
        self.wta.restype = None
        if kitti:
            if not (official / "official_adapter.cpp").is_file():
                raise FileNotFoundError("Prepare KITTI native dependencies with prepare_dependencies.py first.")
            provenance = read_json(official / "PROVENANCE.json")
            for path, key in (("official_adapter.cpp", "adapter_sha256"),
                              ("cpp/evaluate_scene_flow.cpp", "official_cpp_sha256")):
                if file_hash(official / path) != provenance[key]:
                    raise ValueError(f"Official scoring source checksum differs: {path}")
            official = Path(shutil.copytree(official, work / "official-sources"))
            windows_flags = ["-D__STDC_LIB_EXT1__=1"] if windows else []
            source = ["-std=c++11", *windows_flags, "-I" + str(official / "cpp"),
                      "-I" + str(official / "include"), str(official / "official_adapter.cpp")]
            self.score = self.compile(work / ("official" + ext), flags + source, ["-lpng"]).score
            self.score.argtypes = [pointer, pointer, integer, integer, integer, ctypes.c_char_p, pointer]
            self.score.restype = integer

    def compile(self, path, flags, libs=()):
        env = os.environ.copy()
        if os.name == "nt":
            env["PATH"] = str(Path(flags[0]).resolve().parent) + os.pathsep + env["PATH"]
        proc = subprocess.run([*flags, "-o", str(path), *libs], env=env, capture_output=True, text=True)
        (path.parent / f"compile_{path.stem}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        if proc.returncode:
            raise RuntimeError(f"Compiler returned {proc.returncode} for {path.name}\n{proc.stdout}{proc.stderr}")
        library = ctypes.CDLL(str(path))
        self.libraries.append(library)
        return library

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if os.name == "nt":
            from _ctypes import FreeLibrary
            for library in reversed(self.libraries):
                FreeLibrary(library._handle)
            self.dll_dir.close()

    def predict(self, left, right, mask, dense):
        _, h, w = left.shape
        pred = np.empty((h, w), dtype=np.int16)
        self.wta(left.ctypes.data, right.ctypes.data, mask.ctypes.data, h, w, pred.ctypes.data)
        return pred[7:-7, 7:-7].copy() if dense else pred

    def kitti_counts(self, gt, pred, png=b""):
        gt = np.ascontiguousarray(np.where(gt > 0, gt, -1), dtype=np.float32)
        pred = np.ascontiguousarray(pred, dtype=np.float32)
        counts = np.zeros(4, dtype=np.int64)
        rc = self.score(gt.ctypes.data, pred.ctypes.data, pred.shape[1], pred.shape[0], 1,
                        png, counts.ctypes.data)
        if rc:
            raise RuntimeError(f"Official KITTI evaluator returned {rc}")
        return int(counts[0]), int(counts[1])
