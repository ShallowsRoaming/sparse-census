"""Locate a compatible local C++ compiler for the archived native implementations."""
import os
from pathlib import Path
import shutil


def compiler_path():
    compiler = shutil.which(os.environ.get('CENSUS_CXX', 'g++'))
    if compiler is None:
        raise FileNotFoundError('Install GCC with OpenMP and set CENSUS_CXX to the g++ executable or add it to PATH.')
    return str(Path(compiler).resolve())


def compiler_output(path, cwd):
    path = Path(path).resolve()
    try:
        return os.path.relpath(path, cwd)
    except ValueError:
        return str(path)

def compiler_environment(compiler):
    env = os.environ.copy()
    env['PATH'] = str(Path(compiler).parent) + os.pathsep + env['PATH']
    return env
