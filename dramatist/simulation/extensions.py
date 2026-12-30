"""Find local profile extensions without executing Python during planning or review."""

import importlib.util
import sys
from uuid import uuid4


def entrypoint(folder, name):
    module = folder / f"{name}.py"
    package = folder / name / "__init__.py"
    if module.is_file() and package.is_file():
        raise ValueError(f"Choose either {module} or {package}")
    if module.is_file():
        return module
    if package.is_file():
        return package
    return None


def load_extension(path, function):
    """Import a trusted profile once per run. Isolate same-named packages and relative imports."""
    spec = importlib.util.spec_from_file_location(f"_dramatist_{uuid4().hex}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    hook = getattr(module, function, None)
    if not callable(hook):
        raise TypeError(f"{path} must define {function}()")
    return hook
