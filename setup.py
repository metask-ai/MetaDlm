# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py

PTH_CONTENT = (
    "import os, sys; "
    "(lambda _m, _a, _o: "
    "(lambda _t, _e: "
    "(lambda _f, _s: "
    "((_m not in ('off', '0', 'false', 'none') or _f) "
    "and (_s or _f or _e or _m in ('auto', 'exact', 'fast'))) "
    "and __import__('metadlm_sglang').activate_metadlm_sglang())("
    "any(x in ('--metadlm-mode', '--qwen4-bd-mode') "
    "or x.startswith(('--metadlm-mode=', '--qwen4-bd-mode=')) "
    "for x in (_t or (_o[1:_o.index('--', 1)] if '--' in _o[1:] else _o[1:]))), "
    "((os.path.basename(_a[0].replace('\\\\', '/').lower()) in ('sglang', 'metadlm-serve') "
    "or _a[0].replace('\\\\', '/').lower().endswith(('/sglang/launch_server.py', 'sglang/launch_server.py', "
    "'/sglang/srt/entrypoints/http_server.py', 'sglang/srt/entrypoints/http_server.py', "
    "'sglang.launch_server', 'sglang.srt.entrypoints.http_server'))) if _a else False) "
    "or any("
    "(len(c) >= 2 and c[0] == '-m' and str(c[1]).lower().startswith('sglang')) "
    "or (os.path.basename(c[0]).lower().startswith('python') and '-m' in c[:-1] "
    "and all(str(x).startswith('-') and x != '--' for x in c[1:c.index('-m')]) "
    "and str(c[c.index('-m') + 1]).lower().startswith('sglang')) "
    "for c in (_a, _o) if c)))("
    "(_a[1:_a.index('--', 1)] if '--' in _a[1:] else _a[1:]), "
    "os.environ.get('QWEN4_Q4_ENABLE', '').strip().lower() in ('1', 'true', 'yes', 'on')))("
    "((os.environ.get('METADLM_MODE') or '').strip().lower() or (os.environ.get('QWEN4_BD_MODE') or '').strip().lower()), "
    "tuple(sys.argv), tuple(getattr(sys, 'orig_argv', ()) or ()))\n"
)


class BuildPyWithAutoloadPth(build_py):
    def run(self) -> None:
        super().run()
        target = Path(self.build_lib) / "metadlm_sglang_autoload.pth"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(PTH_CONTENT, encoding="utf-8")


setup(cmdclass={"build_py": BuildPyWithAutoloadPth})
