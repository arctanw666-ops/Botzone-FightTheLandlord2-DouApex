"""将 cpp/ 下所有头文件与 main.cpp 合并打包为单个可直接提交至 Botzone cpp17 的源码文件。"""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPP_DIR = os.path.join(ROOT, "cpp")
OUT_PATH = os.path.join(ROOT, "bot", "dou_apex_botzone.cpp")

HEADERS = ["rules.hpp", "mini_json.hpp", "nn_engine.hpp", "endgame_solver.hpp"]


def strip_local_includes(code: str) -> str:
    lines = []
    for line in code.splitlines():
        s = line.strip()
        if s == "#pragma once":
            continue
        if re.match(r'^#include\s+"(rules|mini_json|nn_engine|endgame_solver)\.hpp"$', s):
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    parts = [
        "// ==========================================================================\n"
        "// DouApex: Botzone FightTheLandlord2 RL + Equilibrium Bid + Endgame Solver\n"
        "// Auto-bundled single-file C++17 source for Botzone cpp17 (G++ 7.2.0 -O2)\n"
        "// ==========================================================================\n"
    ]
    for h in HEADERS:
        p = os.path.join(CPP_DIR, h)
        with open(p, "r", encoding="utf-8") as f:
            parts.append(f"\n// ---------- {h} ----------\n")
            parts.append(strip_local_includes(f.read()))

    main_p = os.path.join(CPP_DIR, "main.cpp")
    with open(main_p, "r", encoding="utf-8") as f:
        parts.append("\n// ---------- main.cpp ----------\n")
        parts.append(strip_local_includes(f.read()))

    bundled = "\n".join(parts)
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(bundled)

    print(f"已打包单文件 Botzone C++17 源码: {OUT_PATH} ({len(bundled)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
