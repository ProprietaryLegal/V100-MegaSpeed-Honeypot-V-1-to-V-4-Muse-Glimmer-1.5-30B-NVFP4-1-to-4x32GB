"""hardware.py : the cards of CUDA_VISIBLE_DEVICES (1, 2, 4 or 8), the links between them, the disks, the memory and the port. It only looks and changes nothing.

--start : the same without the disks, for scripts/start.sh"""
from __future__ import annotations

import csv
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

WORDS = {1: "one", 2: "two", 4: "four", 8: "eight"}


def ask(*words: str) -> str:
    try:
        return re.sub(r"\x1b\[[0-9;]*m", "", subprocess.run(["nvidia-smi", *words], capture_output=True, text=True, check=True).stdout)
    except FileNotFoundError:
        raise SystemExit("nvidia-smi is missing. Install the NVIDIA driver.") from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"nvidia-smi failed: {(error.stderr or error.stdout).strip()[:300]}") from None


def cards() -> list[int]:
    rows = [[w.strip() for w in row] for row in csv.reader(ask("--query-gpu=index,uuid,name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits").splitlines())]
    wanted = [w for w in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if w]
    if len(set(wanted)) != len(wanted) or len(wanted) not in WORDS:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to one, two, four or eight different cards, for example 0,1,2,3.")
    known = {key: row for row in rows for key in (row[0], row[1])}
    if any(w not in known for w in wanted):
        raise SystemExit("A card of CUDA_VISIBLE_DEVICES is not there. See nvidia-smi -L.")
    chosen = [known[w] for w in wanted]
    for index, _, name, total, used, driver in chosen:
        if "V100" not in name or int(total) < 32000:
            raise SystemExit(f"Card {index} is a {name} with {total} MiB. This build needs Tesla V100 cards with 32 GB.")
        if int(used) > 100:
            raise SystemExit(f"Card {index} is in use ({used} MiB). Nothing was stopped.")
        if int(driver.split(".")[0]) < 525:
            raise SystemExit(f"Driver {driver} is too old for the CUDA 12 runtime. Use 525 or newer; we use 580.")
    return [int(row[0]) for row in chosen]


def links(found: list[int]) -> None:
    """Every card of a board must reach every other one of it over NVLink. Eight cards are two boards."""
    if len(found) == 1:
        return
    rows = [line.split() for line in ask("topo", "-m").splitlines() if line.strip()]
    columns = [w for w in rows[0] if re.fullmatch(r"GPU\d+", w)]
    way = {row[0]: dict(zip(columns, row[1:])) for row in rows[1:] if row[0] in columns}
    for board in (found[:4], found[4:]):
        for i, a in enumerate(board):
            for b in board[i + 1:]:
                if not way.get(f"GPU{a}", {}).get(f"GPU{b}", "").startswith("NV"):
                    raise SystemExit(f"Cards {a} and {b} have no NVLink between them. Choose cards of one board" + ("; with eight, name the four of one board first." if len(found) == 8 else "."))


def room(starting: bool) -> None:
    port = int(os.environ["PORT"])
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            raise SystemExit(f"Port {port} is taken. Set PORT to a free one.") from None
    needs: dict[int, tuple[int, list[str]]] = {}   # by disk, so that two folders on one disk are added up
    for name, need, what, there in (("MODEL_DIR", 18, "the model", "model-00005-of-00005.safetensors"), ("PACK_DIR", 24, "the packed weights", "pack_meta.json")):
        folder = Path(os.environ[name])
        if starting or (folder / there).exists():
            continue
        at = next(p for p in (folder, *folder.parents) if p.exists())
        disk = at.stat().st_dev
        total, names = needs.get(disk, (0, []))
        needs[disk] = (total + need, [*names, f"{what} in {folder}"])
        free = shutil.disk_usage(at).free // 10**9
        if free < needs[disk][0]:
            raise SystemExit(f"{needs[disk][0]} GB are needed for {' and '.join(needs[disk][1])}, and {free} are free there. Set {name} to a folder on another disk.")
    memory = {line.split(":")[0]: int(line.split()[1]) // 2**20 for line in Path("/proc/meminfo").read_text().splitlines()}
    if memory["MemAvailable"] < 24:
        raise SystemExit(f"{memory['MemAvailable']} GiB of the computer's memory are free. The server and the packing need about 24.")


def main() -> None:
    starting = sys.argv[1:] == ["--start"]
    found = cards()
    links(found)
    room(starting)
    print(f"Card{'s' if len(found) > 1 else ''} {', '.join(map(str, found))}: {WORDS[len(found)]} idle V100{'s' if len(found) > 1 else ''} with 32 GB" + (", NVLink between all of them." if len(found) in (2, 4) else ", two boards with NVLink inside each." if len(found) == 8 else "."))
    if not starting:
        print("Disk, memory and port are fine.")


if __name__ == "__main__":
    main()
