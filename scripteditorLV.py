from __future__ import annotations
import argparse
import struct
import math
from pathlib import Path
from typing import List, Tuple, Optional

OP_ARRAY_CONST = 0x32   # [u32 count][u32 source_line]  -> 9 bytes total
OP_INT_CONST   = 0x0C   # [i64 value]                   -> 9 bytes total
OP_ARRAY_PUSH  = 0x33   # [u32 source_line]             -> 5 bytes total
OP_VAR_PUSH    = 0x24   # variable_push (anchor)

XP_SIGNATURE = [0, 500, 1140, 1959, 3007]

I32_MAX = 2_147_483_647
I64_MAX = 2**63 - 1


def u32(b: bytes) -> int:
    return struct.unpack_from("<I", b, 0)[0]


def i64(b: bytes) -> int:
    return struct.unpack_from("<q", b, 0)[0]


def pack_u32(x: int) -> bytes:
    return struct.pack("<I", x)


def pack_i64(x: int) -> bytes:
    return struct.pack("<q", x)


def find_code_start(data: bytes) -> int:
    sig = bytes.fromhex("27 01 00 00 00 00 27 00 00 00 00 00 27 02")
    idx = data.find(sig)
    if idx == -1:
        raise RuntimeError("Could not locate instruction stream start (SOURCE_FILE signature not found).")
    return idx


def get_root_instruction_count_offset(code_start: int) -> int:
    return code_start - 8


def parse_array_const_at(data: bytes, off: int) -> Tuple[int, int]:
    if data[off] != OP_ARRAY_CONST:
        raise ValueError("Not an ARRAY_CONST at the given offset")
    count = u32(data[off+1:off+5])
    line = u32(data[off+5:off+9])
    return count, line


def parse_int_const_at(data: bytes, off: int) -> int:
    if data[off] != OP_INT_CONST:
        raise ValueError("Not an INT_CONST at the given offset")
    return i64(data[off+1:off+9])


def parse_array_push_line_at(data: bytes, off: int) -> int:
    if data[off] != OP_ARRAY_PUSH:
        raise ValueError("Not an ARRAY_PUSH at the given offset")
    return u32(data[off+1:off+5])


def find_xp_table_array_const(data: bytes) -> int:
    for off, b in enumerate(data):
        if b != OP_ARRAY_CONST:
            continue
        try:
            count, _line = parse_array_const_at(data, off)
            if count < len(XP_SIGNATURE):
                continue

            cur = off + 9
            ok = True
            for expected in XP_SIGNATURE:
                v = parse_int_const_at(data, cur)
                if v != expected:
                    ok = False
                    break
                cur += 9
                if data[cur] != OP_ARRAY_PUSH:
                    ok = False
                    break
                cur += 5

            if not ok:
                continue

            insert_off = off + 9 + count * 14
            if insert_off < len(data) and data[insert_off] == OP_VAR_PUSH:
                return off
        except Exception:
            continue

    raise RuntimeError("Could not locate XP table (ARRAY_CONST signature not found).")


def read_xp_values(data: bytes, array_const_off: int) -> List[int]:
    count, _line = parse_array_const_at(data, array_const_off)
    values: List[int] = []
    cur = array_const_off + 9
    for _ in range(count):
        v = parse_int_const_at(data, cur)
        values.append(v)
        cur += 9
        if data[cur] != OP_ARRAY_PUSH:
            raise RuntimeError(f"Expected ARRAY_PUSH after INT_CONST at offset 0x{cur:X}")
        cur += 5
    return values


def _limit(max_signed32: bool) -> int:
    return I32_MAX if max_signed32 else I64_MAX


def generate_extension_geometric(values: List[int], target_len: int, max_signed32: bool) -> List[int]:
    if target_len <= len(values):
        return values[:target_len]

    k = min(6, len(values)-1)
    tail = values[-(k+1):]
    ratios = []
    for a, b in zip(tail[:-1], tail[1:]):
        if a > 0:
            ratios.append(b / a)

    mult = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else 1.1

    out = list(values)
    lim = _limit(max_signed32)

    def would_overflow(m: float) -> bool:
        v = out[-1]
        prev = v
        for _ in range(target_len - len(out)):
            v = int(round(v * m))
            v = max(v, prev + 1)
            prev = v
            if v > lim:
                return True
        return False

    if max_signed32:
        while would_overflow(mult) and mult > 1.01:
            mult = 1.0 + (mult - 1.0) * 0.9

    while len(out) < target_len:
        nxt = int(round(out[-1] * mult))
        if nxt <= out[-1]:
            nxt = out[-1] + 1
        if nxt > lim:
            raise RuntimeError(
                f"Cannot extend to {target_len} without exceeding limit {lim}. "
                f"Try fewer levels, or use --mode linear, or disable --no-max-signed32."
            )
        out.append(nxt)
    return out


def generate_extension_linear(values: List[int], target_len: int, delta: int, max_signed32: bool) -> List[int]:
    if target_len <= len(values):
        return values[:target_len]
    if delta <= 0:
        raise RuntimeError("Linear delta must be > 0.")

    out = list(values)
    lim = _limit(max_signed32)
    while len(out) < target_len:
        nxt = out[-1] + delta
        if nxt <= out[-1]:
            nxt = out[-1] + 1
        if nxt > lim:
            raise RuntimeError(
                f"Cannot extend to {target_len}: value would exceed limit {lim}. "
                f"Reduce --linear-delta, reduce --levels, or use --no-max-signed32."
            )
        out.append(nxt)
    return out


def build_insert_bytes(new_values: List[int], push_line: int) -> bytes:
    chunks = []
    for v in new_values:
        chunks.append(bytes([OP_INT_CONST]) + pack_i64(int(v)))
        chunks.append(bytes([OP_ARRAY_PUSH]) + pack_u32(int(push_line)))
    return b"".join(chunks)


def patch_adc(
    data: bytes,
    target_len: int,
    mode: str,
    max_signed32: bool,
    linear_delta: Optional[int],
    linear_delta_from_last: bool,
) -> Tuple[bytes, dict]:
    code_start = find_code_start(data)
    root_off = get_root_instruction_count_offset(code_start)
    root_before = u32(data[root_off:root_off+4])

    arr_off = find_xp_table_array_const(data)
    old_values = read_xp_values(data, arr_off)
    old_len = len(old_values)

    if target_len < old_len:
        raise RuntimeError(f"Target length {target_len} is smaller than existing {old_len}.")

    used_delta = None
    if mode.upper() in ("L", "LINEAR"):
        if linear_delta_from_last:
            if old_len < 2:
                raise RuntimeError("Need at least 2 existing entries for --linear-delta-from-last.")
            used_delta = old_values[-1] - old_values[-2]
        else:
            if linear_delta is None:
                raise RuntimeError("Linear mode requires --linear-delta or --linear-delta-from-last.")
            used_delta = int(linear_delta)

        new_all = generate_extension_linear(old_values, target_len, used_delta, max_signed32=max_signed32)
    else:
        new_all = generate_extension_geometric(old_values, target_len, max_signed32=max_signed32)

    new_tail = new_all[old_len:]

    insert_off = arr_off + 9 + old_len * 14
    if data[insert_off] != OP_VAR_PUSH:
        raise RuntimeError("Anchor VARIABLE_PUSH not found where expected; refusing to patch.")

    last_push_off = arr_off + 9 + (old_len - 1) * 14 + 9
    push_line = parse_array_push_line_at(data, last_push_off)

    insert_bytes = build_insert_bytes(new_tail, push_line)

    patched = bytearray(data)
    patched[arr_off+1:arr_off+5] = pack_u32(target_len)
    patched = patched[:insert_off] + insert_bytes + patched[insert_off:]

    delta_entries = target_len - old_len
    root_after = root_before + (2 * delta_entries)
    patched[root_off:root_off+4] = pack_u32(root_after)

    report = {
        "mode": "linear" if mode.upper() in ("L", "LINEAR") else "geometric",
        "linear_delta_used": used_delta,
        "xp_table_array_const_offset_hex": f"0x{arr_off:X}",
        "xp_table_old_len": old_len,
        "xp_table_new_len": target_len,
        "insert_offset_hex": f"0x{insert_off:X}",
        "inserted_entries": delta_entries,
        "inserted_bytes": len(insert_bytes),
        "root_instructions_before": root_before,
        "root_instructions_after": root_after,
        "code_start_hex": f"0x{code_start:X}",
        "root_count_offset_hex": f"0x{root_off:X}",
        "max_signed32": max_signed32,
    }
    return bytes(patched), report


def main() -> None:
    ap = argparse.ArgumentParser(description="Extend GT5 Adhoc cumulative XP table in a compiled .adc.")
    ap.add_argument("-i", "--input", required=True, help="Input .adc file")
    ap.add_argument("-o", "--output", required=True, help="Output patched .adc file")
    ap.add_argument("--levels", type=int, required=True, help="Target number of table entries (levels)")
    ap.add_argument("--mode", default="A", choices=["A", "L", "linear"],
                    help="A=geometric (default), L/linear=linear tail")
    ap.add_argument("--linear-delta", type=int, default=None,
                    help="Linear mode: delta added each level (e.g. 5000000)")
    ap.add_argument("--linear-delta-from-last", action="store_true",
                    help="Linear mode: use last delta from existing table")
    ap.add_argument("--no-max-signed32", action="store_true",
                    help="Allow values beyond signed int32 (risk)")
    ap.add_argument("--report", default=None, help="Write JSON report to this path (optional)")
    args = ap.parse_args()

    data = Path(args.input).read_bytes()
    patched, rep = patch_adc(
        data,
        target_len=args.levels,
        mode=args.mode,
        max_signed32=not args.no_max_signed32,
        linear_delta=args.linear_delta,
        linear_delta_from_last=args.linear_delta_from_last,
    )
    Path(args.output).write_bytes(patched)
    if args.report:
        import json
        Path(args.report).write_text(json.dumps(rep, indent=2))
    print("OK")
    import json
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()