"""Make an OpenSTA SDF file and its netlist readable by Icarus Verilog 12.

    python3 prep_sdf.py <netlist.v> <in.sdf> <out_netlist.v> <out.sdf> [max|min]

Icarus 12 has three gaps, each checked with a one-cell test (see the README):
  1. Escaped instance names such as \\dpath.a_reg.out[0]$_DFFE_PP_ are read as a hierarchy
     path. All escaped instance names get plain names, the same in netlist and SDF.
  2. IOPATH (posedge CLK) Q does not match the model path (CLK => Q). The flip-flops here only
     change on the rising edge, so "(posedge CLK) Q" is rewritten as "CLK Q".
  3. INTERCONNECT (wire delay) entries are not supported. They are left in, Icarus skips them;
     the largest one is reported so the size of what is lost is known.
The SDF must carry typical values (write_sdf -include_typ): Icarus uses the typical entry of
each (min:typ:max) triplet, and an empty one means zero delay.
  4. OpenSTA's "typical" is the midpoint of min and max where they differ (different input
     slews). STA's setup check uses the max delays, so every triplet is set to (max:max:max):
     the simulation then sees the same delays as the setup analysis. For a hold check, pass
     "min": every triplet becomes (min:min:min), the delays STA's hold check uses.
"""
import re
import sys


def plain(name):
    return "esc_" + re.sub(r"[^A-Za-z0-9_]", "_", name)


def main(net_in, sdf_in, net_out, sdf_out, pick="max"):
    if pick not in ("max", "min"):
        raise SystemExit("pick must be max or min")
    k = 3 if pick == "max" else 1
    net = open(net_in).read()
    escaped = sorted(set(re.findall(r"^\s*sky130_fd_sc_hd__\w+\s+\\(\S+)\s", net, flags=re.M)))
    mapping = {e: plain(e) for e in escaped}
    if len(set(mapping.values())) != len(mapping):
        raise SystemExit("renaming is not unique")
    for e, p in mapping.items():
        net, n = re.subn(r"(^\s*sky130_fd_sc_hd__\w+\s+)\\" + re.escape(e) + r"(\s)", r"\g<1>" + p + r"\g<2>", net, flags=re.M)
        assert n == 1, (e, n)
    open(net_out, "w").write(net)

    sdf = open(sdf_in).read()
    renamed = 0

    def inst(m):
        nonlocal renamed
        raw = m.group(1)
        name = raw.replace("\\", "")
        if name in mapping:
            renamed += 1
            return f"(INSTANCE {mapping[name]})"
        return m.group(0)

    sdf = re.sub(r"\(INSTANCE\s+([^)\s]+)\)", inst, sdf)
    sdf, n_edge = re.subn(r"\(IOPATH\s+\(posedge\s+(\w+)\)\s+", r"(IOPATH \1 ", sdf)
    if re.search(r"\(IOPATH\s+\(negedge", sdf):
        raise SystemExit("negedge IOPATH found: not handled")
    triplets = re.findall(r"\(([-0-9.]*):([-0-9.]*):([-0-9.]*)\)", sdf)
    empty_typ = sum(1 for t in triplets if t[1] == "")
    spread = max((abs(float(c) - float(a)) for a, b, c in triplets if a and c), default=0.0)
    ic = [float(x) for x in re.findall(r"\(INTERCONNECT\s+\S+\s+\S+\s+\(([-0-9.]+):", sdf)]
    sdf = re.sub(r"\(([-0-9.]+):([-0-9.]+):([-0-9.]+)\)", lambda m: f"({m.group(k)}:{m.group(k)}:{m.group(k)})", sdf)
    open(sdf_out, "w").write(sdf)
    print(f"renamed {len(mapping)} escaped instances in the netlist, {renamed} in the SDF; "
          f"{n_edge} edge IOPATHs rewritten; {len(triplets)} delay triplets, {empty_typ} with empty typical, "
          f"largest min/max spread {spread:.4f} ns, all set to {pick}; {len(ic)} INTERCONNECT entries (skipped by Icarus), "
          f"largest {max(ic, default=0):.4f} ns")
    if empty_typ:
        raise SystemExit("SDF has empty typical values: write it with -include_typ")
    if renamed != len(mapping):
        raise SystemExit("not every renamed instance was found in the SDF")


if __name__ == "__main__":
    main(*sys.argv[1:])
