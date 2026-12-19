"""Write Verilog models with timing paths for the sky130 cells a netlist uses, from a Liberty file.

    python3 lib2verilog.py <liberty.lib> <netlist.v> <out.v>

Each model has the cell's logic (from the Liberty "function" and "ff" groups) and a specify
block with one module path per Liberty timing arc: (A => Y) for combinational arcs and
(CLK => Q) for clock-to-output arcs. The paths carry zero delay; $sdf_annotate fills in the
delays that OpenSTA computed, so the simulation sees the same cell and wire delays as the
static timing analysis. Setup and hold arcs become no module path; the simulator does not
check them, but data that arrives late is captured wrongly, which the testbench detects.
Cells with asynchronous set/reset, latches or state tables are refused, not modelled wrongly.
"""
import re
import sys


# ---------------------------------------------------------------- a small Liberty parser
def tokens(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = text.replace("\\\n", " ")
    for m in re.finditer(r'"[^"]*"|[{}();:,]|[^\s{}();:,"]+', text):
        yield m.group(0)


def parse(toks):
    """Group: (name, [args], {attr: value}, [subgroups])."""
    toks = list(toks)
    pos = 0

    def group_body():
        nonlocal pos
        attrs, groups = {}, []
        while toks[pos] != "}":
            name = toks[pos]
            pos += 1
            if toks[pos] == ":":  # simple attribute
                pos += 1
                val = []
                while toks[pos] != ";":
                    val.append(toks[pos])
                    pos += 1
                pos += 1
                attrs[name] = " ".join(val).strip('"')
            elif toks[pos] == "(":
                pos += 1
                args = []
                while toks[pos] != ")":
                    if toks[pos] != ",":
                        args.append(toks[pos].strip('"'))
                    pos += 1
                pos += 1
                if toks[pos] == "{":
                    pos += 1
                    a, g = group_body()
                    pos += 1  # }
                    groups.append((name, args, a, g))
                else:  # complex attribute
                    if toks[pos] == ";":
                        pos += 1
                    attrs.setdefault(name, args)
            else:
                pos += 1
        return attrs, groups

    name = toks[pos]; pos += 1
    assert toks[pos] == "("
    while toks[pos] != "{":
        pos += 1
    pos += 1
    attrs, groups = group_body()
    return (name, [], attrs, groups)


# ---------------------------------------------------------------- Liberty function -> Verilog
def vexpr(f):
    f = f.strip().strip('"')
    if f in ("1", "0"):
        return "1'b" + f
    f = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)'", r"(~\1)", f)        # postfix complement
    f = f.replace("!", "~").replace("*", "&").replace("+", "|")
    f = re.sub(r"([A-Za-z0-9_)])\s+(?=[A-Za-z_(~])", r"\1 & ", f)  # implicit AND by space
    return f


def model(name, cell):
    _, _, attrs, groups = cell
    pins = [(g[1][0], g[2], g[3]) for g in groups if g[0] == "pin"]
    for kind in ("latch", "statetable", "ff_bank", "latch_bank"):
        if any(g[0] == kind for g in groups):
            raise SystemExit(f"{name}: '{kind}' not supported")
    ffs = [g for g in groups if g[0] == "ff"]
    lines, paths = [], []
    ports = [p for p, _, _ in pins]
    lines.append(f"module {name} ({', '.join(ports)});")
    for p, a, _ in pins:
        d = a.get("direction", "input")
        lines.append(f"  {'output' if d == 'output' else 'input'} {p};")
    for ff in ffs:
        q, qn = ff[1][0], ff[1][1]
        fa = ff[2]
        if "clear" in fa or "preset" in fa:
            raise SystemExit(f"{name}: asynchronous clear/preset not supported")
        clk = vexpr(fa["clocked_on"])
        if not re.fullmatch(r"[A-Za-z_]\w*", clk):
            raise SystemExit(f"{name}: clock '{clk}' is not a plain pin")
        nxt = vexpr(fa["next_state"])
        lines += [f"  reg {q}, {qn};",
                  f"  always @(posedge {clk}) begin {q} <= {nxt}; {qn} <= ~({nxt}); end"]
    for p, a, sub in pins:
        if a.get("direction") != "output":
            continue
        if "function" in a:
            lines.append(f"  assign {p} = {vexpr(a['function'])};")
        for t in sub:
            if t[0] != "timing":
                continue
            ttype = t[2].get("timing_type", "combinational")
            rel = t[2].get("related_pin", "").strip('"')
            for r in rel.split():
                if ttype in ("combinational", "combinational_rise", "combinational_fall"):
                    paths.append(f"    ({r} => {p}) = (0, 0);")
                elif ttype in ("rising_edge", "falling_edge"):
                    paths.append(f"    ({r} => {p}) = (0, 0);")
    paths = sorted(set(paths))
    if paths:
        lines += ["  specify"] + paths + ["  endspecify"]
    lines.append("endmodule")
    return "\n".join(lines)


def main(lib, netlist, out):
    used = sorted(set(re.findall(r"^\s*(sky130_fd_sc_hd__\w+)\s+\S+\s*\(", open(netlist).read(), flags=re.M)))
    text = open(lib).read()
    cells = {}
    # parse only the cell groups we need: cut each "cell (name) { ... }" by brace matching
    for name in used:
        m = re.search(r'\bcell\s*\(\s*"?%s"?\s*\)\s*\{' % re.escape(name), text)
        if not m:
            raise SystemExit(f"cell {name} not in {lib}")
        depth, i = 1, m.end()
        while depth:
            c = text[i]
            depth += (c == "{") - (c == "}")
            i += 1
        cells[name] = parse(tokens(text[m.start():i]))
    with open(out, "w") as f:
        f.write("// Generated by lib2verilog.py from %s\n`timescale 1ns/1ps\n\n" % lib.split("/")[-1])
        for name in used:
            f.write(model(name, cells[name]) + "\n\n")
    n_paths = sum(model(c, cells[c]).count("=>") for c in used)
    print(f"{len(used)} cell types, {n_paths} module paths -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
