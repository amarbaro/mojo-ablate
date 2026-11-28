"""Cuts a slice out of labelled f32 records.

Usage: pick REC.f32 LABELS RECLEN OFF LEN LABEL OUT.bin
REC.f32 holds records of RECLEN f32; LABELS has one line per record, the label first (tab separated).
Writes floats [OFF, OFF + LEN) of every record labelled LABEL; prints the count.
"""
from std.sys import argv


def main() raises:
    var a = argv()
    var rec = open(String(a[1]), "r").read_bytes()
    var labs = open(String(a[2]), "r").read().split("\n")
    var rl = Int(a[3]) * 4
    var off = Int(a[4]) * 4
    var n = Int(a[5]) * 4
    if len(rec) % rl != 0 or len(rec) // rl > len(labs):
        raise Error("pick: " + String(len(rec) // rl) + " records, " + String(len(labs)) + " labels")
    var hits = 0
    with open(String(a[7]), "w") as f:
        for r in range(len(rec) // rl):
            if String(labs[r].split("\t")[0]) == String(a[6]):
                f.write_bytes(Span(rec)[r * rl + off : r * rl + off + n])
                hits += 1
    print("PASS pick", hits, "of", len(rec) // rl, "records")
