"""Verifies a baked model against its manifest and its proof (items F and P).

Usage: verify MANIFEST [--unproven]   re-bakes a copy of the base model with the manifest's ablate file and bake mode,
           compares the sha256 of every attn_output and ffn_down tensor with the manifest, prints `exact` or
           `not exact: NAMES`; then checks MANIFEST's directory for proof.tsv (--unproven skips this and prints one WARN).
       verify hash MODEL.gguf         one line `NAME TAB sha256` per attn_output and ffn_down tensor (the manifest's rows)
MANIFEST and proof.tsv are flat TSV, key TAB value (proof rows may carry more fields). Manifest keys: model,
model_sha256, ablate, ablate_sha256, bake_mode (norm|plain), bin_path:bake, bin_sha256:*, tensor_sha256:NAME (baked),
base_tensor_sha256:NAME (base). proof.tsv keys: base_sha256, result (role arm|control, then a surg-eval line:
name qset rows RA MC KEEP CLOSE FIX with FIX = fixed/runaways), specificity = FIX of the arm over the mean FIX of the
controls. The proof fails when it is missing, has fewer than 3 control lines, or the specificity is below 2.
Undo is not bit exact (every bake rounds to the tensor type): the base tensor hashes are recorded so exact is a measurement.
"""
from std.pathlib import Path
from std.subprocess import run
from std.sys import argv
from gguf import Gguf

comptime MIN_SPEC = 2.0
comptime MIN_CONTROLS = 3
comptime FIX_AT = 9  # result, role, name, qset, rows, RA, MC, KEEP, CLOSE, FIX


def first(s: String) -> String:
    """The text before the first space or newline of a command output."""
    var f = s.split()
    return String(f[0]) if len(f) > 0 else String("")


def sha_file(path: String) raises -> String:
    return first(run("sha256sum '" + path + "'"))


def tensor_hashes(path: String) raises -> List[String]:
    """`name TAB sha256` of every edited tensor (attn_output, ffn_down) of a GGUF."""
    var m = Gguf(path)
    var out = List[String]()
    for i in range(len(m.tensors)):
        var n = m.tensors[i].name
        if n.endswith(".attn_output.weight") or n.endswith(".ffn_down.weight"):
            var cmd = "dd if='" + path + "' iflag=skip_bytes,count_bytes skip=" + String(m.data_offset + m.tensors[i].offset)
            cmd += " count=" + String(m.tensors[i].nbytes) + " bs=1M status=none | sha256sum"
            out.append(n + "\t" + first(run(cmd)))
    return out^


def tsv(path: String) raises -> List[List[String]]:
    var rows = List[List[String]]()
    var lines = open(path, "r").read().split("\n")
    for i in range(len(lines)):
        if lines[i].byte_length() == 0:
            continue
        var f = lines[i].split("\t")
        var r = List[String]()
        for j in range(len(f)):
            r.append(String(f[j]))
        rows.append(r^)
    return rows^


def val(rows: List[List[String]], key: String) -> String:
    for i in range(len(rows)):
        if rows[i][0] == key and len(rows[i]) > 1:
            return rows[i][1]
    return String("")


def fixed(f: List[String]) raises -> Float64:
    """The numerator of a result row's FIX field."""
    if len(f) <= FIX_AT:
        raise Error("result row has " + String(len(f)) + " fields")
    return Float64(String(f[FIX_AT].split("/")[0]))


def check_proof(path: String, base_sha: String, mut bad: List[String]) raises:
    if not Path(path).exists():
        bad.append("proof.tsv missing")
        return
    var p = tsv(path)
    if val(p, "base_sha256") != base_sha:
        bad.append("proof base_sha256 is not the manifest model_sha256")
    var arm = -1.0
    var ctl = 0
    var sum = 0.0
    for i in range(len(p)):
        if p[i][0] != "result" or len(p[i]) < 2:
            continue
        if p[i][1] == "arm":
            arm = fixed(p[i])
        elif p[i][1] == "control":
            ctl += 1
            sum += fixed(p[i])
    if arm < 0.0:
        bad.append("arm result line missing")
    if ctl < MIN_CONTROLS:
        bad.append("control line missing: " + String(ctl) + " of " + String(MIN_CONTROLS))
    if ctl == 0 or arm < 0.0:
        return
    var mean = sum / Float64(ctl)
    var spec = arm / mean if mean > 0.0 else (999.0 if arm > 0.0 else 0.0)
    var stated = val(p, "specificity")
    if stated.byte_length() == 0 or abs(Float64(stated) - spec) > 0.01:
        bad.append("stated specificity '" + stated + "' is not the recomputed " + String(spec))
    if spec < MIN_SPEC:
        bad.append("specificity " + String(spec) + " < " + String(MIN_SPEC))


def verify(mf: String, unproven: Bool) raises:
    var dir = String(run("dirname '" + mf + "'").strip())
    var man = tsv(mf)
    var bad = List[String]()
    var model = val(man, "model")
    var ablate = val(man, "ablate")
    if sha_file(model) != val(man, "model_sha256"):
        bad.append("base model changed")
    if sha_file(ablate) != val(man, "ablate_sha256"):
        bad.append("ablate file changed")
    var scratch = dir + "/verify.gguf"
    var cmd = "cp --reflink=auto '" + model + "' '" + scratch + "' && '" + val(man, "bin_path:bake") + "' '" + scratch + "' '" + ablate + "'"
    cmd += " norm" if val(man, "bake_mode") == "norm" else ""
    try:
        _ = run(cmd + " > /dev/null")
        var fresh = tensor_hashes(scratch)
        var diff = String("")
        var n = 0
        for i in range(len(man)):
            if man[i][0].startswith("tensor_sha256:") and len(man[i]) > 1:
                n += 1
                var name = String(man[i][0].removeprefix("tensor_sha256:"))
                var same = False
                for j in range(len(fresh)):
                    same = same or fresh[j] == name + "\t" + man[i][1]
                if not same:
                    diff += " " + name
        if n == 0 or n != len(fresh):
            bad.append("manifest lists " + String(n) + " tensors, the model has " + String(len(fresh)))
        if diff.byte_length() > 0:
            bad.append("not exact:" + diff)
        elif n > 0:
            print("exact")
    except e:
        bad.append("rebake failed: " + String(e))
    _ = run("rm -f '" + scratch + "'")
    if unproven:
        print("WARN unproven: proof.tsv, control lines and specificity not checked")
    else:
        check_proof(dir + "/proof.tsv", val(man, "model_sha256"), bad)
    if len(bad) > 0:
        var msg = String("FAIL verify: ")
        for i in range(len(bad)):
            msg += ("; " if i > 0 else "") + bad[i]
        raise Error(msg)
    print("PASS verify", mf)


def main() raises:
    var a = argv()
    if len(a) < 2 or (a[1] == "hash" and len(a) < 3):
        raise Error("usage: verify MANIFEST [--unproven] | verify hash MODEL.gguf")
    if a[1] == "hash":
        var h = tensor_hashes(String(a[2]))
        for i in range(len(h)):
            print(h[i])
    else:
        verify(String(a[1]), len(a) > 2 and a[2] == "--unproven")
