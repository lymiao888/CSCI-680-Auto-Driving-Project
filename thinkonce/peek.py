import json, glob, sys
for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl"))[: int(sys.argv[2]) if len(sys.argv) > 2 else 1]:
    for l in open(f):
        r = json.loads(l)
        st = {k: round(v["ade"], 2) for k, v in r["stale"].items()}
        print(r["step"], "pp=%.0f pre=%.0f b1=%.0f(%d) to=%.0f(%d) acc=%d/%d same=%s exp=%.0f ade=%.2f" % (
            r["t_preproc"]*1e3, r["t_prefill"]*1e3, r["b1_decode"]*1e3, r["b1_passes"], r["to_decode"]*1e3,
            r["to_passes"], r["to_accepted"], r["to_draft_len"], r["to_identical"], r["t_expert"]*1e3, r["ade_b1"]),
            "stale=%s v=%.1f |" % (st, r["speed"]), r["b1_text"])
