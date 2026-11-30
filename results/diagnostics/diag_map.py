import json, sys, os, difflib, collections
sys.path.insert(0, sys.argv[1])
from protein_conditioning.evaluation.reference_tm import read_pdb_ca
from protein_conditioning.preparation.annotate_residues import candidate_table
W = sys.argv[1]
cands, pf = candidate_table(os.path.join(W, "data/clustered_cath/devcand_ids.txt"),
                            os.path.join(W, "data/clustered_cath/heldout_patterns.json"))
print("n candidates", len(cands))
lens = [len(c["sequence"]) for c in cands]
print("sequence length: min %d max %d; <=240: %d; >240: %d" % (min(lens), max(lens), sum(l<=240 for l in lens), sum(l>240 for l in lens)))
kinds = collections.Counter()
rows = []
for c in cands:
    seq = c["sequence"]
    ca, pseq = read_pdb_ca(os.path.join(W, "data/cath_domains", c["domain_id"] + ".pdb"))
    if seq == pseq:
        k = "identical"
    elif pseq in seq:
        k = "pdb is substring of seq (terminal residues unresolved)"
    elif seq in pseq:
        k = "seq is substring of pdb"
    else:
        sm = difflib.SequenceMatcher(None, seq, pseq, autojunk=False)
        ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
        tags = collections.Counter(o[0] for o in ops)
        if set(tags) <= {"delete"}:
            k = "pdb = seq minus internal residues (unresolved gaps)"
        elif set(tags) <= {"insert"}:
            k = "pdb has extra residues"
        elif set(tags) <= {"replace"} and all((o[2]-o[1]) == (o[4]-o[3]) for o in ops):
            k = "same length, substitutions"
        else:
            k = "mixed: " + ",".join("%s=%d" % kv for kv in sorted(tags.items()))
    kinds[k] += 1
    rows.append((c["domain_id"], len(seq), len(pseq), k))
for k, v in kinds.most_common():
    print("%4d  %s" % (v, k))
print()
for r in rows[:40]:
    print("%-9s seq %4d  pdb %4d  %s" % r)
