"""Where every artifact lives.

One rule: a condition has an id, and the id determines the filename at every
stage. `ls results/generated` then tells you exactly what has been generated, and
`ls results/folded` what has been folded, with no lookup table in between.

The previous project used letter prefixes (A_, C_, F_, H_) plus a module that
mapped a prefix to the folder that owned it. That is what we are avoiding.

Condition ids are underscore-joined fields, so they sort and grep usefully:

    experiment2_fraction25_random_block10_family_confidence

    experiment      experiment1 | experiment2 | experiment3 |
                    experiment3_high | experiment4 | pilot
    fraction        fraction0 | fraction10 | fraction25 | fraction50 |
                    fraction100          how much of the chain is specified
    selection       random | homogeneous | buried      which positions
    block           block1 | block5 | block10 | block25    how they are grouped
    supplied        family | exact        family labels or exact residues
    sampler         confidence | random | margin | probe5 | probe10 |
                    probe5_phased | probe10_phased | probe10_family_hidden |
                    attention_dapd | entropy_bounded |
                    confidence_steps150 | confidence_steps200
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# inputs
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "ckpt")
STRUCTURES = os.path.join(DATA, "cath_domains")        # downloaded .pdb files

# preparation outputs, all CPU-only and all written before any generation
PREPARATION = os.path.join(ROOT, "results", "preparation")
REFERENCES = os.path.join(PREPARATION, "references.json")      # the 10 refs
RESIDUES = os.path.join(PREPARATION, "residues.json")          # per-residue table
WINDOWS = os.path.join(PREPARATION, "windows.json")            # candidate blocks
MASKS = os.path.join(PREPARATION, "masks.json")                # every mask
# The pilot tunes hyperparameters, so it MUST run on different proteins from
# the ones the final numbers are reported on.
PILOT_REFERENCES = os.path.join(PREPARATION, "pilot_references.json")
PILOT_MASKS = os.path.join(PREPARATION, "pilot_masks.json")
# Written by analysis/pilot_dependency.py once the acceptance criteria have
# been applied. The final experiment is built FROM this file, not from
# hardcoded defaults, so the configuration the pilot chose is the one that
# runs.
FROZEN_SAMPLER = os.path.join(PREPARATION, "frozen_sampler.json")
# incomplete | rejected | accepted. The final driver refuses to run the
# dependency arms unless this says accepted.
PILOT_STATUS = os.path.join(PREPARATION, "pilot_status.json")
FEASIBILITY = os.path.join(PREPARATION, "feasibility.md")

# per-condition stage outputs
#
# PFC_RESULTS redirects them, so a second backbone's panel is written beside
# the first instead of over it:
#
#     PFC_RESULTS=results_esm150m bash run/esm_panel.sh
#
# PREPARATION IS DELIBERATELY NOT REDIRECTED. Both panels must condition on
# the identical frozen references and masks, or the from-scratch model stops
# being a no-pretrain ablation and becomes a differently-conditioned
# experiment. The manifest stays shared for the same reason: it defines which
# conditions exist, not what any backbone produced.
_OUT = os.environ.get("PFC_RESULTS") or "results"
if not os.path.isabs(_OUT):
    _OUT = os.path.join(ROOT, _OUT)
RESULTS = _OUT
GENERATED = os.path.join(_OUT, "generated")
FOLDED = os.path.join(_OUT, "folded")
REFERENCE_TM = os.path.join(_OUT, "reference_tm")
SEQUENCE_METRICS = os.path.join(_OUT, "sequence_metrics")
LOCAL_STRUCTURE = os.path.join(_OUT, "local_structure")
FACTORIZATION = os.path.join(_OUT, "factorization")
ANALYSIS = os.path.join(_OUT, "analysis")
MANIFEST = os.path.join(ROOT, "results", "manifest.json")

# stage -> directory. The stage name is what drivers and the README use.
#   generated          sequences and the sampler's own log            (GPU)
#   folded             ESMFold pLDDT / pTM / pAE                      (GPU)
#   reference_tm       TM-score against the reference crystal         (CPU)
#   sequence_metrics   identity, diversity, pseudo-perplexity         (CPU)
#   local_structure    local backbone RMSD, secondary-structure match (CPU)
#   factorization      the post-hoc parallel-commit error diagnostic   (GPU)
_STAGES = {"generated": GENERATED, "folded": FOLDED,
           "reference_tm": REFERENCE_TM,
           "sequence_metrics": SEQUENCE_METRICS,
           "local_structure": LOCAL_STRUCTURE,
           "factorization": FACTORIZATION}


def stage_file(stage, condition_id):
    """Path of one condition's output at one stage. Creates the directory."""
    if stage not in _STAGES:
        raise KeyError("unknown stage %r; have %s"
                       % (stage, sorted(_STAGES)))
    d = _STAGES[stage]
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%s.json" % condition_id)


def done(stage, condition_id):
    """True if this condition already has output at this stage.

    Drivers skip finished work by default, so a job that dies halfway can be
    resubmitted without redoing what landed. Nothing is ever overwritten
    unless --force is passed.
    """
    return os.path.exists(stage_file(stage, condition_id))


def ensure_dirs():
    for d in (PREPARATION, GENERATED, FOLDED, REFERENCE_TM,
              SEQUENCE_METRICS, LOCAL_STRUCTURE, FACTORIZATION,
              ANALYSIS, STRUCTURES):
        os.makedirs(d, exist_ok=True)
