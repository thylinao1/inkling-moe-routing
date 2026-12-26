"""Architecture constants and visit<->(physical_layer, pass) mappings for Inkling 2 Mini.

All architectural facts verified directly against `thinkingmachines/Inkling-2-Mini/config.json`
and `decoderesearch/interp-engine` (v1.20.4) on 2026-12-26.
"""

from __future__ import annotations

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
NEURONPEDIA_MODEL_ID = "inkling-2-mini"
NEURONPEDIA_S3_BASE = "https://neuronpedia-datasets.s3.us-east-1.amazonaws.com"
NEURONPEDIA_WEB_BASE = "https://www.neuronpedia.org/inkling-2-mini"

HIDDEN_SIZE = 2304
NUM_PHYSICAL_LAYERS = 24
NUM_VISITS = 48
CORE_START = 6
CORE_END = 18  # exclusive
NUM_PASSES = 3
N_LAYERS_PER_ATTN_RES_BLOCK = 6

N_EXPERTS = 128
TOP_K = 8
N_SHARED_EXPERTS = 0
INTERMEDIATE_SIZE = 1152
NEURONS_PER_VISIT = N_EXPERTS * INTERMEDIATE_SIZE  # 147,456
TOTAL_NEURONS = NUM_VISITS * NEURONS_PER_VISIT  # 7,077,888
ROUTE_SCALE = 8.0
MLP_GATE_SOFTCAP = 4.0
MLP_UP_SOFTCAP = 25.0
GATE_RANK = 64

# Full-attention physical layers (end of each 6-layer block; others use sliding_window=1024)
FULL_ATTN_PHYSICAL_LAYERS = (5, 11, 17, 23)
LOCAL_ATTN_PHYSICAL_LAYERS = tuple(i for i in range(NUM_PHYSICAL_LAYERS) if i not in FULL_ATTN_PHYSICAL_LAYERS)

# Anchor visits for deep S3 explanation + embedding streaming:
# Prelude start/end (0, 5), every looped block start/end + physical layer 12 (matching Neuronpedia's
# featured Skip-Loop examples and visits 24/35/36 SAEs), and Coda start/end (42, 47).
S3_ANCHOR_VISITS = (0, 5, 6, 11, 12, 17, 18, 23, 24, 29, 30, 35, 36, 41, 42, 47)

# 6 corpus domain strata
DOMAIN_STRATA = (
    "prose",
    "code",
    "math_symbolic",
    "multihop_reasoning",
    "multilingual",
    "conversational_instruction",
)


def visit_to_layer_pass(visit: int) -> tuple[int, int]:
    """Map unrolled visit index (0..47) -> (physical_layer 0..23, pass_idx 0..2).

    Prelude (visits 0..5) and Coda (visits 42..47) run once (pass_idx=0).
    Looped core physical layers 6..17 run on passes 0, 1, 2:
      Pass 1 (pass_idx=0): visits 6..17
      Pass 2 (pass_idx=1): visits 18..29
      Pass 3 (pass_idx=2): visits 30..41
    """
    if not 0 <= visit < NUM_VISITS:
        raise ValueError(f"visit must be in [0, {NUM_VISITS - 1}], got {visit}")
    if visit < CORE_START:
        return visit, 0
    core_len = CORE_END - CORE_START  # 12
    core_total = core_len * NUM_PASSES  # 36
    if visit < CORE_START + core_total:
        rel = visit - CORE_START
        return CORE_START + (rel % core_len), rel // core_len
    return CORE_END + (visit - (CORE_START + core_total)), 0


def layer_pass_to_visit(layer: int, pass_idx: int = 0) -> int:
    """Inverse of visit_to_layer_pass."""
    if not 0 <= layer < NUM_PHYSICAL_LAYERS:
        raise ValueError(f"layer must be in [0, {NUM_PHYSICAL_LAYERS - 1}], got {layer}")
    if layer < CORE_START:
        if pass_idx != 0:
            raise ValueError(f"prelude layer {layer} only runs on pass_idx=0")
        return layer
    if layer < CORE_END:
        if not 0 <= pass_idx < NUM_PASSES:
            raise ValueError(f"core layer {layer} pass_idx must be in 0..{NUM_PASSES - 1}")
        return CORE_START + pass_idx * (CORE_END - CORE_START) + (layer - CORE_START)
    if pass_idx != 0:
        raise ValueError(f"coda layer {layer} only runs on pass_idx=0")
    return CORE_START + NUM_PASSES * (CORE_END - CORE_START) + (layer - CORE_END)


def visit_metadata(visit: int) -> dict:
    """Return structured metadata for a visit (0..47)."""
    layer, pass_idx = visit_to_layer_pass(visit)
    if visit < CORE_START:
        stage = "prelude"
    elif visit >= CORE_START + NUM_PASSES * (CORE_END - CORE_START):
        stage = "coda"
    else:
        stage = f"pass_{pass_idx + 1}"
    attn_res_block = visit // N_LAYERS_PER_ATTN_RES_BLOCK  # 0..7 across unrolled 48 visits
    pos_in_block = visit % N_LAYERS_PER_ATTN_RES_BLOCK  # 0..5
    physical_block = layer // N_LAYERS_PER_ATTN_RES_BLOCK  # 0=Block1, 1=Block2, 2=Block3, 3=Block4
    return {
        "visit": visit,
        "physical_layer": layer,
        "pass_idx": pass_idx,
        "pass_num": pass_idx + 1 if CORE_START <= layer < CORE_END else 0,
        "stage": stage,
        "physical_block": physical_block + 1,
        "unrolled_block": attn_res_block + 1,
        "pos_in_block": pos_in_block,
        "is_block_start": pos_in_block == 0,
        "is_block_end": pos_in_block == N_LAYERS_PER_ATTN_RES_BLOCK - 1,
        "is_full_attention": layer in FULL_ATTN_PHYSICAL_LAYERS,
        "has_mlp_message": CORE_START <= layer < CORE_END and pass_idx >= 1,
    }


def flat_neuron_to_expert_unit(flat_index: int) -> tuple[int, int]:
    """Neuronpedia mapping: flat_index = expert * 1152 + unit."""
    if not 0 <= flat_index < NEURONS_PER_VISIT:
        raise ValueError(f"flat_index out of range: {flat_index}")
    return divmod(flat_index, INTERMEDIATE_SIZE)


def neuronpedia_url(visit: int, flat_index: int) -> str:
    return f"{NEURONPEDIA_WEB_BASE}/{visit}/{flat_index}"
