"""Single-teacher choices for prompt tuning and distillation."""

from typing import NamedTuple


class TeacherSpec(NamedTuple):
    model: str
    pretrained: str
    output_dim: int


# The first five keys match the raw retrieval experiments in Table 7.
TEACHERS = {
    "dfn5b_h14": TeacherSpec("ViT-H-14-quickgelu", "dfn5b", 1024),
    "dfn2b_l14": TeacherSpec("ViT-L-14", "dfn2b_s39b", 768),
    "laion_h14": TeacherSpec("ViT-H-14", "laion2b_s32b_b79k", 1024),
    "metaclip_l14": TeacherSpec("ViT-L-14", "metaclip_fullcc", 768),
    "openai_l14": TeacherSpec("ViT-L-14", "openai", 768),
    "openai_b32": TeacherSpec("ViT-B-32", "openai", 512),
}
