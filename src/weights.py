"""Original OpenAI student, pinned as in 942c998."""

STUDENTS = {
    "openai_b32": dict(
        model="ViT-B-32", pretrained="openai", source_branch="main (student backbone)",
        repository="openai/CLIP", filename="ViT-B-32.pt", checkpoint_format="torchscript",
        url="https://openaipublic.blob.core.windows.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
        sha256="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    ),
}
