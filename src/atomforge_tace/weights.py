"""Where the checkpoints come from, pinned per environment profile.

tace downloads a named checkpoint from the Hugging Face repository's `main`
revision, so a re-upload under the same name would change the numbers with no
version change. The plugin downloads the file itself instead: the `tested`
profile at a fixed commit, `latest` at `main`, and passes tace the path.

Host-side: no heavy imports, so the mapping can be tested without tace.
"""

WEIGHTS_REPO = "xvzemin/tace-foundations"

# Hugging Face commits. Update `tested` together with the references and
# tests/tace_values.json.
WEIGHTS_REVISIONS = {
    "tested": "aa4a36a9f6a4d68d3090c0b568a7d42b8b4ef7d9",
    "latest": "main",
}

# File names in the repository. tace 0.2.4's registry names TACE-OMat24-L
# "TACE-OMat24-L.pt", which does not exist (the file is "TACE-OMAT24-L.pt").
CHECKPOINT_FILES = {
    "TACE-OAM-7M": "TACE-OAM-7M.pt",
    "TACE-OMat24-7M": "TACE-OMat24-7M.pt",
    "TACE-OAM-L": "TACE-OAM-L.pt",
    "TACE-OMat24-L": "TACE-OMAT24-L.pt",
    "TECE-OAM-RRA-1.0": "TECE-OAM-RRA-1.0.pt",
    "TECE-OMat24-RRA-1.0": "TECE-OMat24-RRA-1.0.pt",
}


def checkpoint_path(model: str, environment_profile: str) -> str:
    """Download the checkpoint (or reuse the Hugging Face cache) and return its
    local path. Runs in the worker."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=WEIGHTS_REPO,
        filename=CHECKPOINT_FILES[model],
        revision=WEIGHTS_REVISIONS[environment_profile],
    )
