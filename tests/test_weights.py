"""The checkpoint files and the revisions they are pinned to. Runs on the host,
without tace."""

import re
from typing import get_args

from atomforge_tace.spec import TACE, TACECheckpoint
from atomforge_tace.weights import CHECKPOINT_FILES, WEIGHTS_REVISIONS


def test_every_checkpoint_the_spec_offers_has_a_file():
    assert set(CHECKPOINT_FILES) == set(get_args(TACECheckpoint))


def test_every_environment_profile_has_a_revision():
    profiles = get_args(TACE.model_fields["environment_profile"].annotation)

    assert set(WEIGHTS_REVISIONS) == set(profiles)


def test_tested_weights_are_pinned_to_a_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", WEIGHTS_REVISIONS["tested"])


def test_latest_weights_follow_main():
    assert WEIGHTS_REVISIONS["latest"] == "main"
