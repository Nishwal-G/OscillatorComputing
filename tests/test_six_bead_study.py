"""Regression checks against measurements from the six-bead run."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rowerlib.transistor.cli import REFERENCE, DEVICES
from rowerlib.transistor.messages import decode, mean_vector, random_word
from rowerlib.transistor.operating_map import output_bits, summarise
from rowerlib.transistor.report import branch_coordinates, chain_differences


class StudyTests(unittest.TestCase):
    def test_bit_boundary_and_invalid_read(self):
        ref = np.exp(1j * np.deg2rad(-70))
        self.assertEqual(decode(ref, np.exp(1j * np.deg2rad(-58)))[1], 1)
        self.assertEqual(decode(1, 1)[1], 0)
        self.assertEqual(decode(0, 1)[1], -1)
        # A sample at the upper edge belongs to the following interval.
        z = mean_vector(np.arange(4), np.array([np.nan, 0.0, 0.0, np.pi]), 1, 3)
        self.assertAlmostEqual(z.real, 1.0)

    def test_words_are_balanced_within_each_block(self):
        for seed in range(870100, 870110):
            word = random_word(seed)
            self.assertEqual(len(word), 32)
            for index in range(0, 32, 8):
                self.assertEqual(word[index : index + 8].count("1"), 4)

    def test_archived_cells_and_configurations(self):
        selection = json.loads((REFERENCE / "selection.json").read_text())
        report = REFERENCE / Path(selection["report"]).name
        cells = pd.read_csv(REFERENCE / "six_bead_dec01/message_cells.csv")
        self.assertEqual(len(cells), 150)
        for name in selection["names"]:
            score = json.loads(
                (report / "source" / name / "baseline/score.json").read_text()
            )
            self.assertEqual(
                json.loads((DEVICES / f"{name}.json").read_text()),
                score["configuration"],
            )
            bits = output_bits(pd.read_csv(report / "messages" / name / "bits.csv"))
            if name == "chain_28":
                middle = bits[bits.cycles == 8]
                errors = middle.decoded.ne(middle.sent).groupby(middle.gate).sum()
                self.assertEqual(errors.tolist(), [93, 1, 2])
            if name != "start_T":
                archived = summarise(bits, name)
                matched = archived.merge(
                    cells[cells.geometry == name],
                    on=["gate", "bit_rate"],
                    validate="one_to_one",
                )
                self.assertEqual(len(matched), 9)
                np.testing.assert_allclose(
                    matched.balanced_ber_x, matched.balanced_ber_y, atol=1e-12
                )

    def test_proposal_medians_match_run(self):
        folder = REFERENCE / "six_bead_dec01"
        raw = pd.read_csv(folder / "scored_proposals.csv")
        expected = pd.read_csv(folder / "branch_tilt_by_chain.csv").set_index("chain")
        computed = chain_differences(branch_coordinates(raw)).set_index("chain")
        pd.testing.assert_frame_equal(expected, computed[expected.columns], atol=1e-10)
