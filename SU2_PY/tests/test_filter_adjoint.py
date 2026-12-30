"""Regression tests for the surface adjoint window filter."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SU2_PY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SU2_PY))
os.environ.setdefault("SU2_RUN", str(SU2_PY))
from SU2.util import filter_adjoint as FILTER


class WindowTests(unittest.TestCase):
    def test_window_preserves_constant_signal(self):
        positions = np.linspace(0, 1, 257)
        values = np.full_like(positions, 2.0)
        sample_width = (positions[1] - positions[0]) / 2
        for length in (1, 3, 4, 9, 16):
            with self.subTest(length=length):
                result = FILTER.window(
                    positions, values, length * sample_width, "blackman"
                )
                np.testing.assert_allclose(result, values)

    def test_window_cli(self):
        # The outlier at the trailing edge should be clipped before smoothing.
        # The marker edges, point IDs and CSV rows have different orders.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "case.cfg").write_text(
                "MESH_FILENAME= mesh.su2\nSURFACE_ADJ_FILENAME= adjoint\n"
            )
            (root / "mesh.su2").write_text(
                "NDIME= 2\nNELEM= 2\n5 0 1 2\n5 0 2 3\nNPOIN= 4\n"
                "1 0\n0.995 0.001\n0 0\n0.5 -0.1\nNMARK= 1\n"
                "MARKER_TAG= airfoil\nMARKER_ELEMS= 4\n"
                "3 2 3\n3 0 1\n3 3 0\n3 1 2\n"
            )
            source = root / "adjoint.csv"
            source.write_text(
                '"PointID","x","y","Adjoint_Density","Surface_Sensitivity"\n'
                "2,0,0,12,2\n0,1,0,10,99\n3,0.5,-0.1,13,2\n1,0.995,0.001,11,2\n"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "SU2.util.filter_adjoint",
                    "-f",
                    "case.cfg",
                    "-t",
                    "WINDOW",
                ],
                cwd=root,
                check=True,
                env=dict(os.environ, PYTHONPATH=str(SU2_PY), MPLBACKEND="Agg"),
            )
            with (root / "adjoint_filtered.csv").open() as output:
                rows = list(csv.DictReader(output))
            with source.open() as original:
                expected = list(csv.DictReader(original))
            self.assertEqual(len(rows), len(expected))
            for row, before in zip(rows, expected):
                self.assertAlmostEqual(float(row.pop("Surface_Sensitivity")), 2.0)
                before.pop("Surface_Sensitivity")
                self.assertEqual(row, before)


if __name__ == "__main__":
    unittest.main()
