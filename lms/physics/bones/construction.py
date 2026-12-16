"""Puts the guides of skirt, tie and hair into the one system that is solved together."""

from __future__ import annotations

from lms.motion.character import HEAD, HIPS, SKIRT_COLS
from lms.motion.rig import RigData
from lms.physics.cloth.lattice import skirt_lattice
from lms.physics.guides import Guides, Outside
from lms.physics.hair.strands import twin_tail
from lms.physics.parameters import Params
from lms.physics.tie.guides import tie_as_cloth, tie_as_rod


def build_guides(rig: RigData, p: Params) -> Guides:
    """All guides a configuration simulates. Their order fixes the solver's Gauss-Seidel order."""
    g = Guides()
    if p.cloth:
        inner = skirt_lattice(g, rig, p, "skirt")
        if p.panels:
            outer = skirt_lattice(g, rig, p, "panel")
            hips = g.follow(rig.J[HIPS])
            for r in range(1, len(inner)):
                for c in range(SKIRT_COLS):
                    g.outside.append(Outside(outer[r][c], inner[r][c], hips, p.panel_gap))
    if p.tie and p.tie_model == "rod":
        if p.hair and p.hair_model == "rod":
            raise ValueError("tie_model=rod uses the tree solver; combine it with hair_model=tree or shape")
        tie_as_rod(g, rig, p)
    elif p.tie:
        tie_as_cloth(g, rig, p)
    if p.hair:
        head = g.follow(rig.J[HEAD])
        for side in ("右", "左"):
            twin_tail(g, rig, side, head, p)
    return g
