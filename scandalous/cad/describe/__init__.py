# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan -> CAD from a description: a recogniser says what the features ARE, the cloud says where they are.

The recogniser (a language model, or the user) reads pictures of the scan and writes a short description: what the body
is (a box, a body of sections), what the features are (a boss, a pocket, a dimple, a hole, a slot, a notch) and which
face each is on. Everything is measured from the cloud: the body's size, tilt and edge treatment; each feature's
outline, depth, height and form. The solid is built from those measurements, graded against the scan and reported in
plain words. Geometry never invents a feature and the recogniser never measures one."""
from scandalous.cad.describe.body import (
    CELL, DICE, FACES, FLOOR, MIN_AREA, OPPOSITE, PROUD, REACH, STEP, Body, Face, fit_arches, fit_body, fit_sections,
    section_radius)
from scandalous.cad.describe.candidates import (
    Candidate, candidate_at, candidate_in, candidates, colour_images, face_images, note_image, painted_cells, picture,
    projections, region_reading)
from scandalous.cad.describe.features import FORMS, Kind, REGISTRY, forms_of, kind, kinds, profile_runs, register
from scandalous.cad.describe.fit import fit_description
from scandalous.cad.describe.frame import (
    edge_profile, fit_circle, fit_rrect, from_board, mesh, robust_plane, sdf_rrect, to_board)
from scandalous.cad.describe.report import summary
from scandalous.cad.describe.solid import (
    MISS_FULL, MISS_IN, MISS_OK, MISS_OUT, MISS_TOL, MISS_UNSEEN, build, grade, miss_colours, miss_images,
    surface_samples)

__all__ = [
    "Body", "Candidate", "DICE", "Face", "FORMS", "FACES", "FLOOR", "MIN_AREA", "OPPOSITE", "PROUD", "REACH",
    "STEP", "CELL",
    "MISS_TOL", "MISS_FULL", "MISS_OUT", "MISS_IN", "MISS_OK", "MISS_UNSEEN",
    "REGISTRY", "Kind", "kind", "kinds", "forms_of", "register",
    "fit_body", "candidates", "fit_description", "build", "grade", "summary",
    "to_board", "from_board", "mesh", "edge_profile", "profile_runs",
    "face_images", "colour_images", "candidate_at", "candidate_in", "painted_cells", "region_reading",
    "note_image", "projections", "picture",
    "surface_samples", "miss_colours", "miss_images",
    "fit_sections", "fit_arches", "section_radius",
    "fit_circle", "fit_rrect", "robust_plane", "sdf_rrect",
]
