import mujoco
import numpy as np

from .contact import flex_bodies
from .names import Names

MAX_PARTNERS = 3
MAX_NOTES = 10
MIXING = (
    ("the larger value", np.maximum),
    ("the geometric mean", lambda a, b: np.sqrt(a * b)),
    ("the smaller value", np.minimum),
)
REMEDIES = {
    "geom": "Set geom_friction of the other geom too.",
    "flex": "The friction of a flex can only be changed in the model.",
}


def _geom_partners(model, geom: int) -> np.ndarray:
    body = model.geom_bodyid
    weld = model.body_weldid[body]
    parent = model.body_weldid[model.body_parentid[weld]]
    moving = model.body_treeid[body] >= 0
    touches = (model.geom_contype & model.geom_conaffinity[geom]) | (model.geom_conaffinity & model.geom_contype[geom])
    partners = (touches != 0) & (weld != weld[geom]) & (moving | moving[geom])
    if not model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT):
        family = (weld != 0) & (weld[geom] != 0) & ((weld == parent[geom]) | (parent == weld[geom]))
        partners &= ~family
    signature = (np.minimum(body, body[geom]) << 16) + np.maximum(body, body[geom])
    partners &= ~np.isin(signature, model.exclude_signature)
    partners[model.pair_geom2[model.pair_geom1 == geom]] = False
    partners[model.pair_geom1[model.pair_geom2 == geom]] = False
    return np.flatnonzero(partners)


def _flex_partners(model, geom: int) -> np.ndarray:
    body = model.geom_bodyid[geom]
    touches = (model.flex_contype & model.geom_conaffinity[geom]) | (model.flex_conaffinity & model.geom_contype[geom])
    partners = []
    for flex in np.flatnonzero(touches):
        bodies = flex_bodies(model, flex)
        moving = model.body_treeid[body] >= 0 or (model.body_treeid[bodies] >= 0).any()
        if moving and (model.body_weldid[bodies] != model.body_weldid[body]).any():
            partners.append(flex)
    return np.array(partners, dtype=int)


def _mixing(model):
    return MIXING[int(getattr(model.opt, "fricmix", 0))]


def _compare(model, geom: int, kind: str, partners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fields = ("priority", "condim", "friction")
    priority, condim, friction = (getattr(model, f"{kind}_{field}")[partners] for field in fields)
    own_condim, own_friction = model.geom_condim[geom], model.geom_friction[geom]
    lower, higher = priority < model.geom_priority[geom], priority > model.geom_priority[geom]
    dim = np.select([lower, higher], [own_condim, condim], np.maximum(condim, own_condim))
    both = _mixing(model)[1](friction, own_friction)
    mixed = np.select([lower[:, None], higher[:, None]], [own_friction, friction], both)
    used = dim[:, None] >= np.array([3, 4, 6])
    differs = ~np.isclose(mixed, own_friction, rtol=1e-9, atol=0.0)
    return partners[(used & differs).any(axis=1)], partners[dim == 1]


def _listed(labels: list[str], total: int | None = None) -> str:
    more = (len(labels) if total is None else total) - MAX_PARTNERS
    return ", ".join(labels[:MAX_PARTNERS]) + (f" and {more} more" if more > 0 else "")


def _geom_notes(model, names: Names, name: str, pairs) -> list[str]:
    geom, notes, reachable = names.index("geom", name), [], False
    overruled, frictionless, remedies, found = [], [], [], np.zeros(2, dtype=int)
    for kind, partners in (("geom", _geom_partners(model, geom)), ("flex", _flex_partners(model, geom))):
        reachable |= partners.size > 0
        larger, smooth = _compare(model, geom, kind, partners)
        friction, prefix = getattr(model, f"{kind}_friction"), "flex " if kind == "flex" else ""
        found += larger.size, smooth.size
        overruled += [
            f"{prefix}'{names.name(kind, i)}' {np.round(friction[i], 9).tolist()}" for i in larger[:MAX_PARTNERS]
        ]
        if larger.size:
            remedies.append(REMEDIES[kind])
        frictionless += [f"{prefix}'{names.name(kind, i)}'" for i in smooth[:MAX_PARTNERS]]
    if overruled:
        notes.append(
            f"geom_friction of '{name}' alone does not decide its contacts with {_listed(overruled, found[0])}: "
            f"a contact uses the side with the higher priority, or else {_mixing(model)[0]}. {' '.join(remedies)}"
        )
    if frictionless:
        notes.append(
            f"geom_friction of '{name}' has no effect on its contacts with {_listed(frictionless, found[1])}: "
            "they are frictionless (condim 1)."
        )
    involved = np.flatnonzero((model.pair_geom1 == geom) | (model.pair_geom2 == geom))
    explicit = [f"'{pair}'" for pair in (names.name("pair", i) for i in involved) if pair not in pairs]
    if explicit:
        notes.append(
            f"geom_friction of '{name}' does not affect contact pair(s) {_listed(explicit)}: "
            "use pair_friction for those."
        )
    if not reachable and not involved.size:
        notes.append(
            f"geom_friction of '{name}' has no effect: nothing can touch this geom "
            "(see contype, conaffinity, contact exclusions and whether a body can move)."
        )
    return notes


def friction_notes(model, names: Names, geoms, pairs) -> list[str]:
    if not geoms and not pairs:
        return []
    D = mujoco.mjtDisableBit
    if model.opt.disableflags & int(D.mjDSBL_CONTACT | D.mjDSBL_CONSTRAINT):
        return ["Contacts are disabled in this model (option flag), so these frictions have no effect."]
    if model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE):
        return [
            "The model overrides contact parameters globally (option o_friction), so these frictions have no effect."
        ]
    notes = [note for name in geoms for note in _geom_notes(model, names, name, pairs)]
    smooth = [f"'{name}'" for name in pairs if model.pair_dim[names.index("pair", name)] == 1]
    if smooth:
        notes.append(f"pair_friction of {_listed(smooth)} has no effect: the contact is frictionless (condim 1).")
    if len(notes) > MAX_NOTES:
        notes = [*notes[:MAX_NOTES], f"{len(notes) - MAX_NOTES} more friction note(s) omitted."]
    return notes
