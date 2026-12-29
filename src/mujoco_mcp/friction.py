import mujoco
import numpy as np

from .names import Names

MAX_PARTNERS = 3
MAX_NOTES = 10


def _overruling(model, geom: int) -> np.ndarray:
    body = model.geom_bodyid
    weld = model.body_weldid[body]
    parent = model.body_weldid[model.body_parentid[weld]]
    touches = (model.geom_contype & model.geom_conaffinity[geom]) | (model.geom_conaffinity & model.geom_contype[geom])
    partners = (touches != 0) & (weld != weld[geom])
    if not model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT):
        family = (weld != 0) & (weld[geom] != 0) & ((weld == parent[geom]) | (parent == weld[geom]))
        partners &= ~family
    signature = (np.minimum(body, body[geom]) << 16) + np.maximum(body, body[geom])
    partners &= ~np.isin(signature, model.exclude_signature)
    partners[model.pair_geom2[model.pair_geom1 == geom]] = False
    partners[model.pair_geom1[model.pair_geom2 == geom]] = False
    priority, condim = model.geom_priority, model.geom_condim
    shared = np.maximum(condim, condim[geom])
    used = np.stack([shared >= 3, shared >= 4, shared >= 6], axis=1)
    larger = (used & (model.geom_friction > model.geom_friction[geom])).any(axis=1)
    return np.flatnonzero(partners & ((priority > priority[geom]) | (larger & (priority == priority[geom]))))


def friction_notes(model, names: Names, geoms, pairs) -> list[str]:
    if not geoms and not pairs:
        return []
    if model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE):
        return [
            "The model overrides contact parameters globally (option o_friction), so these frictions have no effect."
        ]
    notes = []
    for name in geoms:
        geom = names.index("geom", name)
        overruling = _overruling(model, geom)
        if overruling.size:
            listed = ", ".join(
                f"'{names.name('geom', i)}' {np.round(model.geom_friction[i], 9).tolist()}"
                for i in overruling[:MAX_PARTNERS]
            )
            more = overruling.size - MAX_PARTNERS
            notes.append(
                f"geom_friction of '{name}' does not decide its contacts with {listed}"
                + (f" and {more} more geom(s)" if more > 0 else "")
                + ": the other geom has a larger coefficient or a higher priority. "
                "Configure that geom too, or lower both."
            )
        involved = np.flatnonzero((model.pair_geom1 == geom) | (model.pair_geom2 == geom))
        explicit = [pair for pair in (names.name("pair", i) for i in involved) if pair not in pairs]
        if explicit:
            notes.append(
                f"geom_friction of '{name}' does not affect contact pair(s) {', '.join(explicit[:MAX_PARTNERS])}"
                f"{', ...' if len(explicit) > MAX_PARTNERS else ''}: use pair_friction for those."
            )
    if len(notes) > MAX_NOTES:
        notes = [*notes[:MAX_NOTES], f"{len(notes) - MAX_NOTES} more friction note(s) omitted."]
    return notes
