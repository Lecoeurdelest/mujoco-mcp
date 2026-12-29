import difflib

FIELDS = {"joint": "jnt", "camera": "cam"}
LABELS = {"key": "keyframe", "pair": "contact pair"}
MAX_LISTED = 20


def unknown_name(kind: str, name, valid) -> str:
    text = f"Unknown {LABELS.get(kind, kind)} '{name}'."
    close = difflib.get_close_matches(str(name), valid, n=3)
    if close:
        text += f" Did you mean {' or '.join(repr(c) for c in close)}?"
    if not valid:
        return f"{text} The model has none."
    listed = ", ".join(valid[:MAX_LISTED])
    more = len(valid) - MAX_LISTED
    return f"{text} Valid names: {listed}" + (f", and {more} more (see mujoco_model_info)." if more > 0 else ".")


class Names:
    def __init__(self, model):
        self._model = model
        self._tables: dict[str, tuple[list[str], dict[str, int]]] = {}

    def _table(self, kind: str) -> tuple[list[str], dict[str, int]]:
        if kind not in self._tables:
            text = self._model.names
            starts = getattr(self._model, f"name_{FIELDS.get(kind, kind)}adr").tolist()
            names = [text[start : text.index(b"\0", start)].decode("utf-8", "replace") for start in starts]
            taken, used = set(names), set()
            for i, name in enumerate(names):
                if not name or name in used:
                    name = name or f"{kind}{i}"
                    while name in taken:
                        name += "_"
                    taken.add(name)
                    names[i] = name
                used.add(name)
            self._tables[kind] = names, {name: i for i, name in enumerate(names)}
        return self._tables[kind]

    def all(self, kind: str) -> list[str]:
        return self._table(kind)[0]

    def name(self, kind: str, index: int) -> str:
        return self._table(kind)[0][index]

    def index(self, kind: str, name: str) -> int:
        names, indices = self._table(kind)
        if name not in indices:
            raise ValueError(unknown_name(kind, name, names))
        return indices[name]
