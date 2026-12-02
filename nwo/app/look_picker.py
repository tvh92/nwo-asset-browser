"""Look picker for a batch export: a model can hold several looks (the puffer fish's Default, robot, skeleton and
blizar), and each look ticked here is exported as its own model (named after the look) that a group .blend can hold
side by side. Shown when a selected model has more than one look (nwo.export.models.variant_looks)."""
from __future__ import annotations

from nwo.app.theme import CHECK_GAP, CHECK_SIZE, _draw_check_box, apply_titlebar, current_palette


def look_text(index: int, name: str) -> str:
    return name or f"look {index}"


class LookSelection:
    """Which looks of each model are ticked. Holds no Tk state, so the rules are testable.

    ``listed`` holds (record, [(look index, name), ...]) per model. The default look starts ticked, and so does each look
    ``preticked`` ({model_id: look indices}, the look the browser shows) names."""

    def __init__(self, listed, preticked=None):
        self.models = [(record, list(looks)) for record, looks in listed]
        self.ticked = []
        for record, looks in self.models:
            wanted = {0, *(preticked or {}).get(record.model_id, ())}
            self.ticked.append({index for index, _name in looks if index in wanted} or {looks[0][0]})

    def toggle(self, model: int, index: int | None = None) -> None:
        """Tick or untick one look, or with ``index`` None every look of the model (all ticked unless all already are)."""
        looks = {i for i, _name in self.models[model][1]}
        chosen = looks if index is None else {index}
        if chosen <= self.ticked[model]:
            self.ticked[model] -= chosen
        else:
            self.ticked[model] |= chosen

    def exports(self) -> int:
        return sum(len(ticked) for ticked in self.ticked)

    def result(self) -> dict[str, list[tuple[int, str]]]:
        """{model_id: ticked (index, name) in look order} for every listed model (app.batch.export_jobs: an empty list
        leaves the model out)."""
        return {record.model_id: [(i, name) for i, name in looks if i in ticked]
                for (record, looks), ticked in zip(self.models, self.ticked)}


class LookPickerDialog:
    """Modal list of the looks of every listed model, each with a tick box; a model's row ticks all of its looks."""

    def __init__(self, tk, ttk, parent, listed, preticked=None):
        self.tk, self.ttk, self.parent = tk, ttk, parent
        self.selection = LookSelection(listed, preticked)
        self.confirmed = False
        self.status = tk.StringVar()
        self.boxes = self._tick_boxes()
        top = self.top = tk.Toplevel(parent)
        top.withdraw()
        top.title("Choose looks to export")
        top.transient(parent)
        top.minsize(460, 360)
        top.columnconfigure(0, weight=1)
        top.rowconfigure(1, weight=1)
        ttk.Label(top, text=("These models hold several looks: other versions of the model (a planet's colours, a robot "
                             "or skeleton version) or parts the game shows on their own. Each ticked look is exported as "
                             "its own model named after the look, and the group .blend holds them side by side."),
                  style="Muted.TLabel", wraplength=520, padding=(12, 12, 12, 6)).grid(row=0, column=0, sticky="ew")
        body = ttk.Frame(top, padding=(12, 0))
        body.grid(row=1, column=0, sticky="nsew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(body, show="tree", selectmode="browse")
        scrollbar = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        footer = ttk.Frame(top, padding=12)
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status).grid(row=0, column=0, sticky="w")
        ttk.Button(footer, text="Cancel", command=self._close).grid(row=0, column=1, padx=(18, 0))
        ttk.Button(footer, text="Export", command=self._ok).grid(row=0, column=2, padx=(6, 0))
        for model, (record, looks) in enumerate(self.selection.models):
            self.tree.insert("", "end", iid=f"m{model}", open=True)
            for index, name in looks:
                self.tree.insert(f"m{model}", "end", iid=f"l{model}.{index}")
        self.tree.bind("<ButtonRelease-1>", self._on_click)
        self.tree.bind("<space>", lambda _event: self._toggle(self.tree.focus()) or "break")
        top.bind("<Return>", self._ok)
        top.bind("<Escape>", lambda _event: self._close())
        top.protocol("WM_DELETE_WINDOW", self._close)
        self._refresh()

    def _tick_boxes(self) -> dict:
        palette = current_palette()
        boxes = {}
        for state, fill, border, mark in (("off", palette["field"], palette["muted"], None),
                                          ("on", palette["accent"], palette["accent"], palette["select_fg"]),
                                          ("part", palette["field"], palette["accent"], None)):
            image = self.tk.PhotoImage(master=self.parent, width=CHECK_SIZE + CHECK_GAP, height=CHECK_SIZE)
            _draw_check_box(image, fill, border, mark)
            if state == "part":
                for x in range(4, CHECK_SIZE - 4):
                    image.put(border, to=(x, 8, x + 1, 10))
            boxes[state] = image
        return boxes

    def _refresh(self) -> None:
        for model, (record, looks) in enumerate(self.selection.models):
            ticked = self.selection.ticked[model]
            state = "on" if len(ticked) == len(looks) else "off" if not ticked else "part"
            self.tree.item(f"m{model}", text=f"{record.display_name}  ({len(ticked)} of {len(looks)})",
                           image=self.boxes[state])
            for index, name in looks:
                self.tree.item(f"l{model}.{index}", text=look_text(index, name),
                               image=self.boxes["on" if index in ticked else "off"])
        count = self.selection.exports()
        self.status.set(f"{count} look{'s' if count != 1 else ''} ticked")

    def _toggle(self, item: str) -> None:
        if item.startswith("m"):
            self.selection.toggle(int(item[1:]))
        elif item.startswith("l"):
            model, index = item[1:].split(".")
            self.selection.toggle(int(model), int(index))
        else:
            return
        self._refresh()

    def _on_click(self, event) -> None:
        row = self.tree.identify_row(event.y)
        if row and self.tree.identify_element(event.x, event.y) != "Treeitem.indicator":
            self.tree.focus(row)
            self._toggle(row)

    def _close(self) -> None:
        if self.top.winfo_exists():
            self.top.destroy()

    def _ok(self, _event=None) -> None:
        self.confirmed = True
        self._close()

    def show(self) -> dict[str, list[tuple[int, str]]] | None:
        """Run the dialog until it closes: LookSelection.result(), or None when cancelled."""
        top = self.top
        top.update_idletasks()
        width = min(560, top.winfo_screenwidth() - 40)
        height = min(560, top.winfo_screenheight() - 120)
        x = max(0, (top.winfo_screenwidth() - width) // 2)
        y = max(0, (top.winfo_screenheight() - height) // 2)
        top.geometry(f"{width}x{height}+{x}+{y}")
        top.deiconify()
        top.update()
        apply_titlebar(top)
        top.grab_set()
        self.tree.focus_set()
        first = self.tree.get_children()
        if first:
            self.tree.focus(first[0])
        self.parent.wait_window(top)
        return self.selection.result() if self.confirmed else None
