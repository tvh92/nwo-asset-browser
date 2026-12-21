"""Attach other models to the one the 3D view shows (a tablet in a hand, a pilot in a seat): the window behind Attach….

It edits the ``props`` of the shown model's games.setup.ModelSetup; every change reloads the 3D view, and exports of the
model take the same setup."""
from __future__ import annotations

import queue
import threading
from dataclasses import replace

from nwo.app.theme import apply_titlebar
from nwo.games.setup import Prop

LISTED = 300          # models the search lists at once
REST = 'Rest pose'


def attach_points(payload):
    """The names a prop can be attached to: the model's locators, then its joints, each once."""
    names = [m['name'] for m in payload.get('locators') or [] if m.get('name')]
    return list(dict.fromkeys(names + [name for name in payload.get('joint_names') or [] if name]))


def matching(records, query):
    """Archive models whose path holds every word of ``query``; shortest names first."""
    words = query.casefold().split()
    if not words:
        return []
    found = [r for r in records if getattr(r, 'model_id', None) and not getattr(r, 'no_geometry', False)
             and all(word in r.archive_path.casefold() for word in words)]
    return sorted(found, key=lambda r: (len(r.display_name), r.display_name))


def ordered_clips(clips, host):
    """The prop's clips with the ones that name the host first (the centipede's pilot clips on the centipede)."""
    named = [clip for clip in clips if host.casefold() in clip.casefold()]
    return named + [clip for clip in clips if clip not in set(named)]


def numbers(text, count, name):
    """``count`` numbers of a field such as '0, 1.5, 0'; raises ValueError naming the field."""
    parts = text.replace(',', ' ').split()
    try:
        values = tuple(float(part) for part in parts)
    except ValueError:
        values = ()
    if len(values) != count or any(value != value or abs(value) == float('inf') for value in values):
        raise ValueError(f"{name}: enter {count} number{'s' if count > 1 else ''}, such as {'0, 0, 0' if count > 1 else '1'}")
    return values


class AttachDialog:
    """One window per app, for the model shown when it opened; it closes when another model is shown."""

    def __init__(self, tk, ttk, parent, payload, props, records, read_clips, changed):
        self.tk, self.ttk = tk, ttk
        self.model_id, self.host = payload['model_id'], payload['source_path'].rsplit('/', 1)[-1].rsplit('.', 1)[0]
        self.props, self.records, self.read_clips, self.changed = list(props), list(records), read_clips, changed
        self.found, self.clips, self.job, self.search_job = [], [], 0, None
        self.answers = queue.Queue()
        points = attach_points(payload)
        top = self.top = tk.Toplevel(parent)
        top.withdraw()
        top.title(f'Attach to {self.host}')
        top.transient(parent)
        top.minsize(520, 480)
        body = ttk.Frame(top, padding=12)
        body.pack(fill='both', expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=3)
        body.rowconfigure(10, weight=1)
        self.query, self.point, self.clip = tk.StringVar(), tk.StringVar(), tk.StringVar(value=REST)
        self.frame, self.offset = tk.StringVar(value='0'), tk.StringVar(value='0, 0, 0')
        self.rotation, self.scale = tk.StringVar(value='0, 0, 0'), tk.StringVar(value='1')
        self.status = tk.StringVar(value='Search for the model to attach.')
        ttk.Label(body, text='Model').grid(row=0, column=0, sticky='w')
        self.search = ttk.Entry(body, textvariable=self.query)
        self.search.grid(row=0, column=1, sticky='ew', padx=(8, 0))
        self.query.trace_add('write', lambda *_a: self._search_soon())
        self.results = self._list(body, 1)
        self.results.bind('<<TreeviewSelect>>', lambda _e: self._model_chosen())
        row = 2
        self.fields = {}
        for name, variable, values in (('Attach to', self.point, points), ('Pose', self.clip, (REST,)), ('Pose frame', self.frame, None),
                                       ('Offset x, y, z', self.offset, None), ('Rotation x, y, z (°)', self.rotation, None),
                                       ('Scale', self.scale, None)):
            ttk.Label(body, text=name).grid(row=row, column=0, sticky='w', pady=(4, 0))
            widget = ttk.Entry(body, textvariable=variable) if values is None else \
                ttk.Combobox(body, textvariable=variable, values=values, height=20, state='readonly' if name == 'Pose' else 'normal')
            widget.grid(row=row, column=1, sticky='ew', padx=(8, 0), pady=(4, 0))
            self.fields[name] = widget
            row += 1
        buttons = ttk.Frame(body)
        buttons.grid(row=row, column=0, columnspan=2, sticky='e', pady=8)
        self.add_button = ttk.Button(buttons, text='Attach', command=self.add)
        self.update_button = ttk.Button(buttons, text='Change selected', command=self.update, state='disabled')
        self.remove_button = ttk.Button(buttons, text='Remove selected', command=self.remove, state='disabled')
        for button in (self.remove_button, self.update_button, self.add_button):
            button.pack(side='left', padx=(6, 0))
        ttk.Label(body, text='Attached').grid(row=row + 1, column=0, sticky='w')
        self.attached = self._list(body, 10)
        self.attached.bind('<<TreeviewSelect>>', lambda _e: self._attached_chosen())
        ttk.Label(body, textvariable=self.status, style='Muted.TLabel', wraplength=480).grid(row=11, column=0, columnspan=2, sticky='ew', pady=(6, 0))
        self._show_attached()
        top.bind('<Escape>', lambda _e: self.close())
        top.protocol('WM_DELETE_WINDOW', self.close)
        top.update_idletasks()
        x, y = parent.winfo_rootx() + 60, parent.winfo_rooty() + 60
        top.geometry(f'560x620+{max(0, x)}+{max(0, y)}')
        top.deiconify()
        apply_titlebar(top)
        self.search.focus_set()
        self._poll()

    def _list(self, body, row):
        frame = self.ttk.Frame(body)
        frame.grid(row=row, column=0, columnspan=2, sticky='nsew', pady=(4, 0))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        tree = self.ttk.Treeview(frame, show='tree', selectmode='browse', height=5)
        scroll = self.ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.grid(row=0, column=0, sticky='nsew')
        scroll.grid(row=0, column=1, sticky='ns')
        return tree

    # The model to attach
    def _search_soon(self):
        if self.search_job:
            self.top.after_cancel(self.search_job)
        self.search_job = self.top.after(200, self._search)

    def _search(self):
        self.search_job = None
        found = matching(self.records, self.query.get())
        self.found = found[:LISTED]
        self.results.delete(*self.results.get_children())
        for i, record in enumerate(self.found):
            self.results.insert('', 'end', iid=str(i), text=f"{record.display_name}   {record.archive_path.rsplit('/', 1)[0]}")
        self.status.set(f'{len(found)} models' + (f', the first {LISTED} listed' if len(found) > LISTED else ''))

    def chosen(self):
        picked = self.results.selection()
        return self.found[int(picked[0])] if picked else None

    def _model_chosen(self):
        record = self.chosen()
        if record is not None:
            self._load_clips(record.archive_path, REST)

    def _load_clips(self, path, clip):
        """Read the prop's clips on a thread; the pose list shows them when they arrive."""
        self.job += 1
        self.clip.set(clip)
        self.fields['Pose'].configure(values=(REST,))
        job = self.job
        self.status.set('Reading its animations…')

        def work():
            try:
                self.answers.put((job, self.read_clips(path), ''))
            except Exception as error:   # the prop can still be attached in its rest pose
                self.answers.put((job, [], f'Its animations could not be read: {error}'))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        if not self.top.winfo_exists():
            return
        while not self.answers.empty():
            job, clips, error = self.answers.get()
            if job == self.job:
                self.clips = ordered_clips(clips, self.host)
                self.fields['Pose'].configure(values=(REST, *self.clips))
                self.status.set(error or (f'{len(clips)} animations to pose it with.' if clips else 'It has no animations: rest pose only.'))
        self.top.after(100, self._poll)

    # The attached models
    def _entry(self, path, look=0):
        """The Prop the fields describe, or None with the reason in the status line."""
        if self.point.get() not in self.fields['Attach to'].cget('values'):
            self.status.set('Choose a locator or joint of the model under Attach to.')
            return None
        try:
            frame = int(numbers(self.frame.get(), 1, 'Pose frame')[0])
            scale = numbers(self.scale.get(), 1, 'Scale')[0]
            if scale <= 0 or frame < 0:
                raise ValueError('Scale must be above 0 and the pose frame 0 or more')
            return Prop(path, self.point.get(), look=look, clip='' if self.clip.get() == REST else self.clip.get(), frame=frame,
                        offset=numbers(self.offset.get(), 3, 'Offset'), rotation=numbers(self.rotation.get(), 3, 'Rotation'), scale=scale)
        except ValueError as error:
            self.status.set(str(error))
            return None

    def add(self):
        record = self.chosen()
        if record is None:
            self.status.set('Search for a model and select it in the list first.')
            return
        prop = self._entry(record.archive_path)
        if prop is not None:
            self.props.append(prop)
            self._apply(len(self.props) - 1)

    def update(self):
        index = self._selected()
        if index is None:
            return
        prop = self._entry(self.props[index].path, self.props[index].look)
        if prop is not None:
            self.props[index] = replace(prop)
            self._apply(index)

    def remove(self):
        index = self._selected()
        if index is not None:
            del self.props[index]
            self._apply(None)

    def _apply(self, select):
        self._show_attached(select)
        self.changed(self.model_id, tuple(self.props))

    def _selected(self):
        picked = self.attached.selection()
        return int(picked[0]) if picked else None

    def _show_attached(self, select=None):
        self.attached.delete(*self.attached.get_children())
        for i, prop in enumerate(self.props):
            self.attached.insert('', 'end', iid=str(i), text=prop.text())
        if select is not None:
            self.attached.selection_set(str(select))
        self._buttons()

    def _buttons(self):
        state = 'normal' if self._selected() is not None else 'disabled'
        self.update_button.configure(state=state)
        self.remove_button.configure(state=state)

    def _attached_chosen(self):
        """Fill the fields from the attached model, so Change selected adjusts it."""
        self._buttons()
        index = self._selected()
        if index is None:
            return
        prop = self.props[index]
        text = lambda values: ', '.join(f'{value:g}' for value in values)   # noqa: E731
        self.point.set(prop.point)
        self.frame.set(str(prop.frame))
        self.offset.set(text(prop.offset))
        self.rotation.set(text(prop.rotation))
        self.scale.set(f'{prop.scale:g}')
        self._load_clips(prop.path, prop.clip or REST)

    def exists(self):
        return bool(self.top.winfo_exists())

    def close(self):
        if self.top.winfo_exists():
            self.top.destroy()


__all__ = ['AttachDialog', 'attach_points', 'matching', 'numbers', 'ordered_clips']
