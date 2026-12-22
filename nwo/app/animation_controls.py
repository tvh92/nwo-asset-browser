"""The browser's Animation controls: the clip list, previous and next, playback, root motion and layer bases."""
from __future__ import annotations
from nwo.app.clip_list import (
    LAYER_REST, NOTE_TEXT, PREVIEW_DELAY_MS, REST_POSE, STEP_KEYS, clip_leaves, clip_length, count_clips, cutscene_clips, face_clips,
    group_clips, step_clip)
from nwo.app.clip_playback import DEFAULT_SPEED, SPEEDS, ClipPlayback, playback_options
from nwo.app.model_details import source_details
from nwo.app.workers import LatestWork
from nwo.common import remember_var


class AnimationControls:
    """Part of AssetBrowser (nwo.app.browser), which owns the viewport, the loader and the workers it uses."""

    def _build_animation(self,side):
        """The Animation group of the 3D tab; hidden for a model without clips."""
        ttk=self.ttk
        self.anim_box=anim=ttk.Frame(side);anim.grid(row=4,column=0,sticky='ew',pady=(0,6))
        anim.columnconfigure(1,weight=1)
        self._build_clip_row(anim)
        self._build_playback_row(anim)
        self._build_playback(anim)

    def _build_clip_row(self,anim):
        """The clip button, which opens the clip list, and the previous and next buttons."""
        tk,ttk,tip=self.tk,self.ttk,self.app._tip
        # Row 0: the clip picker. Row 1: play/pause and the scrubber, which takes the whole width. Row 2: frame readout.
        # Row 3: speed and loop. Rows 4 and 5: what the clip list offers. One control per row, so a narrow column needs no more than its widest.
        ttk.Label(anim,text='Animation').grid(row=0,column=0,sticky='w',padx=(0,6))
        self.clip_choice=tk.StringVar(value=REST_POSE)
        # A themed button that opens a searchable clip list (_open_clip_picker), not a Tk menu. It takes the column's
        # width, whatever the divider leaves, and shortens a longer clip name with an ellipsis (_show_clip_choice).
        # It sits in a frame that sets the request (a fixed ``width`` would shrink the label area to that many characters).
        clip_holder=tk.Frame(anim,width=1)
        self.clip_button=ttk.Menubutton(clip_holder,text=REST_POSE,state='disabled')
        clip_holder.configure(height=self.clip_button.winfo_reqheight())
        self.clip_button.place(x=0,y=0,relwidth=1,relheight=1)
        self.clip_button.bind('<ButtonPress-1>',self._open_clip_picker)
        self.clip_button.bind('<KeyPress-space>',self._open_clip_picker)
        self.clip_button.bind('<Configure>',lambda _e:self._show_clip_choice(),add='+')
        self.clip_choice.trace_add('write',lambda *_a:self._show_clip_choice())
        clip_holder.grid(row=0,column=1,columnspan=2,sticky='ew')
        # Previous and next clip, in the list's order; [ and ] do the same over the viewport and these controls.
        self.clip_steps=[]
        for column,(text,offset) in enumerate((('\u25c0',-1),('\u25b6',1)),start=3):
            step=ttk.Button(anim,text=text,width=3,state='disabled',command=lambda offset=offset:self._step_clip(offset))
            step.grid(row=0,column=column,padx=(4 if column==3 else 2,0));self.clip_steps.append(step)
            tip('Previous clip in the list ([).' if offset<0 else 'Next clip in the list (]).',step)
        for widget in (self.viewport,self.clip_button,*self.clip_steps):
            widget.bind('<bracketleft>',lambda _e:self._step_clip(-1))
            widget.bind('<bracketright>',lambda _e:self._step_clip(1))
        self.viewport.bind('<ButtonPress-1>',lambda _e:self.viewport.focus_set(),add='+')   # so [ and ] reach it
        self.clip_labels=[];self.clip_notes=[];self.clip_cutscene=[];self.clip_face=[];self.clip_index=-1;self.clip_popup=None
        self.clip_open_folders=set();self.clip_search=''   # what the Animation list shows again when reopened
        self.clip_seconds=[]

    def _build_playback_row(self,anim):
        """Play, the scrubber, and what the clip list offers and plays over."""
        tk,ttk,tip=self.tk,self.ttk,self.app._tip
        self.play_button=ttk.Button(anim,text='Pause',width=8,state='disabled')
        self.play_button.grid(row=1,column=0,sticky='ew',padx=(0,6),pady=(4,0))
        self.frame_pos=tk.DoubleVar(value=0)
        self.frame_slider=ttk.Scale(anim,from_=0,to=1,variable=self.frame_pos,state='disabled')
        self.frame_slider.grid(row=1,column=1,columnspan=4,sticky='ew',pady=(4,0))
        self.hide_clips_var=remember_var(self.tk.BooleanVar(value=True),'model.hide_extra_clips')
        self.hide_clips_check=ttk.Checkbutton(anim,text='Hide copies and layers',variable=self.hide_clips_var,
                                              command=self._clip_filter_changed)
        self.hide_clips_check.grid(row=4,column=0,columnspan=5,sticky='w',pady=(2,0))
        tip('Leave out of the clip list the clips that add nothing on their own: copies of a clip another animset also holds, '
            'additive layers (aim offsets, head looks, leans and twitches, shown here on the rest pose) and clips that do not '
            'drive this skeleton. The animation picker of an export starts them unticked.',self.hide_clips_check)
        self.borrowed_var=remember_var(self.tk.BooleanVar(value=False),'model.borrowed_animsets')
        self.borrowed_check=ttk.Checkbutton(anim,text='Borrowed animsets',variable=self.borrowed_var,command=self._reload_clips)
        self.borrowed_check.grid(row=5,column=0,columnspan=5,sticky='w',pady=(2,0))
        tip('Also offer animsets the game pairs with another model whose rest rig matches this one (the Blender build\'s --borrow-animset rule). The first use reads every actor, so it is slow.',self.borrowed_check)
        self.root_motion_var=remember_var(self.tk.BooleanVar(value=False),'model.root_motion')
        self.root_motion_check=ttk.Checkbutton(anim,text='Root motion',variable=self.root_motion_var,command=self._root_motion_changed)
        self.root_motion_check.grid(row=6,column=0,columnspan=5,sticky='w',pady=(2,0))
        tip('Move the model along the clip\'s own root motion, from where the clip starts: a walk travels forward, a turn '
            'on the spot turns the whole body, a cutscene shot follows its path through the scene (it may leave the view). '
            'Off, clips play in place, as their joint tracks store them. Rift Apart only; an additive layer moves only with its base clip.',
            self.root_motion_check)
        over=ttk.Frame(anim);over.grid(row=7,column=0,columnspan=5,sticky='ew',pady=(2,0));over.columnconfigure(1,weight=1)
        ttk.Label(over,text='Over').grid(row=0,column=0,sticky='w',padx=(0,6))
        self.layer_base_var=tk.StringVar(value=LAYER_REST)
        self.layer_base_box=ttk.Combobox(over,textvariable=self.layer_base_var,state='disabled',values=(LAYER_REST,))
        self.layer_base_box.grid(row=0,column=1,sticky='ew')
        self.layer_base_box.bind('<<ComboboxSelected>>',self._layer_base_chosen)
        self.layer_bases={};self.layer_base_items=[]   # clip -> chosen base (-1 rest pose); the box's clip indices
        tip('What an additive layer (an aim, look, lean or twitch) plays over. The clips listed first share an '
            'animation graph node with the layer in the game\'s animset, best name match first, and the first of them '
            'is the default; the game picks among them at run time. Rest pose shows the layer on its own. Only for '
            'layers; other clips play as they are.',self.layer_base_box)

    def _build_playback(self,anim):
        """The frame clock behind those controls, with speed and loop."""
        tk,ttk,tip=self.tk,self.ttk,self.app._tip
        self._fill_clip_menu([])
        self.anim_box.grid_remove()   # shown only for a model with clips (_show_animation)
        self.frame_text=tk.StringVar(value='')
        ttk.Label(anim,textvariable=self.frame_text,anchor='e').grid(row=2,column=0,columnspan=5,sticky='e',pady=(2,0))
        tip('Play or pause the clip. At the rest pose, Play all plays every clip in the list\'s order, naming the one '
            'playing on the Animation button; Loop then wraps round the whole list.',self.play_button)
        tip('Drag to scrub through the clip frame by frame; in Play all, through every clip in the list.',self.frame_slider)
        tip('Pick a clip to play on the rest pose. Skinned models only.\nOver the viewport: Space plays or pauses, '
            'Left and Right step a frame, [ and ] change clip.',self.clip_button)
        self.anim_work=LatestWork()
        self.playback=ClipPlayback(self.viewport,self.app.root,self.play_button,self.frame_slider,self.frame_pos,self.frame_text,
                                   request=self._request_clip,on_clip=self._show_sequence_clip)
        self.play_button.configure(command=self.playback.toggle);self.frame_slider.configure(command=self.playback.scrub)
        self.clip_speed_var=remember_var(tk.StringVar(value=DEFAULT_SPEED),'model.clip_speed',tuple(SPEEDS))
        self.clip_loop_var=remember_var(tk.BooleanVar(value=True),'model.clip_loop')
        options=playback_options(tk,ttk,anim,self.playback,self.clip_speed_var,self.clip_loop_var)
        options.grid(row=3,column=0,columnspan=5,sticky='w',pady=(2,0))
        tip('Playback speed. Every source frame is still shown; only the frame clock changes.',options.speed_box)
        tip('Play the clip round and round. Unticked, it stops on its last frame and Play starts it again.',options.loop_check)
        # Over the viewport (click it first): Space plays or pauses, Left and Right step a frame, [ and ] change clip.
        self.playback.bind_keys(self.viewport)

    # Animation playback -------------------------------------------------
    def _set_clips(self,payload):
        clips=payload.get('clips') or []
        self._fill_clip_menu(clips,payload.get('animsets') or [],payload.get('clip_notes') or [],payload.get('clip_seconds') or [])
        self.clip_choice.set(REST_POSE)
        self._show_animation(bool(clips))
        usable=bool(clips) and self.viewport.can_animate
        self._enable_clip_controls(usable)
        game=getattr(self.source_loader,'game',None)
        self.root_motion_check.configure(state='normal' if usable and game is not None and game.has('root_motion') else 'disabled')
        if usable:self._offer_all()
        if not clips:
            self.frame_text.set(payload.get('animation_note') or ('Static model' if payload.get('kind')=='static' else ''))
        elif not self.viewport.can_animate:
            self.frame_text.set('Needs shader support')
        else:
            self._show_clip_count()

    def _shown_clips(self):
        """Indices of the clips the list offers: all of them, or without the noted ones (copies, layers, unplayable)."""
        hide=self.hide_clips_var.get()
        return [i for i in range(len(self.clip_labels)) if not (hide and i<len(self.clip_notes) and self.clip_notes[i])]

    def _show_clip_count(self):
        shown=len(self._shown_clips())
        self.frame_text.set(f'{shown} clips' if shown==len(self.clip_labels) else f'{shown} of {len(self.clip_labels)} clips')

    def _clip_filter_changed(self):
        """Hide copies and layers changed: the open list and the clip count follow; the clip playing keeps playing,
        and Play all keeps its clip when the new list still has it, else goes back to the rest pose."""
        self._close_clip_picker()
        if self.playback.sequence is not None and not self.playback.reorder(*self._sequence_lists()):
            self.clip_choice.set(REST_POSE);self.clip_index=-1
            self._offer_all()
        if self.clip_labels and self.clip_index<0 and self.viewport.can_animate:
            self._show_clip_count()

    def _sequence_lists(self):
        """Play all's clips in the list's order, with their header lengths and names."""
        order=self._clip_order()
        seconds=[self.clip_seconds[i] if i<len(self.clip_seconds) else None for i in order]
        return order,seconds,[self.clip_labels[i] for i in order]

    def _offer_all(self):
        """The rest pose of a model with clips: Play plays them all in order (ClipPlayback.offer_all)."""
        self.playback.offer_all(*self._sequence_lists())

    def _request_clip(self,index):
        self.anim_work.submit(self._decode_clip,index,self._root_motion(),self.layer_bases.get(index))

    def _root_motion(self):
        """Whether clips play with their root motion: the box is ticked and the game decodes it."""
        game=getattr(self.source_loader,'game',None)
        return bool(self.root_motion_var.get()) and game is not None and game.has('root_motion')

    def _root_motion_changed(self):
        """Root motion was switched: the clip shown is decoded again; Play all drops the clips it read ahead."""
        if self.playback.sequence is not None:
            self.playback.sequence.cache.clear()
        elif 0<=self.clip_index<len(self.clip_labels):
            self._choose_clip(self.clip_index,self.clip_choice.get())

    def _decode_clip(self,index,root_motion=False,chosen=None):
        """Worker side: the clip's pose, or the reason it does not decode, tagged with the clip. An additive layer
        plays over ``chosen`` (a clip index; -1 the rest pose), by default over its first partner clip."""
        try:
            partners=self.source_loader.layer_partners(index)
            base=(partners[0] if partners else None) if chosen is None else (None if chosen<0 else chosen)
            return dict(clip=index,pose=self.source_loader.pose(index,root_motion,base),partners=partners,base=base)
        except Exception as error:
            return dict(clip=index,error=str(error))

    def _show_layer_base(self,payload):
        """The Over box for the clip shown: its base choices when it is a layer (additive, or partial on a game
        that composes one), else disabled."""
        layer=bool(payload.get('pose',{}).get('layer'))
        if not layer or self.playback.sequence is not None or payload.get('clip')!=self.clip_index:
            self.layer_base_box.configure(state='disabled',values=(LAYER_REST,));self.layer_base_var.set(LAYER_REST)
            self.layer_base_items=[];return
        partners=[i for i in payload.get('partners') or () if 0<=i<len(self.clip_labels)]
        others=[i for i in range(len(self.clip_labels))
                if i not in partners and i!=self.clip_index and not (i<len(self.clip_notes) and self.clip_notes[i])]
        self.layer_base_items=[-1]+partners+others
        labels=[LAYER_REST]+[f'\u2605 {self.clip_labels[i]}' for i in partners]+[self.clip_labels[i] for i in others]
        self.layer_base_box.configure(state='readonly',values=labels)
        base=payload.get('base')
        self.layer_base_var.set(labels[self.layer_base_items.index(base)] if base in self.layer_base_items else LAYER_REST)

    def _layer_base_chosen(self,_event=None):
        """A base was picked in the Over box: the layer plays again over it (remembered for this model's clip)."""
        place=self.layer_base_box.current()
        if place<0 or place>=len(self.layer_base_items) or not 0<=self.clip_index<len(self.clip_labels):return
        self.layer_bases[self.clip_index]=self.layer_base_items[place]
        self._choose_clip(self.clip_index,self.clip_choice.get())

    def _show_sequence_clip(self,index):
        """Play all moved to clip ``index``: the Animation button and the list's play mark follow it."""
        self.clip_index=index
        self.clip_choice.set(self.clip_labels[index] if 0<=index<len(self.clip_labels) else REST_POSE)

    def _clip_decoded(self,payload):
        self._show_layer_base(payload)
        if 'error' in payload:
            if not self.playback.fail(payload['clip'],payload['error']):
                self.frame_text.set('Cannot play');self.model_info.set(payload['error'])
        elif not self.playback.receive(payload['clip'],payload['pose']):
            self.playback.start(payload['pose'])

    def _show_clip_choice(self):
        """The chosen clip's name on the Animation button, cut with an ellipsis when the button is narrower than it."""
        from tkinter import font as tkfont
        from nwo.app.gallery import elide
        text,button=self.clip_choice.get(),self.clip_button
        room=button.winfo_width()-30   # the drop-down arrow and the padding
        if room>0:
            font=tkfont.nametofont(self.ttk.Style(button).lookup('TMenubutton','font') or 'TkDefaultFont',root=button)
            text=elide(text,font.measure,room)
        if button.cget('text')!=text:button.configure(text=text)

    def _reload_clips(self):
        """The Borrowed animsets box changed: rebuild the clip list of the model shown."""
        payload=self.source_payload
        if not payload or not self.source_selection:return
        self._stop_animation(reset=True)
        self.clip_list_work.submit(self.source_loader.load_animation,self.source_selection[0],
                                   payload['model_id'],payload['source_path'],self.source_output_root,self.borrowed_var.get(),payload.get('setup'))

    def _apply_clip_list(self,clips):
        """Clips that finished loading after the mesh: only for the model still shown."""
        payload=self.source_payload
        if not payload or (payload['model_id'],payload['source_path'])!=(clips['model_id'],clips['source_path']):return
        payload.update(clips=clips['clips'],clip_notes=clips.get('clip_notes') or [],
                       clip_seconds=clips.get('clip_seconds') or [],animsets=clips['animsets'],
                       animation_note=clips['animation_note'],animation_pending=False)
        self._set_clips(payload)
        self.source_text=source_details(payload,getattr(self.selected_record,'used_by','') or '',self.viewport.native_translation)
        self._render_details()

    def _show_animation(self,shown):
        """The Animation controls are hidden, not disabled, for a model without clips."""
        if shown:self.anim_box.grid()
        else:self.anim_box.grid_remove()

    def _fill_clip_menu(self,clips,animsets=(),notes=(),seconds=()):
        """Clip labels for the picker: rest pose, then folders by animset -> action prefix. ``notes``: clip_notes;
        ``seconds``: clip_seconds."""
        self._close_clip_picker()
        self.clip_labels=list(clips)
        self.clip_notes=list(notes)
        self.clip_seconds=list(seconds)
        self.clip_cutscene=cutscene_clips(self.clip_labels,list(animsets))
        self.clip_face=face_clips(self.clip_labels,list(animsets))
        self.clip_open_folders=set();self.clip_search=''   # a new clip list starts with every folder closed

    def _enable_clip_controls(self,usable):
        for widget in (self.clip_button,*self.clip_steps):widget.configure(state='normal' if usable else 'disabled')

    def _clip_order(self):
        """Clip indices in the order the Animation list shows them (folders open, no search)."""
        shown=self._shown_clips();cutscene=set(self.clip_cutscene);face=set(self.clip_face)
        nodes=group_clips([self.clip_labels[i] for i in shown],[n for n,i in enumerate(shown) if i in cutscene],
                          [n for n,i in enumerate(shown) if i in face])
        return [shown[n] for n in clip_leaves(nodes)]

    def _step_clip(self,offset):
        """Play the clip before (-1) or after (1) the one playing, in the Animation list's order; in Play all, move
        through the sequence without leaving it."""
        if self.clip_button.instate(['disabled']) or self.clip_popup is not None:return 'break'
        if self.playback.jump_clip(offset):return 'break'
        index=step_clip(self._clip_order(),self.clip_index,offset)
        if index is not None:self._choose_clip(index,self.clip_labels[index])
        return 'break'

    def _open_clip_picker(self,_event=None):
        """Drop-down list under the Animation button: a search box over a folder tree of clips. Choosing a clip plays
        it and leaves the list open, so clips can be tried one after another; the playing clip is marked. The list
        closes on a click outside it, on the Animation button or on Escape, and reopens with the folders and the
        search it had."""
        if self.clip_button.instate(['disabled']):return 'break'
        if self.clip_popup is not None:
            self._close_clip_picker();return 'break'
        tk,ttk,button=self.tk,self.ttk,self.clip_button
        top=self.clip_popup=tk.Toplevel(button);top.wm_overrideredirect(True)
        frame=ttk.Frame(top,padding=4,relief='solid',borderwidth=1);frame.pack(fill='both',expand=True)
        search=tk.StringVar(value=self.clip_search)
        entry=ttk.Entry(frame,textvariable=search);entry.pack(fill='x',pady=(0,4))
        tree=ttk.Treeview(frame,show='tree',selectmode='browse',columns=('length',))
        tree.column('#0',stretch=True);tree.column('length',width=56,minwidth=44,stretch=False,anchor='e')
        scroll=ttk.Scrollbar(frame,orient='vertical',command=tree.yview);tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');tree.pack(side='left',fill='both',expand=True)

        names={}   # clip row -> its text without the playing mark

        def mark(item):
            return f'▶  {names[item]}' if item==f'clip:{self.clip_index}' else names[item]

        def add_clip(parent,item,text):
            index=int(item[5:])
            length=clip_length(self.clip_seconds[index]) if 0<=index<len(self.clip_seconds) else ''
            note=self.clip_notes[index] if 0<=index<len(self.clip_notes) else None
            if note:text=f'{text}   ({NOTE_TEXT[note]})'   # listed only while copies and layers are shown
            names[item]=text;tree.insert(parent,'end',iid=item,text=mark(item),values=(length,))

        def fill(*_args):
            tree.delete(*tree.get_children());names.clear()
            add_clip('','clip:-1',REST_POSE)
            terms=search.get().casefold().split()
            shown=self._shown_clips()
            if terms:   # flat list of matches while searching
                for i in sorted(shown,key=lambda i:self.clip_labels[i].lower()):
                    label=self.clip_labels[i]
                    if all(t in label.casefold() for t in terms):add_clip('',f'clip:{i}',label)
            else:
                def add(parent,nodes):
                    for text,node in nodes:
                        if isinstance(node,int):
                            add_clip(parent,f'clip:{shown[node]}',text)
                        else:
                            # Named by its path, so the folder stays the same one when the list is reopened.
                            iid=f'{parent or "group"}/{text}'
                            while tree.exists(iid):iid+="'"
                            tree.insert(parent,'end',iid=iid,text=f'{text}  ({count_clips(node)})',
                                        open=iid in self.clip_open_folders)
                            add(iid,node)
                cutscene=set(self.clip_cutscene);face=set(self.clip_face)
                add('',group_clips([self.clip_labels[i] for i in shown],[n for n,i in enumerate(shown) if i in cutscene],
                                   [n for n,i in enumerate(shown) if i in face]))
            current=f'clip:{self.clip_index}'
            if tree.exists(current):
                tree.see(current);tree.selection_set(current);tree.focus(current)

        def choose(item):
            if item.startswith('clip:'):
                index=int(item[5:]);before=f'clip:{self.clip_index}'
                if index!=self.clip_index or self.playback.sequence is not None:   # a clip picked in Play all leaves it
                    self._choose_clip(index,REST_POSE if index<0 else self.clip_labels[index])
                for row in {before,item}:   # move the playing mark; the list stays open and scrolled where it was
                    if tree.exists(row):tree.item(row,text=mark(row))
                tree.focus(item);tree.selection_set(item)
            elif item:
                tree.item(item,open=not tree.item(item,'open'));place()

        def click(event):
            inside=(0<=event.x_root-top.winfo_rootx()<top.winfo_width() and
                    0<=event.y_root-top.winfo_rooty()<top.winfo_height())
            if not inside:   # the grab sends outside clicks here: close the list
                self._close_clip_picker();return 'break'

        pressed=[None]   # row the current press started on

        def press(event):
            pressed[0]=tree.identify_row(event.y)

        def release(event):
            # A click counts only on the row it started on, so a press dragged off a row does nothing.
            row,pressed[0]=pressed[0],None
            if event.widget is tree and row and row==tree.identify_row(event.y) and tree.identify_element(event.x,event.y)!='Treeitem.indicator':
                choose(row)

        preview=[None]   # the pending arrow-key play

        def preview_later(_event=None):
            if preview[0] is not None:top.after_cancel(preview[0])
            preview[0]=top.after(PREVIEW_DELAY_MS,preview_focus)

        def preview_focus():
            preview[0]=None
            item=tree.focus()
            if self.clip_popup is top and item.startswith('clip:') and item!=f'clip:{self.clip_index}':choose(item)

        def first_match(_event=None):
            leaves=[i for i in tree.get_children() if i.startswith('clip:') and i!='clip:-1']
            if search.get().strip():
                choose((leaves or ['clip:-1'])[0])
            else:
                choose((tree.selection() or ('clip:-1',))[0])

        def into_list(_event=None):
            tree.focus_set()
            item=tree.focus() or next(iter(tree.get_children()),'')
            if item:tree.focus(item);tree.selection_set(item)

        # Below the button, at least 380 px wide, flipped above it at the bottom of the screen.
        # The height follows the rows currently shown (resized on search and folder open/close);
        # a flipped list keeps its bottom edge on the button.
        top.update_idletasks()
        row_height=int(ttk.Style(top).lookup('Treeview','rowheight') or 20)
        from tkinter import font as tkfont
        tree_font=tkfont.nametofont(ttk.Style(top).lookup('Treeview','font') or 'TkDefaultFont',root=top)
        longest=max([tree_font.measure(REST_POSE),*(tree_font.measure(label+(f'   ({NOTE_TEXT[note]})' if note else ''))
                                                    for label,note in zip(self.clip_labels,[*self.clip_notes,*[None]*len(self.clip_labels)]))])
        # The longest name plus three folder indents, the length column, the scrollbar and the frame padding.
        width=min(max(button.winfo_width(),380,longest+170),top.winfo_screenwidth()-40)
        x=max(0,min(button.winfo_rootx(),top.winfo_screenwidth()-width))
        below=button.winfo_rooty()+button.winfo_height()
        max_height=top.winfo_screenheight()//2
        flip=below+max_height>top.winfo_screenheight()

        def visible_rows(parent=''):
            return sum(1+(visible_rows(i) if tree.item(i,'open') else 0) for i in tree.get_children(parent))

        pinned=[None]   # a flipped list keeps the top edge it opened with

        def open_folders(parent=''):
            for i in tree.get_children(parent):
                if tree.item(i,'open'):yield i;yield from open_folders(i)

        def place(_event=None):
            if self.clip_popup is not top:return
            if not search.get().strip():self.clip_open_folders=set(open_folders())
            top.update_idletasks()
            rows=max(4,min(18,visible_rows()))
            height=min(rows*row_height+entry.winfo_reqheight()+16,max_height)
            if flip:
                # Growing downward from a fixed top edge keeps every row under the pointer when a folder
                # opens; the list may cover the button while it is open.
                if pinned[0] is None:pinned[0]=max(0,button.winfo_rooty()-height)
                y=pinned[0];height=min(height,top.winfo_screenheight()-y)
            else:y=below
            top.geometry(f'{width}x{height}+{x}+{y}')

        def refill(*_args):
            self.clip_search=search.get();fill();place()

        # <<TreeviewOpen>> fires before the item opens: measure after it.
        tree.bind('<<TreeviewOpen>>',lambda _e:top.after_idle(place))
        tree.bind('<<TreeviewClose>>',lambda _e:top.after_idle(place))
        search.trace_add('write',refill);fill()
        top.bind('<ButtonPress-1>',click,add='+')
        tree.bind('<ButtonPress-1>',press)
        # The second press of a double-click must not toggle or choose: the first click already acted.
        tree.bind('<Double-ButtonPress-1>',lambda _e:'break')
        tree.bind('<ButtonRelease-1>',release)
        tree.bind('<Return>',lambda _e:choose(tree.focus()))
        for key in STEP_KEYS:tree.bind(f'<KeyRelease-{key}>',preview_later,add='+')
        entry.bind('<Return>',first_match)
        entry.bind('<Down>',into_list)
        top.bind('<Escape>',lambda _e:self._close_clip_picker())
        place()
        top.lift();top.grab_set();entry.focus_set();entry.select_range(0,'end')   # typing replaces a kept search
        return 'break'

    def _close_clip_picker(self):
        top,self.clip_popup=self.clip_popup,None
        if top is not None:
            try:
                top.grab_release();top.destroy()
            except self.tk.TclError:
                pass

    def _choose_clip(self,index,label):
        self._stop_animation(reset=False)
        self.clip_choice.set(label)
        self.clip_index=index
        if index<0:
            self._offer_all()   # the rest pose again, with Play all
            self.frame_text.set('Rest pose');return
        self.playback.leave_all()
        self.frame_text.set('Decoding…')
        self._request_clip(index)

    def _stop_animation(self,reset):
        self.playback.pause()
        self.anim_work.submit(lambda:None)   # drop a pending decode for the old model
        if reset:
            self.layer_bases={};self._show_layer_base({})
            self._fill_clip_menu([]);self._enable_clip_controls(False);self.clip_choice.set(REST_POSE)
            self._show_animation(False)
            self.clip_index=-1
            self.playback.clear()
