"""The browser's controls beside the 3D view: camera and draw mode, look and LOD, lighting and tonemap, materials, paint
and attached models."""
from __future__ import annotations
from pathlib import Path
from nwo.app.layout import regrid
from nwo.app.model_details import look_choices, look_label, lod_choices_differ, material_toggles, source_details
from nwo.app.workers import LatestWork
from nwo.common import remember_var
from nwo.viewer.loader import SourcePreviewLoader

ASSEMBLIES_LISTED = 25   # rows of the Assembled… menu
OWN_PAINT = 'Own'   # the Paint box: the colours the model's materials hold themselves


def lighting_controls(ttk, parent, viewport, lighting_var, tonemap_var, note_parent=None):
    """Lighting source selector; returns its combobox. The note about a pending HDRI goes in ``note_parent``."""
    def lighting_changed(_event=None):
        viewport.set_lighting(lighting_var.get(), tonemap_var.get())
    box = ttk.Combobox(parent, textvariable=lighting_var, values=viewport.LIGHTINGS, state='readonly', width=12)
    box.pack(side='left', padx=(4, 0)); box.bind('<<ComboboxSelected>>', lighting_changed)
    note = ttk.Label(note_parent or parent, text='', style='Muted.TLabel')
    note.pack(side='left', padx=4)
    viewport.on_lighting_changed = lambda: note.configure(text=viewport.lighting_note or '')
    return box


class ViewControls:
    """Part of AssetBrowser (nwo.app.browser), which owns the viewport, the loader and the model shown."""

    GAME_TONEMAPS=('Game (captured)','Game (Rift Apart)')   # the games' own display tonemaps (Game.display_tonemap)
    KEY_LIGHTS=('Low (20°)','Game elevation')   # the first is the default

    def _build_view_row(self,side):
        """Draw mode, camera reset and Attach…."""
        ttk,tip=self.ttk,self.app._tip
        # View: camera and draw mode.
        viewrow=ttk.Frame(side);viewrow.grid(row=0,column=0,sticky='ew',pady=(0,4))
        ttk.Label(viewrow,text='View').pack(side='left')
        self.view_mode=self.tk.StringVar(value='Shaded')
        self.mode_box=mode_box=ttk.Combobox(viewrow,textvariable=self.view_mode,values=self.viewport.MODES,state='readonly',width=16)
        mode_box.pack(side='left',padx=4)
        mode_box.bind('<<ComboboxSelected>>',self._mode_changed)
        reset_button=ttk.Button(viewrow,text='Reset view',style='Compact.TButton',command=self.viewport._reset_camera)
        reset_button.pack(side='left',padx=4)
        # What the shown model wears, per model id for this session: games.setup.ModelSetup (paint, attached models).
        self.setups={};self.attach_dialog=None
        self.attach_button=ttk.Button(viewrow,text='Attach…',style='Compact.TButton',command=self.open_attach)
        self.assembly_button=ttk.Button(viewrow,text='Assembled…',style='Compact.TButton',command=self.open_assemblies)
        self.assembly_menu=None;self.assembly_work=LatestWork();self.assembly_polling=False
        tip('Attach other models to this one: a tool in a hand, a pilot in a seat. Each is held at a locator or joint, follows '
            'the animations, and can stand in a frame of one of its own animations. Exports of the model include them.',self.attach_button)
        tip('Show the whole object this model is a part of, as a level puts it together: a ship of hull pieces. '
            'Exports of the model then hold the whole object.',self.assembly_button)
        tip('Shaded: the game BRDF (_c base colour, _g gloss, _n normals, self-lit) under the chosen lighting. It predicts the Blender review render, not game lighting.\nTextured: base colour only. Solid and Wireframe: geometry only.',mode_box)
        tip('Frame the whole model again.\nDrag orbits, right-drag pans, the wheel zooms.',reset_button)

    def _build_source_row(self,side):
        """Look and LOD."""
        ttk,tip=self.ttk,self.app._tip
        # Source: which meshes of the file are drawn. Shown only when the model has a choice (see _update_source_controls).
        self.source_row=lodrow=ttk.Frame(side);lodrow.grid(row=1,column=0,sticky='ew',pady=(0,4))
        self.native_look=self.tk.StringVar(value='0')
        self.native_look_label=ttk.Label(lodrow,text='Look')
        self.native_look_box=ttk.Combobox(lodrow,textvariable=self.native_look,values=(),state='disabled',width=24)
        self.native_look_box.bind('<<ComboboxSelected>>',lambda _e:self._reload_source())
        self.native_lod=self.tk.StringVar(value='Highest')
        self.native_lod_label=ttk.Label(lodrow,text='LOD')
        self.native_lod_label.pack(side='left')
        self.native_lod_box=ttk.Combobox(lodrow,textvariable=self.native_lod,values=('Highest','Lowest','All'),state='disabled',width=9)
        self.native_lod_box.pack(side='left',padx=4)
        self.native_lod_box.bind('<<ComboboxSelected>>',lambda _e:self._reload_source())
        tip("Detail level of the meshes shown. Highest and Lowest use the model's own LOD membership; All also draws meshes no look references (a diagnostic).\nOnly shown for models whose LODs differ.",self.native_lod_box)
        tip('Source look: a model can hold several alternative mesh sets. Only shown when it does.\nA (variant) is a version the game '
            'names and builds from several looks, such as an enemy rank, a weapon upgrade or one character of a shared model.',self.native_look_label,self.native_look_box)
        lodrow.grid_remove()

    def _build_shading(self,side):
        """Lighting, the Rift Apart atmosphere and the tonemap."""
        ttk,tip=self.ttk,self.app._tip
        # Shading: lighting, then the tonemap that turns its output into screen colours.
        self.lighting_var=remember_var(self.tk.StringVar(value='Shared HDRI'),'model.lighting',self.viewport.LIGHTINGS)
        self.lighting_enabled_var=remember_var(self.tk.BooleanVar(value=True),'model.lighting_enabled')
        self.lighting_group=lighting_group=ttk.LabelFrame(side,text='Shading',padding=(4,2))
        lighting_group.grid(row=2,column=0,sticky='ew',pady=(0,4))
        self.lighting_enabled_check=ttk.Checkbutton(
            lighting_group,text='Lighting',variable=self.lighting_enabled_var,
            command=lambda:self.viewport.set_lighting_enabled(self.lighting_enabled_var.get()))
        self.lighting_enabled_check.grid(row=0,column=0,sticky='w')
        self.lighting_controls=ttk.Frame(lighting_group)
        self.lighting_controls.grid(row=0,column=1,sticky='w')
        self.tonemap_var=remember_var(self.tk.StringVar(value='Game (captured)'),'model.tonemap',self.viewport.TONEMAPS)
        lighting_note_row=ttk.Frame(lighting_group);lighting_note_row.grid(row=2,column=0,columnspan=2,sticky='w')
        lighting_box=self.lighting_box=lighting_controls(ttk,self.lighting_controls,self.viewport,self.lighting_var,self.tonemap_var,note_parent=lighting_note_row)
        # Game atmosphere (Rift Apart): the atmosphere that lights the model; the Blender Scene export uses the same one.
        from nwo.games.rcra.atmosphere import DEFAULT as DEFAULT_ATMOSPHERE
        # Only Corson V's Megalopolis by day is offered: the one atmosphere whose lighting is checked against the game.
        self.atmosphere_row=ttk.Frame(lighting_group);self.atmosphere_row.grid(row=3,column=0,columnspan=2,sticky='w',pady=(2,0))
        atmosphere_label=ttk.Label(self.atmosphere_row,text=f'Atmosphere: Corson V day ({Path(DEFAULT_ATMOSPHERE).stem})')
        atmosphere_label.pack(side='left')
        self.key_light_var=remember_var(self.tk.StringVar(value=self.KEY_LIGHTS[0]),'model.atmosphere_key',self.KEY_LIGHTS)
        key_box=ttk.Combobox(self.atmosphere_row,textvariable=self.key_light_var,values=self.KEY_LIGHTS,state='readonly',width=14)
        key_box.pack(side='left',padx=(8,0))
        key_box.bind('<<ComboboxSelected>>',lambda _e:self._atmosphere_changed(),add='+')
        tip("Key light elevation (a presentation choice). Low (the default): 20 degrees up at the atmosphere's azimuth, so the "
            "light reaches under brows and shells and models that are wider than tall (shoulders, wings) do not shade themselves. "
            "Game elevation: the atmosphere's own, 45 degrees up. The probe keeps the sun it was captured with, so only the key "
            'light moves.',key_box)
        lighting_box.bind('<<ComboboxSelected>>',lambda _e:self._atmosphere_changed(),add='+')
        tip("The Rift Apart atmosphere that lights the model: atm_malinon_day, Corson V's Megalopolis by day. Its key light, "
            "environment probe and colour-correction LUT, with the game's auto-exposure metered from the level's probe, so every model gets the same exposure. The environment is "
            "turned so the key light comes from the review sun's side. The Blender Scene export uses this atmosphere while it is the "
            'lighting. Not shown: the level around the model, its shadows, local lights and fog.',atmosphere_label)
        self.atmospheres_available,self.vertex_light_available=True,False
        self.vertex_light_var=remember_var(self.tk.BooleanVar(value=True),'model.vertex_light')   # the choice for the games that have it
        lighting_box.bind('<<ComboboxSelected>>',lambda _e:self._vertex_light_changed(),add='+')
        tonemap_label=ttk.Label(lighting_group,text='Tonemap')
        tonemap_label.grid(row=1,column=0,sticky='w',pady=(2,0))
        tonemap_box=ttk.Combobox(lighting_group,textvariable=self.tonemap_var,values=self.viewport.TONEMAPS,state='readonly',width=19)
        tonemap_box.grid(row=1,column=1,sticky='w',padx=4,pady=(2,0))
        tonemap_box.bind('<<ComboboxSelected>>',lambda _e:self.viewport.set_lighting(tonemap=self.tonemap_var.get()))
        tip('Master switch for lighting. Off shows the unlit surface colour; self-lit emission stays.',self.lighting_enabled_check)
        tip('Viewer rig: fixed key, fill and sky light that turns with the camera (what the gallery thumbnails use).\nShared HDRI: the shared review HDRI, as the Blender review render uses (the default).\nGame atmosphere (Rift Apart): a level\'s own key light, probe and auto-exposure; pick the atmosphere below.\nGame vertex light (the PS2 Ratchet & Clank games, their default): a level\'s own two lights per vertex, as its first placement of the model gets them, with the chrome and glass layers. Display colours, so the tonemap does nothing.',lighting_box)
        tip('Maps the lit HDR result to screen colours.\nACES fit: filmic, desaturates highlights.\nKhronos PBR Neutral: keeps base colours accurate until highlights.\nGame (captured, the R&C 2016 default, also for its gallery thumbnails): the game\'s exposure and tone curve from one Veldin frame, no level colour grade.\nGame (Rift Apart, its default and thumbnails): Rift Apart\'s ACES display and bloom decoded from the game, without its atmosphere colour grade or auto-exposure.\nThe lighting is still the viewer\'s, so overall brightness is not the game\'s.',tonemap_label,tonemap_box)
        self._atmosphere_changed(apply=False)
        self.viewport.set_lighting(self.lighting_var.get(),self.tonemap_var.get())   # the defaults or the remembered choice

    def _build_materials(self,side):
        """The material, effect and paint choices."""
        ttk,tip=self.ttk,self.app._tip
        # Materials: only the toggles that change something for this model (see _update_source_controls).
        self.native_translation_var=remember_var(self.tk.BooleanVar(value=True),'model.native_translation')
        self.experimental_materials_var=remember_var(self.tk.BooleanVar(value=False),'model.experimental_materials')
        self.materials_group=materials=ttk.LabelFrame(side,text='Materials',padding=(4,2))
        materials.grid(row=3,column=0,sticky='ew',pady=(0,4))
        self.native_check=ttk.Checkbutton(materials,text='Native translation',variable=self.native_translation_var,
                                          command=self._native_translation_changed)
        self.experimental_check=ttk.Checkbutton(materials,text='Experimental previews',variable=self.experimental_materials_var,
                                                command=self._experimental_materials_changed)
        self.vertex_motion_var=remember_var(self.tk.BooleanVar(value=False),'model.vertex_animation')
        self.vertex_motion_check=ttk.Checkbutton(materials,text='Vertex animation',variable=self.vertex_motion_var,
                                                 command=self._vertex_motion_changed)
        self.effects_var=remember_var(self.tk.BooleanVar(value=True),'model.visual_effects')
        self.ps2_glow_var=remember_var(self.tk.BooleanVar(value=False),'model.ps2_glow')   # see _choose_glow
        self.effects_check=ttk.Checkbutton(materials,text='Visual effects',variable=self.effects_var,command=self._reload_source)
        tip('Draw the effects the model starts by itself: glows, thrusters, holograms (Rift Apart), and the glow around materials (Size Matters, Secret Agent Clank). They are still frames and can '
            'cover a small model. Off shows, and frames, the model alone. Exports have their own choice in Options…\n'
            'PS2 models with a glow keep their own choice, off at first: that glow turns large bright surfaces white and has not been compared with a console.\n'
            'Shown only for models with such effects.',self.effects_check)
        self.paint_row=ttk.Frame(materials)
        ttk.Label(self.paint_row,text='Paint').pack(side='left')
        self.paint_var=self.tk.StringVar(value=OWN_PAINT)
        self.paint_box=ttk.Combobox(self.paint_row,textvariable=self.paint_var,values=(OWN_PAINT,),state='readonly',width=10)
        self.paint_box.pack(side='left',padx=4)
        self.paint_box.bind('<<ComboboxSelected>>',lambda _e:self._paint_chosen())
        tip('The colour scheme of a model with colour palettes (helper bots, enemy factions). The game gives each character it '
            'places a number, its ColorID; Own shows the one the materials themselves hold. Maynard is a helper bot with paint 2. '
            'Exports of the model use the paint chosen here.',self.paint_box)
        self.motion_work=LatestWork();self.motion_job=None;self.motion_busy=False;self.motion_start=0.0
        tip('Play the vertex programs that move this model\'s vertices over time (crowds and other vertex-animation '
            'textures, flags, wind sway, rotating parts) on the shader clock, from time 0. The 3D view shows the newest '
            'frame the worker has finished, so a heavy model steps (the stadium crowd: about 10 frames a second). Off '
            'shows time 0. Wind, force fields and other engine inputs stay at rest. Shown only for models with such '
            'programs (Rift Apart).',self.vertex_motion_check)
        tip('Shade materials from their translated game shader program instead of the generic reading. Replaces the fallback rules only; exact hand-decoded rules stay.\nShown when a material of this model has a translation; Shaded mode only.',self.native_check)
        tip('Best-effort material previews: pinned Novalis mountain and terrain materials, plus a generic adapter that substitutes viewer geometry for inputs that are not bound (matte lighting; paint and UVs inferred, runtime unverified).\nReplaces the native translation where one exists. Not game-equivalent.\nShown when a material of this model has such a preview; Shaded mode only.',self.experimental_check)
        materials.grid_remove()
        self.native_applicable=self.experimental_applicable=False
        self.viewport.set_lighting_enabled(self.lighting_enabled_var.get())
        self.viewport.set_native_translation(self.native_translation_var.get())
        self.viewport.set_experimental_materials(False)

    def _arrange_view_controls(self,stacked):
        """Vertical layout: one column of controls. Horizontal (stacked) layout: two columns, so the viewport keeps the height."""
        side=self.view_side
        side.configure(padding=(0,6,0,0) if stacked else (8,0,0,0))
        side.columnconfigure(1,weight=1 if stacked else 0,uniform='controls' if stacked else '')
        side.columnconfigure(0,uniform='controls' if stacked else '')
        # Stacked: the animation controls sit beside the view/shading column, spanning its first rows so no row stretches.
        for widget,vrow,srow,sticky in ((self.mode_box.master,0,0,'new'),(self.source_row,1,1,'new'),(self.lighting_group,2,2,'new'),(self.view_hint,6,3,'nw')):
            regrid(widget,row=srow if stacked else vrow,column=0,rowspan=1,sticky=sticky,padx=(0,12) if stacked else 0)
        for widget,vrow,srow,span in ((self.anim_box,4,0,3),(self.materials_group,3,3,1),(self.info_label,5,4,1)):
            regrid(widget,row=srow if stacked else vrow,column=1 if stacked else 0,rowspan=span if stacked else 1,sticky='new',padx=0)

    # Paint and attached models (games.setup) ------------------------------
    def _set_setup(self,model_id,**changes):
        """Change what a model wears and reload it when it is the one shown."""
        from dataclasses import replace
        from nwo.games.setup import ModelSetup
        setup=replace(self.setups.get(model_id) or ModelSetup(),**changes)
        if setup:self.setups[model_id]=setup
        else:self.setups.pop(model_id,None)
        if self.source_selection and self.source_selection[1]==model_id:self._reload_source()

    def _paint_chosen(self):
        if not self.source_selection:return
        text=self.paint_var.get()
        self._set_setup(self.source_selection[1],paint=int(text) if text.isdigit() else None)

    def open_attach(self):
        from nwo.app.attach_dialog import AttachDialog
        payload=self.source_payload
        if payload is None or not self.source_selection:return
        if self.attach_dialog is not None and self.attach_dialog.exists():
            self.attach_dialog.top.lift();self.attach_dialog.search.focus_set();return
        root=self.source_selection[0];setup=self.setups.get(payload['model_id'])
        self.attach_dialog=AttachDialog(self.tk,self.ttk,self.app.root,payload,setup.props if setup else (),self.app.records,
                                        lambda path:self.source_loader.prop_clips(root,path),
                                        lambda model_id,props:self._set_setup(model_id,props=props))

    def open_assemblies(self):
        """Look up the level objects the shown model is a part of, then offer them in a menu."""
        if self.source_payload is None or not self.source_selection:return
        root,model_id,path=self.source_selection[0],self.source_payload['model_id'],self.source_payload['source_path']
        self.assembly_button.configure(text='Searching…',state='disabled')
        self.assembly_work.submit(lambda:(model_id,self.source_loader.assemblies(root,path)))
        if not self.assembly_polling:self.assembly_polling=True;self._poll_assemblies()

    def _poll_assemblies(self):
        if self.closed:return
        if self.assembly_work.events.empty():self.app.root.after(100,self._poll_assemblies);return
        self.assembly_polling=False
        _generation,result,error=self.assembly_work.events.get()
        if self.source_payload is None:return
        self._update_dress_controls(self.source_payload)
        if not error and result[0]!=self.source_payload['model_id']:return   # another model is shown by now
        from nwo.games.setup import Assembly
        menu=self.assembly_menu=self.tk.Menu(self.app.root,tearoff=False)
        if error:menu.add_command(label=f'The levels could not be read: {error}',state='disabled')
        else:
            model_id,rows=result
            setup=self.setups.get(model_id);shown=setup.assembly if setup else None
            choose=lambda assembly:self._set_setup(model_id,assembly=assembly)
            menu.add_command(label=('✓ ' if shown is None else '')+'This model alone',command=lambda:choose(None))
            for row in rows[:ASSEMBLIES_LISTED]:
                assembly=Assembly(row['zone'],row['group'],row['parts'])
                menu.add_command(label=('✓ ' if assembly==shown else '')+assembly.text()+(f" (placed {row['copies']} times)" if row['copies']>1 else ''),
                                 command=lambda a=assembly:choose(a))
            if not rows:menu.add_command(label='No level groups it with other models',state='disabled')
            elif len(rows)>ASSEMBLIES_LISTED:menu.add_command(label=f'{len(rows)-ASSEMBLIES_LISTED} smaller ones not listed',state='disabled')
        button=self.assembly_button
        menu.tk_popup(button.winfo_rootx(),button.winfo_rooty()+button.winfo_height())

    def _update_dress_controls(self,payload):
        """The Paint box for a model with colour palettes, and Attach… for one with places to attach to."""
        setup=self.setups.get(payload['model_id']);game=getattr(self.source_loader,'game',None)
        can=game is not None and game.has('dress') and bool(payload.get('joint_names') or payload.get('locators'))
        self.attach_button.configure(text=f'Attached ({len(setup.props)})…' if setup and setup.props else 'Attach…')
        self.attach_button.pack(side='left',padx=4) if can else self.attach_button.pack_forget()
        self.assembly_button.configure(text='Assembled ✓' if setup and setup.assembly else 'Assembled…',state='normal')
        dressed=game is not None and game.has('dress')
        self.assembly_button.pack(side='left',padx=4) if dressed else self.assembly_button.pack_forget()
        paint=payload.get('paint')
        if paint:
            self.paint_box.configure(values=(OWN_PAINT,*map(str,range(1,paint['count']+1))))
            self.paint_var.set(OWN_PAINT if setup is None or setup.paint is None else str(setup.paint))
            self.paint_row.grid(row=2,column=0,columnspan=2,sticky='w',pady=(2,0))
        else:self.paint_row.grid_remove()
        return bool(paint)

    def _native_translation_changed(self):
        self.viewport.set_native_translation(self.native_translation_var.get())
        if self.source_payload:
            self.source_text = source_details(self.source_payload, getattr(self.selected_record,'used_by','') or '',
                                              self.viewport.native_translation)
            self._render_details()

    def _experimental_materials_changed(self):
        self.viewport.set_experimental_materials(self.experimental_materials_var.get())

    def _mode_changed(self,_event=None):
        self.viewport.set_mode(self.view_mode.get())
        self._sync_material_state()

    def _sync_material_state(self):
        """Material toggles only change Shaded mode, so they are inert in the other modes."""
        state='normal' if self.view_mode.get()=='Shaded' else 'disabled'
        self.native_check.configure(state=state);self.experimental_check.configure(state=state)

    def _look_index(self):
        """The chosen look's index: the Look box shows 'index: name' where the model names its looks."""
        try:return int(self.native_look.get().split(':')[0] or 0)
        except ValueError:return 0

    def _atmosphere_archive(self):
        """The open Rift Apart source of the app's game folder (the preview loader's when it has that folder open)."""
        root=Path(self.app.source_var.get().strip()).expanduser().resolve()
        loader=self.source_loader
        if getattr(loader,'source_root',None)==root and getattr(loader,'archive',None) is not None:return loader.archive
        own=self.__dict__.get('_atmosphere_loader')
        if own is None:own=self._atmosphere_loader=SourcePreviewLoader()
        return own._ensure_archive(root)

    def atmosphere_key_elevation(self):
        """The key light elevation chosen for the Game atmosphere lighting in degrees, or None for the atmosphere's own."""
        if self.key_light_var.get()!=self.KEY_LIGHTS[0]:return None
        from nwo.games.rcra.atmosphere import FRONTAL_KEY_ELEVATION
        return FRONTAL_KEY_ELEVATION

    def atmosphere_path(self):
        """The atmosphere asset the model is lit by, or '' when the lighting is not Game atmosphere."""
        if self.lighting_var.get()!=self.viewport.ATMOSPHERE_LIGHTING or not self.atmospheres_available:return ''
        from nwo.games.rcra.atmosphere import DEFAULT
        return DEFAULT

    def _atmosphere_changed(self,apply=True):
        """Show the Atmosphere line with the Game atmosphere lighting, and hand the atmosphere to the viewer."""
        if self.lighting_var.get()==self.viewport.ATMOSPHERE_LIGHTING and self.atmospheres_available:
            self.atmosphere_row.grid()
            from nwo.games.rcra.atmosphere import DEFAULT as path
            key=self.atmosphere_key_elevation()
            if apply:self.viewport.set_atmosphere(path,self._atmosphere_archive,key)
            else:self.viewport.atmosphere=dict(path=path,archive=self._atmosphere_archive,key_elevation=key)
        else:self.atmosphere_row.grid_remove()
        options=getattr(self.app,'_options_changed',None)
        if apply and callable(options):options()

    def use_game_atmospheres(self,available):
        """Offer the Game atmosphere lighting only for a game with atmospheres (Rift Apart)."""
        self.atmospheres_available=bool(available)
        self._offer_lightings()
        if not available and self.lighting_var.get()==self.viewport.ATMOSPHERE_LIGHTING:
            self.lighting_var.set('Shared HDRI');self.viewport.set_lighting('Shared HDRI')
        self._atmosphere_changed()

    def _offer_lightings(self):
        left_out={self.viewport.ATMOSPHERE_LIGHTING:not self.atmospheres_available,self.viewport.GAME_LIGHT:not self.vertex_light_available}
        self.lighting_box.configure(values=[v for v in self.viewport.LIGHTINGS if not left_out.get(v)])

    def use_vertex_light(self,available):
        """Offer the Game vertex light only for a game with one (the PS2 Ratchet & Clank games), and start with it there unless another
        lighting was chosen for such a game."""
        game_light=self.viewport.GAME_LIGHT
        self.vertex_light_available=False   # what is set here is not the user's choice
        if available and self.vertex_light_var.get():chosen=game_light
        elif self.lighting_var.get()==game_light:chosen='Shared HDRI'
        else:chosen=None
        if chosen and self.lighting_var.get()!=chosen:
            self.lighting_var.set(chosen);self.viewport.set_lighting(chosen)
            self._atmosphere_changed()
        self.vertex_light_available=bool(available)
        self._offer_lightings()

    def _vertex_light_changed(self):
        if self.vertex_light_available:self.vertex_light_var.set(self.lighting_var.get()==self.viewport.GAME_LIGHT)

    def use_game_tonemap(self,tonemap):
        """Show the open game's own display tonemap when the one shown is another game's; a tonemap the user picked
        that belongs to no game stays."""
        if self.tonemap_var.get() in self.GAME_TONEMAPS and self.tonemap_var.get()!=tonemap:
            self.tonemap_var.set(tonemap)
            self.viewport.set_lighting(tonemap=tonemap)

    def _choose_glow(self,payload):
        """A PS2 model with glowing materials keeps a choice of its own in the Visual effects box, off at first (docs/hig.md, Glow)."""
        own=payload.get('glow') is not None and payload.get('platform')=='PS2'
        self.effects_check.configure(variable=self.ps2_glow_var if own else self.effects_var)
        if own:payload['glow']=bool(self.ps2_glow_var.get())

    def _update_source_controls(self,payload):
        """Show the LOD, look and material toggles only where they change something for this model."""
        looks=payload.get('looks') or []
        look=self._look_index()
        multi_look=len(looks)>1
        lod=lod_choices_differ(looks,payload.get('mesh_record_count',0),look) if looks else False
        self.native_look_box.configure(values=look_choices(looks),state='readonly' if multi_look else 'disabled')
        if multi_look and look<len(looks):self.native_look.set(look_label(looks[look]))
        self.native_lod_box.configure(state='readonly' if lod else 'disabled')
        for widget in (self.native_look_label,self.native_look_box):
            if multi_look:widget.pack(side='left',padx=(0,4),before=self.native_lod_label)
            else:widget.pack_forget()
        self.source_row.grid() if (lod or multi_look) else self.source_row.grid_remove()
        self.native_applicable,self.experimental_applicable=material_toggles(payload.get('textures'))
        self.native_check.grid_remove();self.experimental_check.grid_remove()
        if self.native_applicable:self.native_check.grid(row=0,column=0,sticky='w')
        if self.experimental_applicable:self.experimental_check.grid(row=0,column=1,sticky='w',padx=(8,0))
        motion=payload.get('vertex_motion') is not None
        self.vertex_motion_check.grid(row=1,column=0,sticky='w') if motion else self.vertex_motion_check.grid_remove()
        self._vertex_motion_changed()
        effects=bool(payload.get('effect_meshes')) or payload.get('glow') is not None
        self.effects_check.grid(row=1,column=1,sticky='w',padx=(8,0)) if effects else self.effects_check.grid_remove()
        applicable=self._update_dress_controls(payload) or self.native_applicable or self.experimental_applicable or motion or effects
        self.materials_group.grid() if applicable else self.materials_group.grid_remove()
        # A toggle that is hidden must not keep changing the picture.
        self.viewport.set_experimental_materials(self.experimental_applicable and self.experimental_materials_var.get())
        self._sync_material_state()

    def _vertex_motion_changed(self):
        """Vertex animation switched, or another model shown: run the shader clock from 0 for a model with vertex
        motion while the box is ticked, else stop it and show time 0."""
        import time
        if self.motion_job is not None:
            self.app.root.after_cancel(self.motion_job);self.motion_job=None
        payload=self.source_payload
        if payload is not None and payload.get('vertex_motion') is not None and self.vertex_motion_var.get():
            self.motion_start=time.monotonic();self.motion_busy=False
            self._motion_tick()
        else:
            self.motion_work.submit(lambda:None);self.motion_busy=False
            self.viewport.set_vertex_motion(None)

    def _motion_tick(self):
        """Ask the worker for the vertices at the shader time now, unless it is still on the last one."""
        import time
        self.motion_job=None
        payload=self.source_payload
        if self.closed or payload is None or payload.get('vertex_motion') is None or not self.vertex_motion_var.get():return
        if not self.motion_busy:
            self.motion_busy=True
            self.motion_work.submit(self._motion_frame,payload,time.monotonic()-self.motion_start)
        self.motion_job=self.app.root.after(33,self._motion_tick)

    def _motion_frame(self,payload,seconds):
        """Worker side: the payload's vertex motion at ``seconds`` (texture reads share the archive's lock)."""
        try:
            with self.source_loader.texture_lock:
                return dict(payload=payload,frame=payload['vertex_motion'](seconds))
        except Exception:   # a time that does not evaluate keeps the frame shown; the clock goes on
            return dict(payload=None,frame=None)

    def _motion_done(self,result):
        self.motion_busy=False
        if result.get('payload') is self.source_payload and self.vertex_motion_var.get():
            self.viewport.set_vertex_motion(result['frame'])
