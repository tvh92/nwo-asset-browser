"""Tk asset/result browser added to the existing extractor; workers never touch Tk."""
from __future__ import annotations
from pathlib import Path
import queue
import traceback
from nwo.app import catalog
from nwo.app.layout import ScrollFrame, SplitLayout, Splitter
from nwo.app.theme import color, track
from nwo.viewer.loader import SourcePreviewLoader
from nwo.viewer.viewport import ModelViewport
from nwo.app.animation_controls import AnimationControls
from nwo.app.model_details import normalize_details, source_details
from nwo.app.saved_review import SavedReview
from nwo.app.texture_tab import TextureTab
from nwo.app.view_controls import ViewControls
from nwo.app.workers import LatestWork, open_local

FOLDER_MIN, TABLE_MIN = 160, 300   # narrowest folder tree and model list when the divider between them is dragged


def record_model_path(record):
    """Archive path of a model-list record for comparison: ``archive_path`` (pipeline records) or
    ``relative_model`` (Model-list records), with '/' separators and case folded."""
    path = getattr(record, 'archive_path', None) or getattr(record, 'relative_model', None) or ''
    return path.replace('\\', '/').casefold()


class AssetBrowser(ViewControls, AnimationControls, SavedReview):
    ASSET_TYPES=('Model','Level','Flash UI','Texture')

    def __init__(self, app, parent, type_host=None, model_view=None):
        """``parent``: the model Panedwindow (model list | this review frame). ``type_host``: the
        frame where the asset-type views swap (default ``parent.master``); ``model_view``: the
        widget holding the model list and this frame (default ``parent``)."""
        self.app, self.tk, self.ttk = app, app.tk, app.ttk
        self.meta_work, self.detail_work, self.artifact_work = LatestWork(), LatestWork(), LatestWork()
        self.source_work=LatestWork()
        # Clip libraries load after the mesh is shown (SourcePreviewLoader.load_animation).
        self.clip_list_work=LatestWork();self.source_output_root=None
        # Materials load after the geometry is shown (SourcePreviewLoader.load_materials), translating in parallel.
        self.material_work=LatestWork()
        self.source_loader=SourcePreviewLoader()
        self.source_loader.parallel_translation=True
        self.source_selection=None
        self.source_payload=None
        self.refs, self.metadata, self.details = [], {}, None
        self.active_ref = None
        self.review = None
        self.review_report = None
        self.review_worker = None
        self.review_events = queue.Queue()
        self.selected_identity = None
        self.closed = False
        self.generation = 0
        self.selected_record = None
        self.source_text = ''
        self.build_text = ''
        self.placement_text = ''
        from nwo.app.links import LinkService
        self.links = LinkService(app)   # archive-wide links: texture users, level placements, coverage
        view,result,controls=self._build_frame(parent,type_host,model_view)
        side=self._build_viewport(view)
        self._build_view_row(side)
        self._build_source_row(side)
        self._build_shading(side)
        self._build_materials(side)
        self._build_animation(side)
        self._build_info(side)
        self._build_details(result)
        self._build_saved_scene(controls)
        self.reload()
        app.root.after(100,self._drain)

    def _build_frame(self,parent,type_host,model_view):
        """The review frame and its tabs, the model grid and the other asset types' views; returns the tabs still to fill."""
        tk,ttk,app=self.tk,self.ttk,self.app
        self.layout = getattr(app, 'split_layout', None) or SplitLayout()
        self.frame = ttk.LabelFrame(parent, text='Asset and result review', padding=8)
        parent.add(self.frame, weight=2)
        self.frame.columnconfigure(0,weight=1)
        self.frame.rowconfigure(1,weight=1)
        self.status_var=tk.StringVar(value='Select an asset to load its geometry. Blender is optional.')
        ttk.Label(self.frame,textvariable=self.status_var,wraplength=410).grid(row=0,column=0,sticky='ew',pady=3)
        # Model sub-tabs only; Level and Flash UI are separate asset types (_build_type_views).
        self.notebook=notebook=ttk.Notebook(self.frame);notebook.grid(row=1,column=0,sticky='nsew')
        result=ttk.Frame(notebook,padding=6);controls=ttk.Frame(notebook,padding=6)
        view=ttk.Frame(notebook,padding=6)
        textures=ttk.Frame(notebook,padding=6)
        notebook.add(view,text='3D model');notebook.add(textures,text='Textures')
        notebook.add(result,text='Details')
        from nwo.app.gallery import Gallery   # thumbnail grid of the selected or searched models: the list's Grid view
        self.gallery=Gallery(self,app.list_host)
        self._folder_divider()
        self.model_textures=TextureTab(self,textures,archive=False)
        self._build_type_views(type_host if type_host is not None else parent.master,model_view if model_view is not None else parent)
        return view,result,controls

    def _build_viewport(self,view):
        """The 3D view and the scrolling column its controls go in, which is returned."""
        # The viewport is the big pane and grows with the window; the controls sit beside it (Vertical layout)
        # or below it in two columns (Horizontal, see _arrange_view_controls). Drag the sash to resize either.
        view.columnconfigure(0,weight=1);view.rowconfigure(0,weight=1)
        self.view_split=split=Splitter(view,side=430,stacked=180);split.grid(row=0,column=0,sticky='nsew')
        self.layout.register(split)
        holder=split.first;holder.columnconfigure(0,weight=1);holder.rowconfigure(0,weight=1)
        # The controls scroll when the divider leaves them less room than they need (ScrollFrame), so none is cut off.
        split.second.columnconfigure(0,weight=1);split.second.rowconfigure(0,weight=1)
        scroll=ScrollFrame(split.second);scroll.grid(row=0,column=0,sticky='nsew')
        self.view_side=side=scroll.inner
        side.configure(padding=(8,0,0,0));side.columnconfigure(0,weight=1);side.rowconfigure(8,weight=1)
        self.viewport=ModelViewport(holder,width=380,height=560)
        self.viewport.grid(row=0,column=0,sticky='nsew')
        return side

    def _build_info(self,side):
        """Load errors, the mouse hint, and the arrangement of all controls for the chosen layout."""
        ttk=self.ttk
        # Load errors and shader warnings only; the model's counts and ID are in Details.
        self.model_info=self.tk.StringVar(value='Select one source model. It loads directly; no Blender is needed.')
        self.info_label=ttk.Label(side,textvariable=self.model_info,wraplength=400)
        side.bind('<Configure>',lambda e:self.info_label.configure(wraplength=max(120,e.width-16)),add='+')
        self.info_label.grid(row=5,column=0,sticky='ew')
        self.model_info.trace_add('write',lambda *_a:self.info_label.grid() if self.model_info.get() else self.info_label.grid_remove())
        self.view_hint=ttk.Label(side,text='Drag: orbit · Right drag: pan · Wheel: zoom',style='Muted.TLabel');self.view_hint.grid(row=6,column=0,sticky='w',pady=5)
        self.layout.listen(self._arrange_view_controls)

    def _build_details(self,result):
        """The Details tab."""
        ttk,app=self.ttk,self.app
        result.columnconfigure(0,weight=1);result.rowconfigure(0,weight=1)
        self.description=app.ScrolledText(result,height=8,wrap='word',state='disabled',font='TkDefaultFont')
        self.description.grid(row=0,column=0,sticky='nsew')
        links=ttk.Frame(result);links.grid(row=3,column=0,sticky='ew')
        for text, fn in [('Open Blender',self._open_blend),('Artifacts / logs',self._open_folder)]:
            ttk.Button(links,text=text,command=fn).pack(side='left',padx=2)

    def _folder_divider(self):
        """Draggable divider between the folder tree and the model list. Both sit in ``app.list_host``, a grid
        rather than a Panedwindow, so the folder column gets a fixed width that a sash in the gap sets."""
        tk,ttk,host,folder=self.tk,self.ttk,self.app.list_host,self.app.folder_frame
        folder.grid_propagate(False);folder.configure(width=230)
        sash=tk.Frame(host,width=6,borderwidth=0,highlightthickness=0,cursor='sb_h_double_arrow')
        track(sash,background='sash')
        def place(width):
            folder.configure(width=width);host.columnconfigure(0,minsize=width)
            host.update_idletasks()
            folder.grid(row=0,column=0,sticky='nsew',padx=(0,6))   # re-grids the column at the new width
            sash.place(x=width,y=0,width=6,relheight=1)
        def drag(event):
            width=event.x_root-host.winfo_rootx()-3
            place(max(FOLDER_MIN,min(width,host.winfo_width()-6-TABLE_MIN)))
        sash.bind('<B1-Motion>',drag)
        sash.bind('<Enter>',lambda _e:sash.configure(background=color('accent')))
        sash.bind('<Leave>',lambda _e:sash.configure(background=color('sash')))
        place(230)

    # Asset types (Model / Level / Flash UI) --------------------------------
    def _level_fullscreen(self,level_list,full):
        """Full screen in the level viewer also hides the level list pane."""
        if full:
            self.level_view.forget(level_list)
        else:
            self.level_view.insert(0,level_list,weight=1)

    def _build_type_views(self,host,model_view):
        """Level and Flash UI views: a file list on the left, the viewer on the right. They are
        built once and only hidden on a switch, so loaded levels and UI files keep their state."""
        tk,ttk,app=self.tk,self.ttk,self.app
        info=model_view.grid_info()
        self._type_grid={k:info[k] for k in ('row','column','rowspan','columnspan','sticky','padx','pady') if k in info} or dict(row=1,column=0,sticky='nsew')
        self.asset_type=self.ASSET_TYPES[0]
        self._types_shown={self.asset_type}
        # Level viewer (level_panel.py): own archive instance and worker; lists levels on first show.
        from nwo.levels.panel import LevelPanel
        self.level_view=ttk.Panedwindow(host,orient='horizontal')
        level_list=ttk.LabelFrame(self.level_view,text='Levels',padding=6)
        level_right=ttk.LabelFrame(self.level_view,text='Level viewer',padding=6)
        self.level_view.add(level_list,weight=1);self.level_view.add(level_right,weight=4)
        level_right.columnconfigure(0,weight=1);level_right.rowconfigure(0,weight=1)
        self.level_panel=LevelPanel(level_right,tk,ttk,lambda:app.source_var.get().strip(),list_parent=level_list,
                                    on_open_model=self.open_model,layout=self.layout,remember=True,output_root=self._output_root,
                                    on_fullscreen=lambda full:self._level_fullscreen(level_list,full))
        self.level_panel.frame.grid(row=0,column=0,sticky='nsew')
        # Flash UI (flash_tab.py): the .gfx/.swf list on the left; reads the list on first show.
        from nwo.flash.tab import FlashTab
        self.flash_view=ttk.Panedwindow(host,orient='horizontal')
        flash_list=ttk.LabelFrame(self.flash_view,text='Flash UI files',padding=6)
        flash_right=ttk.LabelFrame(self.flash_view,text='Flash UI viewer',padding=6)
        self.flash_view.add(flash_list,weight=1);self.flash_view.add(flash_right,weight=4)
        self.flash_tab=FlashTab(app,flash_right,self.source_loader,list_parent=flash_list,layout=self.layout)
        # Texture (whole archive): its own viewer, with its own list, filter and preview.
        self.texture_view_host=ttk.Frame(host)
        self.archive_textures=TextureTab(self,self.texture_view_host,archive=True)
        self.type_views={'Model':model_view,'Level':self.level_view,'Flash UI':self.flash_view,'Texture':self.texture_view_host}

    def show_asset_type(self,kind):
        """Show one asset type's list and viewer; the others are hidden, not destroyed."""
        if kind not in self.type_views:raise ValueError(f'Unknown asset type: {kind}')
        for name,widget in self.type_views.items():
            if name!=kind:widget.grid_remove()
        self.type_views[kind].grid(**self._type_grid)
        self.asset_type=kind
        app=self.app
        tools=getattr(app,'model_tools',None)
        if tools is not None:
            tools.grid() if kind in ('Model','Texture') else tools.grid_remove()
        for widget in getattr(app,'model_only_tools',()):
            widget.grid_remove() if kind=='Texture' else widget.grid()
        # The List|Grid switch shows the visible list's own mode; the model list keeps its mode while Texture is shown.
        if kind=='Texture':app.list_view_var.set(self.archive_textures.texture_view.get())
        elif kind=='Model':app.show_list_view(app.model_list_view)
        if kind=='Model' and getattr(app,'model_filter_stale',False):   # Search was changed on the Texture type
            app.model_filter_stale=False;app.refresh_table()
        first=kind not in self._types_shown
        self._types_shown.add(kind)
        if kind=='Level':
            self.level_panel.show()
        elif kind=='Flash UI' and not self.flash_tab.files:
            self.flash_tab.load_files()
        elif kind=='Texture':   # refills the list too, so a Search typed on the Model type shows here
            self.archive_textures.activate()
        if first and kind in ('Level','Flash UI'):
            pane=self.type_views[kind]
            def place_sash():
                width=pane.winfo_width()
                if width>1:pane.sashpos(0,max(220,int(width*0.24)))
            self.app.root.after(50,place_sash)

    def open_model(self,path):
        """Show an archive model in the Model asset type: select it in the tree (which loads it) and
        bring up the 3D model tab. Clears the search and filters when they hide it."""
        app=self.app
        wanted=path.replace('\\','/').casefold()
        record=next((r for r in app.records if record_model_path(r)==wanted),None)
        if record is None:
            self.app._append_log(f'{path} is not in the model list; scan the game folder first.','error');return False
        app.asset_type_var.set('Model');self.show_asset_type('Model')
        item=next((i for i,r in app.item_by_record.items() if r is record),None)
        if item is None:
            app.filter_var.set('');app.state_var.set('All');app.folder_scope=''
            if hasattr(app,'shading_var'):app.shading_var.set('All')
            kind=app._variant_kinds().get(id(record)) if hasattr(app,'hide_variant_vars') else None
            if kind:app.hide_variant_vars[kind].set(False)   # a hidden variant kind shows again
            app.refresh_table()
            item=next((i for i,r in app.item_by_record.items() if r is record),None)
        if item is None:return False
        app.table.selection_set(item);app.table.focus(item);app.table.see(item)
        self.notebook.select(0)
        return True

    def reload(self):
        # Saved results come only from the output root; they fill Result details for the selected source.
        roots=[]
        if self.app.output_var.get().strip():roots.append(Path(self.app.output_var.get()))
        self.status_var.set('Reading saved reports…')
        self.meta_work.submit(self._load_results,roots)

    @staticmethod
    def _load_results(roots):
        refs=catalog.discover_results(roots)
        priority={str(Path(r).resolve()):i for i,r in enumerate(roots)}
        refs.sort(key=lambda ref:(priority.get(str(ref.root_path),len(roots)),ref.report_kind!='aggregate',ref.label,str(ref.report_path)))
        return refs,{}   # per-ref inspection is lazy: see _choose_result

    def select_asset(self,record):
        identity=(getattr(record,'model_id',None),getattr(record,'archive_path',None))
        if identity == self.selected_identity and self.source_payload is not None and self.source_selection and str(self.app.source_var.get()) == self.source_selection[0]:return
        self.selected_identity=identity
        self.selected_record=record
        self._load_source(record)
        found=next((i for i,r in enumerate(self.refs) if (r.model_id,r.source_path)==identity),None)
        if found is not None:
            self._choose_result(found)
        else:
            self._reset('No build of this model in the output root.')


    @staticmethod
    def _recorded_source_root(ref):
        # Result summaries point at deliveries below a run directory; reports are parsed once (catalog cache).
        try:
            paths=[catalog._report(ref.report_path)[0]]
            case=catalog.report_row(ref) if ref.report_kind=='aggregate' else None
            if case:
                blend=case.get('delivery',{}).get('blend',{}).get('path')
                if blend:paths.append(catalog._report(Path(blend).parent.parent/'reports'/'manifest.json')[0])
            for data in paths:
                if data.get('source_root'):return data['source_root']
        except (OSError,ValueError,AttributeError):pass
        return ''

    def _source_root(self,ref):
        # First ref per identity wins; computed on selection instead of for every saved result.
        entry=self.metadata.setdefault((ref.model_id,ref.source_path),{})
        if 'source_root' not in entry:entry['source_root']=self._recorded_source_root(ref)
        return entry['source_root']

    def _load_source(self,record):
        if getattr(record,'model_id',None):
            self._load_source_identity(record.model_id,record.archive_path,self.app.source_var.get())
        else:
            self.source_work.submit(lambda:None)
            self.source_selection=None
            self.model_textures._clear_texture_list('Loose-file transform mode has no archive textures to list.')
            self.viewport.clear('Loose-file transform mode has no archive geometry identity. Use the full archive browser to preview native models.')

    def show_look(self,record,look):
        """Show a model's look, as a grid tile asks: at once when the model is the one shown or loading, else with the
        load that selecting it starts."""
        selection=self.source_selection
        if selection and selection[1]==record.model_id and selection[0]==str(self.app.source_var.get()):
            self.pending_look=None
            if self._look_index()!=look:
                self.native_look.set(str(look));self._reload_source()
        else:self.pending_look=(record.model_id,look)

    def _load_source_identity(self,model_id,source_path,source_root):
        selection=(str(source_root),model_id,source_path)
        if selection==self.source_selection and self.source_payload is not None:return
        pending,self.pending_look=getattr(self,'pending_look',None),None
        look=self._look_index() if selection==self.source_selection else 0   # a restarted load keeps its look
        if pending and pending[0]==model_id:look=pending[1]
        self.source_selection=selection
        self.source_payload=None
        self.source_text=''
        self.model_textures._clear_texture_list('Loading the selected model\'s textures…')
        self.native_look.set(str(look));self.native_lod.set('Highest')
        self._redraw_gallery()
        self.viewport.clear('Loading selected source geometry…')
        self.native_look_box.configure(state='disabled');self.native_lod_box.configure(state='disabled')
        self.source_row.grid_remove();self.materials_group.grid_remove()   # re-shown for the model that loads
        if not source_root:
            self.source_work.submit(lambda:None)
            self.viewport.clear('Choose the extracted source archive to load this model. No Blender is required.')
            return
        self._stop_animation(reset=True)
        self.clip_list_work.submit(lambda:None)   # drop the previous model's pending clip list
        self.material_work.submit(lambda:None)    # and its materials
        self.source_output_root=self._output_root()
        self.draw_effects=bool(self.effects_var.get())   # read here: the worker never touches Tk
        if self.attach_dialog is not None and self.attach_dialog.model_id!=model_id:self.attach_dialog.close();self.attach_dialog=None
        self.source_work.submit(self._load_geometry,source_root,model_id,source_path,'Highest',look,self.source_output_root,self.setups.get(model_id))

    def _output_root(self):
        # The pipeline's reference index there links models to their animsets.
        text=self.app.output_var.get().strip()
        return text or None

    def _reload_source(self):
        if not self.source_selection:return
        root,ident,path=self.source_selection
        self._stop_animation(reset=True)
        self.viewport.clear('Loading source look/LOD…')
        self.clip_list_work.submit(lambda:None)
        self.material_work.submit(lambda:None)
        self.source_output_root=self._output_root()
        self.draw_effects=bool(self.effects_var.get())   # read here: the worker never touches Tk
        self.source_work.submit(self._load_geometry,root,ident,path,self.native_lod.get(),self._look_index(),self.source_output_root,self.setups.get(ident))
        self._redraw_gallery()

    def _redraw_gallery(self):
        """The grid highlights the tile of the look shown."""
        gallery=getattr(self,'gallery',None)
        if gallery is not None:gallery._schedule_redraw()

    def _load_geometry(self,root,ident,path,lod,look,output_root,setup=None):
        """The source worker's load: geometry first; animations and materials follow on their own workers."""
        return self.source_loader.load(root,ident,path,lod,look,output_root,True,defer_materials=True,effects=self.draw_effects,setup=setup)

    def _model_info_text(self,pending=False):
        notes=[self.viewport.shading_error,getattr(self.viewport,'shading_warning','')]
        if pending:notes.append('Loading materials… (neutral preview until they are ready)')
        return '\n'.join(t for t in notes if t)

    def _apply_materials(self,payload):
        """A model's materials (load_materials) for the model still shown: textures, rules and the texture list."""
        current=self.source_payload
        if current is None or (current['model_id'],current['source_path'])!=(payload['model_id'],payload['source_path']):return
        current.update({key:payload[key] for key in self.viewport.MATERIAL_KEYS},paint=payload.get('paint'),materials_pending=False)
        self.viewport.set_materials(payload)
        self._update_source_controls(current)
        self.model_textures._set_texture_list(current)
        self.source_text=source_details(current,getattr(self.selected_record,'used_by','') or '',self.viewport.native_translation)
        self._render_details()
        self.model_info.set(self._model_info_text())

    def _reset(self,message):
        self.generation+=1
        self.detail_work.submit(lambda:None)
        self.artifact_work.submit(lambda:None)
        self.active_ref,self.details,self.review_report=None,None,None
        self.inspect_button.configure(state='disabled')
        for box,var,value in [(self.clip_box,self.clip_var,'Saved pose'),(self.variant_box,self.variant_var,'Saved visibility'),(self.lod_box,self.lod_var,'Saved LOD')]:
            box.configure(values=(),state='disabled');var.set(value)
        self.frame_box.configure(state='disabled')
        self.status_var.set(message)
        self.build_text=message
        self._render_details()

    def _request_placements(self,path):
        from nwo.app.links import placement_lines
        self.placement_text='Placed in levels: reading asset links…'
        def show(links):
            if not self.source_payload or self.source_payload['source_path']!=path:return
            self.placement_text=('\n'.join(placement_lines(links.model_placements(path))) if links is not None
                                 else 'Placed in levels: '+self.links.message)
            self._render_details()
        self.links.request(show,key='placements')

    def _choose_result(self,index):
        if index<0 or index>=len(self.refs):return
        self._reset('Checking selected result receipts and files…')
        self.active_ref=self.refs[index]
        ref=self.active_ref
        self._load_source_identity(ref.model_id,ref.source_path,self.app.source_var.get().strip() or self._source_root(ref))
        self.detail_work.submit(lambda ref:catalog.inspect_result(ref,verify_blend=True),self.active_ref)

    def _describe(self,message):
        self.description.configure(state='normal');self.description.delete('1.0','end')
        self.description.insert('1.0',message);self.description.configure(state='disabled')

    def _render_details(self):
        # Source facts from the game files first; a saved build in the output root, when present, below.
        parts=[self.source_text or 'Loading the model from the game files…']
        if self.source_text and self.placement_text:parts.append(self.placement_text)
        if self.build_text:parts.append('Build in the output root\n'+self.build_text)
        self._describe('\n\n'.join(parts))

    def _show_details(self,details):
        self.details=normalize_details(details)
        d=self.details
        self.status_var.set(f"{d.get('kind','unknown').title()} · {d.get('support_status','unknown').title()}")
        self.build_text='\n'.join([*d.get('summary',[]),*d.get('limitations',[])])
        self._render_details()
        okay=d.get('integrity_verified') and bool(d.get('blend_path'))
        self.inspect_button.configure(state='normal' if okay and self.review is None else 'disabled')

    def _open_blend(self):
        if self.details and self.details.get('blend_path'):
            blender=self.app.blender_var.get().strip()
            if not blender or not Path(blender).is_file():
                self.status_var.set('Choose Blender to open this optional saved scene. The 3D model tab works without it.')
                return
            self._open(self.details['blend_path'],blender=blender)

    def _open_folder(self):
        if self.details and self.details.get('blend_path'):self._open(Path(self.details['blend_path']).parent)
        elif self.active_ref:self._open(self.active_ref.root_path)

    def _open(self,path,blender=None):
        try:open_local(path,blender)
        except Exception as error:self.app.messagebox.showerror('Open artifact',str(error))

    def _drain(self):
        if self.closed:return
        try:
            self._drain_once()
        except Exception as error:   # a failed handler must not stop the pump the later results need
            traceback.print_exc()
            self.status_var.set(f'Internal error: {type(error).__name__}: {error}')
        self.app.root.after(100,self._drain)

    def _drain_once(self):
        for worker,kind in [(self.meta_work,'metadata'),(self.detail_work,'details'),(self.artifact_work,'artifact'),(self.source_work,'source'),(self.material_work,'materials'),(self.anim_work,'animation'),(self.clip_list_work,'clip_list'),(self.motion_work,'motion')]:
            try:
                while True:
                    generation,payload,error=worker.events.get_nowait()
                    if generation!=worker.generation:continue
                    if error:
                        if kind=='animation':
                            self.frame_text.set('Cannot play');self.model_info.set(error);continue
                        if kind=='clip_list':
                            self.frame_text.set('Animations unavailable');self.status_var.set(error);continue
                        if kind=='materials':
                            self.model_info.set('Materials unavailable: '+error);self.status_var.set(error);continue
                        self.status_var.set(error)
                        if kind=='source':
                            self.viewport.clear(error);self.model_info.set(error)
                            self.model_textures._clear_texture_list(error)
                            path,ident=(self.source_selection or ('','',''))[2],(self.source_selection or ('','',''))[1]
                            self.source_text=f'{path}\nAsset ID: {ident}\nThis model could not be loaded from the game files:\n{error}'
                            self._render_details()
                        continue
                    if payload is None:continue
                    if kind=='metadata':
                        self.refs,self.metadata=payload
                        if self.source_payload is not None:
                            identity=(self.source_payload['model_id'],self.source_payload['source_path'])
                            self.metadata.setdefault(identity,{})['kind']=self.source_payload['kind']
                        self.status_var.set(f'{len(self.refs)} saved results in the output root.')
                        self.app.refresh_table()
                    elif kind=='details':self._show_details(payload)
                    elif kind=='source':
                        self.source_payload=payload
                        self._choose_glow(payload)
                        self.viewport.set_mesh(payload)
                        self.model_info.set('')
                        self._update_source_controls(payload)
                        identity=(payload['model_id'],payload['source_path'])
                        self.metadata.setdefault(identity,{})['kind']=payload['kind']
                        self._set_clips(payload)
                        if payload.get('animation_pending') and self.source_selection:
                            self.clip_list_work.submit(self.source_loader.load_animation,self.source_selection[0],
                                                       payload['model_id'],payload['source_path'],self.source_output_root,
                                                       self.borrowed_var.get(),payload.get('setup'))
                        pending=bool(payload.get('materials_pending'))
                        if pending and self.source_selection:
                            self.material_work.submit(self.source_loader.load_materials,self.source_selection[0],
                                                      payload['model_id'],payload['source_path'],self.source_output_root,payload.get('setup'))
                        else:
                            self.model_textures._set_texture_list(payload)
                        self.source_text=source_details(payload,getattr(self.selected_record,'used_by','') or '',self.viewport.native_translation)
                        self._request_placements(payload['source_path'])
                        self._render_details()
                        self.model_info.set(self._model_info_text(pending))
                    elif kind=='animation':self._clip_decoded(payload)
                    elif kind=='clip_list':self._apply_clip_list(payload)
                    elif kind=='materials':self._apply_materials(payload)
                    elif kind=='motion':self._motion_done(payload)
                    elif kind=='artifact':self._open(payload)
            except queue.Empty:pass
        self.model_textures.drain();self.archive_textures.drain()
        self.links.drain()
        self.flash_tab.drain()
        try:
            while True:
                kind,values=self.review_events.get_nowait()
                if kind=='log':self.app._append_log(str(values['message']))
                else:
                    self.review=None
                    self.app._set_busy()
                    if self.details and self.details.get('integrity_verified'):
                        self.inspect_button.configure(state='normal')
                    if values.get('token')!=self.generation:continue
                    self.inspect_button.configure(state='normal')
                    if kind=='review_error':self.status_var.set(values['message']);self.app._append_log(values['message'],'error')
                    else:
                        report=values['report']
                        if report.get('status')=='cancelled':self.status_var.set('Review cancelled. Master was not saved.');continue
                        self._show_controls(report);self.status_var.set('Saved scene controls loaded. Choose a source frame or keep the saved pose.')
        except queue.Empty:pass

    def close(self):
        self._close_clip_picker()   # release the grabbed Animation list before anything below can wait
        self.closed=True
        self.playback.close()
        self.meta_work.close();self.detail_work.close();self.artifact_work.close();self.source_work.close();self.material_work.close();self.anim_work.close();self.clip_list_work.close();self.motion_work.close();self.assembly_work.close()
        self.model_textures.close();self.archive_textures.close();self.flash_tab.close();self.level_panel.close()
        self.gallery.close()
        self.links.close()
        self.cancel_review()
        self.source_loader.close_translation_pool()
