"""Saved builds in the browser: reading a .blend's own clips, variants and LODs in a Blender process of its own."""
from __future__ import annotations
import json
from pathlib import Path
import threading
import uuid
from nwo.app.workers import ReviewProcess, review_command

ROOT = Path(__file__).resolve().parents[2]


class SavedReview:
    """Part of AssetBrowser (nwo.app.browser), which owns the result chosen and the review events."""

    def _build_saved_scene(self,controls):
        """The controls of a saved scene, filled by _show_controls."""
        tk,ttk=self.tk,self.ttk
        controls.columnconfigure(1,weight=1)
        self.inspect_button=ttk.Button(controls,text='Load saved scene controls',command=lambda:self.start_review('inspect'),state='disabled')
        self.inspect_button.grid(row=0,column=0,columnspan=2,sticky='ew',pady=(0,8))
        self.clip_var=tk.StringVar(value='Saved pose');self.variant_var=tk.StringVar(value='Saved visibility');self.lod_var=tk.StringVar(value='Saved LOD')
        self.clip_box=self._selector(controls,1,'Clip',self.clip_var)
        self.frame_var=tk.StringVar(value='1')
        ttk.Label(controls,text='Source frame').grid(row=2,column=0,sticky='w')
        self.frame_box=ttk.Spinbox(controls,textvariable=self.frame_var,from_=1,to=1,state='disabled',width=12)
        self.frame_box.grid(row=2,column=1,sticky='ew',pady=5)
        self.timing_var=tk.StringVar(value='Load the scene to read supported source timing.')
        ttk.Label(controls,textvariable=self.timing_var,wraplength=390).grid(row=3,column=0,columnspan=2,sticky='ew')
        self.variant_box=self._selector(controls,4,'Variant',self.variant_var)
        self.lod_box=self._selector(controls,5,'Look / LOD',self.lod_var)
        self.selector_note=tk.StringVar(value='Variants and LODs are available only when source identities are recorded in this saved scene.')
        ttk.Label(controls,textvariable=self.selector_note,wraplength=390).grid(row=6,column=0,columnspan=2,sticky='ew',pady=6)
        ttk.Button(controls,text='Cancel review',command=self.cancel_review).grid(row=8,column=0,columnspan=2,sticky='ew')
        ttk.Label(controls,text='Shared review HDRI · Cycles OptiX RTX 3060\nSource timing; additive clips are standalone previews.',wraplength=390,style='Muted.TLabel').grid(row=9,column=0,columnspan=2,sticky='ew',pady=8)
        self.clip_box.bind('<<ComboboxSelected>>',lambda _e:self._clip_changed())

    def _selector(self,parent,row,label,variable):
        self.ttk.Label(parent,text=label).grid(row=row,column=0,sticky='w',padx=(0,6))
        box=self.ttk.Combobox(parent,textvariable=variable,state='disabled')
        box.grid(row=row,column=1,sticky='ew',pady=5)
        return box

    def _clip_changed(self):
        index=self.clip_box.current()-1
        rows=(self.review_report or {}).get('clips',[])
        if index<0:
            self.frame_box.configure(state='disabled');self.timing_var.set('Saved pose and frame are retained.');return
        row=rows[index]
        self.frame_box.configure(from_=row['frame_start'],to=row['frame_end'],state='normal')
        self.frame_var.set(str(row['frame_start']))
        self.timing_var.set(f"Frames {row['frame_start']}–{row['frame_end']} at {row['fps']:g} source fps · {row.get('kind') or 'source clip'}")

    def start_review(self,mode):
        if self.review or self.app.runner or (self.app.worker and self.app.worker.is_alive()):
            self.status_var.set('Wait for the active scan, batch or review to finish.');return
        if not self.details or not self.details.get('integrity_verified'):return
        blender=Path(self.app.blender_var.get())
        if not blender.is_file():self.status_var.set('Choose a valid Blender executable.');return
        request={'schema':'rcps4-asset-review-request-v1','mode':mode,
                 'master_blend':str(self.details['blend_path']),'master_sha256':self.details['blend_sha256']}
        run_dir=ROOT/'.cache'/'reviews'/uuid.uuid4().hex
        run_dir.mkdir(parents=True)
        request.update(output_dir=str(run_dir),report_path=str(run_dir/'report.json'))
        request_path=run_dir/'request.json';request_path.write_text(json.dumps(request,indent=2),encoding='utf8')
        token=self.generation
        self.review=ReviewProcess(review_command(blender,ROOT/'nwo'/'pipeline'/'review.py',request_path),run_dir/'report.json',ROOT,event=lambda kind,**v:self.review_events.put((kind,v)))
        self.status_var.set('Reading saved scene…')
        self.inspect_button.configure(state='disabled')
        self.app.start_button.configure(state='disabled')
        def work():
            try:
                report=self.review.run()
                self.review_events.put(('review_done',{'report':report,'token':token,'mode':mode}))
            except Exception as error:self.review_events.put(('review_error',{'message':str(error),'token':token}))
        self.review_worker=threading.Thread(target=work,daemon=True);self.review_worker.start()

    def cancel_review(self):
        if self.review:
            self.status_var.set('Stopping the owned review process…')
            threading.Thread(target=self.review.cancel,daemon=True).start()

    def _show_controls(self,report):
        self.review_report=report
        for key,box,var,first in [('clips',self.clip_box,self.clip_var,'Saved pose'),('variants',self.variant_box,self.variant_var,'Saved visibility'),('lods',self.lod_box,self.lod_var,'Saved LOD')]:
            rows=report.get(key,[])
            values=[first]+[r.get('selector') or r.get('label') for r in rows]
            box.configure(values=values,state='readonly' if rows else 'disabled');box.current(0)
        self._clip_changed()
        self.selector_note.set('\n'.join(filter(None,[report.get('variants_unavailable_reason'),report.get('lods_unavailable_reason')])))
